package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	satomic "sync/atomic"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/catalog"
	"github.com/yetone/magpie/internal/provider"
)

func setupBundledTest(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	resetCodexBundledCache()
	wasReaders, wasRun, wasExec := codexReaders, codexBundledRun, codexBundledExecInTests
	t.Cleanup(func() {
		codexReaders = wasReaders
		codexBundledRun = wasRun
		codexBundledExecInTests = wasExec
		resetCodexBundledCache()
	})
	return home
}

func makeFakeBin(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCodexLocalBundledWeakestLinkAndDynamicGate(t *testing.T) {
	home := setupBundledTest(t)
	bin180 := makeFakeBin(t, home, "codex-180")
	bin172 := makeFakeBin(t, home, "codex-172")
	binDev := makeFakeBin(t, home, "codex-dev")

	var readers []CodexReader
	codexReaders = func(place) []CodexReader { return readers }

	var calls satomic.Int32
	codexBundledRun = func(_ context.Context, bin string) ([]byte, error) {
		calls.Add(1)
		switch bin {
		case bin180, binDev:
			return []byte(`{"models":[{"slug":"gpt-6.2-sol","model_messages":{"instructions_template":"v180 template","extra":"big"},"tool_mode":"code_mode_only","multi_agent_reasoning_effort":"xhigh"}]}`), nil
		case bin172:
			return nil, &exec.ExitError{ProcessState: exitCodeState(t, 2)}
		default:
			return nil, errors.New("unexpected bin")
		}
	}

	ms := []catalog.Model{{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2-Sol"}}

	// 1. Single reader 0.180.0: probes once, exposes full messages.
	readers = []CodexReader{{Kind: "cli", Version: "0.180.0", bin: bin180}}
	got, allow := codexLocalBundled(here(home), ms, true)
	if !allow || got["gpt-6.2-sol"].BaseInstructions != "v180 template" || got["gpt-6.2-sol"].Messages["extra"] != "big" {
		t.Fatalf("step 1: allow=%v got=%+v", allow, got)
	}
	if calls.Load() != 1 {
		t.Fatalf("step 1: calls=%d, want 1", calls.Load())
	}

	// 2. Older reader 0.172.0 appears (unsupported --bundled): dynamically masks
	// model_messages while reusing cached 0.180.0 entry (1 probe for 172, 0 for 180).
	readers = []CodexReader{
		{Kind: "cli", Version: "0.180.0", bin: bin180},
		{Kind: "app", Version: "0.172.0", bin: bin172},
	}
	got, allow = codexLocalBundled(here(home), ms, true)
	if allow {
		t.Fatalf("step 2: expected allow=false when older 0.172.0 reader exists")
	}
	if got["gpt-6.2-sol"].BaseInstructions != "v180 template" || got["gpt-6.2-sol"].MultiAgentReasoningEffort != "xhigh" {
		t.Fatalf("step 2: expected non-message fields preserved, got=%+v", got)
	}
	if calls.Load() != 2 {
		t.Fatalf("step 2: calls=%d, want 2 (1 for 180 + 1 for 172)", calls.Load())
	}

	// 3. Unknown-version or non-semver reader ("dev", "0.180.1+abc", whitespace)
	// also masks model_messages, never bypassing the version gate via Atoi -> 0.
	for _, badVer := range []string{"", "dev", "nightly", "0.180.1+abc", " 0.180.0 "} {
		readers = []CodexReader{
			{Kind: "cli", Version: "0.180.0", bin: bin180},
			{Kind: "ide", Version: badVer, bin: bin172},
		}
		got, allow = codexLocalBundled(here(home), ms, true)
		if allow {
			t.Fatalf("bad version %q bypassed weakest-link gate", badVer)
		}
		if got["gpt-6.2-sol"].BaseInstructions != "v180 template" {
			t.Fatalf("bad version %q lost base_instructions: %+v", badVer, got)
		}
	}
	// Non-semver reader as the ONLY probeable binary beside an older semver
	// reader must also never expose model_messages.
	readers = []CodexReader{
		{Kind: "cli", Version: "dev", bin: binDev},
		{Kind: "app", Version: "0.170.0"},
	}
	if _, allow = codexLocalBundled(here(home), ms, true); allow {
		t.Fatalf("non-semver probed reader leaked model_messages to older 0.170.0 reader")
	}

	// 4. App upgrades to 0.180.0: cached entry still holds full Messages so
	// allow flips back to true immediately without re-probing 0.180.0.
	readers = []CodexReader{
		{Kind: "cli", Version: "0.180.0", bin: bin180},
		{Kind: "app", Version: "0.180.0", bin: bin180},
	}
	callsBefore := calls.Load()
	got, allow = codexLocalBundled(here(home), ms, true)
	if !allow || got["gpt-6.2-sol"].Messages["extra"] != "big" {
		t.Fatalf("step 4: allow=%v got=%+v", allow, got)
	}
	if calls.Load() != callsBefore {
		t.Fatalf("step 4: unexpected re-probe (calls %d -> %d)", callsBefore, calls.Load())
	}

	// 5. Caller passes allowMessages=false (T3 Code / secondary home): masks Messages.
	got, allow = codexLocalBundled(here(home), ms, false)
	if allow || got["gpt-6.2-sol"].BaseInstructions != "v180 template" {
		t.Fatalf("step 5: allow=%v got=%+v", allow, got)
	}
}

func TestCodexLocalBundledProbeOrdering(t *testing.T) {
	home := setupBundledTest(t)
	bin165 := makeFakeBin(t, home, "codex-165")
	bin175 := makeFakeBin(t, home, "codex-175")
	bin180 := makeFakeBin(t, home, "codex-180")
	ms := []catalog.Model{{ID: "ark/gpt-6.2-sol"}}

	// Case A: allowMessages=true, 0.175.0 & 0.180.0 both probeable -> probes 0.175.0 first, allow=true.
	var probed []string
	codexReaders = func(place) []CodexReader {
		return []CodexReader{
			{Kind: "cli", Version: "0.180.0", bin: bin180},
			{Kind: "app", Version: "0.175.0", bin: bin175},
		}
	}
	codexBundledRun = func(_ context.Context, bin string) ([]byte, error) {
		probed = append(probed, bin)
		return []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"from-` + filepath.Base(bin) + `","model_messages":{"v":"` + filepath.Base(bin) + `"}}]}`), nil
	}
	got, allow := codexLocalBundled(here(home), ms, true)
	if !allow || got["gpt-6.2-sol"].BaseInstructions != "from-codex-175" || len(probed) != 1 || probed[0] != bin175 {
		t.Fatalf("case A: allow=%v got=%+v probed=%v", allow, got, probed)
	}

	// Case B: allowMessages=false (T3 Code / secondary home) -> probes highest (0.180.0) directly.
	resetCodexBundledCache()
	probed = nil
	got, allow = codexLocalBundled(here(home), ms, false)
	if allow || got["gpt-6.2-sol"].BaseInstructions != "from-codex-180" || len(probed) != 1 || probed[0] != bin180 {
		t.Fatalf("case B: allow=%v got=%+v probed=%v", allow, got, probed)
	}

	// Case C: unprobeable older reader (0.172.0 without bin) already blocks messages ->
	// probes highest (0.180.0) directly instead of stale 0.175.0.
	resetCodexBundledCache()
	probed = nil
	codexReaders = func(place) []CodexReader {
		return []CodexReader{
			{Kind: "ide", Version: "0.172.0"},
			{Kind: "app", Version: "0.175.0", bin: bin175},
			{Kind: "cli", Version: "0.180.0", bin: bin180},
		}
	}
	got, allow = codexLocalBundled(here(home), ms, true)
	if allow || got["gpt-6.2-sol"].BaseInstructions != "from-codex-180" || len(probed) != 1 || probed[0] != bin180 {
		t.Fatalf("case C: allow=%v got=%+v probed=%v", allow, got, probed)
	}

	// Case D: lowest 0.165.0 fails with non-zero exit -> falls back to highest (0.180.0), allow=false.
	resetCodexBundledCache()
	probed = nil
	codexReaders = func(place) []CodexReader {
		return []CodexReader{
			{Kind: "cli", Version: "0.175.0", bin: bin175},
			{Kind: "app", Version: "0.180.0", bin: bin180},
			{Kind: "ide", Version: "0.165.0", bin: bin165},
		}
	}
	codexBundledRun = func(_ context.Context, bin string) ([]byte, error) {
		probed = append(probed, bin)
		if bin == bin165 {
			return nil, &exec.ExitError{ProcessState: exitCodeState(t, 2)}
		}
		return []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"from-` + filepath.Base(bin) + `","model_messages":{"v":"` + filepath.Base(bin) + `"}}]}`), nil
	}
	got, allow = codexLocalBundled(here(home), ms, true)
	if allow || got["gpt-6.2-sol"].BaseInstructions != "from-codex-180" {
		t.Fatalf("case D: allow=%v got=%+v probed=%v", allow, got, probed)
	}
	if len(probed) != 2 || probed[0] != bin165 || probed[1] != bin180 {
		t.Fatalf("case D probe order = %v, want [%s %s]", probed, bin165, bin180)
	}
}

func TestCodexLocalBundledSkipsNonLocalAndUnneeded(t *testing.T) {
	home := setupBundledTest(t)
	bin := makeFakeBin(t, home, "codex")
	codexReaders = func(place) []CodexReader {
		return []CodexReader{{Kind: "cli", Version: "0.180.0", bin: bin}}
	}
	var calls satomic.Int32
	codexBundledRun = func(context.Context, string) ([]byte, error) {
		calls.Add(1)
		return []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"x"}]}`), nil
	}

	openAI := []catalog.Model{{ID: "ark/gpt-6.2-sol"}}
	nonOpenAI := []catalog.Model{{ID: "anthropic/claude-opus-5"}, {ID: "deepseek/deepseek-v4.1-flash"}}

	// Headless portable config generation (at.gen) must never probe.
	genAt := here(home)
	genAt.gen = true
	if got, allow := codexLocalBundled(genAt, openAI, true); got != nil || allow {
		t.Errorf("at.gen probed: got=%v allow=%v", got, allow)
	}

	// WSL (at.spell != nil) must never probe host binary.
	wslAt := here(home)
	wslAt.spell = func(s string) string { return s }
	if got, allow := codexLocalBundled(wslAt, openAI, true); got != nil || allow {
		t.Errorf("at.spell probed: got=%v allow=%v", got, allow)
	}

	// Non-OpenAI-only model list must never probe.
	if got, allow := codexLocalBundled(here(home), nonOpenAI, true); got != nil || allow {
		t.Errorf("non-OpenAI list probed: got=%v allow=%v", got, allow)
	}

	// Signed-in ChatGPT user whose models_cache.json already covers the OpenAI slug must never probe.
	codexDir := filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(codexDir, "models_cache.json"), []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"cached"}]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, allow := codexLocalBundled(here(home), openAI, true); got != nil || allow {
		t.Errorf("cache-covered list probed: got=%v allow=%v", got, allow)
	}

	if calls.Load() != 0 {
		t.Fatalf("expected 0 probe calls, got %d", calls.Load())
	}
}

func TestCodexLocalBundledFailureCachingAndSingleflight(t *testing.T) {
	home := setupBundledTest(t)
	bin := makeFakeBin(t, home, "codex")
	r := CodexReader{Kind: "cli", Version: "0.180.0", bin: bin}
	codexReaders = func(place) []CodexReader { return []CodexReader{r} }
	ms := []catalog.Model{{ID: "ark/gpt-6.2-sol"}}

	// 1. Timeout and exit 127 (missing node/interpreter) are cached with transient TTL.
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "timeout", err: context.DeadlineExceeded},
		{name: "exit127", err: &exec.ExitError{ProcessState: exitCodeState(t, 127)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetCodexBundledCache()
			var calls satomic.Int32
			codexBundledRun = func(context.Context, string) ([]byte, error) {
				if calls.Add(1) == 1 {
					return nil, tc.err
				}
				return []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"recovered"}]}`), nil
			}
			if got, _ := codexLocalBundled(here(home), ms, true); got != nil {
				t.Fatalf("first error returned %+v", got)
			}
			if got, _ := codexLocalBundled(here(home), ms, true); got != nil || calls.Load() != 1 {
				t.Fatalf("during TTL: got=%+v calls=%d", got, calls.Load())
			}
			key, _ := codexBundledCacheKey(r)
			codexBundledCache.mu.Lock()
			e := codexBundledCache.entries[key]
			if e.permanent || e.expiresAt.IsZero() {
				codexBundledCache.mu.Unlock()
				t.Fatalf("%s should be transient, got permanent=%v expiresAt=%v", tc.name, e.permanent, e.expiresAt)
			}
			e.expiresAt = time.Now().Add(-time.Second)
			codexBundledCache.entries[key] = e
			codexBundledCache.mu.Unlock()

			if got, allow := codexLocalBundled(here(home), ms, true); !allow || got["gpt-6.2-sol"].BaseInstructions != "recovered" || calls.Load() != 2 {
				t.Fatalf("after TTL retry: allow=%v got=%+v calls=%d", allow, got, calls.Load())
			}
		})
	}

	// 2. Singleflight deduplicates concurrent probes for the same binary.
	resetCodexBundledCache()
	var calls satomic.Int32
	gate := make(chan struct{})
	started := make(chan struct{}, 1)
	codexBundledRun = func(context.Context, string) ([]byte, error) {
		calls.Add(1)
		select {
		case started <- struct{}{}:
		default:
		}
		<-gate
		return []byte(`{"models":[{"slug":"gpt-6.2-sol","base_instructions":"shared"}]}`), nil
	}
	var wg sync.WaitGroup
	results := make([]string, 8)
	for i := range results {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			got, _ := codexLocalBundled(here(home), ms, true)
			results[idx] = got["gpt-6.2-sol"].BaseInstructions
		}(i)
	}
	<-started
	time.Sleep(15 * time.Millisecond)
	close(gate)
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("singleflight calls = %d, want 1", calls.Load())
	}
	for i, s := range results {
		if s != "shared" {
			t.Errorf("goroutine %d got %q, want shared", i, s)
		}
	}
}

func TestCodexLocalBundledRealSubprocessAndCacheEviction(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell script fixture")
	}
	home := setupBundledTest(t)
	codexBundledExecInTests = true
	codexBundledRun = nil

	script := filepath.Join(home, "codex-shim")
	writeScript := func(ver string) {
		t.Helper()
		payload, _ := json.Marshal(map[string]any{
			"models": []map[string]any{{
				"slug":                         "gpt-6.2-sol",
				"model_messages":               map[string]any{"instructions_template": "real-" + ver, "marker": ver},
				"tool_mode":                    "code_mode_only",
				"multi_agent_reasoning_effort": "xhigh",
			}},
		})
		src := "#!/bin/sh\nif [ \"$1\" = \"debug\" ] && [ \"$2\" = \"models\" ] && [ \"$3\" = \"--bundled\" ]; then\n  printf '%s' '" + string(payload) + "'\n  exit 0\nfi\nexit 2\n"
		if err := os.WriteFile(script, []byte(src), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	writeScript("0.180.0")
	ver := "0.180.0"
	codexReaders = func(place) []CodexReader {
		return []CodexReader{{Kind: "cli", Version: ver, bin: script}}
	}
	ms := []catalog.Model{{ID: "ark/gpt-6.2-sol"}}

	got, allow := codexLocalBundled(here(home), ms, true)
	if !allow || got["gpt-6.2-sol"].BaseInstructions != "real-0.180.0" || got["gpt-6.2-sol"].Messages["marker"] != "0.180.0" {
		t.Fatalf("v1 subprocess: allow=%v got=%+v", allow, got)
	}

	// Upgrading version invalidates cache key and evicts the previous entry for
	// the same binary path.
	writeScript("0.181.0")
	ver = "0.181.0"
	got, allow = codexLocalBundled(here(home), ms, true)
	if !allow || got["gpt-6.2-sol"].BaseInstructions != "real-0.181.0" || got["gpt-6.2-sol"].Messages["marker"] != "0.181.0" {
		t.Fatalf("v2 subprocess: allow=%v got=%+v", allow, got)
	}
	codexBundledCache.mu.Lock()
	cacheLen := len(codexBundledCache.entries)
	codexBundledCache.mu.Unlock()
	if cacheLen != 1 {
		t.Errorf("cache retained stale entry after upgrade: len = %d, want 1", cacheLen)
	}
}

func TestCodexLocalBundledEndToEndPaths(t *testing.T) {
	home := syncHome(t)
	resetCodexBundledCache()
	wasReaders, wasRun, wasExec := codexReaders, codexBundledRun, codexBundledExecInTests
	t.Cleanup(func() {
		codexReaders = wasReaders
		codexBundledRun = wasRun
		codexBundledExecInTests = wasExec
		resetCodexBundledCache()
	})

	// Configure a local custom provider serving gpt-6.2-sol with no models_cache.json.
	if err := provider.Save(provider.Provider{
		ID:        "arktest",
		Name:      "Ark Test",
		Responses: "http://127.0.0.1:1/v1",
		Key:       "k",
		Models:    []string{"gpt-6.2-sol"},
	}); err != nil {
		t.Fatal(err)
	}
	catalog.Touched()

	bin180 := makeFakeBin(t, home, "codex-180")
	var readers []CodexReader
	codexReaders = func(place) []CodexReader { return readers }
	var calls satomic.Int32
	codexBundledRun = func(context.Context, string) ([]byte, error) {
		calls.Add(1)
		return []byte(`{"models":[{"slug":"gpt-6.2-sol","model_messages":{"instructions_template":"local-e2e-prompt","rich":"63kb"},"tool_mode":"code_mode_only","multi_agent_reasoning_effort":"xhigh"}]}`), nil
	}

	readModel := func(path string) map[string]any {
		t.Helper()
		var doc struct {
			Models []map[string]any `json:"models"`
		}
		if err := json.Unmarshal([]byte(readFile(path)), &doc); err != nil {
			t.Fatal(err)
		}
		for _, m := range doc.Models {
			if m["slug"] == "arktest/gpt-6.2-sol" {
				return m
			}
		}
		t.Fatalf("arktest/gpt-6.2-sol not found in %s", path)
		return nil
	}

	// 1. Local Codex disk catalog with single 0.180.0 reader gets full model_messages.
	readers = []CodexReader{{Kind: "cli", Version: "0.180.0", bin: bin180}}
	if err := codex(home).Fields[0].Set("arktest/gpt-6.2-sol"); err != nil {
		t.Fatal(err)
	}
	diskPath := filepath.Join(home, ".codex", "magpie-models.json")
	e := readModel(diskPath)
	msgs, _ := e["model_messages"].(map[string]any)
	if e["base_instructions"] != "local-e2e-prompt" || msgs == nil || msgs["rich"] != "63kb" || e["tool_mode"] != "code_mode_only" {
		t.Fatalf("disk with single reader: %+v", e)
	}

	// 2. Older reader arrives -> re-syncing via codex(home) runs codexcat.Keep and
	// strips model_messages from disk while keeping base_instructions & tool_mode.
	readers = []CodexReader{
		{Kind: "cli", Version: "0.180.0", bin: bin180},
		{Kind: "app", Version: "0.170.0"},
	}
	if err := codex(home).Fields[0].Set("arktest/gpt-6.2-sol"); err != nil {
		t.Fatal(err)
	}
	e = readModel(diskPath)
	if e["base_instructions"] != "local-e2e-prompt" || e["tool_mode"] != "code_mode_only" {
		t.Fatalf("disk after downgrade lost base_instructions/tool_mode: %+v", e)
	}
	if _, hasMsgs := e["model_messages"]; hasMsgs {
		t.Fatalf("disk after downgrade kept stale model_messages: %+v", e["model_messages"])
	}

	// 3. T3 Code catalog gets local instructions/tool_mode but never model_messages.
	readers = []CodexReader{{Kind: "cli", Version: "0.180.0", bin: bin180}}
	t3Path := filepath.Join(home, "settings.json")
	if err := t3CodexCatalogPut(t3Path); err != nil {
		t.Fatal(err)
	}
	e = readModel(t3CodexCatalog(t3Path))
	if e["base_instructions"] != "local-e2e-prompt" || e["tool_mode"] != "code_mode_only" {
		t.Fatalf("T3 Code catalog: %+v", e)
	}
	if _, hasMsgs := e["model_messages"]; hasMsgs {
		t.Fatalf("T3 Code catalog leaked model_messages: %+v", e["model_messages"])
	}

	// 4. Headless `Generate(GenRequest{Agent: "codex"})` must NEVER probe local binary.
	resetCodexBundledCache()
	callsBefore := calls.Load()
	res, err := Generate(GenRequest{
		Agent:   "codex",
		Gateway: genTestGW,
		Key:     genTestKey,
		Models:  []string{"arktest/gpt-6.2-sol"},
		Model:   "arktest/gpt-6.2-sol",
	})
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != callsBefore {
		t.Fatalf("Generate(codex) probed local codex binary (%d calls)", calls.Load()-callsBefore)
	}
	foundCat := false
	for _, f := range res.Files {
		if f.Path == ".codex/magpie-models.json" {
			foundCat = true
			var doc struct {
				Models []map[string]any `json:"models"`
			}
			if err := json.Unmarshal([]byte(f.Content), &doc); err != nil {
				t.Fatal(err)
			}
			for _, m := range doc.Models {
				if m["slug"] == "arktest/gpt-6.2-sol" {
					if m["base_instructions"] == "local-e2e-prompt" {
						t.Errorf("Generate(codex) leaked local bundled prompt into portable output")
					}
					if _, hasMsgs := m["model_messages"]; hasMsgs {
						t.Errorf("Generate(codex) leaked local model_messages into portable output")
					}
				}
			}
		}
	}
	if !foundCat {
		t.Fatalf("Generate(codex) did not emit .codex/magpie-models.json")
	}
}

func TestCodexReaderBinDiscovery(t *testing.T) {
	dir := t.TempDir()

	// macOS bundle binary discovery (prefers CodexCLI.app, falls back to codex-cli/bin/codex).
	bundle := filepath.Join(dir, "ChatGPT.app")
	fallbackBin := filepath.Join(bundle, "Contents", "Resources", "codex-cli", "bin", "codex")
	writeFile(t, fallbackBin, "bin")
	if got := bundledCodexBin(bundle); got != fallbackBin {
		t.Errorf("bundledCodexBin fallback = %q, want %q", got, fallbackBin)
	}
	primaryBin := filepath.Join(bundle, "Contents", "Resources", "codex-cli", "CodexCLI.app", "Contents", "MacOS", "codex")
	writeFile(t, primaryBin, "bin")
	if got := bundledCodexBin(bundle); got != primaryBin {
		t.Errorf("bundledCodexBin primary = %q, want %q", got, primaryBin)
	}

	// Windows store binary discovery ignores directories and prefers app/resources/codex.exe.
	storeRoot := filepath.Join(dir, "store")
	if err := os.MkdirAll(filepath.Join(storeRoot, "app", "resources", "codex.exe"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := storeCodexBin(storeRoot); got != "" {
		t.Errorf("storeCodexBin returned directory %q", got)
	}
	storeExe := filepath.Join(storeRoot, "resources", "codex.exe")
	writeFile(t, storeExe, "exe")
	if got := storeCodexBin(storeRoot); got != storeExe {
		t.Errorf("storeCodexBin = %q, want %q", got, storeExe)
	}

	// Extension binary discovery prefers matching host OS/arch target directory,
	// including VS Code's real macos-aarch64 / win32-x64 naming.
	extDir := filepath.Join(dir, "ext")
	binName := "codex"
	hostDir := fmt.Sprintf("%s-%s", runtime.GOOS, runtime.GOARCH)
	switch runtime.GOOS {
	case "darwin":
		if runtime.GOARCH == "arm64" {
			hostDir = "macos-aarch64"
		} else {
			hostDir = "macos-x86_64"
		}
	case "windows":
		binName = "codex.exe"
		if runtime.GOARCH == "amd64" {
			hostDir = "win32-x64"
		}
	}
	otherTarget := filepath.Join(extDir, "bin", "aaaa-otheros-otherarch", binName)
	hostTarget := filepath.Join(extDir, "bin", hostDir, binName)
	writeFile(t, otherTarget, "other")
	writeFile(t, hostTarget, "host")
	if got := extensionCodexBin(extDir); got != hostTarget {
		t.Errorf("extensionCodexBin = %q, want host target %q", got, hostTarget)
	}
}

func exitCodeState(t *testing.T, code int) *os.ProcessState {
	t.Helper()
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.Command("cmd", "/c", fmt.Sprintf("exit %d", code))
	} else {
		cmd = exec.Command("sh", "-c", fmt.Sprintf("exit %d", code))
	}
	err := cmd.Run()
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		t.Fatalf("expected ExitError, got %v", err)
	}
	return ee.ProcessState
}
