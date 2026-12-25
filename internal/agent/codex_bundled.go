package agent

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/catalog"
	"github.com/yetone/magpie/internal/codexcat"
	"github.com/yetone/magpie/internal/proc"
)

const (
	codexBundledTimeout      = 3 * time.Second
	codexBundledTransientTTL = 5 * time.Minute
	codexBundledCacheMax     = 16
)

// codexBundledRun overrides the subprocess probe in tests. When nil in a test
// binary, real subprocess probing is skipped unless codexBundledExecInTests is
// set so unrelated tests stay deterministic regardless of the host's codex CLI.
var (
	codexBundledRun         func(ctx context.Context, bin string) ([]byte, error)
	codexBundledExecInTests bool
)

type codexBundledCacheEntry struct {
	resolved  string
	entries   map[string]codexcat.LocalBundledEntry
	permanent bool      // unsupported binary or invalid output: keep until binary identity changes
	expiresAt time.Time // transient failure (timeout / exec start error / missing runtime): retry after TTL
}

type codexBundledFlight struct {
	done chan struct{}
	res  codexBundledCacheEntry
}

var codexBundledCache struct {
	mu      sync.Mutex
	entries map[string]codexBundledCacheEntry
	flights map[string]*codexBundledFlight
}

func resetCodexBundledCache() {
	codexBundledCache.mu.Lock()
	codexBundledCache.entries = nil
	codexBundledCache.flights = nil
	codexBundledCache.mu.Unlock()
}

// codexLocalBundled probes the local Codex binary's bundled catalog on demand
// when ms contains an OpenAI model slug missing from models_cache.json.
func codexLocalBundled(at place, ms []catalog.Model, allowMessages bool) (map[string]codexcat.LocalBundledEntry, bool) {
	if at.spell != nil || at.gen || !codexcat.HasOpenAIModel(ms) {
		return nil, false
	}
	if !codexcat.NeedsLocalBundled(ms, codexcat.CacheEntries()) {
		return nil, false
	}
	return codexLocalBundledReaders(codexReaders(at), allowMessages)
}

// codexLocalBundledWith is codexLocalBundled reusing a caller-provided
// codexReaders snapshot so one catalog write scans local readers once.
//
// Probing is strictly skipped for WSL (at.spell != nil) and headless portable
// config generation (at.gen). Cached entries always retain their full four
// read-only fields (including model_messages); whether model_messages may be
// exposed is decided dynamically on every call from rs (weakest-link version
// gate) and the caller's allowMessages flag.
func codexLocalBundledWith(at place, rs []CodexReader, ms []catalog.Model, allowMessages bool) (map[string]codexcat.LocalBundledEntry, bool) {
	if at.spell != nil || at.gen || !codexcat.HasOpenAIModel(ms) {
		return nil, false
	}
	if !codexcat.NeedsLocalBundled(ms, codexcat.CacheEntries()) {
		return nil, false
	}
	return codexLocalBundledReaders(rs, allowMessages)
}

func codexLocalBundledReaders(rs []CodexReader, allowMessages bool) (map[string]codexcat.LocalBundledEntry, bool) {
	candidates := codexBundledCandidates(rs, allowMessages)
	if len(candidates) == 0 {
		return nil, false
	}
	for _, r := range candidates {
		entries, ok := probeCodexBundled(r)
		if !ok || len(entries) == 0 {
			continue
		}
		return entries, allowMessages && codexLocalMessagesSafe(rs, r.Version)
	}
	return nil, false
}

// isCodexSemver reports whether v parses as a clean numeric semver
// (major.minor.patch with optional -prerelease, no surrounding whitespace and
// no +build metadata) so Newer comparisons never silently coerce malformed
// strings like "dev" to 0.
func isCodexSemver(v string) bool {
	if v != strings.TrimSpace(v) {
		return false
	}
	v = strings.TrimPrefix(v, "v")
	if v == "" || strings.Contains(v, "+") {
		return false
	}
	num, pre, hasPre := strings.Cut(v, "-")
	if hasPre && pre == "" {
		return false
	}
	parts := strings.Split(num, ".")
	if len(parts) != 3 {
		return false
	}
	for _, p := range parts {
		if p == "" {
			return false
		}
		if _, err := strconv.Atoi(p); err != nil {
			return false
		}
	}
	return true
}

// codexBundledCandidates returns local readers with a known binary path in
// probe order:
//   - When allowMessages is true and the lowest-version probeable reader would
//     actually satisfy codexLocalMessagesSafe(rs, ...), try that lowest reader
//     first so its bundled model_messages stay compatible with every newer
//     shared reader; if it lacks `debug models --bundled`, fall back highest
//     down (messages will be masked, so newer instructions win).
//   - Otherwise (allowMessages is false, or an unknown/older unprobeable
//     reader already prevents exposing model_messages), probe known valid
//     semver versions highest down, then unknown/non-semver versions.
func codexBundledCandidates(rs []CodexReader, allowMessages bool) []CodexReader {
	var known, unknown []CodexReader
	for _, r := range rs {
		if r.bin == "" {
			continue
		}
		if isCodexSemver(r.Version) {
			known = append(known, r)
		} else {
			unknown = append(unknown, r)
		}
	}
	slices.SortStableFunc(known, func(a, b CodexReader) int {
		switch {
		case a.Version == b.Version:
			return 0
		case Newer(a.Version, b.Version):
			return -1
		case Newer(b.Version, a.Version):
			return 1
		default:
			return strings.Compare(b.Version, a.Version)
		}
	})
	if allowMessages && len(known) > 1 && codexLocalMessagesSafe(rs, known[len(known)-1].Version) {
		lowestVer := known[len(known)-1].Version
		split := len(known) - 1
		for split > 0 && !Newer(known[split-1].Version, lowestVer) {
			split--
		}
		// Move all readers tied at the lowest version to the front, keeping
		// higher-version fallbacks in descending order behind them.
		reordered := make([]CodexReader, 0, len(known))
		reordered = append(reordered, known[split:]...)
		reordered = append(reordered, known[:split]...)
		known = reordered
	}
	return append(known, unknown...)
}

// codexLocalMessagesSafe reports whether probedVersion and every reader in rs
// are valid numeric semvers and every reader is at least as new as
// probedVersion, so model_messages extracted from probedVersion can safely be
// read by every shared local Codex reader.
func codexLocalMessagesSafe(rs []CodexReader, probedVersion string) bool {
	if !isCodexSemver(probedVersion) || len(rs) == 0 {
		return false
	}
	for _, r := range rs {
		if !isCodexSemver(r.Version) || Newer(probedVersion, r.Version) {
			return false
		}
	}
	return true
}

// codexBundledCacheKey identifies a local binary by its resolved path (via
// proc.RealPath so Windows NTFS junctions resolve too), size, modification
// time, and detected reader version (covering shims/wrappers whose stub script
// stays unchanged across package upgrades).
func codexBundledCacheKey(r CodexReader) (key, resolved string) {
	resolved = filepath.Clean(r.bin)
	if real, err := proc.RealPath(r.bin); err == nil && real != "" {
		resolved = filepath.Clean(real)
	}
	var size, mtime int64
	if info, err := os.Stat(resolved); err == nil {
		size = info.Size()
		mtime = info.ModTime().UnixNano()
	}
	return fmt.Sprintf("%s|%d|%d|%s", resolved, size, mtime, r.Version), resolved
}

func probeCodexBundled(r CodexReader) (map[string]codexcat.LocalBundledEntry, bool) {
	key, resolved := codexBundledCacheKey(r)
	now := time.Now()

	codexBundledCache.mu.Lock()
	if e, ok := codexBundledCache.entries[key]; ok {
		if len(e.entries) > 0 || e.permanent || now.Before(e.expiresAt) {
			codexBundledCache.mu.Unlock()
			return e.entries, len(e.entries) > 0
		}
		delete(codexBundledCache.entries, key)
	}
	if fl, ok := codexBundledCache.flights[key]; ok {
		codexBundledCache.mu.Unlock()
		<-fl.done
		return fl.res.entries, len(fl.res.entries) > 0
	}
	fl := &codexBundledFlight{done: make(chan struct{})}
	if codexBundledCache.flights == nil {
		codexBundledCache.flights = map[string]*codexBundledFlight{}
	}
	codexBundledCache.flights[key] = fl
	codexBundledCache.mu.Unlock()

	res, cacheable := runCodexBundledProbe(r.bin)
	res.resolved = resolved

	codexBundledCache.mu.Lock()
	if cacheable {
		if codexBundledCache.entries == nil {
			codexBundledCache.entries = map[string]codexBundledCacheEntry{}
		}
		// Evict stale cache entries for the same binary path after an upgrade,
		// and bound total cached binaries so long-running processes stay small.
		for k, old := range codexBundledCache.entries {
			if k != key && old.resolved == resolved {
				delete(codexBundledCache.entries, k)
			}
		}
		if len(codexBundledCache.entries) >= codexBundledCacheMax {
			for k := range codexBundledCache.entries {
				if k != key {
					delete(codexBundledCache.entries, k)
					break
				}
			}
		}
		codexBundledCache.entries[key] = res
	}
	fl.res = res
	delete(codexBundledCache.flights, key)
	close(fl.done)
	codexBundledCache.mu.Unlock()

	return res.entries, len(res.entries) > 0
}

func isTransientExitCode(code int) bool {
	if code == 126 || code == 127 {
		return true
	}
	return runtime.GOOS == "windows" && code == 9009
}

func envWithBinDir(bin string) []string {
	dir := filepath.Dir(bin)
	if dir == "" || dir == "." {
		return nil
	}
	env := os.Environ()
	sep := string(os.PathListSeparator)
	for i, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || !strings.EqualFold(k, "PATH") {
			continue
		}
		if v == dir || strings.HasPrefix(v, dir+sep) {
			return nil
		}
		out := slices.Clone(env)
		if v == "" {
			out[i] = k + "=" + dir
		} else {
			out[i] = k + "=" + dir + sep + v
		}
		return out
	}
	return append(slices.Clone(env), "PATH="+dir)
}

func runCodexBundledProbe(bin string) (codexBundledCacheEntry, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), codexBundledTimeout)
	defer cancel()

	var (
		out []byte
		err error
	)
	if run := codexBundledRun; run != nil {
		out, err = run(ctx, bin)
	} else if testing.Testing() && !codexBundledExecInTests {
		return codexBundledCacheEntry{}, false
	} else {
		cmd := proc.ProbeContext(ctx, bin, "debug", "models", "--bundled")
		if env := envWithBinDir(bin); env != nil {
			cmd.Env = env
		}
		out, err = proc.OutputOf(cmd)
	}

	if err != nil {
		var ee *exec.ExitError
		if ctx.Err() == nil && errors.As(err, &ee) && ee.ExitCode() > 0 && !isTransientExitCode(ee.ExitCode()) {
			// Normal non-zero exit (e.g. older Codex without `debug models --bundled`):
			// cache until binary identity changes.
			return codexBundledCacheEntry{permanent: true}, true
		}
		// Timeout, exec start failure, or missing interpreter (126/127/9009):
		// retry after transient TTL.
		return codexBundledCacheEntry{expiresAt: time.Now().Add(codexBundledTransientTTL)}, true
	}

	entries, ok := parseCodexBundled(out)
	if !ok {
		return codexBundledCacheEntry{permanent: true}, true
	}
	return codexBundledCacheEntry{entries: entries}, true
}

func parseCodexBundled(b []byte) (map[string]codexcat.LocalBundledEntry, bool) {
	var doc struct {
		Models []struct {
			Slug                      string         `json:"slug"`
			BaseInstructions          string         `json:"base_instructions"`
			ModelMessages             map[string]any `json:"model_messages"`
			ToolMode                  string         `json:"tool_mode"`
			MultiAgentReasoningEffort string         `json:"multi_agent_reasoning_effort"`
		} `json:"models"`
	}
	if err := json.Unmarshal(b, &doc); err != nil || len(doc.Models) == 0 {
		return nil, false
	}
	out := make(map[string]codexcat.LocalBundledEntry, len(doc.Models))
	for _, m := range doc.Models {
		slug := strings.ToLower(strings.TrimSpace(m.Slug))
		if slug == "" {
			continue
		}
		tmpl, _ := m.ModelMessages["instructions_template"].(string)
		base := cmp.Or(m.BaseInstructions, tmpl)
		out[slug] = codexcat.LocalBundledEntry{
			BaseInstructions:          base,
			Messages:                  m.ModelMessages,
			ToolMode:                  m.ToolMode,
			MultiAgentReasoningEffort: m.MultiAgentReasoningEffort,
		}
	}
	if len(out) == 0 {
		return nil, false
	}
	return out, true
}
