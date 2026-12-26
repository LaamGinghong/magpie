package gateway

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// The final item arrives before completed, whose output is empty in Codex's capture.
func TestPluginNativeCompactionRoundTrip(t *testing.T) {
	t.Setenv("FAKE_COMPACTION", "1")
	reply := sse(
		`data: {"type":"response.output_item.added","item":{"type":"compaction","encrypted_content":"initial"}}`,
		`data: {"type":"response.output_item.done","item":{"id":"cmp_fixture","type":"compaction","encrypted_content":"sealed-final"}}`,
		`data: {"type":"response.completed","response":{"status":"completed","output":[],"usage":{"input_tokens":9,"output_tokens":2}}}`)
	pid, seen := asSentFake(t, true, "text/event-stream", reply)
	p, err := provider.Find(pid)
	if err != nil || !p.CarriesCompaction() {
		t.Fatalf("plugin capability missing: %v", err)
	}
	if p.NativeCompaction {
		t.Fatal("enabled without user setting")
	}
	nativeOn(t, pid)
	code, body := nativeAsk(t, pid+"/fake-resp", compactTurn)
	if code != 200 || !strings.Contains(body, "sealed-final") {
		t.Fatalf("compact: %d %s", code, body)
	}
	asks := seen()
	if len(asks) != 1 || !strings.Contains(asks[0].body, "compaction_trigger") {
		t.Fatalf("trigger missing: %+v", asks)
	}
	if _, ok := checkpointFor("sealed-final"); !ok {
		t.Fatal("final sealed item was not recorded")
	}
	code, body = nativeAsk(t, pid+"/fake-resp", `{"model":"%s","stream":true,"input":[{"type":"compaction","id":"cmp_fixture","encrypted_content":"sealed-final"},{"role":"user","content":"continue"}]}`)
	asks = seen()
	if code != 200 || len(asks) != 2 || !strings.Contains(asks[1].body, "sealed-final") {
		t.Fatalf("replay: %d %s %+v", code, body, asks)
	}
	if New().compactsUnary(*p, "fake-resp") {
		t.Fatal("trigger capability enabled unary endpoint")
	}
}

func TestPluginCompactionOffSummarises(t *testing.T) {
	t.Setenv("FAKE_COMPACTION", "1")
	pid := besideFake(t, "fakeco", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "compaction_trigger") {
			t.Error("disabled trigger reached upstream")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(`data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"SUMMARY"}]}}`, `data: {"type":"response.completed","response":{"status":"completed","output":[]}}`))
	}))
	code, body := nativeAsk(t, pid+"/fake-resp", compactTurn)
	if code != 200 || !strings.Contains(body, magpieCompaction) {
		t.Fatalf("off: %d %s", code, body)
	}
}

// A declared capability never turns an upstream refusal into a local summary.
func TestPluginNativeCompactionRefusalGoesBack(t *testing.T) {
	t.Setenv("FAKE_COMPACTION", "1")
	var calls atomic.Int32
	pid := besideFake(t, "fakeco", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		b, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(b), "compaction_trigger") {
			t.Error("upstream received a summary request instead of the trigger")
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		io.WriteString(w, `{"error":{"message":"Invalid value: 'compaction_trigger'. Supported values are: 'message', 'reasoning'.","type":"invalid_request_error","param":"input[1].type"}}`)
	}))
	nativeOn(t, pid)
	code, body := nativeAsk(t, pid+"/fake-resp", compactTurn)
	if code != http.StatusBadRequest || !strings.Contains(body, "Invalid value: 'compaction_trigger'") || strings.Contains(body, magpieCompaction) {
		t.Fatalf("refusal: %d %s", code, body)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("upstream called %d times, want 1", got)
	}
}

// Per-model opt-in: provider does not set compaction:true; only fake-resp does.
// Supported models compact natively; unsupported Responses models on the same
// plugin keep local summaries; sealed items are rejected on unsupported models
// (with a route error, not a false signed-out error) and stripped on aside calls.
func TestPluginPerModelNativeCompaction(t *testing.T) {
	t.Setenv("FAKE_GROK", "1")
	t.Setenv("FAKE_COMPACTION_MODELS", "fake-resp=true")
	var mu sync.Mutex
	var bodies []string
	pid := besideFake(t, "fakeco", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if strings.Contains(string(b), "compaction_trigger") {
			io.WriteString(w, sse(
				`data: {"type":"response.output_item.done","item":{"id":"cmp_model","type":"compaction","encrypted_content":"sealed-model"}}`,
				`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`))
			return
		}
		io.WriteString(w, sse(
			`data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"SUMMARY-OR-REPLY"}]}}`,
			`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`))
	}))
	p, err := provider.Find(pid)
	if err != nil || !p.CarriesCompaction() {
		t.Fatalf("per-model opt-in did not expose provider capability: %v", err)
	}
	if p.NativeCompaction {
		t.Fatal("enabled without user setting")
	}
	nativeOn(t, pid)

	// NativeCompactionOf reflects per-model capability (used by omp config sync).
	of := provider.NativeCompactionOf()
	if of == nil || !of(pid+"/fake-resp") || of(pid+"/grok-4.7") {
		t.Fatalf("NativeCompactionOf: fake-resp=%v grok-4.7=%v", of != nil && of(pid+"/fake-resp"), of != nil && of(pid+"/grok-4.7"))
	}

	// Supported model compacts natively and records checkpoint.
	code, body := nativeAsk(t, pid+"/fake-resp", compactTurn)
	if code != 200 || !strings.Contains(body, "sealed-model") {
		t.Fatalf("supported compact: %d %s", code, body)
	}
	if _, ok := checkpointFor("sealed-model"); !ok {
		t.Fatal("sealed-model checkpoint not recorded")
	}

	// Unsupported Responses model on same provider keeps local summary.
	code, body = nativeAsk(t, pid+"/grok-4.7", compactTurn)
	if code != 200 || !strings.Contains(body, magpieCompaction) {
		t.Fatalf("unsupported model should keep local summary: %d %s", code, body)
	}
	mu.Lock()
	if len(bodies) < 2 || strings.Contains(bodies[1], "compaction_trigger") {
		t.Fatalf("compaction_trigger leaked to unsupported model: %+v", bodies)
	}
	mu.Unlock()

	// Replaying sealed-model on same account's unsupported model is refused
	// with a route mismatch error, never a false "no longer signed in" error.
	replayTurn := `{"model":"%s","stream":true,"input":[{"type":"compaction","id":"cmp_model","encrypted_content":"sealed-model"},{"role":"user","content":"continue"}]}`
	code, body = nativeAsk(t, pid+"/grok-4.7", replayTurn)
	if code != 400 || !strings.Contains(body, "doesn't route to it") || strings.Contains(body, "no longer signed in") {
		t.Fatalf("cross-model sealed replay: %d %s", code, body)
	}

	// Aside call (e.g. thread title) on same account's unsupported model strips the seal.
	req := httptest.NewRequest(http.MethodPost, CodexPath+"/responses", strings.NewReader(fmt.Sprintf(replayTurn, pid+"/grok-4.7")))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer chatgpt-token")
	req.Header.Set("x-openai-subagent", "thread_title")
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("aside call on unsupported model: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	last := bodies[len(bodies)-1]
	mu.Unlock()
	if strings.Contains(last, "sealed-model") {
		t.Fatalf("aside call leaked sealed compaction to unsupported model: %s", last)
	}

	// Original supported model can still replay its sealed compaction intact.
	code, body = nativeAsk(t, pid+"/fake-resp", replayTurn)
	if code != 200 {
		t.Fatalf("same-model replay failed: %d %s", code, body)
	}
	mu.Lock()
	replayed := bodies[len(bodies)-1]
	mu.Unlock()
	if !strings.Contains(replayed, "sealed-model") {
		t.Fatalf("same-model replay dropped sealed compaction: %s", replayed)
	}

	// checkpointGone reports clearly if a sealed model no longer carries native compaction.
	why, _ := checkpointGone(pid+"/grok-4.7", "account", checkpointWriter{Who: pid + "@api key", Provider: pid, Model: "grok-4.7"})
	if !strings.Contains(why, "no longer carries native compaction") {
		t.Fatalf("checkpointGone for unsupported sealed model = %q, want no longer carries native compaction", why)
	}
	// Legacy checkpoint without cp.Model falls back to provider-level check and reports routing mismatch.
	for _, asked := range []string{"coding", "gpt-5.3", pid + "/grok-4.7"} {
		why, _ := checkpointGone(asked, "account", checkpointWriter{Who: pid + "@api key", Provider: pid})
		if !strings.Contains(why, "doesn't route to it") {
			t.Fatalf("checkpointGone(%q) with empty cp.Model = %q, want route mismatch", asked, why)
		}
	}
}

// Per-model opt-out via dynamic provider.models hook: provider sets compaction:true,
// grok-4.7 sets compaction:false in provider.models and keeps local summaries.
func TestPluginNativeCompactionOptOut(t *testing.T) {
	t.Setenv("FAKE_COMPACTION", "1")
	t.Setenv("FAKE_GROK", "1")
	t.Setenv("FAKE_COMPACTION_HOOK", "grok-4.7=false")
	var mu sync.Mutex
	var bodies []string
	pid := besideFake(t, "fakeco", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if strings.Contains(string(b), "compaction_trigger") {
			io.WriteString(w, sse(
				`data: {"type":"response.output_item.done","item":{"id":"cmp_out","type":"compaction","encrypted_content":"sealed-out"}}`,
				`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`))
			return
		}
		io.WriteString(w, sse(
			`data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"LOCAL-SUMMARY"}]}}`,
			`data: {"type":"response.completed","response":{"status":"completed","output":[]}}`))
	}))
	nativeOn(t, pid)

	code, body := nativeAsk(t, pid+"/fake-resp", compactTurn)
	if code != 200 || !strings.Contains(body, "sealed-out") {
		t.Fatalf("inherited model compact: %d %s", code, body)
	}
	code, body = nativeAsk(t, pid+"/grok-4.7", compactTurn)
	if code != 200 || !strings.Contains(body, magpieCompaction) {
		t.Fatalf("opted-out model should keep local summary: %d %s", code, body)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(bodies) < 2 || strings.Contains(bodies[1], "compaction_trigger") {
		t.Fatalf("compaction_trigger reached opted-out model: %+v", bodies)
	}
}
