package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/plugin"
	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/testenv"
)

// chatImageDetails is the detail of every image_url in a Chat body, in
// order, "" for one without.
func chatImageDetails(t *testing.T, body []byte) []string {
	t.Helper()
	var v any
	if err := json.Unmarshal(body, &v); err != nil {
		t.Fatalf("body: %v\n%s", err, body)
	}
	var out []string
	var walk func(any)
	walk = func(v any) {
		switch x := v.(type) {
		case map[string]any:
			if x["type"] == "image_url" {
				u, _ := x["image_url"].(map[string]any)
				d, _ := u["detail"].(string)
				out = append(out, d)
			}
			for k, c := range x {
				if k != "image_url" {
					walk(c)
				}
			}
		case []any:
			for _, c := range x {
				walk(c)
			}
		}
	}
	walk(v)
	return out
}

// A Responses request's image detail reaches a Chat Completions upstream:
// Chat's image_url takes low, high and auto as they are, and Responses'
// original, which Chat lacks, goes as high, the closest it has. An image
// with no detail goes without one. A tool's image keeps its detail too
// (mysterious_dove, Codex: detail=high and detail=original were dropped).
func TestResponsesImageDetailReachesChat(t *testing.T) {
	img := `"image_url":"data:image/png;base64,` + pngA + `"`
	body := `{"model":"m","input":[
		{"role":"user","content":[{"type":"input_text","text":"look"},
			{"type":"input_image","detail":"high",` + img + `},
			{"type":"input_image","detail":"original",` + img + `},
			{"type":"input_image","detail":"low",` + img + `},
			{"type":"input_image","detail":"auto",` + img + `},
			{"type":"input_image",` + img + `}]},
		{"type":"function_call","call_id":"c1","name":"view_image","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","detail":"original",` + img + `}]}]}`
	r, err := parseResponses([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	out := buildChat(r, "m", "api.example.com", false)
	got := chatImageDetails(t, out)
	want := []string{"high", "high", "low", "auto", "", "high"}
	if len(got) != len(want) {
		t.Fatalf("want %d images, got %v\n%s", len(want), got, out)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("image %d: detail %q, want %q\n%s", i, got[i], want[i], out)
		}
	}
}

// A Chat request's image detail reaches a Responses upstream as the client
// asked, not as auto; one without detail still goes as auto (#1474).
func TestChatImageDetailReachesResponses(t *testing.T) {
	url := `"data:image/png;base64,` + pngA + `"`
	body := `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"look"},
		{"type":"image_url","image_url":{"url":` + url + `,"detail":"low"}},
		{"type":"image_url","image_url":{"url":` + url + `,"detail":"high"}},
		{"type":"image_url","image_url":{"url":` + url + `}}]}]}`
	r, err := parseChat([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	out := buildResponses(r, "m", "api.example.com", false)
	images := inputImages(t, string(out))
	want := []string{"low", "high", "auto"}
	if len(images) != len(want) {
		t.Fatalf("want %d input_image, got %d\n%s", len(want), len(images), out)
	}
	for i, im := range images {
		if d, _ := im["detail"].(string); d != want[i] {
			t.Errorf("image %d: detail %q, want %q\n%s", i, d, want[i], out)
		}
	}
}

// Codex's screenshot, detail "original", goes to a Responses API other
// than OpenAI's or DeepSeek's own as high, the closest it has: OpenCode
// Go answered 400 "invalid image detail" for DeepSeek V4.1 Flash
// (qiu_eth). The rest of the body goes as it came, low and auto too.
func TestOriginalDetailHighOnARelay(t *testing.T) {
	sent := toolImageUp(t, provider.Responses)
	img := `"image_url":"data:image/png;base64,` + pngA + `"`
	postToolImages(t, "/v1/responses", `{"model":"probe/eye","stream":true,"input":[
		{"role":"user","content":[{"type":"input_text","text":"look"},
			{"type":"input_image","detail":"original",`+img+`},
			{"type":"input_image","detail":"low",`+img+`}]},
		{"type":"function_call","call_id":"c1","name":"view_image","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","detail":"original",`+img+`}]},
		{"role":"user","content":[{"type":"input_text","text":"and now?"}]}]}`)
	var got []string
	for _, im := range inputImages(t, sent()) {
		d, _ := im["detail"].(string)
		got = append(got, d)
	}
	if want := []string{"high", "low", "high"}; !slices.Equal(got, want) {
		t.Errorf("details %q, want %q\n%s", got, want, sent())
	}
}

// OpenAI's own API, a ChatGPT account's, DeepSeek's, and a plugin model
// explicitly declaring imageDetailOriginal on Responses take "original";
// a relay's, OpenCode Go's among them, isn't known to.
func TestTakesOriginalDetail(t *testing.T) {
	for base, want := range map[string]bool{
		"https://api.openai.com/v1":             true,
		"https://chatgpt.com/backend-api/codex": true,
		"https://api.deepseek.com/v1":           true,
		"https://opencode.ai/zen/go/v1":         false,
		"https://openrouter.ai/api/v1":          false,
		"":                                      false,
	} {
		if got := takesOriginalDetail(provider.Provider{ID: "x", Responses: base}, "gpt-6.2-sol"); got != want {
			t.Errorf("%q: %v, want %v", base, got, want)
		}
	}
	if !takesOriginalDetail(provider.Provider{ID: "x", Preset: provider.RemoteMagpiePreset, Responses: "http://10.0.0.2:3425/v1"}, "gpt-6.2-sol") {
		t.Error("a remote magpie decides for its own upstream")
	}

	p := provider.PluginForTest("ark-test", "ark-test")
	p.Account.PluginModelsForTest(
		plugin.Model{ID: "gpt-6.2-sol", NPM: "@ai-sdk/openai", Image: true, ImageDetailOriginal: true},
		plugin.Model{ID: "dual-proto", NPM: "@ai-sdk/anthropic", Also: []string{"@ai-sdk/openai"}, Image: true, ImageDetailOriginal: true},
		plugin.Model{ID: "chat-only", NPM: "@ai-sdk/openai-compatible", Image: true, ImageDetailOriginal: true},
		plugin.Model{ID: "doubao-seed", NPM: "@ai-sdk/openai", Image: true, ImageDetailOriginal: false},
	)
	for model, want := range map[string]bool{
		"gpt-6.2-sol": true,
		"dual-proto":  true,
		"chat-only":   false,
		"doubao-seed": false,
		"unknown":     false,
	} {
		if got := takesOriginalDetail(p, model); got != want {
			t.Errorf("plugin model %q: %v, want %v", model, got, want)
		}
	}
}

// End-to-end Responses forwarding through a non-passthrough provider plugin:
// a model declaring imageDetailOriginal: true preserves detail: "original",
// while another model on the same plugin downgrades it to "high".
func TestOriginalDetailPluginResponses(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(dir, ".config"))
	t.Setenv("XDG_DATA_HOME", filepath.Join(dir, ".local", "share"))
	t.Setenv("XDG_CACHE_HOME", filepath.Join(dir, ".cache"))
	t.Setenv("MAGPIE_BUN", testenv.Bun(t))
	provider.ForgetAccounts()
	t.Cleanup(provider.ForgetAccounts)
	t.Cleanup(plugin.Settle)

	var mu sync.Mutex
	var bodies []string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, pluginSealedAnswer)
	}))
	t.Cleanup(up.Close)

	pluginPath := filepath.Join(dir, "origdemo", "index.js")
	if err := os.MkdirAll(filepath.Dir(pluginPath), 0o755); err != nil {
		t.Fatal(err)
	}
	src := fmt.Sprintf(`export default async () => ({
  auth: {
    provider: "origdemo",
    methods: [{ type: "api", label: "Key" }],
    async loader() {
      return { apiKey: "k", fetch: (url, init) => fetch(url, init) }
    }
  },
  config(cfg) {
    cfg.provider.origdemo = {
      npm: "@ai-sdk/openai",
      api: %q,
      models: {
        "orig-on": { modalities: { input: ["text", "image"] }, imageDetailOriginal: true },
        "orig-off": { modalities: { input: ["text", "image"] } }
      }
    }
  }
})`, up.URL+"/v1")
	if err := os.WriteFile(pluginPath, []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}

	ctx := t.Context()
	if _, err := plugin.Add(ctx, pluginPath); err != nil {
		t.Fatal(err)
	}
	if _, err := plugin.APIKey(ctx, "origdemo", 0, nil, "test-key", plugin.NewAccount); err != nil {
		t.Fatal(err)
	}
	if _, err := plugin.Providers(ctx); err != nil {
		t.Fatal(err)
	}

	s := New()
	img := `"image_url":"data:image/png;base64,` + pngA + `"`
	send := func(model string) []string {
		t.Helper()
		mu.Lock()
		start := len(bodies)
		mu.Unlock()
		payload := `{"model":"` + model + `","stream":true,"input":[
			{"role":"user","content":[{"type":"input_text","text":"look"},
				{"type":"input_image","detail":"original",` + img + `},
				{"type":"input_image","detail":"low",` + img + `}]},
			{"type":"function_call","call_id":"c1","name":"view_image","arguments":"{}"},
			{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","detail":"original",` + img + `}]}]}`
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		s.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s: status %d: %s", model, rec.Code, rec.Body.String())
		}
		mu.Lock()
		gotBodies := append([]string(nil), bodies[start:]...)
		mu.Unlock()
		if len(gotBodies) != 1 {
			t.Fatalf("%s: upstream got %d requests, want 1", model, len(gotBodies))
		}
		var details []string
		for _, im := range inputImages(t, gotBodies[0]) {
			d, _ := im["detail"].(string)
			details = append(details, d)
		}
		return details
	}

	if got, want := send("origdemo/orig-on"), []string{"original", "low", "original"}; !slices.Equal(got, want) {
		t.Errorf("origdemo/orig-on details = %q, want %q", got, want)
	}
	if got, want := send("origdemo/orig-off"), []string{"high", "low", "high"}; !slices.Equal(got, want) {
		t.Errorf("origdemo/orig-off details = %q, want %q", got, want)
	}
}
