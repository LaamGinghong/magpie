package codexcat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/yetone/magpie/internal/catalog"
)

func TestCodexCatalogImageDetailOriginal(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))

	codexDir := filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cache := `{"models":[{"slug":"gpt-6.2-sol","display_name":"GPT-6.2 Sol","description":"cached","base_instructions":"cached prompt","supported_reasoning_levels":[{"effort":"high","description":"High"}],"shell_type":"unified_exec","visibility":"list","supported_in_api":true,"priority":1,"support_verbosity":false,"default_verbosity":null,"apply_patch_tool_type":"freeform","truncation_policy":{"mode":"tokens","limit":10000},"experimental_supported_tools":[],"input_modalities":["text","image"],"supports_reasoning_summaries":true,"supports_parallel_tool_calls":true}]}`
	if err := os.WriteFile(filepath.Join(codexDir, "models_cache.json"), []byte(cache), 0o600); err != nil {
		t.Fatal(err)
	}

	listedRaw := json.RawMessage(`{"slug":"listed-model","display_name":"Listed","description":"listed","base_instructions":"listed prompt","supported_reasoning_levels":[{"effort":"high","description":"High"}],"shell_type":"unified_exec","visibility":"list","supported_in_api":true,"priority":1,"support_verbosity":false,"default_verbosity":null,"apply_patch_tool_type":"freeform","truncation_policy":{"mode":"tokens","limit":10000},"experimental_supported_tools":[],"input_modalities":["text","image"],"supports_reasoning_summaries":true,"supports_parallel_tool_calls":true}`)

	ms := []catalog.Model{
		{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2 Sol", Images: true, ImageDetailOriginal: true},
		{ID: "ark/deepseek-v4.1-flash-1214", Name: "DeepSeek V4.1 Flash", Images: true, ImageDetailOriginal: true},
		{ID: "ark/deepseek-v4.1-flash-off", Name: "DeepSeek V4.1 Flash Off", Images: true},
		{ID: "ark/doubao-seed", Name: "Doubao Seed", Images: true},
		{ID: "ark/text-only", Name: "Text Only", Images: false, ImageDetailOriginal: true},
		{ID: "group/mix", Name: "Mix", Images: true, ImageDetailOriginal: true},
		{ID: "auto/gpt-6.2-sol", Name: "Auto GPT-6.2 Sol", Images: true, ImageDetailOriginal: true},
		{ID: "codex/gpt-6.2-sol", Name: "Codex GPT-6.2 Sol", Images: true, ImageDetailOriginal: true},
		{ID: "relay/listed-on", Name: "Listed On", Images: true, ImageDetailOriginal: true, Codex: listedRaw},
		{ID: "relay/listed-off", Name: "Listed Off", Images: false, ImageDetailOriginal: true, Codex: listedRaw},
	}

	first := Catalog(ms)
	var got struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(first, &got); err != nil {
		t.Fatal(err)
	}
	by := map[string]map[string]any{}
	for _, e := range got.Models {
		by[e["slug"].(string)] = e
	}

	want := map[string]bool{
		"ark/gpt-6.2-sol":              true,
		"ark/deepseek-v4.1-flash-1214": true,
		"ark/deepseek-v4.1-flash-off":  false,
		"ark/doubao-seed":              false,
		"ark/text-only":                false,
		"group/mix":                    false,
		"auto/gpt-6.2-sol":             false,
		"codex/gpt-6.2-sol":            true,
		"relay/listed-on":              true,
		"relay/listed-off":             false,
	}
	for slug, wantOn := range want {
		e, ok := by[slug]
		if !ok {
			t.Fatalf("missing entry %s", slug)
		}
		v, present := e["supports_image_detail_original"]
		if wantOn {
			if !present || v != true {
				t.Errorf("%s: supports_image_detail_original = %v (present=%v), want true", slug, v, present)
			}
		} else if present {
			t.Errorf("%s: unexpected supports_image_detail_original = %v, want omitted", slug, v)
		}
	}

	// Keep must not leave supports_image_detail_original stuck at true once a
	// model withdraws imageDetailOriginal or disables image input.
	turnedOff := Keep(first, Catalog([]catalog.Model{
		{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2 Sol", Images: true, ImageDetailOriginal: false},
	}))
	var after struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(turnedOff, &after); err != nil {
		t.Fatal(err)
	}
	if len(after.Models) != 1 {
		t.Fatalf("got %d entries after turn-off, want 1", len(after.Models))
	}
	if v, present := after.Models[0]["supports_image_detail_original"]; present {
		t.Errorf("Keep preserved stale supports_image_detail_original = %v after turn-off", v)
	}

	// Ensure Tag changes when ImageDetailOriginal flips.
	t1 := Tag([]catalog.Model{{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2 Sol", Images: true}})
	t2 := Tag([]catalog.Model{{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2 Sol", Images: true, ImageDetailOriginal: true}})
	if t1 == t2 {
		t.Errorf("Tag unchanged when ImageDetailOriginal toggled: %q", t1)
	}
}
