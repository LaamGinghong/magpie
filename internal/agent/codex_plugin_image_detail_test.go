package agent

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"testing"

	"github.com/yetone/magpie/internal/catalog"
	"github.com/yetone/magpie/internal/codexcat"
	"github.com/yetone/magpie/internal/plugin"
	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/testenv"
)

// A provider plugin can declare imageDetailOriginal: true on models whose
// upstream accepts detail: "original" on image inputs. All Codex catalogs
// (disk, T3 Code, and gateway) must reflect it consistently, including on
// DeepSeek models served by a plugin, while ignoring non-boolean values,
// disabled image input (even with Vision description fallback on), and
// routing groups, and clearing the flag on disk when disabled later.
func TestCodexPluginImageDetailOriginal(t *testing.T) {
	home := syncHome(t)
	t.Setenv("MAGPIE_BUN", testenv.Bun(t))
	provider.ForgetAccounts()
	t.Cleanup(provider.ForgetAccounts)
	t.Cleanup(plugin.Settle)
	wasDescribed := provider.Described
	t.Cleanup(func() {
		provider.Described = wasDescribed
		catalog.Touched()
	})

	path := filepath.Join(home, "demo", "index.js")
	writeFile(t, path, `export default async () => ({
  auth: { provider: "demo", methods: [{ type: "api", label: "Key" }] },
  config(cfg) {
    cfg.provider.demo = {
      npm: "@ai-sdk/openai", api: "http://127.0.0.1:1/v1",
      models: {
        static: { modalities: { input: ["text", "image"] }, imageDetailOriginal: true },
        "override-off": { modalities: { input: ["text", "image"] }, imageDetailOriginal: true },
        "static-invalid-str": { modalities: { input: ["text", "image"] }, imageDetailOriginal: "true" },
        "static-invalid-num": { modalities: { input: ["text", "image"] }, imageDetailOriginal: 1 }
      }
    }
  },
  provider: {
    id: "demo",
    models(p) {
      const vision = { capabilities: { input: { text: true, image: true } } }
      const textOnly = { capabilities: { input: { text: true, image: false } } }
      return {
        ...p.models,
        "override-off": { ...vision, imageDetailOriginal: false },
        dynamic: { ...vision, imageDetailOriginal: true },
        "dual-proto": { ...vision, api: { npm: "@ai-sdk/anthropic" }, also: ["@ai-sdk/openai"], imageDetailOriginal: true },
        "chat-only": { ...vision, api: { npm: "@ai-sdk/openai-compatible" }, imageDetailOriginal: true },
        "deepseek-v4.1-flash-1214": { ...vision, imageDetailOriginal: true },
        plain: vision,
        "text-only": { ...textOnly, imageDetailOriginal: true },
        disabled: { ...vision, imageDetailOriginal: true },
        "invalid-str": { ...vision, imageDetailOriginal: "true" },
        "invalid-num": { ...vision, imageDetailOriginal: 1 }
      }
    }
  }
})`)

	ctx := t.Context()
	if _, err := plugin.Add(ctx, path); err != nil {
		t.Fatal(err)
	}
	if _, err := plugin.APIKey(ctx, "demo", 0, nil, "test", plugin.NewAccount); err != nil {
		t.Fatal(err)
	}
	if _, err := plugin.Providers(ctx); err != nil {
		t.Fatal(err)
	}

	// Turn off Accepts images on demo/disabled and enable Vision description
	// fallback so m.Images becomes true via fallback while e.Images stays false.
	no := false
	if err := provider.SetModelImage("demo/disabled", &no); err != nil {
		t.Fatal(err)
	}
	provider.Described = func() bool { return true }

	// Both mixed and all-true routing groups must not inherit imageDetailOriginal.
	if err := provider.SaveGroup(provider.Group{
		ID:      "mix",
		Name:    "Mix",
		Members: []string{"demo/dynamic", "demo/plain"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := provider.SaveGroup(provider.Group{
		ID:      "all-on",
		Name:    "All On",
		Members: []string{"demo/static", "demo/dynamic"},
	}); err != nil {
		t.Fatal(err)
	}
	catalog.Touched()

	if err := codex(home).Fields[0].Set("demo/dynamic"); err != nil {
		t.Fatal(err)
	}

	want := map[string]bool{
		"demo/static":                   true,
		"demo/dynamic":                  true,
		"demo/dual-proto":               true,
		"demo/chat-only":                false,
		"demo/deepseek-v4.1-flash-1214": true,
		"demo/override-off":             false,
		"demo/static-invalid-str":       false,
		"demo/static-invalid-num":       false,
		"demo/plain":                    false,
		"demo/text-only":                false,
		"demo/disabled":                 false,
		"demo/invalid-str":              false,
		"demo/invalid-num":              false,
		"group/mix":                     false,
		"group/all-on":                  false,
	}

	check := func(source string, raw []byte, expect map[string]bool) {
		t.Helper()
		var list struct {
			Models []struct {
				Slug            string   `json:"slug"`
				InputModalities []string `json:"input_modalities"`
				DetailOriginal  *bool    `json:"supports_image_detail_original"`
			} `json:"models"`
		}
		if err := json.Unmarshal(raw, &list); err != nil {
			t.Fatal(err)
		}
		by := map[string]struct {
			modalities []string
			detail     *bool
		}{}
		for _, m := range list.Models {
			by[m.Slug] = struct {
				modalities []string
				detail     *bool
			}{modalities: m.InputModalities, detail: m.DetailOriginal}
		}
		for id, wantOn := range expect {
			entry, ok := by[id]
			if !ok {
				t.Errorf("%s: missing model %s", source, id)
				continue
			}
			if wantOn {
				if entry.detail == nil || !*entry.detail {
					t.Errorf("%s: %s supports_image_detail_original = %v, want true", source, id, entry.detail)
				}
			} else if entry.detail != nil {
				t.Errorf("%s: %s supports_image_detail_original = %v, want omitted", source, id, *entry.detail)
			}
		}
		// Prove Vision description fallback actually added "image" modality to
		// demo/disabled and demo/text-only while supports_image_detail_original stayed off.
		for _, id := range []string{"demo/disabled", "demo/text-only"} {
			if !slices.Contains(by[id].modalities, "image") {
				t.Errorf("%s: %s input_modalities = %v, want image present via Vision fallback", source, id, by[id].modalities)
			}
		}
	}

	diskPath := filepath.Join(home, ".codex", "magpie-models.json")
	check("disk", []byte(readFile(diskPath)), want)
	t3 := filepath.Join(home, "settings.json")
	if err := t3CodexCatalogPut(t3); err != nil {
		t.Fatal(err)
	}
	check("T3 Code", []byte(readFile(t3CodexCatalog(t3))), want)
	shown, _ := provider.CatalogFor("codex")
	check("gateway", codexcat.Catalog(provider.CodexCatalog(shown)), want)

	// Disabling Accepts images on a previously enabled model must clear
	// supports_image_detail_original on disk even after codexcat.Keep runs.
	if err := provider.SetModelImage("demo/dynamic", &no); err != nil {
		t.Fatal(err)
	}
	catalog.Touched()
	if err := codex(home).Fields[0].Set("demo/static"); err != nil {
		t.Fatal(err)
	}
	want["demo/dynamic"] = false
	check("disk after disable", []byte(readFile(diskPath)), want)
}
