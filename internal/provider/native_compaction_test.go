package provider

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/plugin"
)

// Codex's own compaction (#1099) is offered only where the wire carries
// it: a Responses API, a ChatGPT account, GitHub Copilot. Another agent's
// sign-in, a plugin's, and a provider without a Responses API can't be
// set to it; a model a provider asks on another API isn't compacted there.
func TestCarriesCompaction(t *testing.T) {
	for _, tt := range []struct {
		name string
		p    Provider
		want bool
	}{
		{"a relay on Responses", Provider{Responses: "https://relay.example/v1"}, true},
		{"chat completions only", Provider{Chat: "https://relay.example/v1"}, false},
		{"anthropic only", Provider{Anthropic: "https://relay.example"}, false},
		{"a ChatGPT account", Provider{Responses: "https://chatgpt.com/backend-api/codex", Account: &Account{Agent: "codex"}}, true},
		{"GitHub Copilot", Provider{Chat: "https://api.githubcopilot.com", Responses: "https://api.githubcopilot.com", Account: &Account{Agent: "copilot"}}, true},
		{"another agent's sign-in", Provider{Responses: "https://x.example/v1", Account: &Account{Agent: "workbuddy"}}, false},
		{"a plugin's", Provider{Responses: "plugin://x", Account: &Account{Agent: "plugin:x"}}, false},
		{"OpenCode Go preset", Provider{ID: "opencode-go", Preset: "opencode-go", Responses: OpenCodeGoChat}, false},
		{"OpenCode Go custom legacy URL", Provider{ID: "my-go", Responses: "https://opencode.ai/zen/go/v1"}, false},
		{"OpenCode Go custom URL", Provider{ID: "my-go", Responses: OpenCodeGoChat}, false},
		{"OpenCode Go host case and port", Provider{ID: "my-go", Responses: "https://OpenCode.AI:443/inference/go/openai/v1"}, false},
		{"another relay whose path names opencode.ai/zen/go", Provider{ID: "relay", Responses: "https://relay.example/opencode.ai/zen/go/v1"}, true},
		{"OpenCode Zen", Provider{ID: "opencode-zen", Preset: "opencode-zen", Responses: "https://opencode.ai/zen/v1"}, true},
	} {
		if got := tt.p.CarriesCompaction(); got != tt.want {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
	on := Provider{Responses: "https://relay.example/v1", NativeCompaction: true}
	if !on.CompactsOn("m") {
		t.Error("a relay set to compact natively doesn't")
	}
	on.NativeCompaction = false
	if on.CompactsOn("m") {
		t.Error("a relay not set to compacts natively")
	}
	chat := Provider{Chat: "https://relay.example/v1", NativeCompaction: true}
	if chat.CompactsOn("m") {
		t.Error("a chat-only relay compacts natively")
	}
	goStale := Provider{ID: "opencode-go", Preset: "opencode-go", Responses: OpenCodeGoChat, NativeCompaction: true}
	if goStale.CompactsOn("muse-ember-1.1") {
		t.Error("OpenCode Go with stale NativeCompaction still compacts natively")
	}
}

// The option is saved, refused where the wire can't carry it, turned off
// again, and kept by a copy.
func TestSetNativeCompaction(t *testing.T) {
	isolate(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	if err := Save(Provider{ID: "relay", Name: "Relay", Responses: "https://relay.example/v1", Key: "sk-1"}); err != nil {
		t.Fatal(err)
	}
	if err := Save(Provider{ID: "chat", Name: "Chat", Chat: "https://chat.example/v1", Key: "sk-2"}); err != nil {
		t.Fatal(err)
	}
	if err := SetNativeCompaction("relay", true); err != nil {
		t.Fatal(err)
	}
	if p, _ := Find("relay"); !p.NativeCompaction {
		t.Fatal("not saved")
	}
	if err := SetNativeCompaction("chat", true); err == nil || !strings.Contains(err.Error(), "can't carry") {
		t.Fatalf("a chat-only provider took it: %v", err)
	}
	if p, _ := Find("chat"); p.NativeCompaction {
		t.Fatal("saved on a chat-only provider")
	}
	id, err := AddCopy(Provider{Name: "Relay copy", Responses: "https://relay.example/v1", Models: []string{"m"}}, "relay")
	if err != nil {
		t.Fatal(err)
	}
	if c, _ := Find(id); !c.NativeCompaction {
		t.Error("a copy lost it")
	}
	if err := SetNativeCompaction("relay", false); err != nil {
		t.Fatal(err)
	}
	if p, _ := Find("relay"); p.NativeCompaction {
		t.Fatal("not turned off")
	}
}

func TestPluginCompactionCapability(t *testing.T) {
	isolate(t)
	p := PluginForTest("relay", "relay")
	p.Responses = "https://relay.example/v1"
	if p.CarriesCompaction() {
		t.Fatal("undeclared plugin carries compaction")
	}
	p.Account.plugin.Compaction = true
	if !p.CarriesCompaction() {
		t.Fatal("declared plugin cannot carry compaction")
	}
	if p.CompactsOn("m") {
		t.Fatal("capability enabled the user setting")
	}
	p.NativeCompaction = true
	if !p.CompactsOn("m") {
		t.Fatal("enabled plugin cannot compact")
	}
}

func TestPluginPerModelCompactionCapability(t *testing.T) {
	isolate(t)
	yes, no := true, false

	// Opt-in: provider does not declare compaction, only selected Responses models do.
	p := PluginForTest("ark", "ark")
	p.Responses = "plugin://ark/v1"
	p.Chat = "plugin://ark/v1"
	p.Account.plugin.Models = []plugin.Model{
		{ID: "gpt-6", NPM: "@ai-sdk/openai", Compaction: &yes, Former: []string{"gpt-6-old"}},
		{ID: "dual-resp", NPM: "@ai-sdk/anthropic", Also: []string{"@ai-sdk/openai"}, Compaction: &yes},
		{ID: "deepseek", NPM: "@ai-sdk/openai"},
		{ID: "chat-only", NPM: "@ai-sdk/openai-compatible", Compaction: &yes},
	}
	if !p.CarriesCompaction() {
		t.Fatal("opt-in plugin with a Responses compaction model should carry compaction")
	}
	if !p.CarriesCompactionOn("gpt-6") || !p.CarriesCompactionOn("gpt-6-old") || !p.CarriesCompactionOn("dual-resp") {
		t.Fatal("opted-in Responses models (including former id and also-Responses) should carry compaction")
	}
	if p.CarriesCompactionOn("deepseek") || p.CarriesCompactionOn("unlisted") {
		t.Fatal("undeclared or unlisted models must not carry compaction under opt-in")
	}
	if p.CarriesCompactionOn("chat-only") {
		t.Fatal("non-Responses model marked compaction:true must not carry compaction")
	}
	if p.CompactsOn("gpt-6") {
		t.Fatal("per-model capability must not enable NativeCompaction by itself")
	}
	p.NativeCompaction = true
	if !p.CompactsOn("gpt-6") || !p.CompactsOn("gpt-6-old") || !p.CompactsOn("dual-resp") {
		t.Fatal("enabled opt-in plugin must compact opted-in Responses models")
	}
	if p.CompactsOn("deepseek") || p.CompactsOn("chat-only") || p.CompactsOn("unlisted") {
		t.Fatal("enabled opt-in plugin must not compact non-opted-in or non-Responses models")
	}

	// Non-Responses model alone marked compaction:true does not expose provider switch.
	chatOnly := PluginForTest("chatp", "chatp")
	chatOnly.Responses = "plugin://chatp/v1"
	chatOnly.Account.plugin.Models = []plugin.Model{
		{ID: "chat-only", NPM: "@ai-sdk/openai-compatible", Compaction: &yes},
	}
	if chatOnly.CarriesCompaction() {
		t.Fatal("plugin with only non-Responses model marked compaction:true must not carry compaction")
	}

	// Opt-out: provider declares compaction:true, individual model sets compaction:false.
	optOut := PluginForTest("optout", "optout")
	optOut.Responses = "plugin://optout/v1"
	optOut.Account.plugin.Compaction = true
	optOut.Account.plugin.Models = []plugin.Model{
		{ID: "gpt-6", NPM: "@ai-sdk/openai"},
		{ID: "deepseek", NPM: "@ai-sdk/openai", Compaction: &no},
		{ID: "chat-only", NPM: "@ai-sdk/openai-compatible"},
	}
	optOut.NativeCompaction = true
	if !optOut.CarriesCompaction() || !optOut.CompactsOn("gpt-6") || !optOut.CompactsOn("unlisted") {
		t.Fatal("provider-level compaction should still cover undeclared Responses and unlisted models")
	}
	if optOut.CarriesCompactionOn("deepseek") || optOut.CompactsOn("deepseek") {
		t.Fatal("model explicitly marked compaction:false must opt out")
	}
	if optOut.CarriesCompactionOn("chat-only") || optOut.CompactsOn("chat-only") {
		t.Fatal("listed non-Responses model must not carry compaction even under provider-level compaction:true")
	}
}
