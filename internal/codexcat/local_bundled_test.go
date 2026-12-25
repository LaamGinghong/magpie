package codexcat

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/catalog"
)

func TestLocalBundledPriorityAndGates(t *testing.T) {
	// models_cache.json has gpt-6.1-sol (with explicit effort) and gpt-6.0-sol
	// (intentionally without multi_agent_reasoning_effort). gpt-6.2-sol and
	// gpt-6.3-astra are missing from models_cache.json and supplied by LocalBundled.
	cacheMsgs := map[string]any{"instructions_template": "cached 6.1 sol", "source": "cache"}
	cm, _ := json.Marshal(cacheMsgs)
	v1Home(t, `{"etag":"W/\"a\"","models":[`+
		`{"slug":"gpt-6.1-sol","base_instructions":"cached 6.1 sol","model_messages":`+string(cm)+`,"tool_mode":"cached_mode","multi_agent_reasoning_effort":"high"},`+
		`{"slug":"gpt-6.0-sol","base_instructions":"cached 6.0 sol"}`+
		`]}`)

	localMsgs := map[string]any{
		"instructions_template":   "local 6.2 sol",
		"persistent_instructions": "local persistent",
	}
	local := map[string]LocalBundledEntry{
		"gpt-6.1-sol": {
			BaseInstructions:          "local 6.1 sol should lose to cache",
			Messages:                  map[string]any{"source": "local"},
			ToolMode:                  "local_mode",
			MultiAgentReasoningEffort: "low",
		},
		// Must NOT leak multi_agent_reasoning_effort when models_cache.json
		// already has gpt-6.0-sol with no effort.
		"gpt-6.0-sol": {
			BaseInstructions:          "local 6.0 sol",
			MultiAgentReasoningEffort: "xhigh",
		},
		"gpt-6.2-sol": {
			BaseInstructions:          "local 6.2 sol",
			Messages:                  localMsgs,
			ToolMode:                  "code_mode_only",
			MultiAgentReasoningEffort: "xhigh",
		},
		// Explicit empty tool_mode in local bundled must NOT fall through to
		// embedded bundledToolMode("gpt-6-astra") == "code_mode_only".
		"gpt-6-astra": {
			BaseInstructions: "local 6 astra",
			ToolMode:         "",
		},
		// Entry without BaseInstructions must be skipped by officialIn / sameGeneration.
		"gpt-6.3-astra": {
			BaseInstructions: "",
			ToolMode:         "code_mode_only",
		},
	}

	ms := []catalog.Model{
		{ID: "ark/gpt-6.1-sol", Name: "GPT-6.1-Sol", Efforts: []string{"low", "high", "xhigh", "max", "ultra"}},
		{ID: "ark/gpt-6.0-sol", Name: "GPT-6.0-Sol", Efforts: []string{"low", "high", "xhigh", "max", "ultra"}},
		{ID: "ark/gpt-6.2-sol", Name: "GPT-6.2-Sol", Efforts: []string{"low", "high", "xhigh", "max", "ultra"}},
		{ID: "ark/gpt-6-astra", Name: "GPT-6-Astra", Efforts: []string{"low", "high", "max"}},
		// Newer generation slug should inherit local 6.2 sol (skipping empty-base 6.3-astra).
		{ID: "ark/gpt-6.4-sol", Name: "GPT-6.4-Sol", Efforts: []string{"low", "high", "max", "persistent"}},
		// OwnSlug without cache entry must take madeEntry (not ownEntry from LocalBundled).
		{ID: "codex/gpt-6.2-sol", Name: "Codex GPT-6.2-Sol", Context: 272000, Efforts: []string{"low", "high", "xhigh", "max", "ultra"}},
		// Group whose members all resolve to local 6.2 sol.
		{ID: "group/sol", Name: "Sol Group", Members: []string{"ark/gpt-6.2-sol", "relay/gpt-6.2-sol"}},
	}

	decode := func(b []byte) map[string]map[string]any {
		t.Helper()
		var doc struct {
			Models []map[string]any `json:"models"`
		}
		if err := json.Unmarshal(b, &doc); err != nil {
			t.Fatal(err)
		}
		out := map[string]map[string]any{}
		for _, e := range doc.Models {
			out[e["slug"].(string)] = e
		}
		return out
	}

	// 1. AllowLocalMessages: true -> local model_messages exposed.
	gotOn := decode(CatalogUsedWith(ms, CatalogOptions{
		LocalBundled:       local,
		AllowLocalMessages: true,
	}))

	// models_cache.json wins over LocalBundled.
	if e := gotOn["ark/gpt-6.1-sol"]; e["base_instructions"] != "cached 6.1 sol" ||
		!reflect.DeepEqual(e["model_messages"], cacheMsgs) ||
		e["tool_mode"] != "cached_mode" ||
		e["multi_agent_reasoning_effort"] != "high" {
		t.Errorf("cache did not win over local bundled: %+v", e)
	}

	// models_cache.json entry omitting multi_agent_reasoning_effort must not fall through to local.
	if e := gotOn["ark/gpt-6.0-sol"]; e["base_instructions"] != "cached 6.0 sol" {
		t.Errorf("ark/gpt-6.0-sol base_instructions = %v", e["base_instructions"])
	} else if ef, present := e["multi_agent_reasoning_effort"]; present {
		t.Errorf("ark/gpt-6.0-sol leaked local multi_agent_reasoning_effort = %v past cached entry", ef)
	}

	// LocalBundled wins over embedded bundled().
	if e := gotOn["ark/gpt-6.2-sol"]; e["base_instructions"] != "local 6.2 sol" ||
		!reflect.DeepEqual(e["model_messages"], localMsgs) ||
		e["tool_mode"] != "code_mode_only" ||
		e["multi_agent_reasoning_effort"] != "xhigh" {
		t.Errorf("local bundled did not populate ark/gpt-6.2-sol: %+v", e)
	}

	// OwnSlug without cache entry must go through madeEntry (ends " via magpie"),
	// still benefiting from the 4 LocalBundled fields without becoming an ownEntry.
	if e := gotOn["codex/gpt-6.2-sol"]; e == nil {
		t.Fatal("missing codex/gpt-6.2-sol")
	} else {
		desc, _ := e["description"].(string)
		if !strings.HasSuffix(desc, " via magpie") {
			t.Errorf("codex/gpt-6.2-sol description = %q, want madeEntry suffix ' via magpie'", desc)
		}
		if e["base_instructions"] != "local 6.2 sol" ||
			!reflect.DeepEqual(e["model_messages"], localMsgs) ||
			e["tool_mode"] != "code_mode_only" ||
			e["multi_agent_reasoning_effort"] != "xhigh" {
			t.Errorf("codex/gpt-6.2-sol did not get local bundled 4 fields: %+v", e)
		}
	}

	// Explicit empty ToolMode in LocalBundled must not fall back to embedded bundledToolMode.
	if e := gotOn["ark/gpt-6-astra"]; e["base_instructions"] != "local 6 astra" {
		t.Errorf("ark/gpt-6-astra base_instructions = %v", e["base_instructions"])
	} else if tm, present := e["tool_mode"]; present {
		t.Errorf("ark/gpt-6-astra tool_mode = %v, want omitted (not embedded fallback)", tm)
	}

	// sameGeneration inherits from local 6.2 sol, and persistent_turn_budget is still attached (#11127).
	if e := gotOn["ark/gpt-6.4-sol"]; e["base_instructions"] != "local 6.2 sol" {
		t.Errorf("ark/gpt-6.4-sol base_instructions = %v", e["base_instructions"])
	} else {
		msgs, _ := e["model_messages"].(map[string]any)
		if msgs == nil || msgs["persistent_instructions"] != "local persistent" || msgs["persistent_turn_budget"] == nil {
			t.Errorf("ark/gpt-6.4-sol model_messages missing persistent fields: %+v", msgs)
		}
	}

	// Group inherits local bundled text + model_messages when AllowLocalMessages is true.
	if e := gotOn["group/sol"]; e["base_instructions"] != "local 6.2 sol" || !reflect.DeepEqual(e["model_messages"], localMsgs) {
		t.Errorf("group/sol did not inherit local bundled: %+v", e)
	}

	// 2. AllowLocalMessages: false -> model_messages masked, other 3 fields preserved.
	gotOff := decode(CatalogUsedWith(ms, CatalogOptions{
		LocalBundled:       local,
		AllowLocalMessages: false,
	}))
	if e := gotOff["ark/gpt-6.2-sol"]; e["base_instructions"] != "local 6.2 sol" ||
		e["tool_mode"] != "code_mode_only" ||
		e["multi_agent_reasoning_effort"] != "xhigh" {
		t.Errorf("AllowLocalMessages=false dropped non-message fields: %+v", e)
	} else if _, hasMsgs := e["model_messages"]; hasMsgs {
		t.Errorf("AllowLocalMessages=false leaked model_messages: %+v", e["model_messages"])
	}
	// Cached entry still keeps its own model_messages even when AllowLocalMessages is false.
	if e := gotOff["ark/gpt-6.1-sol"]; !reflect.DeepEqual(e["model_messages"], cacheMsgs) {
		t.Errorf("AllowLocalMessages=false affected cached model_messages: %+v", e["model_messages"])
	}
	// Persistent still keeps persistent_turn_budget even when AllowLocalMessages is false.
	if e := gotOff["ark/gpt-6.4-sol"]; e["base_instructions"] != "local 6.2 sol" {
		t.Errorf("ark/gpt-6.4-sol base_instructions = %v", e["base_instructions"])
	} else {
		msgs, _ := e["model_messages"].(map[string]any)
		if msgs == nil || msgs["persistent_turn_budget"] == nil || msgs["persistent_instructions"] != nil {
			t.Errorf("ark/gpt-6.4-sol model_messages under AllowLocalMessages=false: %+v", msgs)
		}
	}
}

func TestNeedsLocalBundled(t *testing.T) {
	own := map[string]map[string]any{
		"gpt-6.1-sol": {"base_instructions": "cached"},
		"gpt-6-empty": {"base_instructions": ""},
	}
	vendorEntry := json.RawMessage(`{"slug":"gpt-6.2-sol","shell_type":"unified_exec","base_instructions":"vendor","supported_reasoning_levels":[{"effort":"high","description":"High"}]}`)
	cases := []struct {
		name     string
		ms       []catalog.Model
		wantHas  bool
		wantNeed bool
	}{
		{
			name: "non-openai models only",
			ms: []catalog.Model{
				{ID: "anthropic/claude-opus-5"},
				{ID: "deepseek/deepseek-v4.1-flash"},
			},
			wantHas:  false,
			wantNeed: false,
		},
		{
			name: "vendor codex-shaped entry skipped",
			ms: []catalog.Model{
				{ID: "relay/gpt-6.2-sol", Codex: vendorEntry},
			},
			wantHas:  false,
			wantNeed: false,
		},
		{
			name: "openai covered by models_cache.json",
			ms: []catalog.Model{
				{ID: "ark/gpt-6.1-sol"},
				{ID: "relay/gpt-6.1-sol-2026-11-01"},
			},
			wantHas:  true,
			wantNeed: false,
		},
		{
			name: "openai missing from models_cache.json",
			ms: []catalog.Model{
				{ID: "anthropic/claude-opus-5"},
				{ID: "ark/gpt-6.2-sol"},
			},
			wantHas:  true,
			wantNeed: true,
		},
		{
			name: "cache entry has empty instructions",
			ms: []catalog.Model{
				{ID: "ark/gpt-6-empty"},
			},
			wantHas:  true,
			wantNeed: true,
		},
		{
			name: "missing openai model inside routing group",
			ms: []catalog.Model{
				{ID: "group/mix", Members: []string{"anthropic/claude-opus-5", "ark/gpt-6.2-sol"}},
			},
			wantHas:  true,
			wantNeed: true,
		},
	}
	for _, tc := range cases {
		if got := HasOpenAIModel(tc.ms); got != tc.wantHas {
			t.Errorf("%s: HasOpenAIModel = %v, want %v", tc.name, got, tc.wantHas)
		}
		if got := NeedsLocalBundled(tc.ms, own); got != tc.wantNeed {
			t.Errorf("%s: NeedsLocalBundled = %v, want %v", tc.name, got, tc.wantNeed)
		}
	}
}
