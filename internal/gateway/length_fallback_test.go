package gateway

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

func TestWholeTruncatedReason(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{"chat length", `{"choices":[{"finish_reason":"length"}]}`, "length"},
		{"chat max tokens", `{"choices":[{"finish_reason":"max_tokens"}]}`, "max_tokens"},
		{"anthropic max tokens", `{"stop_reason":"max_tokens"}`, "max_tokens"},
		{"responses output limit", `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}`, "max_output_tokens"},
		{"gemini max tokens", `{"candidates":[{"finishReason":"MAX_TOKENS"}]}`, "MAX_TOKENS"},
		{"chat complete", `{"choices":[{"finish_reason":"stop"}]}`, ""},
		{"responses other reason", `{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}`, ""},
		{"invalid json", `{"choices":`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := wholeTruncatedReason([]byte(tc.body)); got != tc.want {
				t.Fatalf("wholeTruncatedReason() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestGroupWholeLengthCutAsksOtherProviders(t *testing.T) {
	for _, tc := range []struct {
		name       string
		proto      provider.Protocol
		path       string
		body       string
		cut        string
		answer     string
		answerText string
	}{
		{
			name: "chat", proto: provider.Chat, path: "/v1/chat/completions",
			body:   `{"model":"group/g","messages":[{"role":"user","content":"hi"}]}`,
			cut:    `{"id":"cut","choices":[{"message":{"role":"assistant","content":"half"},"finish_reason":"length"}]}`,
			answer: chatOK, answerText: "hello",
		},
		{
			name: "anthropic", proto: provider.Anthropic, path: "/v1/messages",
			body:       `{"model":"group/g","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`,
			cut:        `{"id":"cut","type":"message","role":"assistant","content":[{"type":"text","text":"half"}],"stop_reason":"max_tokens"}`,
			answer:     `{"id":"ok","type":"message","role":"assistant","content":[{"type":"text","text":"from-b"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`,
			answerText: "from-b",
		},
		{
			name: "responses", proto: provider.Responses, path: "/v1/responses",
			body:       `{"model":"group/g","input":"hi"}`,
			cut:        `{"id":"cut","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}`,
			answer:     `{"id":"ok","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"from-b"}]}],"usage":{"input_tokens":1,"output_tokens":1}}`,
			answerText: "from-b",
		},
		{
			name: "gemini", proto: provider.Gemini, path: "/v1beta/models/group/g:generateContent",
			body:       `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`,
			cut:        `{"candidates":[{"content":{"role":"model","parts":[{"text":"half"}]},"finishReason":"MAX_TOKENS"}]}`,
			answer:     `{"candidates":[{"content":{"role":"model","parts":[{"text":"from-b"}]},"finishReason":"STOP"}]}`,
			answerText: "from-b",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fresh(t)
			a := &scripted{replies: []reply{{200, "application/json", tc.cut}}}
			b := &scripted{replies: []reply{{200, "application/json", tc.answer}}}
			if tc.proto == provider.Gemini {
				geminiOn(t, "a", a)
				geminiOn(t, "b", b)
			} else {
				scriptedOn(t, "a", tc.proto, a)
				scriptedOn(t, "b", tc.proto, b)
			}
			if err := provider.SaveGroup(provider.Group{Name: "G", Members: []string{"a/m", "b/m"}, Routing: provider.Ordered}); err != nil {
				t.Fatal(err)
			}
			s := New()
			recorder := httptest.NewRecorder()
			s.Handler().ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			code, body := recorder.Code, recorder.Body.String()
			if code != http.StatusOK || !strings.Contains(body, tc.answerText) || strings.Contains(body, "half") || a.n != 1 || b.n != 1 {
				t.Fatalf("cut reply: code=%d body=%s a=%d b=%d", code, body, a.n, b.n)
			}
			route := s.trace.routes[len(s.trace.routes)-1]
			if len(route.Tries) != 2 || route.Tries[0].Status != http.StatusBadGateway || route.Tries[0].Rest != nil {
				t.Fatalf("tries=%+v", route.Tries)
			}
			if _, ok := restOf("a"); ok {
				t.Fatal("the truncated provider rests")
			}
		})
	}
}

func TestGroupWholeLengthCutKeepsTheLastReply(t *testing.T) {
	fresh(t)
	a := &scripted{replies: []reply{{200, "application/json", `{"id":"first","choices":[{"message":{"content":"first-half"},"finish_reason":"length"}]}`}}}
	b := &scripted{replies: []reply{{200, "application/json", `{"id":"second","choices":[{"message":{"content":"second-half"},"finish_reason":"length"}]}`}}}
	scriptedOn(t, "a", provider.Chat, a)
	scriptedOn(t, "b", provider.Chat, b)
	if err := provider.SaveGroup(provider.Group{Name: "G", Members: []string{"a/m", "b/m"}, Routing: provider.Ordered}); err != nil {
		t.Fatal(err)
	}
	code, body := post(t, "/v1/chat/completions", `{"model":"group/g","messages":[{"role":"user","content":"hi"}]}`)
	if code != http.StatusOK || !strings.Contains(body, "second-half") || strings.Contains(body, "first-half") || !strings.Contains(body, `"finish_reason":"length"`) || a.n != 1 || b.n != 1 {
		t.Fatalf("both cut: code=%d body=%s a=%d b=%d", code, body, a.n, b.n)
	}
}

func TestGroupCutVoidUsesTheNextProvider(t *testing.T) {
	fresh(t)
	a := &scripted{replies: []reply{{200, "application/json", `{"id":"cut","choices":[{"message":{"role":"assistant","content":"","reasoning_content":"thinking"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":8192,"completion_tokens_details":{"reasoning_tokens":8192}}}`}}}
	b := &scripted{replies: []reply{{200, "application/json", chatOK}}}
	scriptedOn(t, "a", provider.Chat, a)
	scriptedOn(t, "b", provider.Chat, b)
	if err := provider.SaveGroup(provider.Group{Name: "G", Members: []string{"a/m", "b/m"}, Routing: provider.Ordered}); err != nil {
		t.Fatal(err)
	}
	s := New()
	code, body := postTo(t, s, "/v1/chat/completions", `{"model":"group/g","messages":[{"role":"user","content":"hi"}]}`)
	if code != http.StatusOK || !strings.Contains(body, "hello") || strings.Contains(body, "cut at its length") || a.n != 1 || b.n != 1 {
		t.Fatalf("cut void: code=%d body=%s a=%d b=%d", code, body, a.n, b.n)
	}
	route := s.trace.routes[len(s.trace.routes)-1]
	if len(route.Tries) != 2 || route.Tries[0].Rest != nil {
		t.Fatalf("tries=%+v", route.Tries)
	}
	if _, ok := restOf("a"); ok {
		t.Fatal("the cut-void provider rests")
	}
}

func geminiOn(t *testing.T, id string, upstream *scripted) {
	t.Helper()
	server := httptest.NewServer(upstream)
	t.Cleanup(server.Close)
	if err := provider.Save(provider.Provider{ID: id, Name: strings.ToUpper(id), Key: "k", Models: []string{"m"}, Gemini: server.URL + "/v1beta", StreamOff: true}); err != nil {
		t.Fatal(err)
	}
}
