package openairesponses_test

import (
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/XiaoConstantine/llm-go"
	"github.com/XiaoConstantine/llm-go/internal/openairesponses"
	"github.com/XiaoConstantine/llm-go/openai/azure"
	"github.com/XiaoConstantine/llm-go/openai/codex"
	"github.com/XiaoConstantine/llm-go/openai/responses"
	sdkresponses "github.com/openai/openai-go/v3/responses"
)

func responseFactories() map[string]func(*httptest.Server) (llm.Generator, error) {
	caps := []llm.Capability{llm.CapabilityStreaming, llm.CapabilityTools}
	return map[string]func(*httptest.Server) (llm.Generator, error){
		"responses": func(s *httptest.Server) (llm.Generator, error) {
			return responses.New(responses.Config{Model: "model", APIKey: "key", BaseURL: s.URL, HTTPClient: s.Client(), Capabilities: caps})
		},
		"azure": func(s *httptest.Server) (llm.Generator, error) {
			return azure.New(azure.Config{Model: "model", APIKey: "key", BaseURL: s.URL, HTTPClient: s.Client(), Capabilities: caps})
		},
		"codex": func(s *httptest.Server) (llm.Generator, error) {
			return codex.New(codex.Config{Model: "model", AccessToken: "token", AccountID: "account", BaseURL: s.URL, HTTPClient: s.Client(), Capabilities: caps})
		},
	}
}

func TestStreamErrorRetryAfter(t *testing.T) {
	const busy = `{"type":"service_unavailable_error","code":"server_is_overloaded","message":"Busy.","headers":{"retry-after":"61"}}`
	overload := responses.APIError{Type: "service_unavailable_error", Code: "server_is_overloaded", Message: "Busy."}
	serverErr := responses.APIError{Code: "server_error"}
	limit := responses.APIError{Code: "rate_limit_exceeded", Message: "Please try again in 1.898s."}
	failedLimit := func(headers string) string {
		return `{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"Please try again in 1.898s.","headers":` + headers + `}}}`
	}
	request := llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{{Text: "hello"}}}}}
	for _, test := range []struct {
		name, event string
		detail      responses.APIError
		kind        llm.ErrorKind
		delay       time.Duration
	}{
		{"failed", `{"type":"response.failed","response":{"status":"failed","error":` + busy + `}}`, overload, llm.KindProvider, 61 * time.Second},
		{"nested", `{"type":"error","error":` + busy + `}`, overload, llm.KindProvider, 61 * time.Second},
		{"sibling", `{"type":"error","headers":{"ReTrY-AfTeR":"\t9 "},"error":{"code":"server_error"}}`, serverErr, llm.KindProvider, 9 * time.Second},
		{"nested first", `{"type":"error","headers":{"Retry-After":"9","X-Should-Retry":"false"},"error":` + busy + `}`, overload, llm.KindProvider, 61 * time.Second},
		{"invalid nested", `{"type":"error","headers":{"Retry-After":9},"error":{"code":"server_error","headers":{"Retry-After":[]}}}`, serverErr, llm.KindProvider, 9 * time.Second},
		{"nested zero", `{"type":"error","headers":{"Retry-After":"9"},"error":{"code":"server_error","headers":{"Retry-After":"0"}}}`, serverErr, llm.KindProvider, 0},
		{"flat", `{"type":"error","code":"server_error","headers":{"Retry-After":"7"}}`, responses.APIError{Type: "error", Code: "server_error"}, llm.KindProvider, 7 * time.Second},
		{"server type", `{"type":"error","error":{"type":"server_error","headers":{"retry-after":"7"}}}`,
			responses.APIError{Type: "server_error"}, llm.KindProvider, 7 * time.Second},
		{"rate type", `{"type":"error","error":{"type":"rate_limit_error","headers":{"retry-after":"7"}}}`,
			responses.APIError{Type: "rate_limit_error"}, llm.KindRateLimit, 7 * time.Second},
		{"token limit", `{"type":"error","error":{"type":"tokens","code":"rate_limit_exceeded","headers":{"retry-after":"7"}}}`,
			responses.APIError{Type: "tokens", Code: "rate_limit_exceeded"}, llm.KindRateLimit, 7 * time.Second},
		{"rate limit type", `{"type":"error","error":{"type":"rate_limit","code":"rate_limit_exceeded"},"headers":{"Retry-After":"61"}}`,
			responses.APIError{Type: "rate_limit", Code: "rate_limit_exceeded"}, llm.KindRateLimit, 61 * time.Second},
		{"repeated rate code", `{"type":"response.failed","response":{"error":{"type":"rate_limit_exceeded","code":"rate_limit_exceeded","headers":{"Retry-After":"61"}}}}`,
			responses.APIError{Type: "rate_limit_exceeded", Code: "rate_limit_exceeded"}, llm.KindRateLimit, 61 * time.Second},
		{"repeated rate code message", `{"type":"response.failed","response":{"error":{"type":"rate_limit_exceeded","code":"rate_limit_exceeded","message":"Please try again in 61s."}}}`,
			responses.APIError{Type: "rate_limit_exceeded", Code: "rate_limit_exceeded", Message: "Please try again in 61s."}, llm.KindRateLimit, 61 * time.Second},
		{"flat message", `{"type":"error","message":"Our servers are currently overloaded. Please try again later.","headers":{"Retry-After":"61"}}`,
			responses.APIError{Type: "error", Message: "Our servers are currently overloaded. Please try again later."}, llm.KindProvider, 61 * time.Second},
		{"failed message", `{"type":"response.failed","response":{"error":{"message":"Unable to verify model access right now. Please retry.","headers":{"Retry-After":"61"}}}}`,
			responses.APIError{Message: "Unable to verify model access right now. Please retry."}, llm.KindProvider, 61 * time.Second},
		{"nested message", `{"type":"error","error":{"message":"An error occurred while processing your request. You can retry your request.","headers":{"Retry-After":61}}}`,
			responses.APIError{Message: "An error occurred while processing your request. You can retry your request."}, llm.KindProvider, 61 * time.Second},
		{"unclassified", `{"type":"error","error":{"message":"Busy."},"headers":{"Retry-After":"61"}}`,
			responses.APIError{Message: "Busy."}, llm.KindProvider, 61 * time.Second},
		{"unclassified without header", `{"type":"response.failed","response":{"error":{"message":"Please try again in 61s."}}}`,
			responses.APIError{Message: "Please try again in 61s."}, llm.KindProvider, 0},
		{"context message", `{"type":"error","error":{"code":"server_error","message":"Exceeded maximum context length","headers":{"retry-after":"7"}}}`,
			responses.APIError{Code: "server_error", Message: "Exceeded maximum context length"}, llm.KindContextLimit, 0},
		{"malformed", `{"type":"error","error":{"code":"server_error","headers":42}}`, serverErr, llm.KindProvider, 0},
		{"negative", `{"type":"error","error":{"code":"server_error","headers":{"Retry-After":"-1"}}}`, serverErr, llm.KindProvider, 0},
		{"overflow", `{"type":"response.failed","response":{"error":{"code":"server_error","headers":{"Retry-After":"99999999999999999999"}}}}`, serverErr, llm.KindProvider, math.MaxInt64},
		{"header first", failedLimit(`{"Retry-After":"3"}`), limit, llm.KindRateLimit, 3 * time.Second},
		{"last case variant", failedLimit(`{"Retry-After":"5","retry-after":"30"}`), limit, llm.KindRateLimit, 30 * time.Second},
		{"array variant", failedLimit(`{"Retry-After":"61","retry-after":[]}`), limit, llm.KindRateLimit, 61 * time.Second},
		{"null variant", failedLimit(`{"Retry-After":61,"retry-after":null}`), limit, llm.KindRateLimit, 61 * time.Second},
		{"newline variant", failedLimit(`{"Retry-After":"61","retry-after":"\n1"}`), limit, llm.KindRateLimit, 61 * time.Second},
		{"invalid variant", failedLimit(`{"Retry-After":"61","retry-after":"bad"}`), limit, llm.KindRateLimit, 61 * time.Second},
		{"zero variant", failedLimit(`{"Retry-After":"61","retry-after":0}`), limit, llm.KindRateLimit, 0},
		{"elapsed variant", failedLimit(`{"Retry-After":"61","retry-after":"Wed, 21 Oct 2015 07:28:00 GMT"}`), limit, llm.KindRateLimit, 0},
		{"wrong name", failedLimit(`{"retry_after":"5"}`), limit, llm.KindRateLimit, 1898 * time.Millisecond},
		{"zero", failedLimit(`{"Retry-After":"0"}`), limit, llm.KindRateLimit, 0},
		{"elapsed", failedLimit(`{"Retry-After":"Wed, 21 Oct 2015 07:28:00 GMT"}`), limit, llm.KindRateLimit, 0},
		{"bad header", failedLimit(`{"Retry-After":"bad"}`), limit, llm.KindRateLimit, 1898 * time.Millisecond},
		{"invalid whitespace", failedLimit(`{"retry-after":"\n5\n"}`), limit, llm.KindRateLimit, 1898 * time.Millisecond},
		{"milliseconds", `{"type":"response.failed","response":{"error":{"code":"slow_down","message":"Try again in 28.5ms."}}}`,
			responses.APIError{Code: "slow_down", Message: "Try again in 28.5ms."}, llm.KindProvider, 28 * time.Millisecond},
		{"seconds", `{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"Try again in 35 seconds."}}}`,
			responses.APIError{Code: "rate_limit_exceeded", Message: "Try again in 35 seconds."}, llm.KindRateLimit, 35 * time.Second},
		{"message overflow", `{"type":"response.failed","response":{"error":{"code":"slow_down","message":"Try again in 9223372037s."}}}`,
			responses.APIError{Code: "slow_down", Message: "Try again in 9223372037s."}, llm.KindProvider, math.MaxInt64},
		{"unrelated message", `{"type":"response.failed","response":{"error":{"code":"server_is_overloaded","message":"Try again in 7s."}}}`,
			responses.APIError{Code: "server_is_overloaded", Message: "Try again in 7s."}, llm.KindProvider, 0},
		{"standalone message", `{"type":"error","error":{"code":"rate_limit_exceeded","message":"Please try again in 1.898s."}}`, limit, llm.KindRateLimit, 0},
	} {
		for name, factory := range responseFactories() {
			t.Run(test.name+"/"+name, func(t *testing.T) {
				var requests atomic.Int32
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					requests.Add(1)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "data: %s\n\n", test.event)
				}))
				defer server.Close()
				client, err := factory(server)
				if err != nil {
					t.Fatal(err)
				}
				check := func(op string, err error) {
					t.Helper()
					modelErr, ok := errors.AsType[*llm.Error](err)
					if !ok || modelErr.Kind != test.kind || modelErr.Op != op || modelErr.HTTPStatus != 0 || modelErr.Retryable != nil {
						t.Fatalf("%s error = %#v", op, err)
					}
					detail, ok := errors.AsType[*responses.APIError](err)
					if !ok || *detail != test.detail {
						t.Fatalf("%s detail = %#v, want %#v", op, detail, test.detail)
					}
					if direct, ok := modelErr.Err.(*responses.APIError); !ok || direct != detail {
						t.Errorf("%s cause = %T, want the original *responses.APIError", op, modelErr.Err)
					}
					raw, err := json.Marshal(modelErr)
					if err != nil {
						t.Fatal(err)
					}
					var record struct{ Err responses.APIError }
					if err := json.Unmarshal(raw, &record); err != nil || record.Err != test.detail {
						t.Errorf("%s decoded Err = %+v, want %+v (error %v)", op, record.Err, test.detail, err)
					}
					if modelErr.RetryAfter != test.delay {
						t.Errorf("%s RetryAfter = %v, want %v", op, modelErr.RetryAfter, test.delay)
					}
				}
				_, err = client.Generate(t.Context(), request)
				check("generate", err)
				stream, err := client.Stream(t.Context(), request)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = stream.Close() }()
				_, err = stream.Recv()
				check("stream", err)
				if got := requests.Load(); got != 2 {
					t.Errorf("requests = %d, want one per call", got)
				}
			})
		}
	}
}

// A caller can add context to the provider cause before WithRetry sees it.
type annotatedGenerator struct{ llm.Generator }

func (g annotatedGenerator) Generate(ctx context.Context, req llm.Request) (*llm.Response, error) {
	resp, err := g.Generator.Generate(ctx, req)
	if modelErr, ok := errors.AsType[*llm.Error](err); ok {
		clone := *modelErr
		clone.Err = fmt.Errorf("tenant: %w", modelErr.Err)
		return resp, &clone
	}
	return resp, err
}

func TestStreamRetryEligibility(t *testing.T) {
	failed := func(typ, code string) string {
		return fmt.Sprintf(`{"type":"response.failed","response":{"error":{"type":%q,"code":%q,"headers":{"Retry-After":"1"}}}}`, typ, code)
	}
	const policyEvent = `{"type":"error","error":{"code":"content_policy_violation"},"headers":{"retry-after":"1"}}`
	const slow = `{"type":"response.failed","response":{"error":{"code":"slow_down","message":"Try again in 1ms."}}}`
	const rate = `{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"Try again in 1ms."}}}`
	request := llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{{Text: "hello"}}}}}
	for _, test := range []struct {
		name, event string
		kind        llm.ErrorKind
		delay       time.Duration
		attempts    int32
	}{
		{"context", failed("invalid_request_error", "context_length_exceeded"), llm.KindContextLimit, 0, 1},
		{"context by message", `{"type":"error","message":"Exceeded maximum context length","headers":{"Retry-After":"1"}}`, llm.KindContextLimit, 0, 1},
		{"policy", policyEvent, llm.KindProvider, 0, 1},
		{"auth", `{"type":"error","code":"invalid_api_key","headers":{"Retry-After":1}}`, llm.KindAuthentication, 0, 1},
		{"request", failed("invalid_request_error", "server_is_overloaded"), llm.KindInvalidRequest, 0, 1},
		{"permanent code", failed("server_error", "invalid_prompt"), llm.KindProvider, 0, 1},
		{"permanent type", failed("invalid_prompt", "server_error"), llm.KindProvider, 0, 1},
		{"unknown", failed("server_error", "future_error"), llm.KindProvider, 0, 1},
		{"unknown type", failed("future_error", ""), llm.KindProvider, 0, 1},
		{"unknown code", failed("", "future_error"), llm.KindProvider, 0, 1},
		{"near match", failed("", "server_is_overloaded_extra"), llm.KindProvider, 0, 1},
		// WithRetry already retries KindRateLimit without a provider delay.
		{"quota", failed("", "insufficient_quota"), llm.KindRateLimit, 0, 2},
		{"rate conflict", failed("rate_limit_error", "invalid_prompt"), llm.KindRateLimit, 0, 2},
		{"unknown rate code", failed("rate_limit_error", "future_error"), llm.KindRateLimit, 0, 2},
		{"rate type without code", failed("rate_limit", ""), llm.KindRateLimit, 0, 2},
		{"rate type with different code", failed("rate_limit_exceeded", "slow_down"), llm.KindRateLimit, 0, 2},
		{"permanent with rate message", `{"type":"response.failed","response":{"error":{"type":"invalid_prompt","code":"rate_limit_exceeded","message":"Try again in 1ms."}}}`, llm.KindRateLimit, 0, 2},
		{"slow down", slow, llm.KindProvider, time.Millisecond, 2},
		{"rate limit", rate, llm.KindRateLimit, time.Millisecond, 2},
	} {
		for name, factory := range responseFactories() {
			t.Run(test.name+"/"+name, func(t *testing.T) {
				t.Parallel()
				var posts atomic.Int32
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					posts.Add(1)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "data: %s\n\n", test.event)
				}))
				defer server.Close()
				client, err := factory(server)
				if err != nil {
					t.Fatal(err)
				}
				policy := llm.RetryPolicy{MaxAttempts: 2, InitialBackoff: time.Millisecond}
				retrying, err := llm.WithRetry(client, policy)
				if err != nil {
					t.Fatal(err)
				}
				check := func(call string, err error) {
					t.Helper()
					e, ok := errors.AsType[*llm.Error](err)
					if !ok || e.Kind != test.kind || e.HTTPStatus != 0 {
						t.Fatalf("%s error = %#v", call, err)
					}
					if e.RetryAfter != test.delay {
						t.Errorf("%s delay = %v, want %v", call, e.RetryAfter, test.delay)
					}
					if e.Retryable != nil {
						t.Errorf("%s Retryable = %v, want nil", call, *e.Retryable)
					}
					if got := posts.Swap(0); got != test.attempts {
						t.Errorf("%s sent %d POSTs, want %d", call, got, test.attempts)
					}
				}
				_, err = retrying.Generate(t.Context(), request)
				check("generate", err)
				annotated, err := llm.WithRetry(annotatedGenerator{client}, policy)
				if err != nil {
					t.Fatal(err)
				}
				_, err = annotated.Generate(t.Context(), request)
				check("wrapped cause", err)
				stream, err := retrying.Stream(t.Context(), request)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = stream.Close() }()
				_, err = stream.Recv()
				check("stream", err)
			})
		}
	}
}

func TestOutputItemStatusAcrossAdapters(t *testing.T) {
	factories := responseFactories()
	request := llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{{Text: "read"}}}},
		Tools: []llm.Tool{{Name: "read", InputSchema: jsontext.Value(`{"type":"object"}`)}}}
	for _, test := range []struct {
		name, kind, status, arguments, terminal string
		wantError, withoutAdded                 bool
	}{
		{"truncated call", "function_call", "incomplete", `{"q":`, "incomplete", false, false},
		{"nonterminal call", "function_call", "in_progress", `{"q":`, "incomplete", false, false},
		{"nonexecutable valid arguments", "function_call", "incomplete", `{}`, "incomplete", false, false},
		{"truncated message", "message", "incomplete", "", "incomplete", false, false},
		{"completed malformed call", "function_call", "completed", `{"q":`, "completed", true, false},
		{"incomplete item in completed response", "function_call", "incomplete", `{}`, "completed", true, false},
		{"unknown item status", "function_call", "unknown", `{}`, "incomplete", true, false},
		{"incomplete call without added", "function_call", "incomplete", `{"q":`, "incomplete", false, true},
		{"hosted in progress", "web_search_call", "in_progress", "", "completed", false, false},
		{"hosted incomplete", "web_search_call", "incomplete", "", "completed", false, true},
		{"hosted completed", "web_search_call", "completed", "", "completed", false, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			message := `{"type":"message","id":"msg_0","role":"assistant","status":"completed","content":[{"type":"output_text","text":"answer","annotations":[]}]}`
			item := fmt.Sprintf(`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","status":%q,"arguments":%q}`, test.status, test.arguments)
			added := `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","status":"in_progress","arguments":""}`
			delta := fmt.Sprintf(`{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_1","delta":%q}`, test.arguments)
			done := fmt.Sprintf(`{"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_1","arguments":%q}`, test.arguments)
			wantText := "answer"
			wantFinish := llm.FinishReasonLength
			if test.terminal == "completed" {
				wantFinish = llm.FinishReasonStop
			}
			wantReplay := test.kind == "web_search_call" && test.status == "completed"
			switch test.kind {
			case "message":
				item = fmt.Sprintf(`{"type":"message","id":"msg_1","role":"assistant","status":%q,"content":[{"type":"output_text","text":"partial","annotations":[]}]}`, test.status)
				added = `{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}`
				delta = `{"type":"response.output_text.delta","output_index":1,"content_index":0,"item_id":"msg_1","delta":"partial"}`
				done = `{"type":"response.output_text.done","output_index":1,"content_index":0,"item_id":"msg_1","text":"partial"}`
				wantText += "partial"
			case "web_search_call":
				item = fmt.Sprintf(`{"type":"web_search_call","status":%q}`, test.status)
				added = `{"type":"web_search_call","status":"in_progress"}`
			}
			terminal := fmt.Sprintf(`{"id":"resp","status":%q,"output":[%s,%s],"incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}`, test.terminal, message, item)
			check := func(t *testing.T, response *llm.Response, err error) {
				t.Helper()
				if test.wantError {
					var modelErr *llm.Error
					if !errors.As(err, &modelErr) || modelErr.Kind != llm.KindMalformedResponse {
						t.Fatalf("error = %v, want malformed response", err)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if response.Text() != wantText || response.FinishReason != wantFinish || len(response.Message.ToolCalls) != 0 || (len(response.Message.ProviderData) != 0) != wantReplay || response.Usage == nil || response.Usage.TotalTokens != 7 {
					t.Fatalf("response = %#v", response)
				}
			}
			t.Run("full response", func(t *testing.T) {
				var wire sdkresponses.Response
				if err := wire.UnmarshalJSON([]byte(terminal)); err != nil {
					t.Fatal(err)
				}
				codec := openairesponses.Codec{Provider: "openai", ProviderDataAPI: "openai-responses", MaxProviderDataBytes: 1 << 20}
				response, err := codec.FullResponse("generate", "model", request.Tools, llm.ResponseFormatText, wire)
				check(t, response, err)
			})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				events := []string{
					`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_0","role":"assistant","status":"in_progress","content":[]}}`,
					`{"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"msg_0","delta":"answer"}`,
					`{"type":"response.output_item.done","output_index":0,"item":` + message + `}`,
				}
				if !test.withoutAdded {
					events = append(events, `{"type":"response.output_item.added","output_index":1,"item":`+added+`}`)
					if test.kind != "web_search_call" {
						events = append(events, delta, done)
					}
				}
				events = append(events,
					`{"type":"response.output_item.done","output_index":1,"item":`+item+`}`,
					`{"type":"response.`+test.terminal+`","response":`+terminal+`}`)
				for _, event := range events {
					_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
				}
			}))
			defer server.Close()
			for name, factory := range factories {
				for _, mode := range []string{"generate", "stream"} {
					t.Run(name+"/"+mode, func(t *testing.T) {
						client, err := factory(server)
						if err != nil {
							t.Fatal(err)
						}
						if mode == "generate" {
							response, err := client.Generate(context.Background(), request)
							check(t, response, err)
							return
						}
						stream, err := client.Stream(context.Background(), request)
						if err != nil {
							t.Fatal(err)
						}
						defer func() { _ = stream.Close() }()
						response := &llm.Response{}
						toolStarts, toolEnds := 0, 0
						for {
							chunk, recvErr := stream.Recv()
							if recvErr != nil {
								if recvErr != io.EOF {
									err = recvErr
								}
								break
							}
							openairesponses.MergeChunk(response, chunk)
							for _, event := range chunk.Events {
								if event.Kind == llm.StreamEventToolCallStart {
									toolStarts++
								}
								if event.Kind == llm.StreamEventToolCallEnd {
									toolEnds++
									if toolStarts != 1 {
										t.Fatalf("tool end without exactly one start: starts=%d", toolStarts)
									}
									if !test.wantError && event.ToolCall != nil {
										t.Fatal("incomplete tool end contains executable call")
									}
								}
							}
						}
						check(t, response, err)
						if !test.wantError && test.kind == "function_call" && toolEnds != 1 {
							t.Fatalf("tool ends = %d, want 1", toolEnds)
						}
					})
				}
			}
		})
	}
}
