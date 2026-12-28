package models

import (
	"reflect"
	"slices"
	"testing"

	llm "github.com/XiaoConstantine/llm-go"
)

func TestBuiltinCatalogSnapshot(t *testing.T) {
	catalog := BuiltinCatalog()
	if catalog == nil {
		t.Fatal("BuiltinCatalog() = nil")
	}
	deepseek, ok := catalog.Model(ProviderDeepSeek, "deepseek-v4-flash")
	if !ok {
		t.Fatal("DeepSeek representative model is missing")
	}
	if deepseek.API != llm.APIOpenAIChatCompletions || !deepseek.Reasoning ||
		deepseek.ContextWindow != 1_000_000 || deepseek.MaxOutputTokens != 384_000 || deepseek.Cost == nil {
		t.Fatalf("DeepSeek model = %#v", deepseek)
	}
	compatibility := deepseek.Compatibility
	if compatibility == nil || compatibility.OpenAIChat == nil ||
		compatibility.OpenAIChat.MaxTokensField != llm.MaxTokensFieldLegacy ||
		compatibility.OpenAIChat.ReasoningContentReplay != llm.CompatibilityEnabled ||
		compatibility.OpenAIChat.ThinkingFormat != llm.ThinkingFormatDeepSeek {
		t.Fatalf("DeepSeek compatibility = %#v", compatibility)
	}

	deepseekV41, ok := catalog.Model(ProviderDeepSeek, "deepseek-flash")
	if !ok || deepseekV41.Name != "DeepSeek V4.1 Flash" || !hasCapability(deepseekV41.Capabilities, llm.CapabilityVision) || deepseekV41.Compatibility == nil || deepseekV41.Compatibility.OpenAIChat == nil || deepseekV41.Compatibility.OpenAIChat.ToolResultImageFallback != llm.CompatibilityEnabled {
		t.Fatalf("DeepSeek V4.1 Flash model = %#v", deepseekV41)
	}

	gpt56, ok := catalog.Model("openai", "gpt-5.6")
	if !ok || gpt56.ContextWindow != 1_050_000 || gpt56.MaxOutputTokens != 128_000 || gpt56.Cost == nil || gpt56.Cost.Input != 4 || hasCapability(gpt56.Capabilities, llm.CapabilityJSON) {
		t.Fatalf("GPT-5.6 model = %#v", gpt56)
	}

	opus55, ok := catalog.Model("anthropic", "claude-opus-5-5")
	if !ok || opus55.ContextWindow != 1_000_000 || opus55.Cost == nil || opus55.Cost.Input != 4 || opus55.Compatibility == nil || opus55.Compatibility.Anthropic == nil || opus55.Compatibility.Anthropic.Temperature != llm.CompatibilityDisabled {
		t.Fatalf("Claude Opus 5.5 model = %#v", opus55)
	}

	gpt6Sol, ok := catalog.Model("openai", "gpt-6-sol")
	if !ok || gpt6Sol.ContextWindow != 1_050_000 || gpt6Sol.Cost == nil || gpt6Sol.Cost.Input != 2 || len(gpt6Sol.Cost.Tiers) != 1 || hasCapability(gpt6Sol.Capabilities, llm.CapabilityJSON) {
		t.Fatalf("GPT-6 Sol model = %#v", gpt6Sol)
	}

	gpt6Luna, ok := catalog.Model("openai", "gpt-6-luna")
	if !ok || gpt6Luna.ContextWindow != 1_050_000 || gpt6Luna.Cost == nil || gpt6Luna.Cost.Input != 0.1 || len(gpt6Luna.Cost.Tiers) != 1 || hasCapability(gpt6Luna.Capabilities, llm.CapabilityJSON) {
		t.Fatalf("GPT-6 Luna model = %#v", gpt6Luna)
	}

	automatic, ok := catalog.Model(ProviderOpenRouter, "openrouter/auto")
	if !ok || automatic.Cost != nil {
		t.Fatalf("OpenRouter automatic model = (%#v, %t), want unknown cost", automatic, ok)
	}

	audio, ok := catalog.Model(ProviderOpenRouter, "openai/gpt-audio")
	if !ok {
		t.Fatal("OpenRouter audio model is missing")
	}
	hasAudio := false
	for _, capability := range audio.Capabilities {
		hasAudio = hasAudio || capability == llm.CapabilityAudio
	}
	if !hasAudio {
		t.Fatalf("OpenRouter audio capabilities = %#v, want audio", audio.Capabilities)
	}
	if audio.Cost != nil {
		t.Fatalf("OpenRouter audio cost = %#v, want unknown because audio and text token rates differ", audio.Cost)
	}

	mistral, ok := catalog.Model(ProviderMistral, "mistral-small-2603")
	if !ok || mistral.API != llm.APIMistralConversations || !mistral.Reasoning ||
		!hasCapability(mistral.Capabilities, llm.CapabilityVision) || mistral.ContextWindow != 256_000 {
		t.Fatalf("Mistral representative model = %#v", mistral)
	}

	gemini, ok := catalog.Model("google", "gemini-3.8-flash")
	if !ok || gemini.API != llm.APIGeminiGenerateContent || !gemini.Reasoning ||
		!hasCapability(gemini.Capabilities, llm.CapabilityAudio) || gemini.ContextWindow != 1_048_576 ||
		gemini.Compatibility == nil || gemini.Compatibility.Gemini == nil ||
		gemini.Compatibility.Gemini.ThinkingLevelsOnly != llm.CompatibilityEnabled {
		t.Fatalf("Gemini 3.8 Flash model = %#v", gemini)
	}

	vertex, ok := catalog.Model(ProviderGoogleVertex, "gemini-3.8-flash")
	if !ok || vertex.API != llm.APIGoogleVertex || !vertex.Reasoning ||
		!hasCapability(vertex.Capabilities, llm.CapabilityAudio) || vertex.ContextWindow != 1_048_576 ||
		vertex.Compatibility == nil || vertex.Compatibility.Gemini == nil ||
		vertex.Compatibility.Gemini.ThinkingLevelsOnly != llm.CompatibilityEnabled {
		t.Fatalf("Vertex Gemini 3.8 Flash model = %#v", vertex)
	}
	for _, id := range []string{"gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon"} {
		vertex, ok := catalog.Model(ProviderGoogleVertex, id)
		if !ok || vertex.API != llm.APIGoogleVertex || !vertex.Reasoning ||
			!hasCapability(vertex.Capabilities, llm.CapabilityTools) || vertex.ContextWindow != 1_048_576 {
			t.Fatalf("Vertex %s model = %#v, ok = %v", id, vertex, ok)
		}
	}

	bedrock, ok := catalog.Model(ProviderAmazonBedrock, "anthropic.claude-opus-4-6-v1")
	if !ok || bedrock.API != llm.APIBedrockConverseStream || !bedrock.Reasoning ||
		!hasCapability(bedrock.Capabilities, llm.CapabilityVision) || bedrock.ContextWindow != 1_000_000 {
		t.Fatalf("Bedrock representative model = %#v", bedrock)
	}
}

func TestBuiltinCatalogCodexRouteLimits(t *testing.T) {
	catalog := BuiltinCatalog()
	tests := []struct {
		id              string
		contextWindow   int
		maxOutputTokens int
		vision          bool
		additionalTools llm.CompatibilityToggle
		toolSearch      llm.CompatibilityToggle
	}{
		{id: "gpt-6.1-sol", contextWindow: 500_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6.1-terra", contextWindow: 500_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6.2-astra", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6.2-sol", contextWindow: 500_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6.3-astra", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-5.6-luna", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-5.6-sol", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-5.6-terra", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6-astra", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6-luna", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
		{id: "gpt-6-sol", contextWindow: 272_000, maxOutputTokens: 128_000, vision: true, additionalTools: llm.CompatibilityEnabled, toolSearch: llm.CompatibilityEnabled},
	}
	if got := len(catalog.Models("openai-codex")); got != len(tests) {
		t.Errorf("Codex model count = %d, want %d", got, len(tests))
	}
	for _, test := range tests {
		model, ok := catalog.Model("openai-codex", test.id)
		if !ok {
			t.Errorf("openai-codex/%s is missing", test.id)
			continue
		}
		if model.API != llm.APIOpenAICodexResponses || model.ContextWindow != test.contextWindow || model.MaxOutputTokens != test.maxOutputTokens {
			t.Errorf("openai-codex/%s route metadata = API %q, context %d, output %d", test.id, model.API, model.ContextWindow, model.MaxOutputTokens)
		}
		if hasCapability(model.Capabilities, llm.CapabilityVision) != test.vision {
			t.Errorf("openai-codex/%s vision = %v, want %v", test.id, hasCapability(model.Capabilities, llm.CapabilityVision), test.vision)
		}
		if model.Compatibility == nil || model.Compatibility.OpenAIResponses == nil {
			t.Errorf("openai-codex/%s lacks Responses compatibility", test.id)
			continue
		}
		compatibility := model.Compatibility.OpenAIResponses
		if compatibility.StrictTools != llm.CompatibilityEnabled || compatibility.AdditionalTools != test.additionalTools || compatibility.ToolSearch != test.toolSearch {
			t.Errorf("openai-codex/%s compatibility = %#v", test.id, compatibility)
		}
	}

	for _, id := range []string{"gpt-5.3-codex-spark", "gpt-5.4", "gpt-5.4-mini", "gpt-5.5"} {
		if _, ok := catalog.Model("openai-codex", id); ok {
			t.Errorf("retired Codex model %q remains discoverable", id)
		}
		if _, ok := catalog.Model("openai", id); !ok {
			t.Errorf("direct OpenAI model %q was pruned by Codex policy", id)
		}
	}
	for _, test := range []struct {
		id   string
		cost llm.ModelCost
	}{
		{"gpt-6.1-sol", llm.ModelCost{Input: 2, Output: 10, CacheRead: 0.1, CacheWrite: 2.5,
			Tiers: []llm.ModelCostTier{{InputTokensAbove: 272_000, Input: 4, Output: 15, CacheRead: 0.2, CacheWrite: 5}}}},
		{"gpt-6.1-terra", llm.ModelCost{Input: 1, Output: 5, CacheRead: 0.05, CacheWrite: 1.25,
			Tiers: []llm.ModelCostTier{{InputTokensAbove: 272_000, Input: 2, Output: 7.5, CacheRead: 0.1, CacheWrite: 2.5}}}},
	} {
		model, ok := catalog.Model("openai-codex", test.id)
		if !ok || !model.Reasoning || !reflect.DeepEqual(model.Cost, &test.cost) {
			t.Errorf("Codex %s reasoning/pricing = %#v", test.id, model)
		}
	}

	direct, ok := catalog.Model("openai", "gpt-5.5")
	if !ok || direct.ContextWindow != 1_050_000 {
		t.Fatalf("direct OpenAI gpt-5.5 metadata = %#v", direct)
	}

	direct, ok = catalog.Model("openai", "gpt-6-astra")
	if !ok || direct.ContextWindow != 1_050_000 || direct.MaxOutputTokens != 128_000 || direct.Cost == nil ||
		len(direct.Cost.Tiers) != 1 || direct.Cost.Tiers[0].InputTokensAbove != 272_000 {
		t.Fatalf("direct OpenAI gpt-6-astra metadata = %#v", direct)
	}

	for _, test := range []struct {
		id        string
		cacheRead float64
	}{
		{id: "claude-fable-5", cacheRead: 1},
		{id: "claude-fable-5-1", cacheRead: 0.25},
	} {
		fable, ok := catalog.Model("anthropic", test.id)
		if !ok || fable.ContextWindow != 1_000_000 || fable.MaxOutputTokens != 128_000 || fable.Cost == nil ||
			fable.Cost.CacheRead != test.cacheRead || fable.Compatibility == nil || fable.Compatibility.Anthropic == nil ||
			fable.Compatibility.Anthropic.AdaptiveThinking != llm.CompatibilityEnabled ||
			fable.Compatibility.Anthropic.StrictTools != llm.CompatibilityEnabled {
			t.Errorf("anthropic/%s metadata = %#v", test.id, fable)
		}
	}
}

func TestBuiltinCatalogProtocolCapabilitiesAreUsable(t *testing.T) {
	catalog := BuiltinCatalog()
	for _, model := range catalog.Models("anthropic") {
		if model.API == llm.APIAnthropicMessages && !hasCapability(model.Capabilities, llm.CapabilityVision) {
			t.Errorf("Anthropic model %q lacks vision", model.ID)
		}
	}
	confirmedJSON := map[string]bool{
		"gpt-4-turbo": true, "gpt-4.1": true, "gpt-4.1-mini": true, "gpt-4.1-nano": true,
		"gpt-4o": true, "gpt-4o-2024-05-13": true, "gpt-4o-2024-08-06": true,
		"gpt-4o-2024-11-20": true, "gpt-4o-mini": true,
		"o1": true, "o1-pro": true, "o3": true, "o3-mini": true, "o3-pro": true, "o4-mini": true,
	}
	for _, model := range catalog.Models("") {
		if model.API != llm.APIOpenAIResponses {
			continue
		}
		hasJSON := hasCapability(model.Capabilities, llm.CapabilityJSON)
		wantJSON := model.Provider == "openai" && confirmedJSON[model.ID]
		if hasJSON != wantJSON {
			t.Errorf("Responses model %s/%s JSON capability = %v, want %v", model.Provider, model.ID, hasJSON, wantJSON)
		}
	}
	disabledLongCache := map[string]bool{
		"accounts/fireworks/models/glm-5p2":       true,
		"accounts/fireworks/models/kimi-k3":       true,
		"accounts/fireworks/routers/glm-5p2-fast": true,
		"accounts/fireworks/routers/kimi-k3-fast": true,
	}
	for _, model := range catalog.Models("") {
		if model.API != llm.APIOpenAIChatCompletions {
			continue
		}
		if model.Compatibility == nil || model.Compatibility.OpenAIChat == nil {
			t.Errorf("Chat model %s/%s lacks compatibility metadata", model.Provider, model.ID)
			continue
		}
		compatibility := model.Compatibility.OpenAIChat
		wantLong := llm.CompatibilityEnabled
		if model.Provider == ProviderFireworks && disabledLongCache[model.ID] {
			wantLong = llm.CompatibilityDisabled
		}
		if compatibility.LongCacheRetention != wantLong {
			t.Errorf("Chat model %s/%s long cache = %q, want %q", model.Provider, model.ID, compatibility.LongCacheRetention, wantLong)
		}
		wantFallback := hasCapability(model.Capabilities, llm.CapabilityVision)
		if (compatibility.ToolResultImageFallback == llm.CompatibilityEnabled) != wantFallback {
			t.Errorf("Chat model %s/%s image fallback = %q, vision %v", model.Provider, model.ID, compatibility.ToolResultImageFallback, wantFallback)
		}
		if model.Provider == ProviderOpenRouter {
			if compatibility.SessionAffinity != llm.CompatibilityEnabled || compatibility.SessionAffinityFormat != llm.SessionAffinityOpenRouter {
				t.Errorf("OpenRouter model %s session affinity = %q/%q", model.ID, compatibility.SessionAffinity, compatibility.SessionAffinityFormat)
			}
		} else if compatibility.SessionAffinity != llm.CompatibilityDefault || compatibility.SessionAffinityFormat != llm.SessionAffinityDefault {
			t.Errorf("Chat model %s/%s has unexpected session affinity = %q/%q", model.Provider, model.ID, compatibility.SessionAffinity, compatibility.SessionAffinityFormat)
		}
	}
	collection, err := New(ProviderConfig{ID: "openai", API: OpenAIResponses, APIKey: "test"})
	if err != nil {
		t.Fatal(err)
	}
	model, ok := catalog.Model("openai", "gpt-4.1")
	if !ok {
		t.Fatal("gpt-4.1 missing")
	}
	generator, err := collection.GeneratorFor(model)
	if err != nil {
		t.Fatal(err)
	}
	if !hasCapability(generator.Info().Capabilities, llm.CapabilityJSON) {
		t.Fatal("gpt-4.1 Collection generator lacks JSON capability")
	}
}

func hasCapability(capabilities []llm.Capability, target llm.Capability) bool {
	return slices.Contains(capabilities, target)
}

func TestBuiltinCatalogMatchesProviderProfiles(t *testing.T) {
	catalog := BuiltinCatalog()
	for _, profile := range BuiltinProviders() {
		entries := catalog.Models(profile.ID())
		if len(entries) == 0 {
			t.Fatalf("catalog has no models for built-in provider %q", profile.ID())
		}
		collection, err := New(profile.Config("test-key"))
		if err != nil {
			t.Fatalf("New(%s) error = %v", profile.ID(), err)
		}
		for _, model := range entries {
			if model.API != llm.API(profile.API()) {
				t.Errorf("catalog model %s/%s uses API %q, built-in profile uses %q", model.Provider, model.ID, model.API, profile.API())
				continue
			}
			generator, err := collection.GeneratorFor(model)
			if err != nil {
				t.Errorf("GeneratorFor(%s/%s) error = %v", model.Provider, model.ID, err)
				continue
			}
			if info := generator.Info(); info.Provider != model.Provider || info.Model != model.ID {
				t.Errorf("GeneratorFor(%s/%s).Info() = %#v", model.Provider, model.ID, info)
			}
		}
	}
}

func TestBuiltinCatalogVertexJSONAndLongContextPricing(t *testing.T) {
	catalog := BuiltinCatalog()
	for _, model := range catalog.Models(ProviderGoogleVertex) {
		google, ok := catalog.Model("google", model.ID)
		if !ok || !hasCapability(google.Capabilities, llm.CapabilityJSON) {
			continue
		}
		if !hasCapability(model.Capabilities, llm.CapabilityJSON) {
			t.Errorf("Vertex %s lacks the JSON capability of its Gemini counterpart", model.ID)
		}
	}
	for _, test := range []struct {
		id                  string
		input, output, read float64
	}{
		{"gemini-2.5-pro", 2.5, 15, 0.25},
		{"gemini-3.1-pro-preview", 4, 18, 0.4},
		{"gemini-3.1-pro-preview-customtools", 4, 18, 0.4},
	} {
		model, ok := catalog.Model(ProviderGoogleVertex, test.id)
		want := []llm.ModelCostTier{{InputTokensAbove: 200_000, Input: test.input, Output: test.output, CacheRead: test.read}}
		if !ok || model.Cost == nil || !slices.Equal(model.Cost.Tiers, want) {
			t.Errorf("Vertex %s cost = %#v, want tier %#v", test.id, model.Cost, want)
		}
	}
}

func TestBuiltinCatalogReturnsOwnedMetadata(t *testing.T) {
	first, ok := BuiltinCatalog().Model(ProviderDeepSeek, "deepseek-v4-flash")
	if !ok {
		t.Fatal("representative model is missing")
	}
	first.Capabilities[0] = llm.CapabilityAudio
	first.Cost.Input = 999
	first.Compatibility.OpenAIChat.MaxTokensField = llm.MaxTokensFieldCompletion

	second, ok := BuiltinCatalog().Model(ProviderDeepSeek, "deepseek-v4-flash")
	if !ok || second.Capabilities[0] == llm.CapabilityAudio || second.Cost.Input == 999 ||
		second.Compatibility.OpenAIChat.MaxTokensField != llm.MaxTokensFieldLegacy {
		t.Fatalf("BuiltinCatalog() retained caller mutation: %#v", second)
	}
}
