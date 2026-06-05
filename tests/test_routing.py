from llm_router_gateway.routing import RouteLLMInspiredRouter, extract_prompt_features
from llm_router_gateway.schemas import ChatCompletionRequest
from llm_router_gateway.settings import Settings
from llm_router_gateway.types import RoutingMode


def request_for(content: str, **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[{"role": "user", "content": content}],
        **kwargs,
    )


def test_cost_mode_prefers_cheapest_model_for_simple_prompt():
    router = RouteLLMInspiredRouter(Settings(routing_mode=RoutingMode.COST))

    decision = router.route(request_for("Say hello in one short sentence."))

    assert decision.selected_model == "gpt-4o-mini"
    assert decision.mode == RoutingMode.COST
    assert decision.features.requires_reasoning is False


def test_quality_mode_selects_highest_quality_eligible_model():
    router = RouteLLMInspiredRouter(Settings(routing_mode=RoutingMode.QUALITY))

    decision = router.route(request_for("Summarize this note."))

    assert decision.selected_model == "gpt-4.1"
    assert decision.quality_band == 0.0


def test_reasoning_prompt_routes_to_reasoning_candidate_when_available():
    router = RouteLLMInspiredRouter(Settings(routing_mode=RoutingMode.BALANCED))

    decision = router.route(
        request_for("Debug the root cause and reason step by step about a multi-step distributed systems failure.")
    )

    assert decision.selected_model == "o4-mini"
    assert decision.features.requires_reasoning is True
    assert decision.eligible_models == ["o4-mini"]


def test_model_subset_constrains_candidates():
    router = RouteLLMInspiredRouter(Settings(routing_mode=RoutingMode.QUALITY, model_subset=["gpt-4o-mini"]))

    decision = router.route(request_for("Explain the tradeoff."))

    assert decision.selected_model == "gpt-4o-mini"
    assert decision.eligible_models == ["gpt-4o-mini"]


def test_extract_prompt_features_marks_tools():
    features = extract_prompt_features(
        request_for(
            "Use the available function to check the order status.",
            tools=[{"type": "function", "function": {"name": "lookup_order"}}],
        )
    )

    assert features.has_tools is True
    assert features.estimated_tokens > 0
