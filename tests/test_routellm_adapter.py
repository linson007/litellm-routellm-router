import importlib

import pytest

from llm_router_gateway.app import route_auto_request
from llm_router_gateway.routellm_adapter import RouteLLMMFRouter, last_user_prompt
from llm_router_gateway.routing import RoutingDecision
from llm_router_gateway.schemas import ChatCompletionRequest
from llm_router_gateway.settings import Settings
from llm_router_gateway.types import RouterBackend, RoutingMode


class FakeMFController:
    def __init__(self, selected_model="gpt-4.1"):
        self.selected_model = selected_model
        self.calls = []

    def route(self, prompt: str, router: str, threshold: float) -> str:
        self.calls.append((prompt, router, threshold))
        return self.selected_model


def request_for(prompt: str, **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[{"role": "system", "content": "Be concise."}, {"role": "user", "content": prompt}],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("mode", "expected_threshold"),
    [
        (RoutingMode.COST, 0.18),
        (RoutingMode.BALANCED, 0.11593),
        (RoutingMode.QUALITY, 0.05),
    ],
)
def test_routellm_mf_adapter_routes_with_threshold_for_mode(mode, expected_threshold):
    controller = FakeMFController(selected_model="gpt-4.1")
    settings = Settings(router_backend=RouterBackend.ROUTELLM_MF)
    router = RouteLLMMFRouter(settings, controller=controller)

    decision = router.route(request_for("Explain routing", routing_mode=mode))

    assert decision.selected_model == "gpt-4.1"
    assert decision.backend == "routellm-mf"
    assert decision.threshold == expected_threshold
    assert decision.eligible_models == ["gpt-4o-mini", "gpt-4.1"]
    assert controller.calls == [("Explain routing", "mf", expected_threshold)]
    metadata = decision.metadata()
    assert metadata["backend"] == "routellm-mf"
    assert metadata["threshold"] == expected_threshold


def test_last_user_prompt_prefers_most_recent_user_message():
    request = ChatCompletionRequest(
        model="auto",
        messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "second"},
        ],
    )

    assert last_user_prompt(request) == "second"


def test_route_auto_request_fails_open_to_heuristic(monkeypatch):
    class BrokenMFRouter:
        def __init__(self, settings):
            pass

        def route(self, request):
            raise RuntimeError("checkpoint unavailable")

    app_module = importlib.import_module("llm_router_gateway.app")
    monkeypatch.setattr(app_module, "RouteLLMMFRouter", BrokenMFRouter)
    settings = Settings(router_backend=RouterBackend.ROUTELLM_MF, routellm_fail_open=True)

    decision = route_auto_request(request_for("Say hello."), settings)

    assert isinstance(decision, RoutingDecision)
    assert decision.backend == "heuristic-fallback"
    assert decision.selected_model == "gpt-4o-mini"
    assert "checkpoint unavailable" in decision.reason


def test_route_auto_request_raises_when_fail_open_disabled(monkeypatch):
    class BrokenMFRouter:
        def __init__(self, settings):
            pass

        def route(self, request):
            raise RuntimeError("router down")

    app_module = importlib.import_module("llm_router_gateway.app")
    monkeypatch.setattr(app_module, "RouteLLMMFRouter", BrokenMFRouter)
    settings = Settings(router_backend=RouterBackend.ROUTELLM_MF, routellm_fail_open=False)

    with pytest.raises(RuntimeError, match="router down"):
        route_auto_request(request_for("Say hello."), settings)
