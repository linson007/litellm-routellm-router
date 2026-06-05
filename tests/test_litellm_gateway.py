import pytest
from fastapi.testclient import TestClient

from llm_router_gateway.app import app, get_litellm_client, get_settings
from llm_router_gateway.settings import Settings
from llm_router_gateway.types import RouterBackend, RoutingMode


class StubLiteLLMClient:
    def __init__(self) -> None:
        self.calls = []

    async def complete(self, request, model):
        self.calls.append((request, model))
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }


@pytest.fixture
def stub_client():
    client = StubLiteLLMClient()
    app.dependency_overrides[get_litellm_client] = lambda: client
    app.dependency_overrides[get_settings] = lambda: Settings(
        default_model="test/cheap-model",
        router_backend=RouterBackend.HEURISTIC,
    )
    yield client
    app.dependency_overrides.clear()


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_router_health_reports_configuration(stub_client):
    with TestClient(app) as client:
        response = client.get("/health/router")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["router_backend"] == RouterBackend.HEURISTIC
    assert body["routing_mode"] == RoutingMode.BALANCED
    assert body["thresholds"]["balanced"] == 0.11593


def test_router_preview_returns_decision_without_calling_litellm(stub_client):
    with TestClient(app) as client:
        response = client.post(
            "/v1/router/preview",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["backend"] == "heuristic"
    assert body["selected_model"] == "gpt-4o-mini"
    assert stub_client.calls == []


def test_router_preview_direct_model_bypasses_router(stub_client):
    with TestClient(app) as client:
        response = client.post(
            "/v1/router/preview",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    assert response.json() == {
        "mode": "direct",
        "selected_model": "gpt-4o-mini",
        "reason": "Explicit model bypassed the router.",
    }
    assert stub_client.calls == []


def test_auto_model_uses_router_to_select_litellm_model(stub_client):
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "gpt-4o-mini"
    assert body["router"]["mode"] == "routellm-inspired-balanced"
    assert body["router"]["selected_model"] == "gpt-4o-mini"
    assert body["router"]["features"]["estimated_tokens"] == 1
    assert stub_client.calls[0][1] == "gpt-4o-mini"


def test_explicit_model_passthrough(stub_client):
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "anthropic/claude-3-haiku", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    assert stub_client.calls[0][1] == "anthropic/claude-3-haiku"


def test_streaming_rejected_until_implemented(stub_client):
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "stream=true is not implemented yet"
