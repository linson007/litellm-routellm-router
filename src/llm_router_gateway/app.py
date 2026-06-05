from typing import Any

from fastapi import Depends, FastAPI, HTTPException

from .litellm_client import LiteLLMClient
from .routellm_adapter import RouteLLMMFRouter
from .routing import RouteLLMInspiredRouter
from .schemas import ChatCompletionRequest, ChatCompletionResponse
from .settings import Settings, get_settings
from .types import RouterBackend

app = FastAPI(title="LiteLLM + RouteLLM Router Gateway")


def get_litellm_client(settings: Settings = Depends(get_settings)) -> LiteLLMClient:
    return LiteLLMClient(settings)


def choose_baseline_model(request: ChatCompletionRequest, settings: Settings) -> tuple[str, dict[str, object]]:
    """Choose a model and return router metadata."""

    if request.model != "auto":
        return request.model, {
            "mode": "direct",
            "selected_model": request.model,
            "reason": "Explicit model bypassed the router.",
        }

    decision = route_auto_request(request, settings)
    return decision.selected_model, decision.metadata()


def route_auto_request(request: ChatCompletionRequest, settings: Settings):
    if settings.router_backend == RouterBackend.ROUTELLM_MF:
        try:
            return RouteLLMMFRouter(settings).route(request)
        except Exception as exc:
            if not settings.routellm_fail_open:
                raise
            decision = RouteLLMInspiredRouter(settings).route(request)
            return decision.__class__(
                selected_model=decision.selected_model,
                mode=decision.mode,
                features=decision.features,
                eligible_models=decision.eligible_models,
                quality_band=decision.quality_band,
                reason=f"RouteLLM MF backend failed open to heuristic router: {exc}",
                backend="heuristic-fallback",
            )
    return RouteLLMInspiredRouter(settings).route(request)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/router")
def router_health(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    """Report router configuration without loading heavyweight RouteLLM checkpoints."""

    return {
        "status": "ok",
        "router_backend": settings.router_backend,
        "routing_mode": settings.routing_mode,
        "weak_model": settings.weak_model,
        "strong_model": settings.strong_model,
        "routellm_router_name": settings.routellm_router_name,
        "routellm_fail_open": settings.routellm_fail_open,
        "thresholds": {
            "cost": settings.routellm_cost_threshold,
            "balanced": settings.routellm_balanced_threshold,
            "quality": settings.routellm_quality_threshold,
        },
    }


@app.post("/v1/router/preview")
def router_preview(
    request: ChatCompletionRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Preview the routing decision without making a LiteLLM provider call."""

    if request.model != "auto":
        _, metadata = choose_baseline_model(request, settings)
        return metadata
    return route_auto_request(request, settings).metadata()


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    settings: Settings = Depends(get_settings),
    client: LiteLLMClient = Depends(get_litellm_client),
) -> ChatCompletionResponse:
    if request.stream:
        raise HTTPException(status_code=400, detail="stream=true is not implemented yet")

    selected_model, router_metadata = choose_baseline_model(request, settings)
    response = await client.complete(request, selected_model)
    response.setdefault("model", selected_model)
    response["router"] = router_metadata
    return ChatCompletionResponse.model_validate(response)
