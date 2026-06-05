from fastapi import Depends, FastAPI, HTTPException

from .litellm_client import LiteLLMClient
from .routing import RouteLLMInspiredRouter
from .schemas import ChatCompletionRequest, ChatCompletionResponse
from .settings import Settings, get_settings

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

    decision = RouteLLMInspiredRouter(settings).route(request)
    return decision.selected_model, decision.metadata()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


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
