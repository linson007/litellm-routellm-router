from fastapi import Depends, FastAPI, HTTPException

from .litellm_client import LiteLLMClient
from .schemas import ChatCompletionRequest, ChatCompletionResponse
from .settings import Settings, get_settings

app = FastAPI(title="LiteLLM + RouteLLM Router Gateway")


def get_litellm_client(settings: Settings = Depends(get_settings)) -> LiteLLMClient:
    return LiteLLMClient(settings)


def choose_baseline_model(request: ChatCompletionRequest, settings: Settings) -> str:
    """Resolve 'auto' to the configured LiteLLM model for the baseline."""

    return settings.default_model if request.model == "auto" else request.model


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

    selected_model = choose_baseline_model(request, settings)
    response = await client.complete(request, selected_model)
    response.setdefault("model", selected_model)
    response["router"] = {
        "mode": "litellm-baseline",
        "selected_model": selected_model,
    }
    return ChatCompletionResponse.model_validate(response)
