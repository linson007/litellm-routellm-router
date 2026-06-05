from typing import Any

import litellm

from .schemas import ChatCompletionRequest
from .settings import Settings


class LiteLLMClient:
    """Small adapter around LiteLLM to keep the app easy to test."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def complete(self, request: ChatCompletionRequest, model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.model_dump(exclude_none=True) for message in request.messages],
            "timeout": self.settings.request_timeout_seconds,
        }
        for optional_key in ("temperature", "max_tokens", "tools", "tool_choice"):
            value = getattr(request, optional_key)
            if value is not None:
                payload[optional_key] = value

        response = await litellm.acompletion(**payload)
        if hasattr(response, "model_dump"):
            return response.model_dump()
        if isinstance(response, dict):
            return response
        return dict(response)
