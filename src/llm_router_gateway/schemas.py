from typing import Any, Literal

from pydantic import BaseModel, Field

from .types import RoutingMode


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] | str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="auto", description="Use 'auto' to let the gateway choose.")
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    routing_mode: RoutingMode | None = Field(
        default=None,
        description="Optional router mode for model='auto': quality, balanced, or cost.",
    )
    model_subset: list[str] | None = Field(
        default=None,
        description="Optional list of candidate model names to constrain routing.",
    )


class ChatCompletionResponse(BaseModel):
    id: str | None = None
    object: str | None = None
    created: int | None = None
    model: str | None = None
    choices: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    router: dict[str, Any] | None = None
