from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from .routing import (
    PromptFeatures,
    RoutingDecision,
    extract_prompt_features,
)
from .schemas import ChatCompletionRequest
from .settings import Settings
from .types import RoutingMode


class RouteLLMControllerProtocol(Protocol):
    def route(self, prompt: str, router: str, threshold: float) -> str: ...


class RouteLLMMFRouter:
    """Production router adapter for RouteLLM's trained matrix-factorization router.

    RouteLLM's MF router chooses between a configured weak/cheap model and a
    strong/high-quality model. This adapter only asks RouteLLM for the selected
    model; the actual provider call still goes through our LiteLLM adapter so
    request handling, timeout, response decoration, and fail-open behavior remain
    centralized in this gateway.
    """

    def __init__(
        self,
        settings: Settings,
        controller: RouteLLMControllerProtocol | None = None,
    ) -> None:
        self.settings = settings
        self._controller = controller

    @property
    def controller(self) -> RouteLLMControllerProtocol:
        if self._controller is None:
            self._controller = get_routellm_controller(
                router_name=self.settings.routellm_router_name,
                strong_model=self.settings.strong_model,
                weak_model=self.settings.weak_model,
            )
        return self._controller

    def route(self, request: ChatCompletionRequest) -> RoutingDecision:
        mode = request.routing_mode or self.settings.routing_mode
        threshold = self.threshold_for_mode(mode)
        prompt = last_user_prompt(request)
        features = extract_prompt_features(request)

        selected_model = self.controller.route(
            prompt,
            self.settings.routellm_router_name,
            threshold,
        )

        return RoutingDecision(
            selected_model=selected_model,
            mode=mode,
            features=features,
            eligible_models=[self.settings.weak_model, self.settings.strong_model],
            quality_band=0.0,
            reason=(
                "Selected by RouteLLM trained matrix-factorization router "
                f"'{self.settings.routellm_router_name}' at threshold {threshold}."
            ),
            backend="routellm-mf",
            threshold=threshold,
        )

    def threshold_for_mode(self, mode: RoutingMode) -> float:
        if mode == RoutingMode.COST:
            return self.settings.routellm_cost_threshold
        if mode == RoutingMode.QUALITY:
            return self.settings.routellm_quality_threshold
        return self.settings.routellm_balanced_threshold


@lru_cache(maxsize=8)
def get_routellm_controller(
    router_name: str,
    strong_model: str,
    weak_model: str,
) -> RouteLLMControllerProtocol:
    # Import lazily so tests and heuristic-only deployments do not pay the
    # RouteLLM/Torch/HuggingFace startup cost unless the MF backend is used.
    from routellm.controller import Controller

    return Controller(
        routers=[router_name],
        strong_model=strong_model,
        weak_model=weak_model,
    )


def last_user_prompt(request: ChatCompletionRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            return content_to_text(message.content)
    if request.messages:
        return content_to_text(request.messages[-1].content)
    return ""


def content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    parts.append(str(part["text"]))
                elif part.get("type") == "text" and "content" in part:
                    parts.append(str(part["content"]))
        return "\n".join(parts)
    return "" if content is None else str(content)
