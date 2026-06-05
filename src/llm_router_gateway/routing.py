from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Any

from pydantic import BaseModel, Field

from .schemas import ChatCompletionRequest
from .settings import Settings
from .types import RoutingMode


class CandidateModel(BaseModel):
    """A model that can be selected by the router."""

    name: str
    quality: float = Field(ge=0.0, le=1.0)
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    max_context_tokens: int = Field(gt=0)
    reasoning: bool = False
    latency_ms: int = Field(default=1000, gt=0)

    @property
    def blended_cost_per_1m(self) -> float:
        # A simple average is enough for selection; production systems should use
        # prompt/output token estimates separately.
        return (self.input_cost_per_1m + self.output_cost_per_1m) / 2


@dataclass(frozen=True)
class PromptFeatures:
    estimated_tokens: int
    complexity_score: float
    requires_reasoning: bool
    has_tools: bool


@dataclass(frozen=True)
class RoutingDecision:
    selected_model: str
    mode: RoutingMode
    features: PromptFeatures
    eligible_models: list[str]
    quality_band: float
    reason: str
    backend: str = "heuristic"
    threshold: float | None = None

    def metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "mode": f"routellm-inspired-{self.mode.value}",
            "backend": self.backend,
            "selected_model": self.selected_model,
            "eligible_models": self.eligible_models,
            "quality_band": self.quality_band,
            "features": {
                "estimated_tokens": self.features.estimated_tokens,
                "complexity_score": round(self.features.complexity_score, 3),
                "requires_reasoning": self.features.requires_reasoning,
                "has_tools": self.features.has_tools,
            },
            "reason": self.reason,
        }
        if self.threshold is not None:
            metadata["threshold"] = self.threshold
        return metadata


DEFAULT_CANDIDATES = [
    CandidateModel(
        name="gpt-4o-mini",
        quality=0.90,
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        max_context_tokens=128_000,
        reasoning=False,
        latency_ms=900,
    ),
    CandidateModel(
        name="gpt-4.1-mini",
        quality=0.91,
        input_cost_per_1m=0.40,
        output_cost_per_1m=1.60,
        max_context_tokens=1_000_000,
        reasoning=False,
        latency_ms=1200,
    ),
    CandidateModel(
        name="o4-mini",
        quality=0.86,
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        max_context_tokens=200_000,
        reasoning=True,
        latency_ms=2500,
    ),
    CandidateModel(
        name="gpt-4.1",
        quality=0.92,
        input_cost_per_1m=2.00,
        output_cost_per_1m=8.00,
        max_context_tokens=1_000_000,
        reasoning=False,
        latency_ms=2200,
    ),
]


class RouteLLMInspiredRouter:
    """Lightweight heuristic router built on top of LiteLLM.

    This is not RouteLLM's trained matrix-factorization router. It keeps the
    same product shape: estimate prompt difficulty, keep models within a
    quality band, and choose the cheapest candidate that should preserve quality.
    The interface can later be swapped for RouteLLM's trained controller.
    """

    def __init__(self, settings: Settings, candidates: list[CandidateModel] | None = None) -> None:
        self.settings = settings
        self.candidates = candidates or DEFAULT_CANDIDATES

    def route(self, request: ChatCompletionRequest) -> RoutingDecision:
        mode = request.routing_mode or self.settings.routing_mode
        features = extract_prompt_features(request)
        candidates = self._eligible_candidates(request, features)
        if not candidates:
            fallback = self.settings.default_model
            return RoutingDecision(
                selected_model=fallback,
                mode=mode,
                features=features,
                eligible_models=[],
                quality_band=0.0,
                reason="No configured candidate matched context/reasoning constraints; used DEFAULT_MODEL.",
            )

        if mode == RoutingMode.QUALITY:
            selected = max(candidates, key=lambda model: model.quality)
            return self._decision(selected, mode, features, candidates, 0.0, "Selected highest quality eligible model.")

        best_prompt_quality = max(self._prompt_adjusted_quality(model, features) for model in candidates)
        band = 0.06 if mode == RoutingMode.COST else 0.03
        within_band = [
            model
            for model in candidates
            if best_prompt_quality - self._prompt_adjusted_quality(model, features) <= band
        ]
        selected = min(within_band, key=lambda model: (model.blended_cost_per_1m, model.latency_ms))
        return self._decision(
            selected,
            mode,
            features,
            within_band,
            band,
            "Selected cheapest model within the prompt-adjusted quality band.",
        )

    def _eligible_candidates(self, request: ChatCompletionRequest, features: PromptFeatures) -> list[CandidateModel]:
        subset = set(request.model_subset or self.settings.model_subset or [])
        candidates = [model for model in self.candidates if not subset or model.name in subset]
        candidates = [model for model in candidates if model.max_context_tokens >= features.estimated_tokens]
        if features.requires_reasoning:
            reasoning_candidates = [model for model in candidates if model.reasoning]
            if reasoning_candidates:
                return reasoning_candidates
        return candidates

    def _prompt_adjusted_quality(self, model: CandidateModel, features: PromptFeatures) -> float:
        complexity_bonus = features.complexity_score * (0.08 if model.reasoning else 0.03)
        tool_penalty = 0.02 if features.has_tools and not model.reasoning else 0.0
        return min(1.0, model.quality + complexity_bonus - tool_penalty)

    def _decision(
        self,
        selected: CandidateModel,
        mode: RoutingMode,
        features: PromptFeatures,
        eligible: list[CandidateModel],
        quality_band: float,
        reason: str,
    ) -> RoutingDecision:
        return RoutingDecision(
            selected_model=selected.name,
            mode=mode,
            features=features,
            eligible_models=[model.name for model in eligible],
            quality_band=quality_band,
            reason=reason,
        )


def extract_prompt_features(request: ChatCompletionRequest) -> PromptFeatures:
    text_parts: list[str] = []
    for message in request.messages:
        content = message.content
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            text_parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))

    text = "\n".join(text_parts)
    words = text.split()
    estimated_tokens = max(1, int(len(words) / 0.75))
    lower_text = text.lower()

    reasoning_markers = (
        "prove",
        "derive",
        "debug",
        "root cause",
        "step by step",
        "architecture",
        "optimize",
        "tradeoff",
        "multi-step",
        "reason",
        "math",
    )
    marker_hits = sum(1 for marker in reasoning_markers if marker in lower_text)
    length_score = 1 - exp(-estimated_tokens / 1200)
    marker_score = min(1.0, marker_hits / 3)
    complexity_score = min(1.0, (length_score * 0.55) + (marker_score * 0.45))

    return PromptFeatures(
        estimated_tokens=estimated_tokens,
        complexity_score=complexity_score,
        requires_reasoning=complexity_score >= 0.45 or marker_hits >= 2,
        has_tools=bool(request.tools),
    )
