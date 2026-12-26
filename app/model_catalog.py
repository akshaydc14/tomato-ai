import json
from math import ceil
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.config import Settings


class ModelMetadata(BaseModel):
    model_id: str = Field(min_length=1)
    provider: Literal["groq", "gemini"]
    provider_model_id: str | None = None
    input_price_per_million_usd: float = Field(default=0, ge=0)
    output_price_per_million_usd: float = Field(default=0, ge=0)
    initial_latency_ms: float = Field(default=1000, gt=0)
    quality_score: float = Field(default=0.5, ge=0, le=1)
    supports_streaming: bool = True
    supports_tools: bool = True
    supports_multiturn: bool = True
    supports_tool_results: bool = True
    supports_system_messages: bool = True
    supports_vision: bool = False

    @property
    def upstream_model_id(self) -> str:
        return self.provider_model_id or self.model_id

    @property
    def has_pricing(self) -> bool:
        return {
            "input_price_per_million_usd",
            "output_price_per_million_usd",
        }.issubset(self.model_fields_set)


def default_model_metadata() -> list[ModelMetadata]:
    return [
        ModelMetadata(
            model_id="openai/gpt-oss-120b",
            provider="groq",
            input_price_per_million_usd=0.15,
            output_price_per_million_usd=0.60,
            initial_latency_ms=700,
            quality_score=0.85,
        ),
        ModelMetadata(
            model_id="gemini-3.5-flash-lite",
            provider="gemini",
            input_price_per_million_usd=0.10,
            output_price_per_million_usd=0.40,
            initial_latency_ms=900,
            quality_score=0.86,
        ),
    ]


class ModelCatalog:
    def __init__(self, models: list[ModelMetadata], settings: Settings) -> None:
        providers = {"groq", "gemini"}
        model_ids: set[str] = set()
        for model in models:
            if model.provider not in providers:
                raise ValueError(f"Unsupported model provider: {model.provider}")
            if model.model_id in model_ids:
                raise ValueError(f"Duplicate model metadata: {model.model_id}")
            model_ids.add(model.model_id)

        if settings.gateway_default_model not in model_ids:
            models.append(
                ModelMetadata(
                    model_id=settings.gateway_default_model,
                    provider=settings.gateway_provider_name,
                    provider_model_id=settings.gateway_default_model,
                    initial_latency_ms=1000,
                )
            )
        self.models = models
        self.by_model_id = {model.model_id: model for model in models}

    @classmethod
    def from_settings(cls, settings: Settings) -> "ModelCatalog":
        if settings.gateway_model_metadata_json:
            try:
                models = TypeAdapter(list[ModelMetadata]).validate_json(
                    settings.gateway_model_metadata_json
                )
            except ValidationError as exc:
                raise ValueError("GATEWAY_MODEL_METADATA_JSON is invalid") from exc
        else:
            models = default_model_metadata()
        return cls(models, settings)

    def eligible_models(self, payload: dict) -> list[ModelMetadata]:
        messages = payload.get("messages", [])
        has_tools = bool(payload.get("tools") or payload.get("tool_choice"))
        has_tool_results = any(
            isinstance(message, dict)
            and (
                message.get("role") == "tool"
                or bool(message.get("tool_calls"))
                or bool(message.get("function_call"))
            )
            for message in messages
        )
        has_system_messages = any(
            isinstance(message, dict) and message.get("role") == "system"
            for message in messages
        )
        needs_vision = any(_contains_image(message.get("content")) for message in messages if isinstance(message, dict))
        needs_multiturn = len(messages) > 1

        return [
            model
            for model in self.models
            if (not payload.get("stream") or model.supports_streaming)
            and (not has_tools or model.supports_tools)
            and (not needs_multiturn or model.supports_multiturn)
            and (not has_tool_results or model.supports_tool_results)
            and (not has_system_messages or model.supports_system_messages)
            and (not needs_vision or model.supports_vision)
        ]


def _contains_image(content: object) -> bool:
    if isinstance(content, dict):
        if content.get("type") in {"image_url", "input_image"}:
            return True
        return any(_contains_image(value) for value in content.values())
    if isinstance(content, list):
        return any(_contains_image(item) for item in content)
    return False


class LatencyTracker:
    def __init__(self, alpha: float) -> None:
        self._alpha = alpha
        self._ewma_ms: dict[str, float] = {}

    def estimate_ms(self, model: ModelMetadata) -> float:
        return self._ewma_ms.get(model.model_id, model.initial_latency_ms)

    def observe(self, model_id: str, latency_ms: float) -> None:
        previous = self._ewma_ms.get(model_id)
        if previous is None:
            self._ewma_ms[model_id] = latency_ms
        else:
            self._ewma_ms[model_id] = (
                self._alpha * latency_ms + (1 - self._alpha) * previous
            )


def estimated_request_cost(payload: dict, model: ModelMetadata) -> float:
    encoded_messages = json.dumps(payload.get("messages", []), ensure_ascii=False)
    input_tokens = max(1, ceil(len(encoded_messages) / 4))
    output_tokens = max(1, int(payload.get("max_tokens") or 256))
    return (
        input_tokens * model.input_price_per_million_usd
        + output_tokens * model.output_price_per_million_usd
    ) / 1_000_000


def policy_sort_key(
    policy: str,
    model: ModelMetadata,
    payload: dict,
    latency_tracker: LatencyTracker,
    default_model: str,
    default_provider: str,
) -> tuple[float, int, str, str]:
    if policy == "fastest":
        score = latency_tracker.estimate_ms(model)
    elif policy == "best_quality":
        score = -model.quality_score
    else:
        score = estimated_request_cost(payload, model)

    is_default_route = int(
        model.model_id != default_model or model.provider != default_provider
    )
    return score, is_default_route, model.provider, model.model_id
