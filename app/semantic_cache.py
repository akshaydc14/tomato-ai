import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Protocol
from urllib.parse import quote
from uuid import UUID

import httpx
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.guardrails import CACHE_GUARDRAIL_VERSION
from app.models import SemanticCacheEntry

logger = logging.getLogger(__name__)
_SSE_SEPARATOR = re.compile(r"\r\n\r\n|\n\n|\r\r")
_GENERATION_PARAMETERS = {
    "temperature",
    "top_p",
    "n",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "seed",
    "response_format",
    "user",
}
_ALLOWED_FIELDS = _GENERATION_PARAMETERS | {
    "model",
    "messages",
    "stream",
    "stream_options",
}


class EmbeddingServiceError(RuntimeError):
    def __init__(self, message: str, *, request_attempted: bool = False) -> None:
        self.request_attempted = request_attempted
        super().__init__(message)


class CacheUnavailable(RuntimeError):
    pass


def cache_error_log_context(error: BaseException) -> dict[str, str | None]:
    original = error.__cause__ or error
    while (wrapped := getattr(original, "orig", None)) is not None:
        original = wrapped

    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if not isinstance(sqlstate, str) or not re.fullmatch(r"[0-9A-Z]{5}", sqlstate):
        sqlstate = None

    message = str(original).lower()
    if "expected list or ndarray" in message and "query argument" in message:
        reason = "asyncpg_vector_codec_rejected_sqlalchemy_text_binding"
    elif "dimension" in message and "vector" in message:
        reason = "vector_dimension_mismatch"
    elif "operator does not exist" in message and "vector" in message:
        reason = "vector_operator_type_mismatch"
    elif "type" in message and "vector" in message and "does not exist" in message:
        reason = "vector_type_unavailable"
    else:
        reason = "database_driver_error"

    return {
        "cache_database_error_type": type(original).__name__,
        "cache_database_sqlstate": sqlstate,
        "cache_database_error_reason": reason,
    }


class CacheHooks(Protocol):
    async def before_embedding(self, request: "CacheableRequest") -> bool: ...

    async def before_lookup(self, request: "CacheableRequest") -> bool: ...

    async def before_store(
        self, request: "CacheableRequest", response: dict[str, Any]
    ) -> bool: ...


class AllowCacheHooks:
    async def before_embedding(self, request: "CacheableRequest") -> bool:
        return True

    async def before_lookup(self, request: "CacheableRequest") -> bool:
        return True

    async def before_store(
        self, request: "CacheableRequest", response: dict[str, Any]
    ) -> bool:
        return True


@dataclass(frozen=True)
class CacheableRequest:
    team_id: UUID
    model: str
    routing_policy: str
    system_instruction: str | None
    user_text: str
    generation_params: dict[str, Any]


@dataclass(frozen=True)
class EmbeddingResult:
    values: list[float]
    input_tokens: int | None


@dataclass(frozen=True)
class CacheLookup:
    response: dict[str, Any] | None
    similarity: float | None


class CacheEligibility:
    def __init__(self, default_model: str) -> None:
        self._default_model = default_model

    def evaluate(self, team_id: UUID, policy: str, payload: dict) -> CacheableRequest | None:
        if set(payload) - _ALLOWED_FIELDS:
            return None
        if payload.get("n", 1) != 1:
            return None
        if payload.get("tools") or payload.get("tool_choice"):
            return None
        stream_options = payload.get("stream_options")
        if stream_options and not (
            isinstance(stream_options, dict)
            and set(stream_options) <= {"include_usage"}
        ):
            return None

        messages = payload.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 2:
            return None
        system_instruction: str | None = None
        user_text: str | None = None
        for index, message in enumerate(messages):
            if (
                not isinstance(message, dict)
                or set(message) - {"role", "content"}
                or not isinstance(message.get("content"), str)
            ):
                return None
            if message.get("role") == "system" and index == 0 and system_instruction is None:
                system_instruction = message["content"]
            elif message.get("role") == "user" and user_text is None:
                user_text = message["content"]
            else:
                return None
        if user_text is None or not user_text.strip():
            return None

        parameters = {
            key: payload[key]
            for key in sorted(_GENERATION_PARAMETERS)
            if key in payload
        }
        parameters["_guardrail_version"] = CACHE_GUARDRAIL_VERSION
        try:
            json.dumps(parameters, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return None
        return CacheableRequest(
            team_id=team_id,
            model=str(payload.get("model") or self._default_model),
            routing_policy=policy,
            system_instruction=system_instruction,
            user_text=user_text,
            generation_params=parameters,
        )


class GeminiEmbeddingService:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def embed(self, text: str) -> EmbeddingResult:
        if not self._settings.gemini_api_key:
            raise EmbeddingServiceError("Gemini embedding credentials are unavailable")
        model = quote(self._settings.gemini_embedding_model, safe="-_.")
        url = (
            f"{self._settings.gemini_embedding_base_url.rstrip('/')}"
            f"/models/{model}:embedContent"
        )
        request_body = {
            "model": f"models/{self._settings.gemini_embedding_model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self._settings.gemini_embedding_dimensions,
        }
        try:
            response = await self._client.post(
                url,
                headers={"x-goog-api-key": self._settings.gemini_api_key},
                json=request_body,
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingServiceError(
                "Gemini embedding request failed", request_attempted=True
            ) from exc

        embedding = body.get("embedding") if isinstance(body, dict) else None
        values = embedding.get("values") if isinstance(embedding, dict) else None
        if not isinstance(values, list) or len(values) != self._settings.gemini_embedding_dimensions:
            raise EmbeddingServiceError(
                "Gemini returned an incompatible embedding", request_attempted=True
            )
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in values
        ):
            raise EmbeddingServiceError(
                "Gemini returned invalid embedding values", request_attempted=True
            )
        if not any(values):
            raise EmbeddingServiceError(
                "Gemini returned a zero-magnitude embedding", request_attempted=True
            )
        usage = body.get("usageMetadata", {})
        prompt_tokens = usage.get("promptTokenCount") if isinstance(usage, dict) else None
        if (
            not isinstance(prompt_tokens, int)
            or isinstance(prompt_tokens, bool)
            or prompt_tokens < 0
        ):
            prompt_tokens = None
        return EmbeddingResult([float(value) for value in values], prompt_tokens)


class SemanticCacheRepository:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    async def lookup(
        self, request: CacheableRequest, embedding: list[float]
    ) -> CacheLookup:
        try:
            async with self._session_factory() as session:
                now = datetime.now(timezone.utc)
                await session.execute(
                    delete(SemanticCacheEntry).where(
                        SemanticCacheEntry.team_id == request.team_id,
                        SemanticCacheEntry.expires_at <= now,
                    )
                )
                filters = self._filters(request, now)
                if session.bind.dialect.name == "postgresql":
                    distance = SemanticCacheEntry.embedding.cosine_distance(embedding)
                    result = await session.execute(
                        select(SemanticCacheEntry.cached_response, distance.label("distance"))
                        .where(*filters)
                        .order_by(distance)
                        .limit(1)
                    )
                    row = result.one_or_none()
                    if row is None:
                        await session.commit()
                        return CacheLookup(None, None)
                    similarity = 1.0 - float(row.distance)
                    await session.commit()
                    if not math.isfinite(similarity):
                        return CacheLookup(None, None)
                    similarity = min(1.0, max(-1.0, similarity))
                    if similarity < self._settings.gateway_semantic_cache_threshold:
                        return CacheLookup(None, similarity)
                    return CacheLookup(dict(row.cached_response), similarity)

                result = await session.scalars(
                    select(SemanticCacheEntry).where(*filters)
                )
                best: SemanticCacheEntry | None = None
                best_similarity: float | None = None
                for entry in result:
                    similarity = cosine_similarity(embedding, entry.embedding)
                    if best_similarity is None or similarity > best_similarity:
                        best = entry
                        best_similarity = similarity
                await session.commit()
                if (
                    best is None
                    or best_similarity is None
                    or best_similarity < self._settings.gateway_semantic_cache_threshold
                ):
                    return CacheLookup(None, best_similarity)
                return CacheLookup(dict(best.cached_response), best_similarity)
        except SQLAlchemyError as exc:
            raise CacheUnavailable("Semantic cache lookup failed") from exc

    async def store(
        self,
        request: CacheableRequest,
        embedding: list[float],
        response: dict[str, Any],
    ) -> None:
        try:
            async with self._session_factory() as session:
                now = datetime.now(timezone.utc)
                session.add(
                    SemanticCacheEntry(
                        team_id=request.team_id,
                        embedding=embedding,
                        embedding_model=self._settings.gemini_embedding_model,
                        embedding_dimensions=self._settings.gemini_embedding_dimensions,
                        model=request.model,
                        routing_policy=request.routing_policy,
                        system_instruction=request.system_instruction,
                        generation_params=request.generation_params,
                        cached_response=response,
                        created_at=now,
                        expires_at=now
                        + timedelta(
                            seconds=self._settings.gateway_semantic_cache_ttl_seconds
                        ),
                    )
                )
                await session.commit()
        except SQLAlchemyError as exc:
            raise CacheUnavailable("Semantic cache storage failed") from exc

    def _filters(
        self, request: CacheableRequest, now: datetime
    ) -> tuple[Any, ...]:
        return (
            SemanticCacheEntry.team_id == request.team_id,
            SemanticCacheEntry.model == request.model,
            SemanticCacheEntry.routing_policy == request.routing_policy,
            SemanticCacheEntry.system_instruction == request.system_instruction,
            SemanticCacheEntry.generation_params == request.generation_params,
            SemanticCacheEntry.embedding_model == self._settings.gemini_embedding_model,
            SemanticCacheEntry.embedding_dimensions
            == self._settings.gemini_embedding_dimensions,
            SemanticCacheEntry.expires_at > now,
        )


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    bypasses: int = 0
    total_similarity: float = 0.0
    similarity_samples: int = 0
    total_lookup_ms: float = 0.0
    lookups: int = 0

    def record_lookup(
        self, hit: bool, similarity: float | None, latency_ms: float
    ) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        if similarity is not None:
            self.total_similarity += similarity
            self.similarity_samples += 1
        self.total_lookup_ms += latency_ms
        self.lookups += 1

    def record_bypass(self) -> None:
        self.bypasses += 1

    def snapshot(self) -> dict[str, float | int]:
        lookups = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "hit_rate": self.hits / lookups if lookups else 0.0,
            "average_similarity": (
                self.total_similarity / self.similarity_samples
                if self.similarity_samples
                else 0.0
            ),
            "average_lookup_ms": (
                self.total_lookup_ms / self.lookups if self.lookups else 0.0
            ),
        }


class CacheHookRunner:
    def __init__(self, hooks: CacheHooks | None = None) -> None:
        self.hooks = hooks or AllowCacheHooks()

    async def before_embedding(self, request: CacheableRequest) -> bool:
        return await self.hooks.before_embedding(request)

    async def before_lookup(self, request: CacheableRequest) -> bool:
        return await self.hooks.before_lookup(request)

    async def before_store(
        self, request: CacheableRequest, response: dict[str, Any]
    ) -> bool:
        return await self.hooks.before_store(request, response)


class StreamCacheAccumulator:
    def __init__(self) -> None:
        self._buffer = ""
        self._id: str | None = None
        self._created: int | None = None
        self._model: str | None = None
        self._content: list[str] = []
        self._finish_reason: str | None = None
        self._usage: dict[str, Any] | None = None

    def feed(self, text: str) -> None:
        self._buffer += text
        while separator := _SSE_SEPARATOR.search(self._buffer):
            event = self._buffer[: separator.start()]
            self._buffer = self._buffer[separator.end() :]
            self._read_event(event)

    def response(self) -> dict[str, Any] | None:
        if self._buffer:
            self._read_event(self._buffer)
            self._buffer = ""
        if self._id is None or self._created is None or self._model is None:
            return None
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self._content)}
        response: dict[str, Any] = {
            "id": self._id,
            "object": "chat.completion",
            "created": self._created,
            "model": self._model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": self._finish_reason,
                }
            ],
        }
        if self._usage is not None:
            response["usage"] = self._usage
        return response

    def _read_event(self, event: str) -> None:
        data = "\n".join(
            line[5:].lstrip(" ")
            for line in event.splitlines()
            if line.startswith("data:")
        )
        if not data or data.strip() == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            return
        if not isinstance(chunk, dict):
            return
        self._id = chunk.get("id", self._id)
        self._created = chunk.get("created", self._created)
        self._model = chunk.get("model", self._model)
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self._usage = usage
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str):
                    self._content.append(content)
            if choice.get("finish_reason") is not None:
                self._finish_reason = choice["finish_reason"]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return -1.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return dot / (left_norm * right_norm)


def cached_stream(
    response: dict[str, Any], *, include_usage: bool = False
) -> list[str]:
    choice = response["choices"][0]
    message = choice["message"]
    common = {
        "id": response["id"],
        "object": "chat.completion.chunk",
        "created": response["created"],
        "model": response["model"],
    }
    chunks = [
        {
            **common,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
    ]
    content = message.get("content")
    if isinstance(content, str) and content:
        chunks.append(
            {
                **common,
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
        )
    chunks.append(
        {
            **common,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": choice.get("finish_reason") or "stop",
                }
            ],
        }
    )
    if include_usage and isinstance(response.get("usage"), dict):
        chunks.append(
            {
                **common,
                "choices": [],
                "usage": response["usage"],
            }
        )
    return [
        *(f"data: {json.dumps(chunk, separators=(',', ':'), ensure_ascii=False)}\n\n" for chunk in chunks),
        "data: [DONE]\n\n",
    ]
