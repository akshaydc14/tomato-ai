import asyncio
import hashlib
import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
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
    verification_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SemanticMatchResult:
    accepted: bool
    reason: str
    exact_match: bool = False


_WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)?")
_NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w])")
_DATE_RE = re.compile(r"(?<!\d)\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?!\d)")
_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:['’-][A-Za-z]+)?)\b")
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}
_UNIT_ALIASES = {
    "kilometer": "length_km", "kilometers": "length_km",
    "kilometre": "length_km", "kilometres": "length_km", "km": "length_km",
    "mile": "length_mi", "miles": "length_mi", "mi": "length_mi",
    "meter": "length_m", "meters": "length_m", "metre": "length_m",
    "metres": "length_m", "m": "length_m",
    "centimeter": "length_cm", "centimeters": "length_cm",
    "centimetre": "length_cm", "centimetres": "length_cm", "cm": "length_cm",
    "millimeter": "length_mm", "millimeters": "length_mm",
    "millimetre": "length_mm", "millimetres": "length_mm", "mm": "length_mm",
    "kilogram": "mass_kg", "kilograms": "mass_kg", "kg": "mass_kg",
    "gram": "mass_g", "grams": "mass_g", "g": "mass_g",
    "milligram": "mass_mg", "milligrams": "mass_mg", "mg": "mass_mg",
    "pound": "mass_lb", "pounds": "mass_lb", "lb": "mass_lb", "lbs": "mass_lb",
    "ounce": "mass_oz", "ounces": "mass_oz", "oz": "mass_oz",
    "liter": "volume_l", "liters": "volume_l", "litre": "volume_l",
    "litres": "volume_l", "l": "volume_l", "milliliter": "volume_ml",
    "milliliters": "volume_ml", "millilitre": "volume_ml",
    "millilitres": "volume_ml", "ml": "volume_ml",
    "celsius": "temperature_c", "°c": "temperature_c",
    "fahrenheit": "temperature_f", "°f": "temperature_f",
    "percent": "ratio_percent", "%": "ratio_percent",
    "second": "time_s", "seconds": "time_s", "sec": "time_s", "secs": "time_s",
    "minute": "time_min", "minutes": "time_min", "min": "time_min",
    "mins": "time_min", "hour": "time_h", "hours": "time_h", "hr": "time_h",
    "hrs": "time_h", "day": "time_day", "days": "time_day",
    "week": "time_week", "weeks": "time_week", "year": "time_year",
    "years": "time_year", "usd": "currency_usd", "dollar": "currency_usd",
    "dollars": "currency_usd", "inr": "currency_inr", "rupee": "currency_inr",
    "rupees": "currency_inr", "eur": "currency_eur", "euro": "currency_eur",
    "euros": "currency_eur",
}
_UNIT_RE = re.compile(
    r"(?<![a-z])(?:kilometers?|kilometres?|km|miles?|mi|meters?|metres?|"
    r"centimeters?|centimetres?|cm|millimeters?|millimetres?|mm|"
    r"kilograms?|kg|milligrams?|mg|grams?|g|pounds?|lbs?|ounces?|oz|"
    r"liters?|litres?|ml|celsius|fahrenheit|°c|°f|percent|%|"
    r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|years?|"
    r"usd|dollars?|inr|rupees?|eur|euros?)(?![a-z])",
    re.IGNORECASE,
)
_AMBIGUOUS_UNIT_RE = re.compile(r"\d\s*(m|s|in|l)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can't|cant|"
    r"don't|dont|doesn't|doesnt|didn't|didnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|"
    r"weren't|werent|won't|wont|wouldn't|wouldnt|"
    r"shouldn't|shouldnt|couldn't|couldnt|"
    r"neither|nor|exclude|excluding|avoid|except)\b",
    re.IGNORECASE,
)
_ENTITY_STOPWORDS = {
    "a", "an", "and", "are", "at", "can", "calculate", "could", "define",
    "describe", "do", "does", "explain", "find", "for", "give", "help",
    "how", "i", "is", "it", "let", "list", "me", "my", "name", "on",
    "please", "provide", "return", "show", "should", "summarize", "tell",
    "the", "translate", "what", "when", "where", "which", "who", "why",
    "would", "write",
}
_CONTENT_STOPWORDS = _ENTITY_STOPWORDS | {
    "about", "after", "also", "as", "before", "by", "from", "into", "of",
    "or", "than", "that", "these", "this", "those", "to", "use", "using",
    "with", "without",
}


class SemanticMatchVerifier:
    VERSION = "m6-v1"
    MIN_ANCHOR_OVERLAP = 0.80

    @classmethod
    def metadata_for(cls, text: str) -> dict[str, Any]:
        features = _semantic_features(text)
        return {
            "version": cls.VERSION,
            "normalized_hash": _feature_hash("prompt", features["normalized"]),
            **{
                name: sorted(_feature_hash(name, item) for item in values)
                for name, values in features.items()
                if name != "normalized"
            },
        }

    @classmethod
    def verify(
        cls, incoming_text: str, stored_metadata: dict[str, Any] | None
    ) -> SemanticMatchResult:
        if not isinstance(stored_metadata, dict) or stored_metadata.get("version") != cls.VERSION:
            return SemanticMatchResult(False, "verification_metadata_unavailable")

        incoming = cls.metadata_for(incoming_text)
        if incoming["normalized_hash"] == stored_metadata.get("normalized_hash"):
            return SemanticMatchResult(True, "exact_match", exact_match=True)

        for feature, reason in (
            ("entities", "entity_conflict"),
            ("dates", "date_conflict"),
            ("numbers", "number_conflict"),
            ("units", "unit_conflict"),
            ("negations", "negation_conflict"),
        ):
            if feature == "numbers":
                current = sorted(incoming.get(feature, ()))
                stored = sorted(stored_metadata.get(feature, ()))
            else:
                current = set(incoming.get(feature, ()))
                stored = set(stored_metadata.get(feature, ()))
            if current != stored and (current or stored):
                return SemanticMatchResult(False, reason)

        current_anchors = set(incoming.get("anchors", ()))
        stored_anchors = set(stored_metadata.get("anchors", ()))
        overlap = len(current_anchors & stored_anchors) / max(
            1, min(len(current_anchors), len(stored_anchors))
        )
        if not current_anchors or not stored_anchors or overlap < cls.MIN_ANCHOR_OVERLAP:
            return SemanticMatchResult(False, "insufficient_shared_context")
        return SemanticMatchResult(True, "compatible_paraphrase")


def _feature_hash(feature: str, value: str) -> str:
    return hashlib.sha256(f"{feature}:{value}".encode("utf-8")).hexdigest()


def _normalize_prompt(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[\w]+", normalized, flags=re.UNICODE))


def _normalize_numeric(value: str) -> str:
    is_percent = value.endswith("%")
    numeric = value[:-1] if is_percent else value
    normalized = format(Decimal(numeric.replace(",", "")).normalize(), "f")
    return f"{normalized}%" if is_percent else normalized


def _extract_numbers(text: str) -> list[str]:
    values = [_normalize_numeric(match.group()) for match in _NUMBER_RE.finditer(text)]
    tokens = [match.group().casefold() for match in _WORD_RE.finditer(text)]
    index = 0
    while index < len(tokens):
        if tokens[index] not in _NUMBER_WORDS:
            index += 1
            continue
        total = 0
        current = 0
        consumed = False
        while index < len(tokens):
            word = tokens[index]
            if word == "and" and consumed and index + 1 < len(tokens) and tokens[index + 1] in _NUMBER_WORDS:
                index += 1
                continue
            value = _NUMBER_WORDS.get(word)
            if value is None:
                break
            consumed = True
            index += 1
            if value == 100:
                current = max(current, 1) * value
            elif value >= 1_000:
                total += max(current, 1) * value
                current = 0
            else:
                current += value
        if consumed:
            values.append(str(total + current))
    return values


def _extract_dates(text: str) -> set[str]:
    dates = {
        re.sub(r"\s+", "", match.group().casefold())
        for match in _DATE_RE.finditer(text)
    }
    words = [match.group().casefold() for match in _WORD_RE.finditer(text)]
    dates.update(f"month:{_MONTHS[word]}" for word in words if word in _MONTHS)
    return dates


def _extract_entities(text: str) -> set[str]:
    entities = {
        _canonical_entity(match.group())
        for match in _ENTITY_RE.finditer(text)
        if match.group().casefold() not in _ENTITY_STOPWORDS
        and match.group().casefold() not in _MONTHS
    }
    entities.update(
        _canonical_entity(match.group(1))
        for match in re.finditer(r"\b([a-z][a-z'-]+)['’]s\b", text, re.IGNORECASE)
        if match.group(1).casefold() not in _ENTITY_STOPWORDS
    )
    entities.update(
        match.group(1).casefold()
        for match in re.finditer(
            r"\b(?:of|in|from|near|about|around|within|outside)\s+"
            r"(?:the\s+|a\s+|an\s+)?([a-z][a-z'-]+)\b",
            text,
            re.IGNORECASE,
        )
        if match.group(1).casefold() not in _ENTITY_STOPWORDS
        and match.group(1).casefold() not in _MONTHS
        and not match.group(1).isdigit()
    )
    return entities


def _canonical_entity(value: str) -> str:
    normalized = value.casefold().replace("’", "'")
    return normalized[:-2] if normalized.endswith("'s") else normalized


def _extract_units(text: str) -> set[str]:
    units = {
        _UNIT_ALIASES[match.group().casefold()]
        for match in _UNIT_RE.finditer(text)
        if match.group().casefold() in _UNIT_ALIASES
    }
    units.update(
        _UNIT_ALIASES[match.group(1).casefold()]
        for match in _AMBIGUOUS_UNIT_RE.finditer(text)
        if match.group(1).casefold() in _UNIT_ALIASES
    )
    return units


def _semantic_features(text: str) -> dict[str, Any]:
    normalized = _normalize_prompt(text)
    entities = _extract_entities(text)
    numbers = _extract_numbers(text)
    dates = _extract_dates(text)
    units = _extract_units(text)
    negations = {str(len(_NEGATION_RE.findall(re.sub(r"\bnot only\b", "", text, flags=re.I))))}
    excluded = (
        _CONTENT_STOPWORDS
        | entities
        | set(numbers)
        | dates
        | units
        | set(_NUMBER_WORDS)
        | set(_MONTHS)
        | set(_UNIT_ALIASES)
    )
    anchors = {
        token.casefold()
        for token in _WORD_RE.findall(text)
        if token.casefold() not in excluded
    }
    return {
        "normalized": normalized,
        "entities": entities,
        "numbers": numbers,
        "dates": dates,
        "units": units,
        "negations": negations,
        "anchors": anchors,
    }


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
                        select(
                            SemanticCacheEntry.cached_response,
                            SemanticCacheEntry.verification_metadata,
                            distance.label("distance"),
                        )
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
                    return CacheLookup(
                        dict(row.cached_response),
                        similarity,
                        (
                            dict(row.verification_metadata)
                            if isinstance(row.verification_metadata, dict)
                            else None
                        ),
                    )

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
                return CacheLookup(
                    dict(best.cached_response),
                    best_similarity,
                    (
                        dict(best.verification_metadata)
                        if isinstance(best.verification_metadata, dict)
                        else None
                    ),
                )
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
                        verification_metadata=SemanticMatchVerifier.metadata_for(
                            request.user_text
                        ),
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
            SemanticCacheEntry.verification_metadata.is_not(None),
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
    rejected_semantic_matches: int = 0
    semantic_match_rejection_reasons: dict[str, int] = field(default_factory=dict)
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

    def record_rejected_semantic_match(self, reason: str) -> None:
        self.rejected_semantic_matches += 1
        self.semantic_match_rejection_reasons[reason] = (
            self.semantic_match_rejection_reasons.get(reason, 0) + 1
        )

    def snapshot(self) -> dict[str, Any]:
        lookups = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "rejected_semantic_matches": self.rejected_semantic_matches,
            "semantic_match_rejection_reasons": dict(
                self.semantic_match_rejection_reasons
            ),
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
