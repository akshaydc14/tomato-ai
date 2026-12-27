import asyncio
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

from app.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerBackend,
    CircuitPermit,
)
from app.config import Settings
from app.model_catalog import (
    LatencyTracker,
    ModelCatalog,
    ModelMetadata,
    policy_sort_key,
)
from app.providers.base import (
    ProviderAdapter,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)
from app.usage import UsageTotals


@dataclass
class RoutingDiagnostics:
    request_id: str
    team_id: str
    routing_policy: str
    started_at: float = field(default_factory=time.monotonic)
    selected_provider: str | None = None
    attempted_providers: list[str] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    final_attempt_index: int | None = None
    retries: int = 0
    fallback_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0
    circuit_states: dict[str, str] = field(default_factory=dict)

    def attempted(self, provider: str) -> None:
        if provider not in self.attempted_providers:
            self.attempted_providers.append(provider)


@dataclass(frozen=True)
class CompletionRoute:
    provider_name: str
    model: ModelMetadata
    response: dict


@dataclass(frozen=True)
class StreamRoute:
    provider_name: str
    model: ModelMetadata
    iterator: AsyncIterator[str]
    first_chunk: str
    breaker: CircuitBreakerBackend
    permit: CircuitPermit


class NoEligibleModelsError(Exception):
    pass


class AllProvidersFailedError(Exception):
    def __init__(
        self, last_error: ProviderUpstreamError | ProviderTransportError | None
    ) -> None:
        self.last_error = last_error
        super().__init__("All eligible providers failed")


class RoutingService:
    def __init__(
        self,
        settings: Settings,
        providers: Mapping[str, ProviderAdapter],
        catalog: ModelCatalog,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        circuit_factory: Callable[[int, float, int], CircuitBreakerBackend] | None = None,
    ) -> None:
        self._settings = settings
        self._providers = providers
        self._catalog = catalog
        self._sleep = sleep
        self._jitter = jitter
        create_breaker = circuit_factory or CircuitBreaker
        self.latencies = LatencyTracker(settings.gateway_latency_ewma_alpha)
        self.circuits = {
            provider: create_breaker(
                settings.gateway_circuit_failure_threshold,
                settings.gateway_circuit_cooldown_seconds,
                settings.gateway_circuit_half_open_probes,
            )
            for provider in providers
        }

    def candidates(
        self, model_name: str | None, policy: str, payload: dict
    ) -> list[ModelMetadata]:
        eligible = [
            model
            for model in self._catalog.eligible_models(payload)
            if model.provider in self._providers
        ]
        known_model = self._catalog.by_model_id.get((model_name or "").strip())
        preferred = next(
            (model for model in eligible if known_model and model.model_id == known_model.model_id),
            None,
        )
        ordered = sorted(
            eligible,
            key=lambda model: policy_sort_key(
                policy,
                model,
                payload,
                self.latencies,
                self._settings.gateway_default_model,
                self._settings.gateway_provider_name,
            ),
        )
        if preferred is None:
            return ordered
        return [preferred, *(model for model in ordered if model.model_id != preferred.model_id)]

    async def complete(
        self,
        payload: dict,
        policy: str,
        diagnostics: RoutingDiagnostics,
        chaos_provider: str | None = None,
        *,
        allowed_model_ids: set[str] | None = None,
    ) -> CompletionRoute:
        candidates = self.candidates(payload.get("model"), policy, payload)
        if allowed_model_ids is not None:
            candidates = [
                candidate
                for candidate in candidates
                if candidate.model_id in allowed_model_ids
            ]
        if not candidates:
            raise NoEligibleModelsError

        deadline = time.monotonic() + self._settings.gateway_request_deadline_seconds
        last_error: ProviderUpstreamError | ProviderTransportError | None = None
        for model in candidates:
            provider_name = model.provider
            provider = self._providers[provider_name]
            breaker = self.circuits[provider_name]
            diagnostics.attempted(provider_name)
            for retry_index in range(self._settings.gateway_max_retries + 1):
                permit = await breaker.try_acquire()
                await self._capture_circuit_state(diagnostics, provider_name, breaker)
                if permit is None:
                    diagnostics.fallback_reasons.append(f"{provider_name}:circuit_open")
                    break

                diagnostics.attempts.append(
                    {
                        "provider": provider_name,
                        "model": model.model_id,
                        "status": "in_progress",
                    }
                )
                attempt_index = len(diagnostics.attempts) - 1
                chaos_failure = chaos_provider == provider_name
                if chaos_failure:
                    await breaker.abandon(permit)
                    diagnostics.attempts[attempt_index]["status"] = "simulated_failure"
                    error: ProviderUpstreamError | ProviderTransportError = (
                        ProviderTransportError("Chaos failure injected")
                    )
                    diagnostics.fallback_reasons.append(f"{provider_name}:chaos_failure")
                    elapsed = 0.0
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        await breaker.abandon(permit)
                        diagnostics.attempts[attempt_index]["status"] = "not_sent"
                        raise AllProvidersFailedError(last_error)
                    diagnostics.attempts[attempt_index]["dispatched"] = True
                    started = time.monotonic()
                    try:
                        result = await asyncio.wait_for(
                            provider.chat_completion(_provider_payload(payload, model)),
                            timeout=remaining,
                        )
                    except asyncio.CancelledError:
                        await breaker.abandon(permit)
                        raise
                    except asyncio.TimeoutError as exc:
                        error = ProviderTimeoutError("Request deadline exceeded")
                        error.__cause__ = exc
                    except (ProviderUpstreamError, ProviderTransportError) as exc:
                        error = exc
                        if isinstance(exc, ProviderUpstreamError):
                            _capture_attempt_usage(
                                diagnostics.attempts[attempt_index], exc.body
                            )
                    else:
                        _capture_attempt_usage(
                            diagnostics.attempts[attempt_index], result.get("usage")
                        )
                        elapsed = time.monotonic() - started
                        self.latencies.observe(model.model_id, elapsed * 1000)
                        await breaker.record_success(permit)
                        diagnostics.attempts[attempt_index]["status"] = "succeeded"
                        diagnostics.final_attempt_index = attempt_index
                        diagnostics.selected_provider = provider_name
                        diagnostics.latency_ms = elapsed * 1000
                        await self._capture_circuit_state(
                            diagnostics, provider_name, breaker
                        )
                        return CompletionRoute(provider_name, model, result)
                    elapsed = time.monotonic() - started

                self.latencies.observe(model.model_id, elapsed * 1000)
                diagnostics.latency_ms = elapsed * 1000
                last_error = error
                if not chaos_failure:
                    diagnostics.attempts[attempt_index]["status"] = "failed"
                if isinstance(error, ProviderUpstreamError) and not _is_retryable(error):
                    await breaker.record_success(permit)
                    await self._capture_circuit_state(diagnostics, provider_name, breaker)
                    raise error

                if not chaos_failure:
                    await breaker.record_failure(permit)
                await self._capture_circuit_state(diagnostics, provider_name, breaker)
                if retry_index < self._settings.gateway_max_retries:
                    delay = self._retry_delay(error, retry_index, deadline)
                    if delay is not None:
                        diagnostics.retries += 1
                        await self._sleep(delay)
                        continue
                diagnostics.fallback_reasons.append(
                    f"{provider_name}:retry_exhausted"
                )
                break

        raise AllProvidersFailedError(last_error)

    async def stream(
        self,
        payload: dict,
        policy: str,
        diagnostics: RoutingDiagnostics,
        chaos_provider: str | None = None,
    ) -> StreamRoute:
        candidates = self.candidates(payload.get("model"), policy, payload)
        if not candidates:
            raise NoEligibleModelsError

        deadline = time.monotonic() + self._settings.gateway_request_deadline_seconds
        last_error: ProviderUpstreamError | ProviderTransportError | None = None
        for model in candidates:
            provider_name = model.provider
            provider = self._providers[provider_name]
            breaker = self.circuits[provider_name]
            diagnostics.attempted(provider_name)
            for retry_index in range(self._settings.gateway_max_retries + 1):
                permit = await breaker.try_acquire()
                await self._capture_circuit_state(diagnostics, provider_name, breaker)
                if permit is None:
                    diagnostics.fallback_reasons.append(f"{provider_name}:circuit_open")
                    break

                diagnostics.attempts.append(
                    {
                        "provider": provider_name,
                        "model": model.model_id,
                        "status": "in_progress",
                    }
                )
                attempt_index = len(diagnostics.attempts) - 1
                chaos_failure = chaos_provider == provider_name
                iterator: AsyncIterator[str] | None = None
                if chaos_failure:
                    await breaker.abandon(permit)
                    diagnostics.attempts[attempt_index]["status"] = "simulated_failure"
                    error: ProviderUpstreamError | ProviderTransportError = (
                        ProviderTransportError("Chaos failure injected")
                    )
                    diagnostics.fallback_reasons.append(f"{provider_name}:chaos_failure")
                    elapsed = 0.0
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        await breaker.abandon(permit)
                        diagnostics.attempts[attempt_index]["status"] = "not_sent"
                        raise AllProvidersFailedError(last_error)
                    diagnostics.attempts[attempt_index]["dispatched"] = True
                    started = time.monotonic()
                    try:
                        iterator = await asyncio.wait_for(
                            provider.stream_chat_completion(
                                _provider_payload(payload, model)
                            ),
                            timeout=remaining,
                        )
                        first_chunk = await asyncio.wait_for(
                            iterator.__anext__(),
                            timeout=max(0.001, deadline - time.monotonic()),
                        )
                        if not first_chunk:
                            raise ProviderTransportError(
                                "Provider returned an empty stream"
                            )
                    except asyncio.CancelledError:
                        if iterator is not None:
                            await _close_iterator(iterator)
                        await breaker.abandon(permit)
                        raise
                    except StopAsyncIteration:
                        error = ProviderTransportError(
                            "Provider returned an empty stream"
                        )
                    except asyncio.TimeoutError as exc:
                        error = ProviderTimeoutError("Request deadline exceeded")
                        error.__cause__ = exc
                    except (ProviderUpstreamError, ProviderTransportError) as exc:
                        error = exc
                        if isinstance(exc, ProviderUpstreamError):
                            _capture_attempt_usage(
                                diagnostics.attempts[attempt_index], exc.body
                            )
                    else:
                        elapsed = time.monotonic() - started
                        self.latencies.observe(model.model_id, elapsed * 1000)
                        diagnostics.selected_provider = provider_name
                        diagnostics.attempts[attempt_index]["status"] = "streaming"
                        diagnostics.final_attempt_index = attempt_index
                        diagnostics.latency_ms = elapsed * 1000
                        await self._capture_circuit_state(
                            diagnostics, provider_name, breaker
                        )
                        return StreamRoute(
                            provider_name,
                            model,
                            iterator,
                            first_chunk,
                            breaker,
                            permit,
                        )
                    elapsed = time.monotonic() - started
                    if iterator is not None:
                        await _close_iterator(iterator)

                self.latencies.observe(model.model_id, elapsed * 1000)
                diagnostics.latency_ms = elapsed * 1000
                last_error = error
                if not chaos_failure:
                    diagnostics.attempts[attempt_index]["status"] = "failed"
                if isinstance(error, ProviderUpstreamError) and not _is_retryable(error):
                    await breaker.record_success(permit)
                    await self._capture_circuit_state(diagnostics, provider_name, breaker)
                    raise error

                if not chaos_failure:
                    await breaker.record_failure(permit)
                await self._capture_circuit_state(diagnostics, provider_name, breaker)
                if retry_index < self._settings.gateway_max_retries:
                    delay = self._retry_delay(error, retry_index, deadline)
                    if delay is not None:
                        diagnostics.retries += 1
                        await self._sleep(delay)
                        continue
                diagnostics.fallback_reasons.append(
                    f"{provider_name}:retry_exhausted"
                )
                break

        raise AllProvidersFailedError(last_error)

    async def _capture_circuit_state(
        self,
        diagnostics: RoutingDiagnostics,
        provider_name: str,
        breaker: CircuitBreakerBackend,
    ) -> None:
        snapshot = await breaker.snapshot()
        diagnostics.circuit_states[provider_name] = snapshot.state.value

    def _retry_delay(
        self,
        error: ProviderUpstreamError | ProviderTransportError,
        retry_index: int,
        deadline: float,
    ) -> float | None:
        retry_after = (
            _retry_after_seconds(error.headers)
            if isinstance(error, ProviderUpstreamError)
            else None
        )
        if retry_after is None:
            exponential = min(
                self._settings.gateway_retry_max_seconds,
                self._settings.gateway_retry_base_seconds * (2**retry_index),
            )
            delay = min(
                self._settings.gateway_retry_max_seconds,
                self._jitter(exponential * 0.5, exponential * 1.5),
            )
        else:
            delay = retry_after
        if time.monotonic() + delay >= deadline:
            return None
        return delay


def _provider_payload(payload: dict, model: ModelMetadata) -> dict:
    return {**payload, "model": model.upstream_model_id}


def _capture_attempt_usage(attempt: dict[str, Any], response_usage: Any) -> None:
    usage = response_usage
    if isinstance(response_usage, dict):
        nested_usage = response_usage.get("usage")
        error = response_usage.get("error")
        error_usage = error.get("usage") if isinstance(error, dict) else None
        if isinstance(nested_usage, dict):
            usage = nested_usage
        elif isinstance(error_usage, dict):
            usage = error_usage
    attempt.update(UsageTotals.from_provider_usage(usage).as_attempt_metadata())


def _is_retryable(error: ProviderUpstreamError) -> bool:
    return error.status_code == 429 or 500 <= error.status_code <= 599


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    value = next(
        (value for name, value in headers.items() if name.lower() == "retry-after"),
        None,
    )
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


async def _close_iterator(iterator: AsyncIterator[str]) -> None:
    close = getattr(iterator, "aclose", None)
    if close is not None:
        await close()
