import asyncio
import json
import logging
import re
import time
from typing import Any, Protocol
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.model_catalog import ModelMetadata
from app.routing import RoutingDiagnostics
from app.usage import UsageTotals, calculate_cost_inr

logger = logging.getLogger(__name__)

_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_SAFE_MODEL = re.compile(r"^[A-Za-z0-9._:/-]{1,200}$")
_SAFE_POLICIES = {"cheapest", "fastest", "best_quality"}
_SAFE_CIRCUIT_STATES = {"closed", "open", "half_open"}
_ERROR_EVENT_DELIMITERS = (b"\r\n\r\n", b"\n\n", b"\r\r")


class TraceQueueError(RuntimeError):
    pass


class TraceQueue(Protocol):
    async def publish_batch(self, records: list[dict[str, Any]]) -> None: ...

    async def claim_one(self) -> str | None: ...

    async def acknowledge(self, message: str) -> None: ...

    async def recover_processing(self) -> int: ...

    async def dead_letter(self, message: str) -> None: ...


class TracePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    team_id: UUID
    created_at: datetime
    requested_model: str | None = Field(default=None, max_length=200)
    routing_policy: str | None = Field(default=None, max_length=32)
    selected_provider: str | None = Field(default=None, max_length=32)
    selected_model: str | None = Field(default=None, max_length=200)
    provider_attempts: list[dict[str, str]] = Field(max_length=100)
    retries: int = Field(ge=0)
    fallback: bool
    fallback_reasons: list[str] = Field(max_length=100)
    circuit_status: dict[str, str] = Field(max_length=10)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    embedding_input_tokens: int | None = Field(default=None, ge=0)
    cost_inr: Decimal | None = Field(default=None, ge=0)
    latency_ms: Decimal = Field(ge=0)
    cache_status: str
    guardrail_outcome: str = Field(max_length=32)
    http_status: int | None = Field(default=None, ge=100, le=599)
    outcome: str
    error_code: str | None = Field(default=None, max_length=64)


class UpstashTraceQueue:
    _DEAD_LETTER_SCRIPT = (
        "local removed = redis.call('LREM', KEYS[1], 1, ARGV[1]); "
        "if removed > 0 then return redis.call('LPUSH', KEYS[2], ARGV[1]); end; "
        "return 0;"
    )

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str,
        token: str,
        queue_name: str,
    ) -> None:
        self._client = client
        self._url = url.rstrip("/")
        self._token = token
        self._pending = queue_name
        self._processing = f"{queue_name}:processing"
        self._dead = f"{queue_name}:dead"

    async def publish_batch(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        messages = [
            json.dumps(record, separators=(",", ":"), ensure_ascii=True)
            for record in records
        ]
        await self._command("LPUSH", self._pending, *messages)

    async def claim_one(self) -> str | None:
        result = await self._command(
            "RPOPLPUSH", self._pending, self._processing
        )
        if result is None:
            return None
        if not isinstance(result, str):
            raise TraceQueueError("Upstash returned an invalid trace message")
        return result

    async def acknowledge(self, message: str) -> None:
        await self._command("LREM", self._processing, "1", message)

    async def recover_processing(self) -> int:
        recovered = 0
        while True:
            result = await self._command(
                "RPOPLPUSH", self._processing, self._pending
            )
            if result is None:
                return recovered
            recovered += 1

    async def dead_letter(self, message: str) -> None:
        await self._command(
            "EVAL",
            self._DEAD_LETTER_SCRIPT,
            "2",
            self._processing,
            self._dead,
            message,
        )

    async def _command(self, *command: str) -> Any:
        if not self._url or not self._token:
            raise TraceQueueError("Upstash trace queue is not configured")
        try:
            response = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._token}"},
                json=list(command),
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TraceQueueError("Upstash trace queue request failed") from exc
        if not isinstance(body, dict) or body.get("error") is not None:
            raise TraceQueueError("Upstash returned an invalid trace queue response")
        return body.get("result")


class TracePublisher:
    def __init__(self, queue: TraceQueue, settings: Settings) -> None:
        self._queue_client = queue
        self._settings = settings
        self._buffer: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=settings.gateway_trace_buffer_size
        )
        self._task: asyncio.Task[None] | None = None
        self.dropped_count = 0

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(
                self._run(), name="tomato-trace-publisher"
            )

    def submit(self, record: dict[str, Any]) -> bool:
        if self._task is None:
            self.dropped_count += 1
            return False
        try:
            self._buffer.put_nowait(record)
        except asyncio.QueueFull:
            self.dropped_count += 1
            logger.warning(
                "Trace buffer is full; dropping telemetry record",
                extra={"request_id": record.get("request_id")},
            )
            return False
        return True

    async def flush(self) -> None:
        await self._buffer.join()

    async def stop(self) -> None:
        if self._task is None:
            return
        await self.flush()
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    async def _run(self) -> None:
        while True:
            first = await self._buffer.get()
            batch = [first]
            while len(batch) < self._settings.gateway_trace_batch_size:
                try:
                    batch.append(self._buffer.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                await self._publish_with_retry(batch)
            finally:
                for _ in batch:
                    self._buffer.task_done()

    async def _publish_with_retry(
        self, batch: list[dict[str, Any]]
    ) -> None:
        attempts = self._settings.gateway_trace_publish_retries + 1
        for attempt in range(attempts):
            try:
                await self._queue_client.publish_batch(batch)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt + 1 == attempts:
                    self.dropped_count += len(batch)
                    logger.error(
                        "Trace publishing exhausted retries",
                        extra={
                            "request_ids": [
                                record.get("request_id") for record in batch
                            ],
                            "error_type": type(exc).__name__,
                        },
                    )
                    return
                await asyncio.sleep(
                    self._settings.gateway_trace_retry_base_seconds
                    * (2**attempt)
                )


class RequestTraceContext:
    def __init__(self, request_id: UUID) -> None:
        self.request_id = request_id
        self.created_at = datetime.now(timezone.utc)
        self.started_at = time.monotonic()
        self.team_id: UUID | None = None
        self.requested_model: str | None = None
        self.routing_policy: str | None = None
        self.diagnostics: RoutingDiagnostics | None = None
        self.selected_provider: str | None = None
        self.cache_status = "BYPASS"
        self.guardrail_outcome = "not_evaluated"
        self.http_status: int | None = None
        self.outcome = "failed"
        self.error_code: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.total_tokens: int | None = None
        self.embedding_input_tokens: int | None = None
        self.cost_inr: Decimal | None = None
        self.latency_ms = Decimal("0")
        self._content_type = ""
        self._response_error_body = bytearray()
        self._sse_buffer = bytearray()
        self._finished = False
        self._usd_to_inr = Decimal("1")

    def bind(self, team_id: UUID, requested_model: Any) -> None:
        self.team_id = team_id
        self.requested_model = _safe_model(requested_model)

    def set_routing_policy(self, policy: str) -> None:
        self.routing_policy = policy if policy in _SAFE_POLICIES else None

    def set_diagnostics(self, diagnostics: RoutingDiagnostics) -> None:
        self.diagnostics = diagnostics

    def add_generation_usage(
        self, totals: UsageTotals | None, model: ModelMetadata
    ) -> None:
        if totals is None:
            return
        self.input_tokens = _sum_known(self.input_tokens, totals.input_tokens)
        self.output_tokens = _sum_known(self.output_tokens, totals.output_tokens)
        self.total_tokens = _sum_known(self.total_tokens, totals.total_tokens)
        cost = calculate_cost_inr(totals, model, self._usd_to_inr)
        self._add_cost(cost)

    def configure_currency(self, usd_to_inr: Decimal) -> None:
        self._usd_to_inr = usd_to_inr

    def add_embedding_usage(
        self, input_tokens: int | None, cost_inr: Decimal | None
    ) -> None:
        self.embedding_input_tokens = _sum_known(
            self.embedding_input_tokens, input_tokens
        )
        self._add_cost(cost_inr)

    def response_started(self, status: int, headers: list[tuple[bytes, bytes]]) -> None:
        self.http_status = status
        decoded = {
            name.decode("latin1").lower(): value.decode("latin1")
            for name, value in headers
        }
        self._content_type = decoded.get("content-type", "").lower()
        self.cache_status = _safe_cache_status(
            decoded.get("x-tomato-cache", self.cache_status)
        )
        self.selected_provider = _safe_provider(
            decoded.get("x-tomato-provider", self.selected_provider)
        )

    def inspect_body(self, chunk: bytes) -> None:
        if self.http_status is not None and self.http_status >= 400:
            if len(self._response_error_body) < 4096:
                self._response_error_body.extend(chunk[: 4096 - len(self._response_error_body)])
            return
        if "text/event-stream" not in self._content_type:
            return
        self._sse_buffer.extend(chunk)
        if len(self._sse_buffer) > 8192:
            self._sse_buffer.clear()
            return
        while True:
            found = _find_delimiter(self._sse_buffer)
            if found is None:
                return
            position, delimiter_length = found
            event = bytes(self._sse_buffer[:position])
            del self._sse_buffer[: position + delimiter_length]
            self._read_sse_error(event)

    def finish(self, publisher: TracePublisher | None) -> None:
        if self._finished:
            return
        self._finished = True
        self.latency_ms = Decimal(
            str(max(0.0, (time.monotonic() - self.started_at) * 1000))
        )
        self._read_json_error(bytes(self._response_error_body))
        if self._sse_buffer:
            self._read_sse_error(bytes(self._sse_buffer))
        if self.http_status is None:
            self.http_status = 500
        if self.outcome != "cancelled":
            if self.http_status >= 400 or self.error_code is not None:
                self.outcome = "failed"
            else:
                self.outcome = "succeeded"
        if self.team_id is not None and publisher is not None:
            publisher.submit(self.to_payload())

    def cancel(self, publisher: TracePublisher | None) -> None:
        if self._finished:
            return
        self.http_status = 499
        self.error_code = "client_cancelled"
        self.outcome = "cancelled"
        self.finish(publisher)

    def fail(self, publisher: TracePublisher | None) -> None:
        if self._finished:
            return
        self.http_status = 500
        self.error_code = "internal_server_error"
        self.outcome = "failed"
        self.finish(publisher)

    def to_payload(self) -> dict[str, Any]:
        diagnostics = self.diagnostics
        attempts: list[dict[str, str]] = []
        if diagnostics is not None:
            for attempt in diagnostics.attempts[:100]:
                provider = _safe_provider(attempt.get("provider"))
                model = _safe_model(attempt.get("model"))
                status = _safe_label_value(attempt.get("status"))
                if provider and model and status:
                    attempts.append(
                        {"provider": provider, "model": model, "status": status}
                    )

        selected_model = self.requested_model
        fallback_reasons: list[str] = []
        retries = 0
        fallback = False
        circuit_status: dict[str, str] = {}
        if diagnostics is not None:
            retries = max(0, diagnostics.retries)
            selected_provider = _safe_provider(diagnostics.selected_provider)
            if selected_provider is not None:
                self.selected_provider = selected_provider
            if (
                diagnostics.final_attempt_index is not None
                and diagnostics.final_attempt_index < len(diagnostics.attempts)
            ):
                selected_model = _safe_model(
                    diagnostics.attempts[diagnostics.final_attempt_index].get("model")
                ) or selected_model
            fallback_reasons = [
                safe
                for reason in diagnostics.fallback_reasons[:100]
                if (safe := _safe_label_value(reason)) is not None
            ]
            providers = {attempt["provider"] for attempt in attempts}
            fallback = len(providers) > 1 or bool(fallback_reasons)
            for provider_name, value in diagnostics.circuit_states.items():
                safe_provider = _safe_provider(provider_name)
                safe_state = value.lower()
                if (
                    safe_provider is not None
                    and safe_state in _SAFE_CIRCUIT_STATES
                ):
                    circuit_status[safe_provider] = safe_state

        return {
            "request_id": str(self.request_id),
            "team_id": str(self.team_id),
            "created_at": self.created_at.isoformat(),
            "requested_model": self.requested_model,
            "routing_policy": self.routing_policy,
            "selected_provider": self.selected_provider,
            "selected_model": selected_model,
            "provider_attempts": attempts,
            "retries": retries,
            "fallback": fallback,
            "fallback_reasons": fallback_reasons,
            "circuit_status": circuit_status,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "embedding_input_tokens": self.embedding_input_tokens,
            "cost_inr": str(self.cost_inr) if self.cost_inr is not None else None,
            "latency_ms": str(self.latency_ms),
            "cache_status": self.cache_status,
            "guardrail_outcome": _safe_label_value(self.guardrail_outcome)
            or "not_evaluated",
            "http_status": self.http_status,
            "outcome": self.outcome,
            "error_code": self.error_code,
        }

    def _read_json_error(self, body: bytes) -> None:
        if not body:
            return
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            self.error_code = _safe_label_value(error.get("code")) or "request_error"

    def _read_sse_error(self, event: bytes) -> None:
        for line in event.splitlines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].lstrip()
            if data == b"[DONE]":
                continue
            try:
                payload = json.loads(data)
            except (ValueError, UnicodeDecodeError):
                continue
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                self.error_code = _safe_label_value(error.get("code")) or "stream_error"

    def _add_cost(self, cost: Decimal | None) -> None:
        if cost is not None:
            self.cost_inr = (self.cost_inr or Decimal("0")) + cost

class TraceCaptureMiddleware:
    def __init__(self, app, *, app_state) -> None:
        self._app = app
        self._app_state = app_state

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") != "/v1/chat/completions":
            await self._app(scope, receive, send)
            return
        request_id = _request_id_from_headers(scope.get("headers", []))
        trace = RequestTraceContext(request_id)
        state = scope.setdefault("state", {})
        state["observability_trace"] = trace

        async def send_with_trace(message) -> None:
            if message["type"] == "http.response.start":
                trace.response_started(
                    message["status"], message.get("headers", [])
                )
            elif message["type"] == "http.response.body":
                trace.inspect_body(message.get("body", b""))
            await send(message)
            if (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
            ):
                trace.finish(self._app_state.trace_publisher)

        try:
            await self._app(scope, receive, send_with_trace)
        except asyncio.CancelledError:
            trace.cancel(self._app_state.trace_publisher)
            raise
        except Exception:
            trace.fail(self._app_state.trace_publisher)
            raise


def _request_id_from_headers(headers: list[tuple[bytes, bytes]]) -> UUID:
    for name, value in headers:
        if name.lower() == b"x-request-id":
            try:
                return UUID(value.decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                break
    return uuid4()


def _find_delimiter(buffer: bytearray) -> tuple[int, int] | None:
    matches = [
        (position, len(delimiter))
        for delimiter in _ERROR_EVENT_DELIMITERS
        if (position := buffer.find(delimiter)) >= 0
    ]
    return min(matches, key=lambda match: match[0]) if matches else None


def _sum_known(current: int | None, value: int | None) -> int | None:
    if value is None:
        return current
    return (current or 0) + value


def _safe_provider(value: Any) -> str | None:
    return value if value in {"groq", "gemini"} else None


def _safe_model(value: Any) -> str | None:
    if isinstance(value, str) and _SAFE_MODEL.fullmatch(value):
        return value
    return None


def _safe_label_value(value: Any) -> str | None:
    if isinstance(value, str) and _SAFE_LABEL.fullmatch(value):
        return value
    return None


def _safe_cache_status(value: Any) -> str:
    return value if value in {"HIT", "MISS", "BYPASS"} else "BYPASS"
