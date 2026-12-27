import asyncio
import copy
import html
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.auth import (
    TeamAuthContext,
    ensure_legacy_team,
    generate_api_key,
)
from app.api_auth import authenticate_request
from app.control_plane import register_control_plane_routes
from app.config import Settings
from app.database import create_database_engine
from app.evaluation import EvaluationWorker
from app.guardrails import (
    GuardrailMetrics,
    Guardrails,
    InvalidResponseFormat,
    StructuredOutputValidator,
)
from app.providers.base import (
    ProviderAdapter,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)
from app.providers.registry import (
    create_provider_registry,
    eval_provider_response,
)
from app.providers.openai_compat import sse_error
from app.model_catalog import ModelCatalog
from app.routing import (
    AllProvidersFailedError,
    NoEligibleModelsError,
    RoutingDiagnostics,
    RoutingService,
    StreamRoute,
)
from app.models import ApiKey, Team
from app.observability_api import register_observability_routes
from app.prompting import TemplateError, render_template, resolve_prompt
from app.rate_limiting import (
    RateLimitUnavailable,
    RateLimiter,
    UpstashRateLimiter,
)
from app.tracing import (
    RequestTraceContext,
    TraceCaptureMiddleware,
    TracePublisher,
    TraceQueue,
    UpstashTraceQueue,
)
from app.schemas import ChatCompletionRequest, EvalTeamRequest
from app.usage import (
    BudgetExceeded,
    PricingConfigurationError,
    RequestOutputLimitExceeded,
    StreamUsageParser,
    UsageAccountant,
    UsageAccountingUnavailable,
    UsageTotals,
    apply_output_limit,
    calculate_embedding_cost_inr,
    estimate_embedding_reservation,
    estimate_reservation,
)
from app.semantic_cache import (
    CacheEligibility,
    CacheHookRunner,
    CacheUnavailable,
    CacheableRequest,
    CacheMetrics,
    EmbeddingServiceError,
    GeminiEmbeddingService,
    SemanticCacheRepository,
    SemanticMatchVerifier,
    StreamCacheAccumulator,
    cache_error_log_context,
    cached_stream,
)

logger = logging.getLogger(__name__)


async def _authenticate_request(request: Request) -> TeamAuthContext | JSONResponse:
    return await authenticate_request(request)


def _openai_error(message: str, error_type: str, code: Any = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "code": code}}


def _normalize_upstream_error(body: Any) -> dict[str, Any]:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        upstream_error = body["error"]
        return _openai_error(
            str(upstream_error.get("message", "Provider request failed")),
            str(upstream_error.get("type", "upstream_error")),
            upstream_error.get("code"),
        )
    message = body if isinstance(body, str) else "Provider request failed"
    return _openai_error(message, "upstream_error")


def _request_id(request: Request) -> str:
    trace = getattr(request.state, "observability_trace", None)
    if isinstance(trace, RequestTraceContext):
        return str(trace.request_id)
    supplied = request.headers.get("x-request-id")
    if supplied:
        try:
            return str(UUID(supplied))
        except ValueError:
            pass
    return str(uuid4())


def _cacheable_completion_response(response: Any) -> bool:
    if not isinstance(response, dict):
        return False
    choices = response.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") is None
    ):
        return False
    message = choices[0].get("message")
    return (
        isinstance(message, dict)
        and isinstance(message.get("content"), str)
        and not message.get("tool_calls")
        and not message.get("function_call")
    )


def _log_cache_metrics(
    request_id: str,
    team_id: UUID,
    outcome: str,
    similarity: float | None,
    latency_ms: float,
    metrics: CacheMetrics,
) -> None:
    logger.info(
        "Semantic cache request",
        extra={
            "request_id": request_id,
            "team_id": str(team_id),
            "cache_outcome": outcome,
            "cache_similarity": similarity,
            "cache_lookup_latency_ms": round(latency_ms, 2),
            **{
                f"cache_{key}": value
                for key, value in metrics.snapshot().items()
            },
        },
    )


def _log_diagnostics(diagnostics: RoutingDiagnostics) -> None:
    diagnostics.latency_ms = (time.monotonic() - diagnostics.started_at) * 1000
    logger.info(
        "Gateway request completed",
        extra={
            "request_id": diagnostics.request_id,
            "team_id": diagnostics.team_id,
            "routing_policy": diagnostics.routing_policy,
            "selected_provider": diagnostics.selected_provider,
            "attempted_providers": diagnostics.attempted_providers,
            "retries": diagnostics.retries,
            "fallback_reason": diagnostics.fallback_reasons,
            "latency_ms": round(diagnostics.latency_ms, 2),
            "circuit_state": diagnostics.circuit_states,
        },
    )


def _chaos_provider(
    request: Request, app_settings: Settings, providers: Mapping[str, ProviderAdapter]
) -> str | JSONResponse | None:
    value = request.headers.get("x-tomato-chaos")
    if value is None:
        return None
    if not app_settings.gateway_eval_enabled:
        return JSONResponse(
            status_code=403,
            content=_openai_error("Chaos injection is disabled", "authentication_error", "chaos_disabled"),
        )
    match = re.fullmatch(r"fail-provider=(groq|gemini)", value)
    if match is None or match.group(1) not in providers:
        return JSONResponse(
            status_code=400,
            content=_openai_error(
                "Invalid chaos header", "invalid_request_error", "invalid_chaos_header"
            ),
        )
    return match.group(1)


def _usage_unavailable_response(request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=_openai_error(
            "Usage accounting service unavailable",
            "service_unavailable",
            "usage_accounting_unavailable",
        ),
        headers={"X-Request-ID": request_id},
    )


def _record_redactions(
    metrics: GuardrailMetrics,
    counts: dict[str, int],
    request_id: str,
    team_id: UUID,
) -> None:
    if not any(counts.values()):
        return
    metrics.record_redactions(counts)
    logger.info(
        "PII redacted",
        extra={
            "request_id": request_id,
            "team_id": str(team_id),
            "redaction_counts": {name: count for name, count in counts.items() if count},
        },
    )


def _repair_payload(payload: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    repair_payload = copy.deepcopy(payload)
    choices = response.get("choices")
    previous_content = []
    if isinstance(choices, list):
        for choice in choices:
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                previous_content.append(content)
    repair_payload["messages"] = [
        *repair_payload.get("messages", []),
        {"role": "assistant", "content": json.dumps(previous_content)},
        {
            "role": "user",
            "content": (
                "The previous response did not satisfy the requested JSON format. "
                "Return a corrected JSON value only."
            ),
        },
    ]
    repair_payload["stream"] = False
    repair_payload.pop("stream_options", None)
    return repair_payload


def _structured_output_error(request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content=_openai_error(
            "The provider response could not be validated as the requested JSON format",
            "invalid_response_error",
            "structured_output_validation_failed",
        ),
        headers={"X-Request-ID": request_id},
    )


def _sse_has_error(chunks: list[str]) -> bool:
    for event in re.split(r"\r\n\r\n|\n\n|\r\r", "".join(chunks)):
        data = "\n".join(
            line[5:].lstrip(" ")
            for line in event.splitlines()
            if line.startswith("data:")
        )
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            return True
    return False


async def _committed_stream(
    route: StreamRoute,
    diagnostics: RoutingDiagnostics,
    finalize_usage=None,
    cache_accumulator: StreamCacheAccumulator | None = None,
) -> AsyncIterator[str]:
    completed = False
    failed = False
    finalized = False
    usage_parser = StreamUsageParser()

    async def finalize() -> None:
        nonlocal finalized
        if finalized:
            return
        finalized = True
        totals = usage_parser.finish()
        cached_response = cache_accumulator.response() if cache_accumulator else None
        if diagnostics.final_attempt_index is not None:
            if totals is not None:
                diagnostics.attempts[diagnostics.final_attempt_index].update(
                    totals.as_attempt_metadata()
                )
            diagnostics.attempts[diagnostics.final_attempt_index]["status"] = (
                "succeeded" if completed else "cancelled" if not failed else "failed"
            )
        if finalize_usage is not None:
            await finalize_usage(totals, completed, cached_response)

    try:
        usage_parser.feed(route.first_chunk)
        if cache_accumulator is not None:
            cache_accumulator.feed(route.first_chunk)
        if "data: [DONE]" in route.first_chunk:
            completed = True
            try:
                await finalize()
            except UsageAccountingUnavailable:
                logger.exception("Usage accounting failed for completed stream")
                yield sse_error(
                    "usage_accounting_error", "Could not persist usage accounting"
                )
                return
        yield route.first_chunk
        async for chunk in route.iterator:
            usage_parser.feed(chunk)
            if cache_accumulator is not None:
                cache_accumulator.feed(chunk)
            if "data: [DONE]" in chunk:
                completed = True
                try:
                    await finalize()
                except UsageAccountingUnavailable:
                    logger.exception("Usage accounting failed for completed stream")
                    yield sse_error(
                        "usage_accounting_error", "Could not persist usage accounting"
                    )
                    return
            yield chunk
        if not completed:
            completed = True
            try:
                await finalize()
            except UsageAccountingUnavailable:
                logger.exception("Usage accounting failed for completed stream")
                yield sse_error(
                    "usage_accounting_error", "Could not persist usage accounting"
                )
    except ProviderTimeoutError:
        failed = True
        diagnostics.fallback_reasons.append("mid_stream_timeout")
        await route.breaker.record_failure(route.permit)
        try:
            await finalize()
        except UsageAccountingUnavailable:
            logger.exception("Usage accounting failed for timed-out stream")
            yield sse_error(
                "usage_accounting_error", "Could not persist usage accounting"
            )
            return
        yield sse_error("upstream_timeout", "Provider stream timed out")
    except ProviderTransportError:
        failed = True
        diagnostics.fallback_reasons.append("mid_stream_transport_error")
        await route.breaker.record_failure(route.permit)
        try:
            await finalize()
        except UsageAccountingUnavailable:
            logger.exception("Usage accounting failed for failed stream")
            yield sse_error(
                "usage_accounting_error", "Could not persist usage accounting"
            )
            return
        yield sse_error("upstream_error", "Provider stream failed")
    except asyncio.CancelledError:
        diagnostics.fallback_reasons.append("client_cancelled")
        raise
    finally:
        if not finalized:
            try:
                await finalize()
            except UsageAccountingUnavailable:
                logger.exception("Usage accounting failed while finalizing stream")
        if completed:
            await route.breaker.record_success(route.permit)
        elif not failed:
            await route.breaker.abandon(route.permit)
        close = getattr(route.iterator, "aclose", None)
        if close is not None:
            await close()
        snapshot = await route.breaker.snapshot()
        diagnostics.circuit_states[route.provider_name] = snapshot.state.value
        _log_diagnostics(diagnostics)


def create_app(
    settings: Settings | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    provider: ProviderAdapter | None = None,
    rate_limiter: RateLimiter | None = None,
    trace_queue: TraceQueue | None = None,
) -> FastAPI:
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=app_settings.log_level.upper())
        app.state.settings = app_settings
        app.state.trace_publisher = None
        engine = create_database_engine(app_settings.database_url)
        app.state.database_engine = engine
        app.state.session_factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.connect():
                pass
            await ensure_legacy_team(
                app.state.session_factory, app_settings.gateway_client_api_key
            )
            async with httpx.AsyncClient(
                timeout=app_settings.gateway_timeout_seconds, transport=upstream_transport
            ) as client:
                app.state.providers = create_provider_registry(
                    client, app_settings, provider_override=provider
                )
                app.state.model_catalog = ModelCatalog.from_settings(app_settings)
                app.state.routing_service = RoutingService(
                    app_settings, app.state.providers, app.state.model_catalog
                )
                app.state.embedding_service = GeminiEmbeddingService(client, app_settings)
                app.state.semantic_cache = SemanticCacheRepository(
                    app.state.session_factory, app_settings
                )
                app.state.semantic_match_verifier = SemanticMatchVerifier()
                app.state.cache_eligibility = CacheEligibility(
                    app_settings.gateway_default_model
                )
                app.state.cache_hooks = CacheHookRunner()
                app.state.cache_metrics = CacheMetrics()
                app.state.guardrails = Guardrails()
                app.state.guardrail_metrics = GuardrailMetrics()
                app.state.rate_limiter = rate_limiter or UpstashRateLimiter(
                    client,
                    app_settings.upstash_redis_rest_url,
                    app_settings.upstash_redis_rest_token,
                )
                app.state.usage_accountant = UsageAccountant(
                    app.state.session_factory, app_settings
                )
                if trace_queue is not None or (
                    app_settings.upstash_redis_rest_url
                    and app_settings.upstash_redis_rest_token
                ):
                    queue = trace_queue or UpstashTraceQueue(
                        client,
                        app_settings.upstash_redis_rest_url,
                        app_settings.upstash_redis_rest_token,
                        app_settings.gateway_trace_queue_name,
                    )
                    app.state.trace_publisher = TracePublisher(queue, app_settings)
                    await app.state.trace_publisher.start()
                else:
                    logger.warning(
                        "Trace publishing disabled because Upstash Redis is not configured"
                    )
                app.state.evaluation_worker = None
                if app_settings.gateway_eval_enabled:
                    app.state.evaluation_worker = EvaluationWorker(
                        app.state.session_factory,
                        app_settings,
                        app.state.model_catalog,
                        app.state.routing_service,
                        app.state.rate_limiter,
                        app.state.usage_accountant,
                        app.state.guardrails,
                    )
                    await app.state.evaluation_worker.start()
                try:
                    yield
                finally:
                    if app.state.evaluation_worker is not None:
                        await app.state.evaluation_worker.stop()
                    if app.state.trace_publisher is not None:
                        await app.state.trace_publisher.stop()
        finally:
            await engine.dispose()

    app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)
    app.add_middleware(TraceCaptureMiddleware, app_state=app.state)
    register_control_plane_routes(app)
    register_observability_routes(app)

    @app.get("/", include_in_schema=False)
    async def landing_page() -> HTMLResponse:
        landing_path = Path(__file__).parent / "static" / "index.html"
        content = landing_path.read_text(encoding="utf-8")
        refund_url = _public_http_url(app_settings.refund_agent_url)
        if refund_url is not None:
            content = content.replace(
                'data-refund-agent-url=""',
                f'data-refund-agent-url="{html.escape(refund_url, quote=True)}"',
            )
        return HTMLResponse(content=content)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": app_settings.gateway_provider_name}

    @app.get("/api/eval/providers")
    async def eval_providers() -> Response:
        if not app_settings.gateway_eval_enabled:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        return JSONResponse(content=eval_provider_response())

    @app.post("/api/eval/team")
    async def eval_create_team(payload: EvalTeamRequest | None = None) -> Response:
        if not app_settings.gateway_eval_enabled:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})

        team_config = payload or EvalTeamRequest()
        raw_key, key_hash = generate_api_key()
        team = Team(
            slug=f"eval-{uuid4().hex}",
            routing_policy=team_config.routing_policy,
            budget_inr=team_config.budget_inr,
            token_budget=team_config.token_budget,
            blocked_topics=team_config.blocked_topics,
        )
        async with app.state.session_factory() as session:
            session.add(team)
            await session.flush()
            session.add(
                ApiKey(
                    team_id=team.id,
                    key_hash=key_hash,
                    rpm_limit=team_config.rpm,
                    is_active=True,
                )
            )
            await session.commit()
        return JSONResponse(content={"api_key": raw_key})

    @app.post("/v1/chat/completions")
    async def chat_completions(
        completion_request: ChatCompletionRequest, request: Request
    ) -> Response:
        auth_result = await _authenticate_request(request)
        if isinstance(auth_result, JSONResponse):
            return auth_result

        request_id = _request_id(request)
        trace: RequestTraceContext | None = getattr(
            request.state, "observability_trace", None
        )
        if trace is not None:
            trace.bind(auth_result.team_id, completion_request.model)
            trace.set_routing_policy(auth_result.routing_policy)
            trace.configure_currency(app_settings.gateway_usd_to_inr)
        try:
            rpm_result = await request.app.state.rate_limiter.consume(
                auth_result.api_key_id, auth_result.rpm_limit
            )
        except RateLimitUnavailable:
            logger.exception(
                "Rate-limit infrastructure unavailable",
                extra={"request_id": request_id, "team_id": str(auth_result.team_id)},
            )
            return JSONResponse(
                status_code=503,
                content=_openai_error(
                    "Rate-limit service unavailable", "service_unavailable", "quota_unavailable"
                ),
                headers={"X-Request-ID": request_id},
            )
        if not rpm_result.allowed:
            return JSONResponse(
                status_code=429,
                content=_openai_error(
                    "Requests per minute limit exceeded",
                    "rate_limit_error",
                    "rpm_limit_exceeded",
                ),
                headers={
                    "Retry-After": str(rpm_result.retry_after),
                    "X-Request-ID": request_id,
                },
            )

        diagnostics = RoutingDiagnostics(
            request_id=request_id,
            team_id=str(auth_result.team_id),
            routing_policy=auth_result.routing_policy,
        )
        if trace is not None:
            trace.set_diagnostics(diagnostics)
        chaos_provider = _chaos_provider(
            request, app_settings, request.app.state.providers
        )
        if isinstance(chaos_provider, JSONResponse):
            chaos_provider.headers["X-Request-ID"] = request_id
            _log_diagnostics(diagnostics)
            return chaos_provider

        payload = completion_request.model_dump(exclude_none=True)
        prompt_name = payload.pop("prompt_name", None)
        prompt_version = payload.pop("prompt_version", None)
        prompt_variables = payload.pop("prompt_variables", None)
        if prompt_name is not None:
            if not isinstance(prompt_name, str) or not prompt_name:
                return JSONResponse(
                    status_code=400,
                    content=_openai_error(
                        "prompt_name must be a non-empty string",
                        "invalid_request_error",
                        "invalid_prompt_reference",
                    ),
                    headers={"X-Request-ID": request_id},
                )
            resolved_prompt = await resolve_prompt(
                request.app.state.session_factory,
                auth_result.team_id,
                prompt_name,
                prompt_version,
            )
            if resolved_prompt is None:
                return JSONResponse(
                    status_code=404,
                    content=_openai_error(
                        "Registered prompt or version was not found",
                        "invalid_request_error",
                        "prompt_not_found",
                    ),
                    headers={"X-Request-ID": request_id},
                )
            try:
                rendered_prompt = render_template(
                    resolved_prompt.version.template, prompt_variables or {}
                )
            except TemplateError as exc:
                return JSONResponse(
                    status_code=400,
                    content=_openai_error(
                        str(exc),
                        "invalid_request_error",
                        "invalid_prompt_variables",
                    ),
                    headers={"X-Request-ID": request_id},
                )
            messages = payload.get("messages") or []
            if messages:
                payload["messages"] = [
                    {"role": "system", "content": rendered_prompt},
                    *messages,
                ]
            else:
                payload["messages"] = [
                    {"role": "user", "content": rendered_prompt}
                ]
        elif prompt_version is not None or prompt_variables is not None:
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "prompt_version and prompt_variables require prompt_name",
                    "invalid_request_error",
                    "invalid_prompt_reference",
                ),
                headers={"X-Request-ID": request_id},
            )
        if not payload.get("messages"):
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "messages are required unless prompt_name is provided",
                    "invalid_request_error",
                    "messages_required",
                ),
                headers={"X-Request-ID": request_id},
            )
        guardrails = request.app.state.guardrails
        guardrail_metrics = request.app.state.guardrail_metrics
        try:
            output_validator = StructuredOutputValidator.from_response_format(
                payload.get("response_format")
            )
        except InvalidResponseFormat:
            if trace is not None:
                trace.guardrail_outcome = "invalid_response_format"
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "Invalid structured response format",
                    "invalid_request_error",
                    "invalid_response_format",
                ),
                headers={"X-Request-ID": request_id},
            )

        if guardrails.contains_blocked_topic(payload, auth_result.blocked_topics):
            if trace is not None:
                trace.guardrail_outcome = "blocked_topic"
            guardrail_metrics.blocked_requests += 1
            logger.info(
                "Request blocked by team topic policy",
                extra={
                    "request_id": request_id,
                    "team_id": str(auth_result.team_id),
                },
            )
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "Request contains a topic blocked for this team",
                    "invalid_request_error",
                    "blocked_topic",
                ),
                headers={"X-Request-ID": request_id},
            )

        payload, request_redactions = guardrails.redact_payload(payload)
        if trace is not None:
            trace.guardrail_outcome = (
                "redacted" if any(request_redactions.values()) else "passed"
            )
        _record_redactions(
            guardrail_metrics, request_redactions, request_id, auth_result.team_id
        )
        input_was_redacted = any(request_redactions.values())

        try:
            apply_output_limit(payload, app_settings)
        except RequestOutputLimitExceeded:
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "Output token limit must be positive and cannot exceed the configured budget reservation limit",
                    "invalid_request_error",
                    "max_tokens_too_large",
                ),
                headers={"X-Request-ID": request_id},
            )

        if payload.get("stream"):
            stream_options = payload.get("stream_options")
            stream_options = dict(stream_options) if isinstance(stream_options, dict) else {}
            stream_options["include_usage"] = True
            payload["stream_options"] = stream_options

        cache_request: CacheableRequest | None = None
        cache_embedding: list[float] | None = None
        cache_status = "BYPASS"
        cache_similarity: float | None = None
        cache_lookup_ms = 0.0
        if app_settings.gateway_semantic_cache_enabled and not input_was_redacted:
            cache_request = request.app.state.cache_eligibility.evaluate(
                auth_result.team_id, auth_result.routing_policy, payload
            )
        if cache_request is None:
            request.app.state.cache_metrics.record_bypass()

        reservation_id = uuid4()
        reservation_created = False
        reservation_owned_by_stream = False
        embedding_reservation_id: UUID | None = None
        embedding_reservation_created = False
        embedding_attempt_recorded = False
        embedding_reconciliation_started = False
        embedding_attempted = False
        embedding_input_tokens: int | None = None
        embedding_cost: Decimal | None = None

        async def record_failed_request() -> JSONResponse | None:
            nonlocal reservation_created
            if not reservation_created:
                return None
            reservation_created = False
            try:
                await request.app.state.usage_accountant.reconcile(
                    reservation_id=reservation_id,
                    request_id=UUID(request_id),
                    team_id=auth_result.team_id,
                    api_key_id=auth_result.api_key_id,
                    attempts=diagnostics.attempts,
                    final_attempt_index=None,
                    totals=None,
                    model_by_id=request.app.state.model_catalog.by_model_id,
                    commit_usage=False,
                    payload=payload,
                )
            except UsageAccountingUnavailable:
                logger.exception(
                    "Could not release failed-request budget reservation",
                    extra={"request_id": request_id, "team_id": str(auth_result.team_id)},
                )
                return _usage_unavailable_response(request_id)
            return None

        async def repair_completion(repair_payload: dict[str, Any]):
            repair_candidates = request.app.state.routing_service.candidates(
                repair_payload.get("model"),
                auth_result.routing_policy,
                repair_payload,
            )
            if not repair_candidates:
                return None

            repair_estimate = estimate_reservation(
                repair_payload, repair_candidates, app_settings
            )
            repair_reservation_id = uuid4()
            await request.app.state.usage_accountant.reserve(
                repair_reservation_id,
                UUID(request_id),
                auth_result.team_id,
                auth_result.token_budget,
                auth_result.budget_inr,
                repair_estimate,
            )
            repair_attempt_start = len(diagnostics.attempts)
            repair_reserved = True

            async def reconcile_repair(
                *,
                final_attempt_index: int | None,
                totals: UsageTotals | None,
                commit_usage: bool,
            ) -> None:
                nonlocal repair_reserved
                attempts = diagnostics.attempts[repair_attempt_start:]
                repair_reserved = False
                await request.app.state.usage_accountant.reconcile(
                    reservation_id=repair_reservation_id,
                    request_id=UUID(request_id),
                    team_id=auth_result.team_id,
                    api_key_id=auth_result.api_key_id,
                    attempts=attempts,
                    final_attempt_index=final_attempt_index,
                    totals=totals,
                    model_by_id=request.app.state.model_catalog.by_model_id,
                    commit_usage=commit_usage,
                    payload=repair_payload,
                )

            try:
                try:
                    repair_route = await request.app.state.routing_service.complete(
                        repair_payload,
                        auth_result.routing_policy,
                        diagnostics,
                        chaos_provider=chaos_provider,
                    )
                except asyncio.CancelledError:
                    for attempt in diagnostics.attempts[repair_attempt_start:]:
                        if attempt.get("status") == "in_progress":
                            attempt["status"] = "cancelled"
                    attempted = len(diagnostics.attempts) > repair_attempt_start
                    await asyncio.shield(
                        reconcile_repair(
                            final_attempt_index=None,
                            totals=None,
                            commit_usage=attempted,
                        )
                    )
                    raise
                except (
                    NoEligibleModelsError,
                    ProviderUpstreamError,
                    AllProvidersFailedError,
                ):
                    await reconcile_repair(
                        final_attempt_index=None,
                        totals=None,
                        commit_usage=False,
                    )
                    return None

                provider_usage = repair_route.response.get("usage")
                totals = (
                    UsageTotals.from_provider_usage(provider_usage)
                    if isinstance(provider_usage, dict)
                    else None
                )
                if trace is not None:
                    trace.add_generation_usage(totals, repair_route.model)
                final_attempt_index = diagnostics.final_attempt_index
                repair_final_index = (
                    final_attempt_index - repair_attempt_start
                    if final_attempt_index is not None
                    and final_attempt_index >= repair_attempt_start
                    else None
                )
                await reconcile_repair(
                    final_attempt_index=repair_final_index,
                    totals=totals,
                    commit_usage=True,
                )
                return repair_route
            finally:
                if repair_reserved:
                    await request.app.state.usage_accountant.release(
                        repair_reservation_id, auth_result.team_id
                    )

        async def validate_structured_response(
            response: dict[str, Any], provider_name: str
        ) -> tuple[dict[str, Any] | None, str | None]:
            if output_validator is None:
                return response, provider_name

            sanitized, redactions = guardrails.redact_response(response)
            _record_redactions(
                guardrail_metrics, redactions, request_id, auth_result.team_id
            )
            if output_validator.validate_response(sanitized):
                return sanitized, provider_name

            guardrail_metrics.validation_failures += 1
            if trace is not None:
                trace.guardrail_outcome = "validation_failed"
            logger.info(
                "Structured output validation failed",
                extra={
                    "request_id": request_id,
                    "team_id": str(auth_result.team_id),
                    "response_format_type": output_validator.response_type,
                },
            )
            guardrail_metrics.repair_attempts += 1
            if trace is not None:
                trace.guardrail_outcome = "validation_repair_attempted"
            logger.info(
                "Structured output repair started",
                extra={
                    "request_id": request_id,
                    "team_id": str(auth_result.team_id),
                },
            )
            repair_route = await repair_completion(_repair_payload(payload, sanitized))
            if repair_route is None:
                return None, None

            repaired_response, repaired_redactions = guardrails.redact_response(
                repair_route.response
            )
            _record_redactions(
                guardrail_metrics,
                repaired_redactions,
                request_id,
                auth_result.team_id,
            )
            if not output_validator.validate_response(repaired_response):
                guardrail_metrics.validation_failures += 1
                logger.info(
                    "Structured output repair failed validation",
                    extra={
                        "request_id": request_id,
                        "team_id": str(auth_result.team_id),
                        "response_format_type": output_validator.response_type,
                    },
                )
                return None, None

            guardrail_metrics.repair_successes += 1
            if trace is not None:
                trace.guardrail_outcome = "validation_repaired"
            logger.info(
                "Structured output repair succeeded",
                extra={
                    "request_id": request_id,
                    "team_id": str(auth_result.team_id),
                },
            )
            return repaired_response, repair_route.provider_name

        try:
            if cache_request is not None:
                if await request.app.state.cache_hooks.before_embedding(cache_request):
                    embedding_reservation_id = uuid4()
                    embedding_estimate = estimate_embedding_reservation(
                        cache_request.user_text, app_settings
                    )
                    await request.app.state.usage_accountant.reserve(
                        embedding_reservation_id,
                        UUID(request_id),
                        auth_result.team_id,
                        auth_result.token_budget,
                        auth_result.budget_inr,
                        embedding_estimate,
                    )
                    embedding_reservation_created = True
                    await request.app.state.usage_accountant.record_embedding_attempt(
                        reservation_id=embedding_reservation_id,
                        request_id=UUID(request_id),
                        team_id=auth_result.team_id,
                        api_key_id=auth_result.api_key_id,
                        model=app_settings.gemini_embedding_model,
                        estimate=embedding_estimate,
                    )
                    embedding_attempt_recorded = True
                    try:
                        embedding_attempted = True
                        embedding_result = await request.app.state.embedding_service.embed(
                            cache_request.user_text
                        )
                    except EmbeddingServiceError as exc:
                        embedding_attempted = exc.request_attempted
                        embedding_reconciliation_started = True
                        embedding_reservation_created = False
                        await request.app.state.usage_accountant.reconcile_embedding(
                            reservation_id=embedding_reservation_id,
                            request_id=UUID(request_id),
                            team_id=auth_result.team_id,
                            api_key_id=auth_result.api_key_id,
                            model=app_settings.gemini_embedding_model,
                            input_tokens=None,
                            cost_inr=None,
                            status="unavailable",
                            attempted=embedding_attempted,
                        )
                        embedding_reconciliation_started = False
                        request.app.state.cache_metrics.record_bypass()
                        logger.warning(
                            "Semantic cache embedding unavailable; continuing without cache",
                            extra={
                                "request_id": request_id,
                                "team_id": str(auth_result.team_id),
                            },
                        )
                    else:
                        embedding_input_tokens = embedding_result.input_tokens
                        embedding_cost = (
                            calculate_embedding_cost_inr(
                                embedding_input_tokens, app_settings
                            )
                            if embedding_input_tokens is not None
                            else None
                        )
                        if trace is not None:
                            trace.add_embedding_usage(
                                embedding_input_tokens, embedding_cost
                            )
                        embedding_reconciliation_started = True
                        embedding_reservation_created = False
                        await request.app.state.usage_accountant.reconcile_embedding(
                            reservation_id=embedding_reservation_id,
                            request_id=UUID(request_id),
                            team_id=auth_result.team_id,
                            api_key_id=auth_result.api_key_id,
                            model=app_settings.gemini_embedding_model,
                            input_tokens=embedding_input_tokens,
                            cost_inr=embedding_cost,
                            status="succeeded",
                            attempted=True,
                        )
                        embedding_reconciliation_started = False
                        if await request.app.state.cache_hooks.before_lookup(cache_request):
                            cache_embedding = embedding_result.values
                            started_lookup = time.monotonic()
                            try:
                                cache_result = await request.app.state.semantic_cache.lookup(
                                    cache_request, cache_embedding
                                )
                            except CacheUnavailable as exc:
                                cache_lookup_ms = (
                                    time.monotonic() - started_lookup
                                ) * 1000
                                request.app.state.cache_metrics.record_bypass()
                                logger.warning(
                                    "Semantic cache lookup unavailable; continuing without cache",
                                    extra={
                                        "request_id": request_id,
                                        "team_id": str(auth_result.team_id),
                                        **cache_error_log_context(exc),
                                    },
                                )
                            else:
                                cache_lookup_ms = (
                                    time.monotonic() - started_lookup
                                ) * 1000
                                cache_similarity = cache_result.similarity
                                cache_hit_response = cache_result.response
                                if cache_hit_response is not None:
                                    match_verification = (
                                        request.app.state.semantic_match_verifier.verify(
                                            cache_request.user_text,
                                            cache_result.verification_metadata,
                                        )
                                    )
                                    if not match_verification.accepted:
                                        request.app.state.cache_metrics.record_rejected_semantic_match(
                                            match_verification.reason
                                        )
                                        logger.info(
                                            "Semantic cache match rejected",
                                            extra={
                                                "request_id": request_id,
                                                "team_id": str(auth_result.team_id),
                                                "reason": match_verification.reason,
                                            },
                                        )
                                        cache_hit_response = None
                                if cache_hit_response is not None:
                                    cache_hit_response, output_redactions = (
                                        guardrails.redact_response(cache_hit_response)
                                    )
                                    _record_redactions(
                                        guardrail_metrics,
                                        output_redactions,
                                        request_id,
                                        auth_result.team_id,
                                    )
                                    if (
                                        not _cacheable_completion_response(cache_hit_response)
                                        or (
                                            output_validator is not None
                                            and not output_validator.validate_response(
                                                cache_hit_response
                                            )
                                        )
                                    ):
                                        if output_validator is not None:
                                            guardrail_metrics.validation_failures += 1
                                        cache_hit_response = None
                                        logger.info(
                                            "Semantic cache entry rejected by response guardrails",
                                            extra={
                                                "request_id": request_id,
                                                "team_id": str(auth_result.team_id),
                                            },
                                        )
                                cache_hit = cache_hit_response is not None
                                cache_status = "HIT" if cache_hit else "MISS"
                                request.app.state.cache_metrics.record_lookup(
                                    cache_hit,
                                    cache_result.similarity,
                                    cache_lookup_ms,
                                )
                                _log_cache_metrics(
                                    request_id,
                                    auth_result.team_id,
                                    cache_status,
                                    cache_similarity,
                                    cache_lookup_ms,
                                    request.app.state.cache_metrics,
                                )
                                if cache_hit_response is not None:
                                    cached = copy.deepcopy(cache_hit_response)
                                    cached.pop("usage", None)
                                    response_headers = {
                                        "X-Tomato-Cache": "HIT",
                                        "X-Request-ID": request_id,
                                    }
                                    if payload.get("stream"):
                                        return StreamingResponse(
                                            cached_stream(cached),
                                            media_type="text/event-stream",
                                            headers={
                                                **response_headers,
                                                "Cache-Control": "no-cache",
                                                "Connection": "keep-alive",
                                                "X-Accel-Buffering": "no",
                                            },
                                        )
                                    return JSONResponse(
                                        content=cached, headers=response_headers
                                    )
                        else:
                            request.app.state.cache_metrics.record_bypass()
                else:
                    request.app.state.cache_metrics.record_bypass()

            candidates = request.app.state.routing_service.candidates(
                payload.get("model"), auth_result.routing_policy, payload
            )
            estimate = estimate_reservation(payload, candidates, app_settings)
            await request.app.state.usage_accountant.reserve(
                reservation_id,
                UUID(request_id),
                auth_result.team_id,
                auth_result.token_budget,
                auth_result.budget_inr,
                estimate,
            )
            reservation_created = True

            if payload.get("stream"):
                stream_route = await request.app.state.routing_service.stream(
                    payload,
                    auth_result.routing_policy,
                    diagnostics,
                    chaos_provider=chaos_provider,
                )
                async def finalize_stream_usage(
                    totals: UsageTotals | None,
                    completed: bool,
                    cached_response: dict[str, Any] | None,
                ) -> None:
                    nonlocal reservation_created
                    if trace is not None:
                        trace.add_generation_usage(totals, stream_route.model)
                    await request.app.state.usage_accountant.reconcile(
                        reservation_id=reservation_id,
                        request_id=UUID(request_id),
                        team_id=auth_result.team_id,
                        api_key_id=auth_result.api_key_id,
                        attempts=diagnostics.attempts,
                        final_attempt_index=diagnostics.final_attempt_index,
                        totals=totals,
                        model_by_id=request.app.state.model_catalog.by_model_id,
                        commit_usage=completed or totals is not None,
                        payload=payload,
                    )
                    reservation_created = False
                    if (
                        completed
                        and output_validator is None
                        and cache_request is not None
                        and cache_embedding is not None
                        and cache_status == "MISS"
                        and cached_response is not None
                        and _cacheable_completion_response(cached_response)
                    ):
                        safe_response, response_redactions = (
                            guardrails.redact_response(cached_response)
                        )
                        _record_redactions(
                            guardrail_metrics,
                            response_redactions,
                            request_id,
                            auth_result.team_id,
                        )
                        if not any(response_redactions.values()) and (
                            await request.app.state.cache_hooks.before_store(
                                cache_request, safe_response
                            )
                        ):
                            try:
                                await request.app.state.semantic_cache.store(
                                    cache_request, cache_embedding, safe_response
                                )
                            except CacheUnavailable as exc:
                                logger.warning(
                                    "Semantic cache storage unavailable after stream completion",
                                    extra={
                                        "request_id": request_id,
                                        "team_id": str(auth_result.team_id),
                                        **cache_error_log_context(exc),
                                    },
                                )

                reservation_owned_by_stream = True
                cache_accumulator = (
                    StreamCacheAccumulator()
                    if (
                        (cache_request is not None and cache_embedding is not None)
                        or output_validator is not None
                    )
                    else None
                )
                if output_validator is not None:
                    buffered_chunks = [
                        chunk
                        async for chunk in _committed_stream(
                            stream_route,
                            diagnostics,
                            finalize_stream_usage,
                            cache_accumulator,
                        )
                    ]
                    if _sse_has_error(buffered_chunks):
                        _log_diagnostics(diagnostics)
                        return JSONResponse(
                            status_code=502,
                            content=_openai_error(
                                "The provider stream failed before a validated response was available",
                                "upstream_error",
                                "stream_validation_failed",
                            ),
                            headers={"X-Request-ID": request_id},
                        )
                    streamed_response = (
                        cache_accumulator.response()
                        if cache_accumulator is not None
                        else None
                    )
                    if streamed_response is None:
                        _log_diagnostics(diagnostics)
                        return _structured_output_error(request_id)
                    validated_response, response_provider = (
                        await validate_structured_response(
                            streamed_response, stream_route.provider_name
                        )
                    )
                    if (
                        validated_response is None
                        or response_provider is None
                    ):
                        _log_diagnostics(diagnostics)
                        return _structured_output_error(request_id)
                    sanitized_response = validated_response
                    buffered_chunks = cached_stream(
                        sanitized_response, include_usage=True
                    )
                    if (
                        cache_request is not None
                        and cache_embedding is not None
                        and cache_status == "MISS"
                        and _cacheable_completion_response(sanitized_response)
                        and await request.app.state.cache_hooks.before_store(
                            cache_request, sanitized_response
                        )
                    ):
                        try:
                            await request.app.state.semantic_cache.store(
                                cache_request, cache_embedding, sanitized_response
                            )
                        except CacheUnavailable as exc:
                            logger.warning(
                                "Semantic cache storage unavailable after stream completion",
                                extra={
                                    "request_id": request_id,
                                    "team_id": str(auth_result.team_id),
                                    **cache_error_log_context(exc),
                                },
                            )
                    _log_diagnostics(diagnostics)
                    return StreamingResponse(
                        iter(buffered_chunks),
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Accel-Buffering": "no",
                            "X-Tomato-Provider": response_provider,
                            "X-Tomato-Cache": cache_status,
                            "X-Request-ID": request_id,
                        },
                    )
                return StreamingResponse(
                    _committed_stream(
                        stream_route,
                        diagnostics,
                        finalize_stream_usage,
                        cache_accumulator,
                    ),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                        "X-Tomato-Provider": stream_route.provider_name,
                        "X-Tomato-Cache": cache_status,
                        "X-Request-ID": request_id,
                    },
                )

            route = await request.app.state.routing_service.complete(
                payload,
                auth_result.routing_policy,
                diagnostics,
                chaos_provider=chaos_provider,
            )
            provider_usage = route.response.get("usage")
            totals = (
                UsageTotals.from_provider_usage(provider_usage)
                if isinstance(provider_usage, dict)
                else None
            )
            if trace is not None:
                trace.add_generation_usage(totals, route.model)
            reservation_created = False
            await request.app.state.usage_accountant.reconcile(
                reservation_id=reservation_id,
                request_id=UUID(request_id),
                team_id=auth_result.team_id,
                api_key_id=auth_result.api_key_id,
                attempts=diagnostics.attempts,
                final_attempt_index=diagnostics.final_attempt_index,
                totals=totals,
                model_by_id=request.app.state.model_catalog.by_model_id,
                commit_usage=True,
                payload=payload,
            )
            response_body, response_provider = await validate_structured_response(
                route.response, route.provider_name
            )
            if response_body is None or response_provider is None:
                _log_diagnostics(diagnostics)
                return _structured_output_error(request_id)

            if (
                cache_request is not None
                and cache_embedding is not None
                and cache_status == "MISS"
                and _cacheable_completion_response(response_body)
                and await request.app.state.cache_hooks.before_store(
                    cache_request, response_body
                )
            ):
                cache_response = response_body
                should_store = True
                if output_validator is None:
                    cache_response, response_redactions = guardrails.redact_response(
                        response_body
                    )
                    _record_redactions(
                        guardrail_metrics,
                        response_redactions,
                        request_id,
                        auth_result.team_id,
                    )
                    should_store = not any(response_redactions.values())
                if should_store:
                    try:
                        await request.app.state.semantic_cache.store(
                            cache_request, cache_embedding, cache_response
                        )
                    except CacheUnavailable as exc:
                        logger.warning(
                            "Semantic cache storage unavailable after completion",
                            extra={
                                "request_id": request_id,
                                "team_id": str(auth_result.team_id),
                                **cache_error_log_context(exc),
                            },
                        )
            _log_diagnostics(diagnostics)
            return JSONResponse(
                content=response_body,
                headers={
                    "X-Tomato-Provider": response_provider,
                    "X-Tomato-Cache": cache_status,
                    "X-Request-ID": request_id,
                },
            )
        except asyncio.CancelledError:
            for attempt in diagnostics.attempts:
                if attempt.get("status") == "in_progress":
                    attempt["status"] = "cancelled"
            if reservation_created:
                reservation_created = False
                try:
                    await asyncio.shield(
                        request.app.state.usage_accountant.reconcile(
                            reservation_id=reservation_id,
                            request_id=UUID(request_id),
                            team_id=auth_result.team_id,
                            api_key_id=auth_result.api_key_id,
                            attempts=diagnostics.attempts,
                            final_attempt_index=None,
                            totals=None,
                            model_by_id=request.app.state.model_catalog.by_model_id,
                            commit_usage=False,
                            payload=payload,
                        )
                    )
                except UsageAccountingUnavailable:
                    logger.exception(
                        "Could not release cancelled-request budget reservation",
                        extra={
                            "request_id": request_id,
                            "team_id": str(auth_result.team_id),
                        },
                    )
            if (
                embedding_reservation_id is not None
                and (embedding_reservation_created or embedding_reconciliation_started)
            ):
                embedding_reservation_created = False
                try:
                    if embedding_attempt_recorded:
                        embedding_reconciliation_started = True
                        await asyncio.shield(
                            request.app.state.usage_accountant.reconcile_embedding(
                                reservation_id=embedding_reservation_id,
                                request_id=UUID(request_id),
                                team_id=auth_result.team_id,
                                api_key_id=auth_result.api_key_id,
                                model=app_settings.gemini_embedding_model,
                                input_tokens=embedding_input_tokens,
                                cost_inr=embedding_cost,
                                status="cancelled",
                                attempted=embedding_attempted,
                            )
                        )
                        embedding_reconciliation_started = False
                    else:
                        await asyncio.shield(
                            request.app.state.usage_accountant.release(
                                embedding_reservation_id, auth_result.team_id
                            )
                        )
                except UsageAccountingUnavailable:
                    logger.exception(
                        "Could not release cancelled embedding reservation",
                        extra={
                            "request_id": request_id,
                            "team_id": str(auth_result.team_id),
                        },
                    )
                finally:
                    embedding_reconciliation_started = False
            raise
        except NoEligibleModelsError:
            accounting_error = await record_failed_request()
            if accounting_error is not None:
                return accounting_error
            diagnostics.fallback_reasons.append("no_compatible_models")
            _log_diagnostics(diagnostics)
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "No configured model supports this request",
                    "invalid_request_error",
                    "no_eligible_models",
                ),
                headers={"X-Request-ID": request_id},
            )
        except ProviderUpstreamError as exc:
            accounting_error = await record_failed_request()
            if accounting_error is not None:
                return accounting_error
            diagnostics.fallback_reasons.append(
                f"provider_client_error:{exc.status_code}"
            )
            _log_diagnostics(diagnostics)
            return JSONResponse(
                status_code=exc.status_code,
                content=_normalize_upstream_error(exc.body),
                headers={"X-Request-ID": request_id},
            )
        except AllProvidersFailedError as exc:
            accounting_error = await record_failed_request()
            if accounting_error is not None:
                return accounting_error
            diagnostics.fallback_reasons.append("all_candidates_failed")
            _log_diagnostics(diagnostics)
            if isinstance(exc.last_error, ProviderUpstreamError):
                status_code = exc.last_error.status_code
                content = _normalize_upstream_error(exc.last_error.body)
            elif isinstance(exc.last_error, ProviderTimeoutError):
                status_code = 504
                content = _openai_error(
                    "All eligible providers timed out", "upstream_timeout", "all_providers_failed"
                )
            else:
                status_code = 502 if exc.last_error is not None else 503
                content = _openai_error(
                    "All eligible providers failed",
                    "upstream_error",
                    "all_providers_failed",
                )
            return JSONResponse(
                status_code=status_code,
                content=content,
                headers={"X-Request-ID": request_id},
            )
        except BudgetExceeded as exc:
            diagnostics.fallback_reasons.append(f"{exc.budget}_budget_exhausted")
            _log_diagnostics(diagnostics)
            budget_name = "INR" if exc.budget == "inr" else "token"
            return JSONResponse(
                status_code=429,
                content=_openai_error(
                    f"Team {budget_name} budget exhausted",
                    "rate_limit_error",
                    f"{exc.budget}_budget_exhausted",
                ),
                headers={"X-Request-ID": request_id},
            )
        except PricingConfigurationError:
            return JSONResponse(
                status_code=503,
                content=_openai_error(
                    "Model pricing is not configured for every eligible provider",
                    "service_unavailable",
                    "model_pricing_unconfigured",
                ),
                headers={"X-Request-ID": request_id},
            )
        except UsageAccountingUnavailable:
            logger.exception(
                "Usage accounting infrastructure unavailable",
                extra={"request_id": request_id, "team_id": str(auth_result.team_id)},
            )
            return _usage_unavailable_response(request_id)
        finally:
            if embedding_reservation_created and embedding_reservation_id is not None:
                await request.app.state.usage_accountant.release(
                    embedding_reservation_id, auth_result.team_id
                )
            if reservation_created and not reservation_owned_by_stream:
                await request.app.state.usage_accountant.release(
                    reservation_id, auth_result.team_id
                )

    return app


def _public_http_url(value: str) -> str | None:
    candidate = value.strip()
    if not candidate:
        return None
    try:
        parsed = urlsplit(candidate)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        parsed.port
    except ValueError:
        return None
    return candidate


app = create_app()
