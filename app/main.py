import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.auth import (
    TeamAuthContext,
    ensure_legacy_team,
    generate_api_key,
    resolve_api_key,
)
from app.config import Settings
from app.database import create_database_engine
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
from app.schemas import ChatCompletionRequest, EvalTeamRequest

logger = logging.getLogger(__name__)


async def _authenticate_request(request: Request) -> TeamAuthContext | JSONResponse:
    authorization = request.headers.get("authorization", "")
    auth_parts = authorization.split(None, 1)
    if len(auth_parts) != 2 or auth_parts[0].lower() != "bearer" or not auth_parts[1].strip():
        return JSONResponse(
            status_code=401,
            content=_openai_error(
                "Invalid or missing API key", "authentication_error", "invalid_api_key"
            ),
            headers={"WWW-Authenticate": "Bearer"},
        )

    context = await resolve_api_key(request.app.state.session_factory, auth_parts[1].strip())
    if context is None:
        return JSONResponse(
            status_code=401,
            content=_openai_error(
                "Invalid or inactive API key", "authentication_error", "invalid_api_key"
            ),
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.team_context = context
    return context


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
    supplied = request.headers.get("x-request-id")
    if supplied:
        try:
            return str(UUID(supplied))
        except ValueError:
            pass
    return str(uuid4())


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


async def _committed_stream(
    route: StreamRoute,
    diagnostics: RoutingDiagnostics,
) -> AsyncIterator[str]:
    completed = False
    failed = False
    try:
        yield route.first_chunk
        async for chunk in route.iterator:
            yield chunk
        completed = True
    except ProviderTimeoutError:
        failed = True
        diagnostics.fallback_reasons.append("mid_stream_timeout")
        await route.breaker.record_failure(route.permit)
        yield sse_error("upstream_timeout", "Provider stream timed out")
    except ProviderTransportError:
        failed = True
        diagnostics.fallback_reasons.append("mid_stream_transport_error")
        await route.breaker.record_failure(route.permit)
        yield sse_error("upstream_error", "Provider stream failed")
    except asyncio.CancelledError:
        diagnostics.fallback_reasons.append("client_cancelled")
        raise
    finally:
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
) -> FastAPI:
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=app_settings.log_level.upper())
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
                yield
        finally:
            await engine.dispose()

    app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)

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
        diagnostics = RoutingDiagnostics(
            request_id=request_id,
            team_id=str(auth_result.team_id),
            routing_policy=auth_result.routing_policy,
        )
        chaos_provider = _chaos_provider(
            request, app_settings, request.app.state.providers
        )
        if isinstance(chaos_provider, JSONResponse):
            chaos_provider.headers["X-Request-ID"] = request_id
            _log_diagnostics(diagnostics)
            return chaos_provider

        payload = completion_request.model_dump(exclude_none=True)
        try:
            if payload.get("stream"):
                stream_route = await request.app.state.routing_service.stream(
                    payload,
                    auth_result.routing_policy,
                    diagnostics,
                    chaos_provider=chaos_provider,
                )
                return StreamingResponse(
                    _committed_stream(stream_route, diagnostics),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                        "X-Tomato-Provider": stream_route.provider_name,
                        "X-Request-ID": request_id,
                    },
                )

            route = await request.app.state.routing_service.complete(
                payload,
                auth_result.routing_policy,
                diagnostics,
                chaos_provider=chaos_provider,
            )
            _log_diagnostics(diagnostics)
            return JSONResponse(
                content=route.response,
                headers={
                    "X-Tomato-Provider": route.provider_name,
                    "X-Request-ID": request_id,
                },
            )
        except NoEligibleModelsError:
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

    return app


app = create_app()
