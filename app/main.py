import logging
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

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
    select_provider_route,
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

        payload = completion_request.model_dump(exclude_none=True)
        try:
            selected_model, selected_provider_name, active_provider = select_provider_route(
                payload.get("model"), app_settings, request.app.state.providers
            )
        except ValueError as exc:
            logger.error("Gateway default provider is not registered", extra={"error": str(exc)})
            return JSONResponse(
                status_code=503,
                content=_openai_error("Configured provider is unavailable", "server_error"),
            )
        if not selected_model:
            return JSONResponse(
                status_code=400,
                content=_openai_error("A model is required", "invalid_request_error"),
            )
        payload["model"] = selected_model
        if payload.get("stream"):
            try:
                chunks = await active_provider.stream_chat_completion(payload)
            except ProviderUpstreamError as exc:
                logger.warning(
                    "Provider rejected streaming request",
                    extra={"provider": selected_provider_name, "status": exc.status_code},
                )
                return JSONResponse(
                    status_code=exc.status_code, content=_normalize_upstream_error(exc.body)
                )
            except ProviderTimeoutError:
                return JSONResponse(
                    status_code=504,
                    content=_openai_error("Provider request timed out", "upstream_timeout"),
                )
            except ProviderTransportError:
                return JSONResponse(
                    status_code=502,
                    content=_openai_error("Could not reach provider", "upstream_error"),
                )
            return StreamingResponse(
                chunks,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "X-Tomato-Provider": selected_provider_name,
                },
            )

        try:
            result = await active_provider.chat_completion(payload)
        except ProviderUpstreamError as exc:
            logger.warning(
                "Provider rejected completion request",
                extra={"provider": selected_provider_name, "status": exc.status_code},
            )
            return JSONResponse(status_code=exc.status_code, content=_normalize_upstream_error(exc.body))
        except ProviderTimeoutError:
            return JSONResponse(
                status_code=504,
                content=_openai_error("Provider request timed out", "upstream_timeout"),
            )
        except ProviderTransportError:
            return JSONResponse(
                status_code=502,
                content=_openai_error("Could not reach provider", "upstream_error"),
            )

        return JSONResponse(
            content=result, headers={"X-Tomato-Provider": selected_provider_name}
        )

    return app


app = create_app()
