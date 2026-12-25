import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings
from app.providers.base import (
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)
from app.providers.registry import (
    create_provider_registry,
    eval_provider_response,
    select_provider_route,
)
from app.schemas import ChatCompletionRequest

logger = logging.getLogger(__name__)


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
        async with httpx.AsyncClient(
            timeout=app_settings.gateway_timeout_seconds, transport=upstream_transport
        ) as client:
            app.state.providers = create_provider_registry(
                client, app_settings, provider_override=provider
            )
            yield

    app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": app_settings.gateway_provider_name}

    @app.get("/api/eval/providers")
    async def eval_providers() -> Response:
        if not app_settings.gateway_eval_enabled:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        return JSONResponse(content=eval_provider_response())

    @app.post("/v1/chat/completions")
    async def chat_completions(
        completion_request: ChatCompletionRequest, request: Request
    ) -> Response:
        if not app_settings.gateway_client_api_key:
            return JSONResponse(
                status_code=503,
                content=_openai_error(
                    "Gateway authentication is not configured",
                    "server_error",
                    "authentication_not_configured",
                ),
            )

        authorization = request.headers.get("authorization", "")
        auth_parts = authorization.split(None, 1)
        if (
            len(auth_parts) != 2
            or auth_parts[0].lower() != "bearer"
            or not hmac.compare_digest(
                auth_parts[1].encode("utf-8"),
                app_settings.gateway_client_api_key.encode("utf-8"),
            )
        ):
            return JSONResponse(
                status_code=401,
                content=_openai_error(
                    "Invalid or missing API key", "authentication_error", "invalid_api_key"
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )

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
