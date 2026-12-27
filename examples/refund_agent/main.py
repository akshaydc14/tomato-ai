import asyncio
import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from examples.refund_agent.agent import (
    AgentProtocolError,
    GatewayRequestError,
    RefundAgent,
    RefundConfirmationError,
)
from examples.refund_agent.orders import OrdersDatabase

_STATIC_DIR = Path(__file__).parent / "static"
_DEFAULT_DATABASE = Path(__file__).parent / "data" / "refund_orders.sqlite3"
_PUBLIC_DEMO_ACCESS_TOKEN = "tomato-demo-2026"


class RefundAgentSettings(BaseSettings):
    gateway_url: str = "http://127.0.0.1:8000/v1"
    team_api_key: str = ""
    demo_access_token: str = _PUBLIC_DEMO_ACCESS_TOKEN
    agent_model: str = "auto"
    refund_db_path: Path = _DEFAULT_DATABASE
    gateway_timeout_seconds: float = Field(default=60.0, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TOMATO_",
        extra="ignore",
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: UUID | None = None
    confirm_refund_order_id: str | None = Field(default=None, max_length=40)


def create_app(
    *,
    database_path: str | Path | None = None,
    gateway_url: str | None = None,
    team_api_key: str | None = None,
    demo_access_token: str | None = None,
    model: str | None = None,
    gateway_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    configured = RefundAgentSettings()
    configured_database_path = (
        database_path
        or configured.refund_db_path
    )
    orders = OrdersDatabase(configured_database_path)
    completion_model = model or configured.agent_model
    completion_url = gateway_url or configured.gateway_url
    api_key = (
        team_api_key if team_api_key is not None else configured.team_api_key
    )
    access_token = (
        demo_access_token
        if demo_access_token is not None
        else configured.demo_access_token
    ) or _PUBLIC_DEMO_ACCESS_TOKEN
    timeout = configured.gateway_timeout_seconds

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(orders.initialize)
        async with httpx.AsyncClient(
            timeout=timeout, transport=gateway_transport
        ) as gateway_client:
            app.state.orders = orders
            app.state.agent = RefundAgent(
                orders,
                gateway_client,
                gateway_url=completion_url,
                team_api_key=api_key,
                model=completion_model,
            )
            yield

    app = FastAPI(title="Tomato AI Refund Agent Demo", lifespan=lifespan)

    def require_demo_access(request: Request) -> JSONResponse | None:
        provided_token = request.headers.get("x-refund-demo-token", "")
        if access_token and not hmac.compare_digest(
            provided_token.encode("utf-8"), access_token.encode("utf-8")
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "code": "demo_auth_required",
                        "message": "A valid demo access token is required.",
                    }
                },
            )
        return None

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/api/orders")
    async def list_orders(request: Request) -> Response:
        denied = require_demo_access(request)
        if denied is not None:
            return denied
        return await asyncio.to_thread(orders.list_orders)

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> JSONResponse:
        denied = require_demo_access(request)
        if denied is not None:
            return denied
        if not body.message.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": "empty_message",
                        "message": "Enter a message before sending.",
                    }
                },
            )
        try:
            result = await app.state.agent.chat(
                body.message,
                session_id=body.session_id,
                confirm_refund_order_id=body.confirm_refund_order_id,
            )
        except RefundConfirmationError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": "refund_confirmation_required",
                        "message": str(exc),
                    }
                },
            )
        except GatewayRequestError:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "code": "gateway_unavailable",
                        "message": "Tomato AI could not complete the request.",
                    }
                },
            )
        except AgentProtocolError:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "code": "invalid_gateway_response",
                        "message": "Tomato AI returned an invalid agent response.",
                    }
                },
            )
        return JSONResponse(content=result)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

