import asyncio
import copy
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import httpx

from examples.refund_agent.orders import OrdersDatabase

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the support assistant for a mock shop.
Use the provided tools for order details, refund eligibility, and refund status.
The application, not you, decides refund eligibility. Never claim a refund was
initiated unless initiate_refund confirms it. For an eligible order, explain
the result and ask the customer to use the explicit confirmation button before
you call initiate_refund. Never call initiate_refund before that confirmation.
Do not invent orders, policy results, refund IDs, or payment outcomes.
"""

_REASON_ENUM = ["damaged", "defective", "incorrect"]
_ORDER_ID_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9-]{1,39}$")
_SAFE_ERROR_CODE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Look up a mock order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": (
                "Check the deterministic refund policy for a delivered order. "
                "Use exactly one reason category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string", "enum": _REASON_ENUM},
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "initiate_refund",
            "description": (
                "Initiate an eligible refund only after the customer used the "
                "explicit confirmation button."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string", "enum": _REASON_ENUM},
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_refund_status",
            "description": "Get the current refund status for an order.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
]


class RefundConfirmationError(ValueError):
    pass


class GatewayRequestError(RuntimeError):
    pass


class AgentProtocolError(RuntimeError):
    pass


@dataclass
class AgentSession:
    messages: list[dict[str, Any]] = field(
        default_factory=lambda: [{"role": "system", "content": SYSTEM_PROMPT}]
    )
    eligible_order_ids: set[str] = field(default_factory=set)
    confirmed_order_ids: set[str] = field(default_factory=set)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class RefundAgent:
    def __init__(
        self,
        orders: OrdersDatabase,
        gateway_client: httpx.AsyncClient,
        *,
        gateway_url: str,
        team_api_key: str,
        model: str = "auto",
        max_tool_rounds: int = 8,
    ) -> None:
        self.orders = orders
        self._gateway_client = gateway_client
        self._completion_url = build_completion_url(gateway_url)
        self._gateway_path = urlsplit(self._completion_url).path
        self._team_api_key = team_api_key
        self._model = model
        self._max_tool_rounds = max_tool_rounds
        self._sessions: dict[UUID, AgentSession] = {}

    async def chat(
        self,
        message: str,
        *,
        session_id: UUID | None = None,
        confirm_refund_order_id: str | None = None,
    ) -> dict[str, Any]:
        session_id = session_id or uuid4()
        session = self._sessions.setdefault(session_id, AgentSession())
        async with session.lock:
            if confirm_refund_order_id is not None:
                order_id = _normalize_order_id(confirm_refund_order_id)
                if order_id not in session.eligible_order_ids:
                    raise RefundConfirmationError(
                        "Check eligibility for this order before confirming a refund."
                    )
                expected = f"I confirm the refund for order {order_id}."
                if message.strip().casefold() != expected.casefold():
                    raise RefundConfirmationError(
                        "The confirmation message must match the selected order."
                    )
                session.confirmed_order_ids.add(order_id)

            session.messages.append({"role": "user", "content": message})
            for _ in range(self._max_tool_rounds):
                response = await self._request_completion(session.messages)
                choice = _first_choice(response)
                assistant_message = choice.get("message")
                if not isinstance(assistant_message, dict):
                    raise AgentProtocolError("Gateway returned no assistant message")

                tool_calls = assistant_message.get("tool_calls") or []
                session.messages.append(copy.deepcopy(assistant_message))
                if not tool_calls:
                    content = assistant_message.get("content")
                    return {
                        "session_id": str(session_id),
                        "message": {
                            "role": "assistant",
                            "content": content if isinstance(content, str) else "",
                        },
                        "history": _visible_history(session.messages),
                        "tool_events": copy.deepcopy(session.tool_events),
                        "eligible_order_ids": sorted(session.eligible_order_ids),
                    }

                if not isinstance(tool_calls, list):
                    raise AgentProtocolError("Gateway returned invalid tool calls")
                for tool_call in tool_calls:
                    result = await self._execute_tool(session, tool_call)
                    session.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": result["tool_call_id"],
                            "name": result["tool"],
                            "content": json.dumps(
                                result["result"], separators=(",", ":")
                            ),
                        }
                    )
                    session.tool_events.append(
                        {
                            "tool": result["tool"],
                            "arguments": result["arguments"],
                            "result": result["result"],
                        }
                    )

        raise AgentProtocolError("Agent exceeded the tool-call round limit")

    async def _request_completion(
        self, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not self._team_api_key:
            logger.error(
                "Tomato AI gateway request is not configured",
                extra={
                    "upstream_http_status": None,
                    "upstream_error_code": "missing_team_api_key",
                    "upstream_request_id": None,
                    "gateway_path": self._gateway_path,
                },
            )
            raise GatewayRequestError("A Tomato AI team API key is required")
        response: httpx.Response | None = None
        try:
            response = await self._gateway_client.post(
                self._completion_url,
                headers={"Authorization": f"Bearer {self._team_api_key}"},
                json={
                    "model": self._model,
                    "messages": messages,
                    "tools": copy.deepcopy(TOOLS),
                    "tool_choice": "auto",
                    "temperature": 0.2,
                    "max_tokens": 500,
                },
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                response = exc.response
            status = response.status_code if response is not None else None
            error_code = (
                _response_error_code(response)
                if isinstance(exc, httpx.HTTPStatusError) and response is not None
                else (
                    "invalid_gateway_json"
                    if response is not None
                    else "gateway_transport_error"
                )
            )
            logger.warning(
                (
                    "Tomato AI gateway request failed "
                    "(upstream_http_status=%s upstream_error_code=%s "
                    "upstream_request_id=%s gateway_path=%s error_type=%s)"
                ),
                status if status is not None else "none",
                error_code,
                (
                    _safe_request_id(response.headers.get("x-request-id"))
                    if response is not None
                    else None
                )
                or "none",
                self._gateway_path,
                type(exc).__name__,
                extra={
                    "upstream_http_status": status,
                    "upstream_error_code": error_code,
                    "upstream_request_id": (
                        _safe_request_id(response.headers.get("x-request-id"))
                        if response is not None
                        else None
                    ),
                    "gateway_path": self._gateway_path,
                    "error_type": type(exc).__name__,
                },
            )
            raise GatewayRequestError(
                "Tomato AI gateway request failed"
            ) from exc
        if not isinstance(payload, dict):
            raise AgentProtocolError("Gateway returned an invalid completion")
        return payload

    async def _execute_tool(
        self, session: AgentSession, tool_call: Any
    ) -> dict[str, Any]:
        if not isinstance(tool_call, dict):
            raise AgentProtocolError("Gateway returned an invalid tool call")
        tool_call_id = tool_call.get("id")
        if not isinstance(tool_call_id, str) or not tool_call_id:
            raise AgentProtocolError("Gateway tool call is missing its ID")
        function = tool_call.get("function")
        if not isinstance(function, dict):
            raise AgentProtocolError("Gateway tool call is missing its function")
        name = function.get("name")
        if not isinstance(name, str):
            raise AgentProtocolError("Gateway tool call has an invalid function name")
        arguments = _parse_arguments(function.get("arguments"))
        result = await self._invoke_tool(session, name, arguments)
        return {
            "tool_call_id": tool_call_id,
            "tool": name,
            "arguments": arguments,
            "result": result,
        }

    async def _invoke_tool(
        self, session: AgentSession, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if name not in {
            "get_order_details",
            "check_refund_eligibility",
            "initiate_refund",
            "get_refund_status",
        }:
            return {"error_code": "unknown_tool", "message": "Unknown tool."}

        try:
            order_id = _normalize_order_id(arguments.get("order_id"))
        except ValueError:
            return {
                "error_code": "invalid_order_id",
                "message": "A valid order ID is required.",
            }

        if name == "get_order_details":
            order = await asyncio.to_thread(
                self.orders.get_order_details, order_id
            )
            if order is None:
                return {
                    "found": False,
                    "error_code": "order_not_found",
                    "message": "No order exists with that ID.",
                }
            return {"found": True, **order}

        if name == "get_refund_status":
            return await asyncio.to_thread(
                self.orders.get_refund_status, order_id
            )

        reason = arguments.get("reason")
        if not isinstance(reason, str):
            return {
                "error_code": "unsupported_reason",
                "message": "A reason category is required.",
            }

        if name == "check_refund_eligibility":
            result = await asyncio.to_thread(
                self.orders.check_refund_eligibility, order_id, reason
            )
            if result.get("eligible"):
                session.eligible_order_ids.add(order_id)
            else:
                session.eligible_order_ids.discard(order_id)
                session.confirmed_order_ids.discard(order_id)
            return result

        result = await asyncio.to_thread(
            self.orders.initiate_refund,
            order_id,
            reason,
            customer_confirmed=order_id in session.confirmed_order_ids,
        )
        if result.get("initiated") or result.get("already_initiated"):
            session.eligible_order_ids.discard(order_id)
        return result


def _first_choice(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise AgentProtocolError("Gateway returned no completion choice")
    return choices[0]


def build_completion_url(gateway_url: str) -> str:
    try:
        parsed = urlsplit(gateway_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "TOMATO_GATEWAY_URL must be an absolute HTTP or HTTPS URL"
        ) from exc

    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        completion_path = path
    else:
        if not re.search(r"/v\d+$", path):
            path = f"{path}/v1"
        completion_path = f"{path}/chat/completions"
    return urlunsplit(
        (parsed.scheme, parsed.netloc, completion_path, parsed.query, "")
    )


def _response_error_code(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return "upstream_http_error"
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, str) and _SAFE_ERROR_CODE.fullmatch(code):
        return code
    return "upstream_http_error"


def _safe_request_id(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return str(UUID(value))
    except (ValueError, AttributeError):
        return None


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        arguments = json.loads(value)
    except ValueError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


def _normalize_order_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("order ID must be a string")
    order_id = value.strip().upper()
    if not _ORDER_ID_PATTERN.fullmatch(order_id):
        raise ValueError("invalid order ID")
    return order_id


def _visible_history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    visible = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            visible.append({"role": role, "content": content})
    return visible
