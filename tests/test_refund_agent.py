import json
from datetime import date, timedelta
from decimal import Decimal

import httpx
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.main import create_app as create_gateway_app
from app.models import Base
from app.rate_limiting import InMemoryRateLimiter
from examples.refund_agent.agent import (
    GatewayRequestError,
    RefundAgent,
    RefundConfirmationError,
    build_completion_url,
)
from examples.refund_agent.main import RefundAgentSettings, create_app
from examples.refund_agent.orders import (
    OrdersDatabase,
    evaluate_refund_eligibility,
)


def test_refund_policy_boundaries_reasons_and_missing_orders(tmp_path):
    database = OrdersDatabase(tmp_path / "orders.sqlite3")
    today = date(2026, 12, 27)
    database.initialize(today=today)

    eligible = database.check_refund_eligibility(
        "ord-1001", "damaged", today=today
    )
    old_order = database.check_refund_eligibility(
        "ORD-1002", "defective", today=today
    )
    unsupported_reason = database.check_refund_eligibility(
        "ORD-1001", "changed my mind", today=today
    )
    missing_order = database.check_refund_eligibility(
        "ORD-9999", "incorrect", today=today
    )
    boundary_order = {
        "delivered_at": (today - timedelta(days=30)).isoformat()
    }
    late_order = {
        "delivered_at": (today - timedelta(days=31)).isoformat()
    }
    future_order = {
        "delivered_at": (today + timedelta(days=1)).isoformat()
    }

    assert eligible["eligible"] is True
    assert eligible["days_since_delivery"] == 7
    assert old_order["eligible"] is False
    assert old_order["error_code"] == "outside_refund_window"
    assert unsupported_reason["error_code"] == "unsupported_reason"
    assert missing_order["error_code"] == "order_not_found"
    assert evaluate_refund_eligibility(
        boundary_order, "incorrect", today=today
    )["eligible"] is True
    assert evaluate_refund_eligibility(
        late_order, "damaged", today=today
    )["eligible"] is False
    assert evaluate_refund_eligibility(
        future_order, "defective", today=today
    )["error_code"] == "not_delivered"


def test_order_database_persists_state_and_refund_initiation_is_idempotent(
    tmp_path,
):
    path = tmp_path / "persistent-orders.sqlite3"
    database = OrdersDatabase(path)
    database.initialize()

    without_confirmation = database.initiate_refund(
        "ORD-1001", "damaged", customer_confirmed=False
    )
    assert without_confirmation["error_code"] == "confirmation_required"
    assert database.get_refund_status("ORD-1001")["refund_status"] == "not_requested"

    first = database.initiate_refund(
        "ORD-1001", "damaged", customer_confirmed=True
    )
    duplicate_without_new_confirmation = database.initiate_refund(
        "ORD-1001", "damaged", customer_confirmed=False
    )
    reopened = OrdersDatabase(path)
    reopened.initialize()
    persisted = reopened.get_refund_status("ORD-1001")

    assert first["initiated"] is True
    assert duplicate_without_new_confirmation["already_initiated"] is True
    assert duplicate_without_new_confirmation["refund_id"] == first["refund_id"]
    assert persisted["refund_status"] == "initiated"
    assert persisted["refund_id"] == first["refund_id"]


def test_reference_app_reads_tomato_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("TOMATO_GATEWAY_URL", "https://gateway.example/v1")
    monkeypatch.setenv("TOMATO_TEAM_API_KEY", "team-test-key")
    monkeypatch.setenv("TOMATO_AGENT_MODEL", "registered-gemini-model")
    monkeypatch.setenv(
        "TOMATO_REFUND_DB_PATH", str(tmp_path / "env-orders.sqlite3")
    )

    settings = RefundAgentSettings()

    assert settings.gateway_url == "https://gateway.example/v1"
    assert settings.team_api_key == "team-test-key"
    assert settings.agent_model == "registered-gemini-model"
    assert settings.refund_db_path == tmp_path / "env-orders.sqlite3"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://gateway.example", "https://gateway.example/v1/chat/completions"),
        ("https://gateway.example/", "https://gateway.example/v1/chat/completions"),
        ("https://gateway.example/v1", "https://gateway.example/v1/chat/completions"),
        (
            "https://gateway.example/v1/chat/completions",
            "https://gateway.example/v1/chat/completions",
        ),
    ],
)
def test_gateway_url_accepts_origin_api_base_and_completion_endpoint(
    base_url, expected
):
    assert build_completion_url(base_url) == expected


@pytest.mark.asyncio
async def test_gateway_failure_logs_safe_status_code_and_request_id(caplog, tmp_path):
    request_id = "7df28cac-2c01-4211-99bf-1238ed220ab7"
    customer_text = "private customer conversation"
    team_key = "do-not-log-team-key"

    def handler(_request):
        return httpx.Response(
            401,
            json={
                "error": {
                    "code": "invalid_api_key",
                    "message": f"rejected request containing {customer_text}",
                }
            },
            headers={"X-Request-ID": request_id},
        )

    database = OrdersDatabase(tmp_path / "diagnostic-orders.sqlite3")
    database.initialize()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as gateway_client:
        agent = RefundAgent(
            database,
            gateway_client,
            gateway_url="https://gateway.example",
            team_api_key=team_key,
        )
        with pytest.raises(GatewayRequestError):
            await agent.chat(customer_text)

    record = next(
        record
        for record in caplog.records
        if record.message.startswith("Tomato AI gateway request failed")
    )
    assert "upstream_http_status=401" in record.message
    assert "upstream_error_code=invalid_api_key" in record.message
    assert f"upstream_request_id={request_id}" in record.message
    assert "gateway_path=/v1/chat/completions" in record.message
    assert "error_type=HTTPStatusError" in record.message
    assert record.upstream_http_status == 401
    assert record.upstream_error_code == "invalid_api_key"
    assert record.upstream_request_id == request_id
    assert record.gateway_path == "/v1/chat/completions"
    assert customer_text not in caplog.text
    assert team_key not in caplog.text
    assert "rejected request containing" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "has_google_signature"),
    [("registered-groq-model", False), ("registered-gemini-model", True)],
)
async def test_agent_loop_preserves_tool_metadata_and_requires_confirmation(
    tmp_path, model, has_google_signature
):
    database = OrdersDatabase(tmp_path / f"{model}.sqlite3")
    database.initialize()
    gateway_calls = []
    signature = {"google": {"thought_signature": "keep-this-provider-metadata"}}

    def completion(message, *, tool_call=None):
        assistant_message = {"role": "assistant", **message}
        if tool_call is not None:
            if has_google_signature:
                tool_call["extra_content"] = signature
            assistant_message["tool_calls"] = [tool_call]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_message,
                        "finish_reason": "tool_calls" if tool_call else "stop",
                    }
                ]
            },
        )

    def handler(request):
        assert request.url == httpx.URL(
            "https://tomato.test/v1/chat/completions"
        )
        assert request.headers["Authorization"] == "Bearer team-demo-key"
        payload = json.loads(request.content)
        assert payload["model"] == model
        assert {tool["function"]["name"] for tool in payload["tools"]} == {
            "get_order_details",
            "check_refund_eligibility",
            "initiate_refund",
            "get_refund_status",
        }
        gateway_calls.append(payload)
        call_number = len(gateway_calls)
        if call_number == 1:
            return completion(
                {
                    "content": None,
                    **(
                        {"extra_content": signature}
                        if has_google_signature
                        else {}
                    ),
                },
                tool_call={
                    "id": "call-details",
                    "type": "function",
                    "function": {
                        "name": "get_order_details",
                        "arguments": '{"order_id":"ORD-1001"}',
                    },
                },
            )
        if call_number == 2:
            previous_assistant = payload["messages"][-2]
            previous_tool_result = payload["messages"][-1]
            if has_google_signature:
                assert (
                    previous_assistant["tool_calls"][0]["extra_content"]
                    == signature
                )
            else:
                assert (
                    previous_assistant["tool_calls"][0].get("extra_content")
                    is None
                )
            assert previous_tool_result["role"] == "tool"
            assert previous_tool_result["tool_call_id"] == "call-details"
            assert json.loads(previous_tool_result["content"])["found"] is True
            return completion(
                {"content": None},
                tool_call={
                    "id": "call-check",
                    "type": "function",
                    "function": {
                        "name": "check_refund_eligibility",
                        "arguments": (
                            '{"order_id":"ORD-1001","reason":"damaged"}'
                        ),
                    },
                },
            )
        if call_number == 3:
            previous_assistant = payload["messages"][-2]
            if has_google_signature:
                assert (
                    previous_assistant["tool_calls"][0]["extra_content"]
                    == signature
                )
            return completion(
                {
                    "content": (
                        "This order is eligible. Use the confirmation button "
                        "to authorize the refund."
                    )
                }
            )
        if call_number == 4:
            return completion(
                {"content": None},
                tool_call={
                    "id": "call-refund",
                    "type": "function",
                    "function": {
                        "name": "initiate_refund",
                        "arguments": (
                            '{"order_id":"ORD-1001","reason":"damaged"}'
                        ),
                    },
                },
            )
        if call_number == 5:
            refund_result = json.loads(payload["messages"][-1]["content"])
            assert refund_result["initiated"] is True
            return completion({"content": "Your refund was initiated."})
        if call_number == 6:
            return completion(
                {"content": None},
                tool_call={
                    "id": "call-duplicate",
                    "type": "function",
                    "function": {
                        "name": "initiate_refund",
                        "arguments": (
                            '{"order_id":"ORD-1001","reason":"damaged"}'
                        ),
                    },
                },
            )
        if call_number == 7:
            duplicate_result = json.loads(payload["messages"][-1]["content"])
            assert duplicate_result["already_initiated"] is True
            return completion(
                {"content": None},
                tool_call={
                    "id": "call-status",
                    "type": "function",
                    "function": {
                        "name": "get_refund_status",
                        "arguments": '{"order_id":"ORD-1001"}',
                    },
                },
            )
        status = json.loads(payload["messages"][-1]["content"])
        assert status["refund_status"] == "initiated"
        return completion({"content": "The existing refund is still initiated."})

    demo = create_app(
        database_path=tmp_path / f"app-{model}.sqlite3",
        gateway_url="https://tomato.test/v1",
        team_api_key="team-demo-key",
        demo_access_token="tomato-demo-2026",
        model=model,
        gateway_transport=httpx.MockTransport(handler),
    )
    async with demo.router.lifespan_context(demo):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=demo), base_url="http://demo.test"
        ) as client:
            index = await client.get("/")
            assert index.status_code == 200
            assert "Tomato AI Refund Agent" in index.text

            initial = await client.post(
                "/api/chat",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
                json={
                    "message": (
                        "My headphones order ORD-1001 arrived damaged."
                    )
                },
            )
            assert initial.status_code == 200
            session_id = initial.json()["session_id"]
            assert initial.json()["eligible_order_ids"] == ["ORD-1001"]
            assert initial.json()["tool_events"][0]["tool"] == "get_order_details"
            assert initial.json()["tool_events"][1]["result"]["eligible"] is True
            assert (
                demo.state.orders.get_refund_status("ORD-1001")["refund_status"]
                == "not_requested"
            )

            missing_confirmation = await client.post(
                "/api/chat",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
                json={
                    "session_id": session_id,
                    "message": "Yes, go ahead.",
                    "confirm_refund_order_id": "ORD-1001",
                },
            )
            assert missing_confirmation.status_code == 400
            assert (
                demo.state.orders.get_refund_status("ORD-1001")["refund_status"]
                == "not_requested"
            )

            confirmed = await client.post(
                "/api/chat",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
                json={
                    "session_id": session_id,
                    "message": "I confirm the refund for order ORD-1001.",
                    "confirm_refund_order_id": "ORD-1001",
                },
            )
            assert confirmed.status_code == 200
            refund_event = next(
                event
                for event in confirmed.json()["tool_events"]
                if event["tool"] == "initiate_refund"
            )
            refund_id = refund_event["result"]["refund_id"]
            assert refund_event["result"]["initiated"] is True

            duplicate = await client.post(
                "/api/chat",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
                json={
                    "session_id": session_id,
                    "message": "Please request the refund again for ORD-1001.",
                },
            )
            assert duplicate.status_code == 200
            duplicate_event = [
                event
                for event in duplicate.json()["tool_events"]
                if event["tool"] == "initiate_refund"
            ][-1]
            status_event = duplicate.json()["tool_events"][-1]
            assert duplicate_event["result"]["already_initiated"] is True
            assert duplicate_event["result"]["refund_id"] == refund_id
            assert status_event["tool"] == "get_refund_status"
            assert status_event["result"]["refund_status"] == "initiated"

            orders = await client.get(
                "/api/orders",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
            )
            assert orders.status_code == 200
            assert next(
                order for order in orders.json()
                if order["order_id"] == "ORD-1001"
            )["refund_id"] == refund_id

    assert len(gateway_calls) == 8


@pytest.mark.asyncio
async def test_agent_reports_nonexistent_order_without_refund_side_effect(tmp_path):
    database = OrdersDatabase(tmp_path / "missing.sqlite3")
    database.initialize()
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-missing",
                        "type": "function",
                        "function": {
                            "name": "get_order_details",
                            "arguments": '{"order_id":"ORD-9999"}',
                        },
                    }
                ],
            }
        else:
            result = json.loads(json.loads(request.content)["messages"][-1]["content"])
            assert result["error_code"] == "order_not_found"
            message = {
                "role": "assistant",
                "content": "I could not find that order.",
            }
        return httpx.Response(
            200, json={"choices": [{"index": 0, "message": message}]}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as gateway_client:
        agent = RefundAgent(
            database,
            gateway_client,
            gateway_url="https://tomato.test/v1",
            team_api_key="team-demo-key",
            model="auto",
        )
        result = await agent.chat("Look up order ORD-9999.")

    assert "could not find" in result["message"]["content"].lower()
    assert result["tool_events"][0]["result"]["found"] is False
    assert database.get_refund_status("ORD-1001")["refund_status"] == "not_requested"


@pytest.mark.asyncio
async def test_demo_access_token_protects_order_and_chat_apis(tmp_path):
    demo = create_app(
        database_path=tmp_path / "protected-demo.sqlite3",
        team_api_key="team-demo-key",
        demo_access_token="demo-access-secret",
    )
    async with demo.router.lifespan_context(demo):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=demo), base_url="http://demo.test"
        ) as client:
            hidden_orders = await client.get("/api/orders")
            hidden_chat = await client.post("/api/chat", json={"message": "hello"})
            visible_orders = await client.get(
                "/api/orders",
                headers={"X-Refund-Demo-Token": "demo-access-secret"},
            )

    assert hidden_orders.status_code == 401
    assert hidden_chat.status_code == 401
    assert visible_orders.status_code == 200


def test_refund_agent_default_token_is_the_public_evaluator_token(monkeypatch):
    monkeypatch.delenv("TOMATO_REFUND_DEMO_TOKEN", raising=False)
    settings = RefundAgentSettings(_env_file=None)
    assert settings.demo_access_token == "tomato-demo-2026"


@pytest.mark.asyncio
async def test_default_public_token_is_required_by_demo_apis(tmp_path, monkeypatch):
    monkeypatch.setenv("TOMATO_REFUND_DEMO_TOKEN", "tomato-demo-2026")
    demo = create_app(
        database_path=tmp_path / "default-token-demo.sqlite3",
        team_api_key="team-demo-key",
        demo_access_token="",
    )
    async with demo.router.lifespan_context(demo):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=demo), base_url="http://demo.test"
        ) as client:
            denied = await client.get("/api/orders")
            allowed = await client.get(
                "/api/orders",
                headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
            )

    assert denied.status_code == 401
    assert allowed.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "provider_name", "provider_host", "with_signature"),
    [
        ("demo-groq-model", "groq", "groq.test", False),
        ("demo-gemini-model", "gemini", "gemini.test", True),
    ],
)
async def test_refund_agent_calls_existing_gateway_for_each_registered_provider(
    tmp_path, model_id, provider_name, provider_host, with_signature
):
    gateway_db = tmp_path / f"gateway-{provider_name}.sqlite3"
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{gateway_db.as_posix()}",
        gateway_provider_name="groq",
        gateway_base_url="https://groq.test/v1",
        gateway_api_key="provider-key",
        gateway_client_api_key="gateway-team-key",
        gateway_default_model=model_id,
        gateway_model_metadata_json=json.dumps(
            [
                {
                    "model_id": "demo-groq-model",
                    "provider": "groq",
                    "provider_model_id": "upstream-groq-model",
                    "input_price_per_million_usd": 0,
                    "output_price_per_million_usd": 0,
                },
                {
                    "model_id": "demo-gemini-model",
                    "provider": "gemini",
                    "provider_model_id": "upstream-gemini-model",
                    "input_price_per_million_usd": 0,
                    "output_price_per_million_usd": 0,
                },
            ]
        ),
        gateway_max_retries=0,
        gateway_semantic_cache_enabled=False,
        gateway_usd_to_inr=Decimal("80"),
        gateway_budget_max_output_tokens=1024,
        gemini_base_url="https://gemini.test/v1beta/openai/",
        gemini_api_key="gemini-provider-key",
    )
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()

    provider_calls = 0
    thought_signature = {"google": {"thought_signature": "google-signature"}}

    def provider_handler(request):
        nonlocal provider_calls
        provider_calls += 1
        assert request.url.host == provider_host
        payload = json.loads(request.content)
        assert payload["model"] == (
            "upstream-groq-model"
            if provider_name == "groq"
            else "upstream-gemini-model"
        )
        if provider_calls == 1:
            tool_call = {
                "id": "call-gateway-roundtrip",
                "type": "function",
                "function": {
                    "name": "get_order_details",
                    "arguments": '{"order_id":"ORD-1001"}',
                },
            }
            if with_signature:
                tool_call["extra_content"] = thought_signature
            message = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
            finish_reason = "tool_calls"
        else:
            assistant_tool_message = payload["messages"][-2]
            tool_result = payload["messages"][-1]
            assert assistant_tool_message["tool_calls"][0]["id"] == (
                "call-gateway-roundtrip"
            )
            if with_signature:
                assert (
                    assistant_tool_message["tool_calls"][0]["extra_content"]
                    == thought_signature
                )
            assert tool_result["role"] == "tool"
            assert tool_result["tool_call_id"] == "call-gateway-roundtrip"
            assert json.loads(tool_result["content"])["order_id"] == "ORD-1001"
            message = {
                "role": "assistant",
                "content": "Order details came through the Tomato AI gateway.",
            }
            finish_reason = "stop"

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-refund-integration",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 6,
                },
            },
        )

    gateway = create_gateway_app(
        settings,
        upstream_transport=httpx.MockTransport(provider_handler),
        rate_limiter=InMemoryRateLimiter(),
    )
    refund_app = create_app(
        database_path=tmp_path / f"orders-{provider_name}.sqlite3",
        gateway_url="http://gateway.test/v1",
        team_api_key="gateway-team-key",
        demo_access_token="tomato-demo-2026",
        model=model_id,
        gateway_transport=httpx.ASGITransport(app=gateway),
    )
    async with gateway.router.lifespan_context(gateway):
        async with refund_app.router.lifespan_context(refund_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=refund_app),
                base_url="http://refund.test",
            ) as client:
                response = await client.post(
                    "/api/chat",
                    headers={"X-Refund-Demo-Token": "tomato-demo-2026"},
                    json={
                        "message": "Show me order ORD-1001."
                    },
                )

    assert response.status_code == 200, (
        f"response={response.text}; provider_calls={provider_calls}"
    )
    assert "came through the Tomato AI gateway" in response.json()["message"]["content"]
    assert provider_calls == 2
