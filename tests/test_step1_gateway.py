"""Offline tests for the Step 1 gateway.

Smoke test with a running gateway and configured provider:
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dev-ignored")
    print(client.chat.completions.create(model="ignored", messages=[{"role": "user", "content": "Hi"}]))
"""

import json
from decimal import Decimal

import httpx
import pytest
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.auth import ensure_legacy_team, hash_api_key, resolve_api_key
from app.config import Settings
from app.database import normalize_database_url
from app.main import create_app
from app.models import ApiKey, Base, Team
from app.providers.openai_compat import _normalize_gemini_sse
from app.rate_limiting import InMemoryRateLimiter


class FragmentedSSEStream(httpx.AsyncByteStream):
    def __init__(self, content: bytes, fragment_size: int = 7) -> None:
        self._content = content
        self._fragment_size = fragment_size

    async def __aiter__(self):
        for offset in range(0, len(self._content), self._fragment_size):
            yield self._content[offset : offset + self._fragment_size]

    async def aclose(self) -> None:
        return None


def test_neon_database_url_uses_asyncpg_tls_and_pooler_safe_caches() -> None:
    url, connect_args = normalize_database_url(
        "postgresql://user:password@ep-example-pooler.neon.tech/db"
        "?sslmode=require&channel_binding=require"
    )
    assert url.drivername == "postgresql+asyncpg"
    assert url.query["prepared_statement_cache_size"] == "0"
    assert "sslmode" not in url.query
    assert "channel_binding" not in url.query
    assert connect_args == {"ssl": "require", "statement_cache_size": 0}


@pytest.fixture
def settings(tmp_path) -> Settings:
    database_path = (tmp_path / "gateway.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="test-key",
        gateway_client_api_key="test-client-key",
        gateway_default_model="test-model",
        gateway_model_metadata_json=json.dumps(
            [
                {
                    "model_id": "test-model",
                    "provider": "groq",
                    "provider_model_id": "test-model",
                    "input_price_per_million_usd": 0,
                    "output_price_per_million_usd": 0,
                },
                {
                    "model_id": "openai/gpt-oss-120b",
                    "provider": "groq",
                    "input_price_per_million_usd": 0.15,
                    "output_price_per_million_usd": 0.6,
                },
                {
                    "model_id": "gemini-3.5-flash-lite",
                    "provider": "gemini",
                    "input_price_per_million_usd": 0.1,
                    "output_price_per_million_usd": 0.4,
                },
            ]
        ),
        gemini_api_key="gemini-test-key",
        gateway_eval_enabled=False,
        gateway_semantic_cache_enabled=False,
    )


async def prepare_test_database(settings: Settings) -> None:
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def request_gateway(
    settings: Settings,
    handler,
    method: str = "POST",
    url: str = "/v1/chat/completions",
    **kwargs,
):
    await prepare_test_database(settings)
    kwargs.setdefault("headers", {"Authorization": "Bearer test-client-key"})
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=InMemoryRateLimiter(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(method, url, **kwargs)


@pytest.mark.asyncio
async def test_non_streaming_completion_forwards_payload_and_headers(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.headers["Content-Type"] == "application/json"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json=completion)

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}], "future_sdk_field": True},
    )
    assert response.status_code == 200
    assert response.json() == completion
    assert response.headers["X-Tomato-Provider"] == "groq"

    engine = create_async_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        legacy_context = await resolve_api_key(session_factory, "test-client-key")
        assert legacy_context is not None
        async with session_factory() as session:
            legacy_team = await session.get(Team, legacy_context.team_id)
            assert legacy_team is not None
            assert legacy_team.slug == "legacy-default"
            legacy_key = await session.get(ApiKey, legacy_context.api_key_id)
            assert legacy_key is not None
            assert legacy_key.key_hash == hash_api_key("test-client-key")
            assert legacy_key.key_hash != "test-client-key"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_gateway_landing_page_links_docs_dashboard_and_configured_refund_agent(
    settings: Settings,
) -> None:
    configured = settings.model_copy(
        update={"refund_agent_url": "https://refund-demo.example.test/"}
    )
    response = await request_gateway(
        configured,
        lambda _request: httpx.Response(500),
        method="GET",
        url="/",
    )

    assert response.status_code == 200
    assert 'href="/docs"' in response.text
    assert 'href="/observability"' in response.text
    assert 'data-refund-agent-url="https://refund-demo.example.test/"' in response.text
    assert 'removeAttribute("aria-disabled")' in response.text


@pytest.mark.asyncio
async def test_gateway_landing_page_does_not_render_invalid_refund_agent_url(
    settings: Settings,
) -> None:
    configured = settings.model_copy(
        update={"refund_agent_url": "javascript:alert(1)"}
    )
    response = await request_gateway(
        configured,
        lambda _request: httpx.Response(500),
        method="GET",
        url="/",
    )

    assert response.status_code == 200
    assert 'href="javascript:alert(1)"' not in response.text
    assert 'aria-disabled="true"' in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-key"}, {"Authorization": "Basic test-client-key"}],
)
async def test_chat_completions_reject_missing_or_invalid_client_key(
    settings: Settings, headers: dict[str, str]
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        pytest.fail("Unauthenticated request reached the provider")

    response = await request_gateway(
        settings,
        upstream,
        headers=headers,
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_chat_completions_reject_without_configured_legacy_key(tmp_path) -> None:
    database_path = (tmp_path / "gateway.db").as_posix()
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_client_api_key="",
        gateway_eval_enabled=False,
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        pytest.fail("Request reached the provider without configured gateway authentication")

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_gemini_model_routes_to_gemini_compatible_endpoint(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-gemini",
        "object": "chat.completion",
        "created": 4,
        "model": "gemini-3.5-flash-lite",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}],
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        assert request.headers["Authorization"] == "Bearer gemini-test-key"
        assert json.loads(request.content)["model"] == "gemini-3.5-flash-lite"
        return httpx.Response(200, json=completion)

    response = await request_gateway(
        settings,
        upstream,
        json={
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"
    assert response.json() == completion


@pytest.mark.asyncio
async def test_gemini_streaming_tool_call_uses_gemini_route(settings: Settings) -> None:
    stream_events = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_lookup",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{\"q\":"},
                                "extra_content": {
                                    "google": {"thought_signature": "sig_lookup"}
                                },
                            },
                            {
                                "id": "call_weather",
                                "type": "function",
                                "function": {"name": "weather", "arguments": "{\"city\":"},
                                "extra_content": {
                                    "google": {"thought_signature": "sig_weather"}
                                },
                            },
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"id": "call_lookup", "function": {"arguments": "\"tea\"}"}},
                            {"id": "call_weather", "function": {"arguments": "\"Pune\"}"}},
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    wire_data = "".join(
        f"data: {json.dumps(event)}\r\n\r\n" for event in stream_events
    ) + "data: [DONE]\r\n\r\n"

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["tools"][0]["function"]["name"] == "lookup"
        return httpx.Response(
            200,
            stream=FragmentedSSEStream(wire_data.encode("utf-8")),
            headers={"content-type": "text/event-stream"},
        )

    response = await request_gateway(
        settings,
        upstream,
        json={
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Use lookup"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"
    frames = [frame for frame in response.text.split("\n\n") if frame.strip()]
    chunks = []
    for frame in frames:
        if frame.startswith("data:"):
            data = frame.removeprefix("data: ").strip()
            chunks.append("[DONE]" if data == "[DONE]" else json.loads(data))
    assert chunks[-1] == "[DONE]"
    first_tool_calls = chunks[0]["choices"][0]["delta"]["tool_calls"]
    second_tool_calls = chunks[1]["choices"][0]["delta"]["tool_calls"]
    assert [call["index"] for call in first_tool_calls] == [0, 1]
    assert [call["index"] for call in second_tool_calls] == [0, 1]
    assert first_tool_calls[0]["id"] == "call_lookup"
    assert (
        first_tool_calls[0]["function"]["arguments"]
        + second_tool_calls[0]["function"]["arguments"]
        == "{\"q\":\"tea\"}"
    )
    assert (
        first_tool_calls[1]["function"]["arguments"]
        + second_tool_calls[1]["function"]["arguments"]
        == "{\"city\":\"Pune\"}"
    )
    assert first_tool_calls[0]["extra_content"]["google"]["thought_signature"] == "sig_lookup"
    assert first_tool_calls[1]["extra_content"]["google"]["thought_signature"] == "sig_weather"
    assert chunks[2]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
async def test_gemini_sse_emits_each_complete_event_incrementally() -> None:
    event = {
        "choices": [
            {"index": 0, "delta": {"content": "partial"}, "finish_reason": None}
        ]
    }

    async def source():
        yield f"data: {json.dumps(event)}\n\n"
        raise AssertionError("Normalizer read beyond the first complete event")

    normalized = _normalize_gemini_sse(source())
    first_event = await normalized.__anext__()
    await normalized.aclose()
    assert json.loads(first_event.removeprefix("data: ").strip()) == event


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "unregistered-model"])
async def test_unknown_and_auto_models_use_configured_default_route(
    settings: Settings, model: str
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://provider.test/v1/chat/completions"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={"model": "test-model", "choices": []})

    response = await request_gateway(
        settings,
        upstream,
        json={"model": model, "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "groq"


@pytest.mark.asyncio
async def test_auto_uses_gemini_when_configured_as_default_route(settings: Settings) -> None:
    settings = settings.model_copy(
        update={
            "gateway_provider_name": "gemini",
            "gateway_default_model": "gemini-3.5-flash-lite",
            "gateway_model_metadata_json": json.dumps(
                [
                    {
                        "model_id": "gemini-3.5-flash-lite",
                        "provider": "gemini",
                        "input_price_per_million_usd": 0.1,
                        "output_price_per_million_usd": 0.4,
                    }
                ]
            ),
        }
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        assert json.loads(request.content)["model"] == "gemini-3.5-flash-lite"
        return httpx.Response(200, json={"model": "gemini-3.5-flash-lite", "choices": []})

    response = await request_gateway(
        settings,
        upstream,
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"


@pytest.mark.asyncio
async def test_eval_provider_registry_is_opt_in(settings: Settings) -> None:
    disabled = await request_gateway(
        settings,
        lambda request: pytest.fail("Eval endpoint should not call an upstream"),
        method="GET",
        url="/api/eval/providers",
    )
    assert disabled.status_code == 404
    disabled_team = await request_gateway(
        settings,
        lambda request: pytest.fail("Disabled eval endpoint should not call an upstream"),
        method="POST",
        url="/api/eval/team",
        json={},
    )
    assert disabled_team.status_code == 404

    enabled_settings = settings.model_copy(update={"gateway_eval_enabled": True})
    enabled = await request_gateway(
        enabled_settings,
        lambda request: pytest.fail("Eval endpoint should not call an upstream"),
        method="GET",
        url="/api/eval/providers",
    )
    assert enabled.status_code == 200
    assert enabled.json() == {"providers": ["groq", "gemini"]}


@pytest.mark.asyncio
async def test_eval_team_defaults_and_persists_only_hashed_api_key(settings: Settings) -> None:
    settings = settings.model_copy(update={"gateway_eval_enabled": True})
    response = await request_gateway(
        settings,
        lambda request: pytest.fail("Team creation should not call a provider"),
        method="POST",
        url="/api/eval/team",
    )
    assert response.status_code == 200
    assert set(response.json()) == {"api_key"}
    raw_key = response.json()["api_key"]
    assert raw_key.startswith("tomato_")

    engine = create_async_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            record = await session.scalar(
                select(ApiKey).where(ApiKey.key_hash == hash_api_key(raw_key))
            )
            assert record is not None
            assert record.key_hash != raw_key
            assert record.rpm_limit == 60
            assert record.is_active is True
            team = await session.get(Team, record.team_id)
            assert team is not None
            assert team.routing_policy == "cheapest"
            assert team.budget_inr == Decimal("100.00")
            assert team.token_budget == 100_000
            assert team.blocked_topics == []
            keys_for_team = await session.scalars(
                select(ApiKey).where(ApiKey.team_id == team.id)
            )
            assert len(list(keys_for_team)) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_team_api_key_authentication_persists_across_app_lifespans(
    settings: Settings,
) -> None:
    settings = settings.model_copy(update={"gateway_eval_enabled": True})
    created = await request_gateway(
        settings,
        lambda request: pytest.fail("Team creation should not call a provider"),
        method="POST",
        url="/api/eval/team",
        json={"rpm": 23, "budget_inr": 45, "blocked_topics": ["spam"]},
    )
    raw_key = created.json()["api_key"]

    def upstream(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={"model": "test-model", "choices": []})

    completion = await request_gateway(
        settings,
        upstream,
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert completion.status_code == 200

    engine = create_async_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        context = await resolve_api_key(session_factory, raw_key)
        assert context is not None
        assert context.rpm_limit == 23
        assert context.budget_inr == Decimal("45.00")
        assert context.blocked_topics == ("spam",)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_key_rotation_deactivates_previous_key(settings: Settings) -> None:
    await request_gateway(
        settings,
        lambda request: pytest.fail("Health check should not call an upstream"),
        method="GET",
        url="/health",
    )
    engine = create_async_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        await ensure_legacy_team(session_factory, "rotated-client-key")
        assert await resolve_api_key(session_factory, "test-client-key") is None
        assert await resolve_api_key(session_factory, "rotated-client-key") is not None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_team_keys_are_isolated_and_inactive_keys_are_rejected(
    settings: Settings,
) -> None:
    settings = settings.model_copy(update={"gateway_eval_enabled": True})
    keys = []
    for request_body in (
        {"routing_policy": "cheapest", "blocked_topics": ["one"]},
        {"routing_policy": "fastest", "blocked_topics": ["two"]},
        {"routing_policy": "best_quality", "blocked_topics": ["three"]},
    ):
        created = await request_gateway(
            settings,
            lambda request: pytest.fail("Team creation should not call a provider"),
            method="POST",
            url="/api/eval/team",
            json=request_body,
        )
        assert created.status_code == 200
        keys.append(created.json()["api_key"])

    engine = create_async_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        first = await resolve_api_key(session_factory, keys[0])
        second = await resolve_api_key(session_factory, keys[1])
        third = await resolve_api_key(session_factory, keys[2])
        assert first is not None and second is not None and third is not None
        assert first.team_id != second.team_id
        assert second.team_id != third.team_id
        assert first.routing_policy == "cheapest"
        assert second.routing_policy == "fastest"
        assert third.routing_policy == "best_quality"
        assert first.blocked_topics == ("one",)
        assert second.blocked_topics == ("two",)
        assert third.blocked_topics == ("three",)

        async with session_factory() as session:
            stored_key = await session.scalar(
                select(ApiKey).where(ApiKey.key_hash == hash_api_key(keys[0]))
            )
            assert stored_key is not None
            stored_key.is_active = False
            await session.commit()
    finally:
        await engine.dispose()

    invalid_response = await request_gateway(
        settings,
        lambda request: pytest.fail("Invalid key reached a provider"),
        headers={"Authorization": "Bearer invalid-key"},
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    inactive_response = await request_gateway(
        settings,
        lambda request: pytest.fail("Inactive key reached a provider"),
        headers={"Authorization": f"Bearer {keys[0]}"},
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert invalid_response.status_code == 401
    assert inactive_response.status_code == 401


@pytest.mark.asyncio
async def test_non_streaming_tool_calls_are_preserved(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "created": 2,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    response = await request_gateway(
        settings,
        lambda request: httpx.Response(200, json=completion),
        json={"messages": [{"role": "user", "content": "Use lookup"}]},
    )
    assert response.json() == completion


@pytest.mark.asyncio
async def test_official_async_openai_sdk_works_with_gateway_base_url(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-sdk",
        "object": "chat.completion",
        "created": 3,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Tomato"},
                "finish_reason": "stop",
            }
        ],
    }
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=completion)
        ),
        rate_limiter=InMemoryRateLimiter(),
    )
    await prepare_test_database(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as http_client:
            async with AsyncOpenAI(
                base_url="http://gateway.test/v1",
                api_key="test-client-key",
                http_client=http_client,
            ) as client:
                result = await client.chat.completions.create(
                    model="test-model", messages=[{"role": "user", "content": "Hi"}]
                )
    assert result.choices[0].message.content == "Hello from Tomato"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider_name", "provider_url"),
    [
        ("openai/gpt-oss-120b", "groq", "https://provider.test/v1/chat/completions"),
        (
            "gemini-3.5-flash-lite",
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
    ],
)
async def test_tool_call_result_round_trip_for_each_provider(
    settings: Settings, model: str, provider_name: str, provider_url: str
) -> None:
    tool_call = {
        "id": "call_round_trip",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{\"item\":\"tea\"}"},
    }
    if provider_name == "gemini":
        tool_call["extra_content"] = {
            "google": {"thought_signature": "preserve-this-signature"}
        }
    request_count = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        assert str(request.url) == provider_url
        payload = json.loads(request.content)
        assert payload["model"] == model
        if request_count == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-tool",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "tool_calls": [tool_call]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        assistant_message = payload["messages"][-2]
        tool_result = payload["messages"][-1]
        forwarded_call = assistant_message["tool_calls"][0]
        assert forwarded_call["id"] == "call_round_trip"
        assert forwarded_call["function"]["arguments"] == "{\"item\":\"tea\"}"
        assert tool_result["role"] == "tool"
        assert tool_result["tool_call_id"] == "call_round_trip"
        if provider_name == "gemini":
            assert (
                forwarded_call["extra_content"]["google"]["thought_signature"]
                == "preserve-this-signature"
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-final",
                "object": "chat.completion",
                "created": 2,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Tea lookup complete"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    await prepare_test_database(settings)
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(upstream),
        rate_limiter=InMemoryRateLimiter(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client:
            headers = {"Authorization": "Bearer test-client-key"}
            initial = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Look up tea"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "parameters": {"type": "object"},
                            },
                        }
                    ],
                },
            )
            assert initial.status_code == 200
            assistant_tool_call = initial.json()["choices"][0]["message"]["tool_calls"][0]
            final = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {"role": "user", "content": "Look up tea"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [assistant_tool_call],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_round_trip",
                            "content": "Tea details",
                        },
                    ],
                },
            )
    assert final.status_code == 200
    assert final.json()["choices"][0]["message"]["content"] == "Tea lookup complete"
    assert request_count == 2


@pytest.mark.asyncio
async def test_streaming_forwards_sse_tool_call_delta_and_done(settings: Settings) -> None:
    stream = (
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Use lookup"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert '"tool_calls"' in response.text
    assert '"finish_reason":"tool_calls"' in response.text
    assert "data: [DONE]" in response.text
    assert response.text == stream


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500])
async def test_upstream_errors_preserve_status_and_openai_shape(settings: Settings, status_code: int) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"message": "provider busy", "type": "rate_limit_error", "code": "busy"}},
        )

    response = await request_gateway(
        settings, upstream, json={"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert response.status_code == status_code
    assert response.json() == {
        "error": {"message": "provider busy", "type": "rate_limit_error", "code": "busy"}
    }


@pytest.mark.asyncio
async def test_streaming_upstream_error_is_returned_before_stream_starts(settings: Settings) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert response.status_code == 429
    assert response.json() == {
        "error": {"message": "slow down", "type": "upstream_error", "code": None}
    }


@pytest.mark.asyncio
async def test_plain_text_upstream_error_is_structured(settings: Settings) -> None:
    response = await request_gateway(
        settings,
        lambda request: httpx.Response(502, text="provider unavailable"),
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 502
    assert response.json() == {
        "error": {
            "message": "provider unavailable",
            "type": "upstream_error",
            "code": None,
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_type", "expected_status"),
    [(httpx.ConnectError, 502), (httpx.ReadTimeout, 504)],
)
async def test_provider_transport_errors_map_to_gateway_status(
    settings: Settings, exception_type: type[httpx.HTTPError], expected_status: int
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        raise exception_type("provider connection failed", request=request)

    response = await request_gateway(
        settings, upstream, json={"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert response.status_code == expected_status
    assert response.json()["error"]["type"] in {"upstream_error", "upstream_timeout"}
