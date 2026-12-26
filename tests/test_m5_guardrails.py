import json
from decimal import Decimal
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.guardrails import (
    GuardrailMetrics,
    Guardrails,
    InvalidResponseFormat,
    StructuredOutputValidator,
)
from app.main import create_app
from app.models import Base, SemanticCacheEntry, Team, UsageRecord
from app.rate_limiting import InMemoryRateLimiter
from app.semantic_cache import CacheEligibility


MODEL_METADATA = [
    {
        "model_id": "test-model",
        "provider": "groq",
        "provider_model_id": "upstream-test-model",
        "input_price_per_million_usd": 1,
        "output_price_per_million_usd": 2,
        "initial_latency_ms": 100,
        "quality_score": 0.5,
    }
]


@pytest.fixture
def settings(tmp_path):
    database_path = (tmp_path / "m5.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="provider-secret",
        gateway_client_api_key="m5-client-key",
        gateway_default_model="test-model",
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
        gateway_max_retries=0,
        gateway_usd_to_inr=Decimal("80"),
        gateway_budget_max_output_tokens=16,
        gateway_semantic_cache_enabled=False,
        gateway_eval_enabled=True,
        gemini_api_key="gemini-embedding-key",
        gemini_embedding_dimensions=3,
    )


def completion_response(content="ok"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-m5",
            "object": "chat.completion",
            "created": 100,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        },
    )


async def open_gateway(settings, handler):
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=InMemoryRateLimiter(),
    )
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    )
    return app, context, client


async def close_gateway(context, client):
    await client.aclose()
    await context.__aexit__(None, None, None)


def user_payload(text, **kwargs):
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": text}],
        **kwargs,
    }


async def post_completion(client, text="hello", *, key="m5-client-key", **kwargs):
    return await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=user_payload(text, **kwargs),
    )


def test_redacts_indian_pii_and_preserves_non_pii_numbers():
    guardrails = Guardrails()
    value = (
        "Call +91 98765 43210, email jane.doe@example.com, Aadhaar "
        "2345 6789 0123, PAN ABCDE1234F. Ref 12345, code 1234567890."
    )
    redacted, counts = guardrails.redact_text(value)
    assert redacted == (
        "Call [PHONE], email [EMAIL], Aadhaar [AADHAAR], PAN [PAN]. "
        "Ref 12345, code 1234567890."
    )
    assert counts == {"PHONE": 1, "EMAIL": 1, "AADHAAR": 1, "PAN": 1}
    numeric_email, email_counts = guardrails.redact_text("9876543210@example.com")
    assert numeric_email == "[EMAIL]"
    assert email_counts["EMAIL"] == 1
    assert email_counts["PHONE"] == 0


def test_blocked_topics_normalize_case_and_boundaries():
    guardrails = Guardrails()
    assert guardrails.contains_blocked_topic(
        {"messages": [{"content": "Please discuss  NUCLEAR   weapons."}]},
        ("nuclear weapons",),
    )
    assert not guardrails.contains_blocked_topic(
        {"messages": [{"content": "A nonnuclear weapons platform"}]},
        ("nuclear weapons",),
    )


def test_structured_validator_supports_json_object_and_schema():
    object_validator = StructuredOutputValidator.from_response_format(
        {"type": "json_object"}
    )
    schema_validator = StructuredOutputValidator.from_response_format(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        }
    )
    response = {
        "choices": [
            {"message": {"content": '{"answer":"yes"}'}}
        ]
    }
    assert object_validator is not None and object_validator.validate_response(response)
    assert schema_validator is not None and schema_validator.validate_response(response)
    assert not schema_validator.validate_response(
        {"choices": [{"message": {"content": '{"answer": 42}'}}]}
    )
    with pytest.raises(InvalidResponseFormat):
        StructuredOutputValidator.from_response_format(
            {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "invalid-type"}},
            }
        )


def test_cache_compatibility_includes_schema_and_guardrail_version():
    eligibility = CacheEligibility("test-model")
    schema = {
        "type": "json_schema",
        "json_schema": {"name": "result", "schema": {"type": "object"}},
    }
    request = eligibility.evaluate(
        team_id=UUID("00000000-0000-0000-0000-000000000001"),
        policy="cheapest",
        payload=user_payload("hello", response_format=schema),
    )
    assert request is not None
    assert request.generation_params["response_format"] == schema
    assert request.generation_params["_guardrail_version"] == "m5-v1"


@pytest.mark.asyncio
async def test_completion_redacts_request_before_provider_and_blocks_team_topic(
    settings, caplog
):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        return completion_response()

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await post_completion(
            client,
            "Call +91 98765 43210 and email jane.doe@example.com",
        )
        assert response.status_code == 200
        assert "[PHONE]" in seen[0]["messages"][0]["content"]
        assert "[EMAIL]" in seen[0]["messages"][0]["content"]
        assert "+91 98765 43210" not in seen[0]["messages"][0]["content"]
        assert "+91 98765 43210" not in caplog.text
        assert "jane.doe@example.com" not in caplog.text

        async with app.state.session_factory() as session:
            team = await session.scalar(
                select(Team).where(Team.slug == "legacy-default")
            )
            team.blocked_topics = ["restricted subject"]
            await session.commit()

        blocked = await post_completion(client, "Tell me about RESTRICTED   SUBJECT.")
        assert blocked.status_code == 400
        assert blocked.json()["error"]["code"] == "blocked_topic"
        assert len(seen) == 1
        assert app.state.guardrail_metrics.blocked_requests == 1
        assert app.state.guardrail_metrics.redaction_counts["PHONE"] == 1
        assert app.state.guardrail_metrics.redaction_counts["EMAIL"] == 1
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_blocked_topics_are_isolated_per_team(settings):
    def handler(request):
        return completion_response()

    app, context, client = await open_gateway(settings, handler)
    try:
        async with app.state.session_factory() as session:
            legacy = await session.scalar(
                select(Team).where(Team.slug == "legacy-default")
            )
            legacy.blocked_topics = ["private topic"]
            await session.commit()

        created = await client.post(
            "/api/eval/team",
            headers={"Authorization": "Bearer m5-client-key"},
            json={"blocked_topics": []},
        )
        assert created.status_code == 200
        new_key = created.json()["api_key"]
        legacy_response = await post_completion(client, "private topic")
        new_team_response = await post_completion(
            client, "private topic", key=new_key
        )
        assert legacy_response.status_code == 400
        assert new_team_response.status_code == 200
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_redacted_input_bypasses_semantic_cache(settings):
    embedding_calls = []

    def handler(request):
        if request.url.path.endswith(":embedContent"):
            embedding_calls.append(request)
            return httpx.Response(
                200,
                json={"embedding": {"values": [1.0] * settings.gemini_embedding_dimensions}},
            )
        return completion_response()

    settings.gateway_semantic_cache_enabled = True
    app, context, client = await open_gateway(settings, handler)
    try:
        response = await post_completion(client, "My email is jane@example.com")
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "BYPASS"
        assert not embedding_calls
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cached_structured_response_is_revalidated_before_hit(settings):
    generation_calls = []

    def handler(request):
        if request.url.path.endswith(":embedContent"):
            return httpx.Response(
                200,
                json={"embedding": {"values": [1.0, 0.0, 0.0]}},
            )
        generation_calls.append(request)
        return completion_response('{"answer":"fresh"}')

    settings.gateway_semantic_cache_enabled = True
    app, context, client = await open_gateway(settings, handler)
    try:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
            },
        }
        body = user_payload("answer", response_format=response_format)
        first_response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m5-client-key"},
            json=body,
        )
        assert first_response.status_code == 200
        async with app.state.session_factory() as session:
            cache_entry = await session.scalar(
                select(SemanticCacheEntry)
            )
            cache_entry.cached_response = {
                "id": "unsafe-cache-entry",
                "object": "chat.completion",
                "created": 100,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "not-json"},
                        "finish_reason": "stop",
                    }
                ],
            }
            await session.commit()
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m5-client-key"},
            json=body,
        )
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "MISS"
        assert response.json()["choices"][0]["message"]["content"] == '{"answer":"fresh"}'
        assert len(generation_calls) == 2
        assert app.state.cache_metrics.misses == 2
        assert app.state.guardrail_metrics.validation_failures == 1
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_invalid_structured_response_repairs_once_and_accounts_both_attempts(
    settings,
):
    provider_bodies = []
    responses = iter([completion_response("not-json"), completion_response('{"answer":"ok"}')])

    def handler(request):
        provider_bodies.append(json.loads(request.content))
        return next(responses)

    app, context, client = await open_gateway(settings, handler)
    try:
        body = user_payload(
            "answer briefly",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            },
        )
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m5-client-key"},
            json=body,
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == '{"answer":"ok"}'
        assert len(provider_bodies) == 2
        assert provider_bodies[1]["stream"] is False
        assert len(provider_bodies[1]["messages"]) == 3
        assert app.state.guardrail_metrics.repair_attempts == 1
        assert app.state.guardrail_metrics.repair_successes == 1
        async with app.state.session_factory() as session:
            usage_records = list(await session.scalars(select(UsageRecord)))
        assert len(usage_records) == 2
        assert all(record.input_tokens == 3 for record in usage_records)
        assert all(record.output_tokens == 2 for record in usage_records)
        assert all(record.cost_inr == Decimal("0.00056000") for record in usage_records)
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_invalid_repair_returns_error_and_does_not_retry_again(settings):
    calls = []

    def handler(request):
        calls.append(request)
        return completion_response("still not json")

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m5-client-key"},
            json=user_payload("answer", response_format={"type": "json_object"}),
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "structured_output_validation_failed"
        assert len(calls) == 2
        assert app.state.guardrail_metrics.repair_attempts == 1
        assert app.state.guardrail_metrics.repair_successes == 0
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_schema_stream_buffers_repairs_and_emits_only_validated_output(settings):
    calls = []

    def stream_response(content):
        return httpx.Response(
            200,
            text=(
                'data: {"id":"stream-m5","object":"chat.completion.chunk",'
                '"created":100,"model":"test-model","choices":[{"index":0,'
                '"delta":{"content":'
                + json.dumps(content)
                + '},"finish_reason":null}]}\n\n'
                'data: {"id":"stream-m5","object":"chat.completion.chunk",'
                '"created":100,"model":"test-model","choices":[{"index":0,'
                '"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: {"id":"stream-m5","object":"chat.completion.chunk",'
                '"created":100,"model":"test-model","choices":[],"usage":'
                '{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if body["stream"]:
            return stream_response("invalid")
        return completion_response('{"answer":"repaired"}')

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m5-client-key"},
            json=user_payload(
                "answer",
                stream=True,
                response_format={"type": "json_object"},
            ),
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "invalid" not in response.text
        assert "repaired" in response.text
        assert response.text.rstrip().endswith("data: [DONE]")
        assert len(calls) == 2
        assert calls[0]["stream"] is True
        assert calls[1]["stream"] is False
        assert app.state.guardrail_metrics.repair_attempts == 1
        async with app.state.session_factory() as session:
            usage_records = list(await session.scalars(select(UsageRecord)))
        assert len(usage_records) == 2
    finally:
        await close_gateway(context, client)


def test_guardrail_metrics_snapshot():
    metrics = GuardrailMetrics()
    metrics.record_redactions({"EMAIL": 2})
    metrics.blocked_requests = 1
    assert metrics.snapshot() == {
        "redactions": {"PHONE": 0, "EMAIL": 2, "AADHAAR": 0, "PAN": 0},
        "blocked_requests": 1,
        "validation_failures": 0,
        "repair_attempts": 0,
        "repair_successes": 0,
    }
