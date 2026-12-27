import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import asyncpg as asyncpg_dialect
from sqlalchemy.ext.asyncio import create_async_engine
from pgvector.sqlalchemy import Vector

from app.config import Settings
from app.database import create_database_engine
from app.main import create_app
from app.models import (
    ApiKey,
    Base,
    EmbeddingUsageRecord,
    SemanticCacheEntry,
    Team,
    TeamUsage,
    UsageRecord,
)
from app.rate_limiting import InMemoryRateLimiter
from app.semantic_cache import (
    CacheEligibility,
    CacheUnavailable,
    GeminiEmbeddingService,
)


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

EMBEDDING_DIMENSIONS = 3


@pytest.fixture
def settings(tmp_path):
    db_path = (tmp_path / "m4.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="groq-key",
        gateway_client_api_key="m4-client-key",
        gateway_default_model="test-model",
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
        gateway_max_retries=0,
        gateway_usd_to_inr=Decimal("80"),
        gateway_embedding_input_price_per_million_usd=Decimal("0.15"),
        gateway_budget_max_output_tokens=16,
        gateway_semantic_cache_enabled=True,
        gemini_api_key="gemini-embedding-key",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimensions=EMBEDDING_DIMENSIONS,
        gateway_semantic_cache_threshold=0.95,
        gateway_semantic_cache_ttl_seconds=3600,
        gateway_eval_enabled=False,
    )


async def prepare_db(settings):
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()


def embedding_response(vector=(1.0, 0.0, 0.0), tokens=3):
    return {
        "embedding": {"values": list(vector)},
        "usageMetadata": {"promptTokenCount": tokens},
    }


def completion_response():
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-cache",
            "object": "chat.completion",
            "created": 100,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "cached answer"},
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
    await prepare_db(settings)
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


async def send_completion(client, *, text="What is tomato?", model="test-model", **kwargs):
    headers = kwargs.pop("headers", {"Authorization": "Bearer m4-client-key"})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        **kwargs.pop("body", {}),
    }
    return await client.post("/v1/chat/completions", headers=headers, json=body)


def api_handler(*, vector_for_text=None, generation_handler=None):
    generation_calls = []
    embedding_calls = []

    def handler(request):
        if request.url.path.endswith(":embedContent"):
            embedding_calls.append(request)
            assert request.headers["x-goog-api-key"] == "gemini-embedding-key"
            assert request.url.path == (
                "/v1beta/models/gemini-embedding-001:embedContent"
            )
            body = json.loads(request.content)
            assert body["model"] == "models/gemini-embedding-001"
            assert body["outputDimensionality"] == EMBEDDING_DIMENSIONS
            text = body["content"]["parts"][0]["text"]
            vector = (
                vector_for_text(text)
                if vector_for_text is not None
                else (1.0, 0.0, 0.0)
            )
            return httpx.Response(200, json=embedding_response(vector))
        generation_calls.append(request)
        if generation_handler is not None:
            return generation_handler(request)
        return completion_response()

    return handler, generation_calls, embedding_calls


@pytest.mark.asyncio
async def test_gemini_embedding_api_request_and_dimensions_are_validated(settings):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=embedding_response())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = GeminiEmbeddingService(client, settings)
        result = await service.embed("some request text")
    assert len(result.values) == EMBEDDING_DIMENSIONS
    assert result.input_tokens == 3
    body = json.loads(seen[0].content)
    assert body["content"]["parts"] == [{"text": "some request text"}]
    assert body["outputDimensionality"] == EMBEDDING_DIMENSIONS


@pytest.mark.asyncio
async def test_semantic_hit_skips_generation_and_accounts_embedding_cost(settings):
    handler, generation_calls, embedding_calls = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        first = await send_completion(client)
        second = await send_completion(client)
        assert first.status_code == second.status_code == 200
        assert first.headers["x-tomato-cache"] == "MISS"
        assert second.headers["x-tomato-cache"] == "HIT"
        assert second.headers.get("x-tomato-provider") is None
        assert second.json()["choices"][0]["message"]["content"] == "cached answer"
        assert "usage" not in second.json()
        assert len(generation_calls) == 1
        assert len(embedding_calls) == 2

        async with app.state.session_factory() as session:
            embedding_records = list(
                await session.scalars(select(EmbeddingUsageRecord))
            )
            generation_records = list(await session.scalars(select(UsageRecord)))
            team_usage = await session.scalar(select(TeamUsage))
            cache_entry = await session.scalar(select(SemanticCacheEntry))
        assert len(embedding_records) == 2
        assert all(row.model == settings.gemini_embedding_model for row in embedding_records)
        assert all(row.input_tokens == 3 for row in embedding_records)
        assert all(row.cost_inr == Decimal("0.00003600") for row in embedding_records)
        assert all(row.estimated_input_tokens == len(b"What is tomato?") for row in embedding_records)
        assert all(row.estimated_cost_inr == Decimal("0.00018000") for row in embedding_records)
        assert all(row.usage_basis == "provider_reported" for row in embedding_records)
        assert all(row.provider == "gemini" for row in embedding_records)
        assert len(generation_records) == 1
        assert team_usage.used_tokens == 11
        assert team_usage.spent_inr == Decimal("0.00063200")
        assert cache_entry.embedding_dimensions == EMBEDDING_DIMENSIONS
        assert cache_entry.team_id == team_usage.team_id
        assert app.state.cache_metrics.snapshot()["hits"] == 1
        assert app.state.cache_metrics.snapshot()["misses"] == 1
        assert app.state.cache_metrics.snapshot()["hit_rate"] == 0.5
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_streaming_cache_hit_returns_openai_sse_without_generation(settings):
    stream_response = (
        'data: {"id":"stream-cache","object":"chat.completion.chunk","created":100,'
        '"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant"},'
        '"finish_reason":null}]}\n\n'
        'data: {"id":"stream-cache","object":"chat.completion.chunk","created":100,'
        '"model":"test-model","choices":[{"index":0,"delta":{"content":"stream answer"},'
        '"finish_reason":null}]}\n\n'
        'data: {"id":"stream-cache","object":"chat.completion.chunk","created":100,'
        '"model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"stream-cache","object":"chat.completion.chunk","created":100,'
        '"model":"test-model","choices":[],"usage":{"prompt_tokens":3,'
        '"completion_tokens":2,"total_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    )

    def generated(request):
        return httpx.Response(
            200, text=stream_response, headers={"content-type": "text/event-stream"}
        )

    handler, generation_calls, _ = api_handler(generation_handler=generated)
    app, context, client = await open_gateway(settings, handler)
    try:
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "What is tomato?"}],
            "stream": True,
        }
        first = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m4-client-key"},
            json=payload,
        )
        second = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m4-client-key"},
            json=payload,
        )
        assert first.status_code == second.status_code == 200
        assert first.headers["x-tomato-cache"] == "MISS"
        assert second.headers["x-tomato-cache"] == "HIT"
        assert second.headers["content-type"].startswith("text/event-stream")
        assert '"content":"stream answer"' in second.text
        assert "data: [DONE]" in second.text
        assert len(generation_calls) == 1
        async with app.state.session_factory() as session:
            generation_usage = await session.scalar(select(UsageRecord))
            embedding_usage = list(
                await session.scalars(select(EmbeddingUsageRecord))
            )
        assert generation_usage.input_tokens == 3
        assert generation_usage.output_tokens == 2
        assert len(embedding_usage) == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cache_isolated_by_team(settings):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        assert (await send_completion(client)).headers["x-tomato-cache"] == "MISS"
        created = await client.post(
            "/api/eval/team",
            headers={"Content-Type": "application/json"},
            json={"rpm": 20, "budget_inr": 100, "token_budget": 1000},
        )
        assert created.status_code == 404
        settings.gateway_eval_enabled = True
        second_team = await client.post(
            "/api/eval/team",
            json={"rpm": 20, "budget_inr": 100, "token_budget": 1000},
        )
        assert second_team.status_code == 200
        response = await send_completion(
            client,
            headers={"Authorization": f"Bearer {second_team.json()['api_key']}"},
        )
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_changes",
    [
        {"body": {"temperature": 0.2}},
        {"body": {"messages": [
            {"role": "system", "content": "Answer briefly"},
            {"role": "user", "content": "What is tomato?"},
        ]}},
        {"body": {"model": "different-model"}},
    ],
)
async def test_cache_compatibility_includes_model_system_and_parameters(
    settings, request_changes
):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        await send_completion(client)
        changes = dict(request_changes)
        body_changes = changes.pop("body")
        headers = changes.pop("headers", {"Authorization": "Bearer m4-client-key"})
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "What is tomato?"}],
            **body_changes,
        }
        response = await client.post(
            "/v1/chat/completions", headers=headers, json=body
        )
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cache_compatibility_includes_team_routing_policy(settings):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        first = await send_completion(client)
        assert first.headers["x-tomato-cache"] == "MISS"
        async with app.state.session_factory() as session:
            team = await session.scalar(select(Team))
            team.routing_policy = "fastest"
            await session.commit()
        second = await send_completion(client)
        assert second.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_expired_entries_and_below_threshold_are_misses(settings):
    handler, generation_calls, _ = api_handler(
        vector_for_text=lambda text: (
            (1.0, 0.0, 0.0) if text == "What is tomato?" else (0.0, 1.0, 0.0)
        )
    )
    settings.gateway_semantic_cache_threshold = 0.99
    app, context, client = await open_gateway(settings, handler)
    try:
        await send_completion(client)
        distinct = await send_completion(client, text="Explain cucumbers")
        assert distinct.headers["x-tomato-cache"] == "MISS"
        expired = await send_completion(client)
        assert expired.headers["x-tomato-cache"] == "HIT"
        engine = app.state.database_engine
        async with app.state.session_factory() as session:
            await session.execute(
                update(SemanticCacheEntry).values(
                    expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
                )
            )
            await session.commit()
        after_expiry = await send_completion(client)
        assert after_expiry.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 3
        async with app.state.session_factory() as session:
            remaining = list(await session.scalars(select(SemanticCacheEntry)))
        assert len(remaining) == 1
        assert engine is not None
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cached_prompt", "incoming_prompt", "expected_hit", "rejection_reason"),
    [
        (
            "Return the capital of Japan and its country",
            "Return the capital of France and its country",
            False,
            "entity_conflict",
        ),
        (
            "return the capital of japan and its country",
            "return the capital of france and its country",
            False,
            "entity_conflict",
        ),
        (
            "What is the distance of 10 km?",
            "What is the distance of 20 km?",
            False,
            "number_conflict",
        ),
        (
            "Did the event happen on March 3, 2024?",
            "Did the event happen on April 3, 2024?",
            False,
            "date_conflict",
        ),
        (
            "What is the weight of 5 kg?",
            "What is the weight of 5 lb?",
            False,
            "unit_conflict",
        ),
        (
            "Explain how to use this feature.",
            "Explain how not to use this feature.",
            False,
            "negation_conflict",
        ),
        (
            "What is the capital of France?",
            "Which city is France's capital?",
            True,
            None,
        ),
    ],
)
async def test_semantic_hit_verification_rejects_conflicts_and_keeps_paraphrases(
    settings, cached_prompt, incoming_prompt, expected_hit, rejection_reason
):
    handler, generation_calls, _ = api_handler(
        vector_for_text=lambda _text: (1.0, 0.0, 0.0)
    )
    settings.gateway_semantic_cache_threshold = 0.80
    app, context, client = await open_gateway(settings, handler)
    try:
        first = await send_completion(client, text=cached_prompt)
        second = await send_completion(client, text=incoming_prompt)
        assert first.headers["x-tomato-cache"] == "MISS"
        assert second.headers["x-tomato-cache"] == (
            "HIT" if expected_hit else "MISS"
        )
        assert len(generation_calls) == (1 if expected_hit else 2)
        assert app.state.cache_metrics.rejected_semantic_matches == (
            0 if expected_hit else 1
        )
        if rejection_reason is not None:
            assert (
                app.state.cache_metrics.semantic_match_rejection_reasons[
                    rejection_reason
                ]
                == 1
            )
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cache_entries_without_verification_metadata_are_never_hits(settings):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        first = await send_completion(client)
        assert first.headers["x-tomato-cache"] == "MISS"
        async with app.state.session_factory() as session:
            entry = await session.scalar(select(SemanticCacheEntry))
            entry.verification_metadata = None
            await session.commit()
        second = await send_completion(client)
        assert second.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 2
        assert app.state.cache_metrics.rejected_semantic_matches == 1
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_ineligible_tools_and_multiturn_requests_bypass_cache(settings):
    handler, generation_calls, embedding_calls = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        tools = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m4-client-key"},
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "What is tomato?"}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            },
        )
        multi_turn = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m4-client-key"},
            json={
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Answer"},
                    {"role": "user", "content": "What is tomato?"},
                ],
            },
        )
        multiple_choices = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer m4-client-key"},
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "What is tomato?"}],
                "n": 2,
            },
        )
        assert tools.headers["x-tomato-cache"] == "BYPASS"
        assert multi_turn.headers["x-tomato-cache"] == "BYPASS"
        assert multiple_choices.headers["x-tomato-cache"] == "BYPASS"
        assert len(embedding_calls) == 0
        assert len(generation_calls) == 3
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_embedding_failure_fails_open_and_reports_bypass(settings):
    generation_calls = []

    def handler(request):
        if request.url.path.endswith(":embedContent"):
            return httpx.Response(503, json={"error": "embedding offline"})
        generation_calls.append(request)
        return completion_response()

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await send_completion(client)
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "BYPASS"
        assert len(generation_calls) == 1
        async with app.state.session_factory() as session:
            row = await session.scalar(select(EmbeddingUsageRecord))
            usage = await session.scalar(select(TeamUsage))
        assert row.status == "unavailable"
        assert row.input_tokens is None
        assert row.usage_basis == "estimated"
        assert row.estimated_input_tokens == len(b"What is tomato?")
        assert row.estimated_cost_inr == Decimal("0.00018000")
        assert usage.reserved_tokens == 0
        assert usage.reserved_inr == Decimal("0E-8")
        assert usage.used_tokens >= row.estimated_input_tokens
        assert usage.spent_inr >= row.estimated_cost_inr
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_missing_embedding_usage_is_persisted_as_estimated_for_miss_and_hit(settings):
    generation_calls = []
    embedding_calls = []

    def handler(request):
        if request.url.path.endswith(":embedContent"):
            embedding_calls.append(request)
            return httpx.Response(
                200, json={"embedding": {"values": [1.0, 0.0, 0.0]}}
            )
        generation_calls.append(request)
        return completion_response()

    app, context, client = await open_gateway(settings, handler)
    try:
        miss = await send_completion(client)
        hit = await send_completion(client)
        assert miss.headers["x-tomato-cache"] == "MISS"
        assert hit.headers["x-tomato-cache"] == "HIT"
        assert len(embedding_calls) == 2
        assert len(generation_calls) == 1

        async with app.state.session_factory() as session:
            records = list(await session.scalars(select(EmbeddingUsageRecord)))
            usage = await session.scalar(select(TeamUsage))
        expected_tokens = len(b"What is tomato?")
        expected_cost = Decimal("0.00018000")
        assert len(records) == 2
        assert all(record.status == "succeeded" for record in records)
        assert all(record.usage_basis == "estimated" for record in records)
        assert all(record.input_tokens is None for record in records)
        assert all(record.cost_inr is None for record in records)
        assert all(record.estimated_input_tokens == expected_tokens for record in records)
        assert all(record.estimated_cost_inr == expected_cost for record in records)
        assert usage.used_tokens == expected_tokens * 2 + 5
        assert usage.spent_inr >= expected_cost * 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_missing_embedding_credentials_are_not_charged(settings):
    settings.gemini_api_key = ""
    handler, generation_calls, embedding_calls = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        response = await send_completion(client)
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "BYPASS"
        assert len(generation_calls) == 1
        assert len(embedding_calls) == 0

        async with app.state.session_factory() as session:
            record = await session.scalar(select(EmbeddingUsageRecord))
            usage = await session.scalar(select(TeamUsage))
        assert record.status == "unavailable"
        assert record.usage_basis == "not_attempted"
        assert record.estimated_input_tokens is None
        assert record.estimated_cost_inr is None
        assert usage.used_tokens == 5
        assert usage.reserved_tokens == 0
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cancelled_embedding_attempt_is_recorded_and_charged_estimated_cost(settings):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    embedding_started = asyncio.Event()

    async def wait_for_cancel(text):
        embedding_started.set()
        await asyncio.Event().wait()

    app.state.embedding_service.embed = wait_for_cancel
    request_task = asyncio.create_task(send_completion(client))
    try:
        await asyncio.wait_for(embedding_started.wait(), timeout=2)
        request_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request_task

        async with app.state.session_factory() as session:
            record = await session.scalar(select(EmbeddingUsageRecord))
            usage = await session.scalar(select(TeamUsage))
        assert record.status == "cancelled"
        assert record.usage_basis == "estimated"
        assert record.estimated_input_tokens == len(b"What is tomato?")
        assert record.estimated_cost_inr == Decimal("0.00018000")
        assert usage.used_tokens == record.estimated_input_tokens
        assert usage.spent_inr == record.estimated_cost_inr
        assert usage.reserved_tokens == 0
        assert generation_calls == []
    finally:
        if not request_task.done():
            request_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request_task
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cache_lookup_and_storage_failures_do_not_block_inference(settings, monkeypatch):
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        async def fail_lookup(*args, **kwargs):
            raise CacheUnavailable("cache database unavailable")

        monkeypatch.setattr(app.state.semantic_cache, "lookup", fail_lookup)
        lookup_failure = await send_completion(client)
        assert lookup_failure.status_code == 200
        assert lookup_failure.headers["x-tomato-cache"] == "BYPASS"
        monkeypatch.undo()

        async def fail_store(*args, **kwargs):
            raise CacheUnavailable("cache database unavailable")

        monkeypatch.setattr(app.state.semantic_cache, "store", fail_store)
        store_failure = await send_completion(client, text="A different query")
        assert store_failure.status_code == 200
        assert store_failure.headers["x-tomato-cache"] == "MISS"
        assert len(generation_calls) == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_cache_hit_preserves_rpm_enforcement(settings):
    settings.gateway_semantic_cache_enabled = True
    handler, generation_calls, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)
    try:
        async with app.state.session_factory() as session:
            key = await session.scalar(select(ApiKey))
            key.rpm_limit = 2
            await session.commit()
        await send_completion(client)
        hit = await send_completion(client)
        limited = await send_completion(client)
        assert hit.headers["x-tomato-cache"] == "HIT"
        assert limited.status_code == 429
        assert len(generation_calls) == 1
    finally:
        await close_gateway(context, client)


def test_cache_eligibility_rejects_non_text_and_unknown_parameters(settings):
    eligibility = CacheEligibility(settings.gateway_default_model)
    team_id = __import__("uuid").uuid4()
    assert eligibility.evaluate(
        team_id,
        "cheapest",
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}
            ]
        },
    ) is None
    assert eligibility.evaluate(
        team_id,
        "cheapest",
        {
            "messages": [{"role": "user", "content": "hello"}],
            "unsupported_future_parameter": True,
        },
    ) is None


@pytest.mark.asyncio
async def test_asyncpg_engine_does_not_register_binary_vector_codec():
    engine = create_database_engine(
        "postgresql+asyncpg://unused:unused@127.0.0.1/unused"
    )
    try:
        listeners = getattr(engine.sync_engine.dispatch, "connect", None)
        assert not any(
            getattr(listener, "__name__", "") == "_register_vector"
            for listener in getattr(listeners, "listeners", ())
        )
        processor = Vector().bind_processor(asyncpg_dialect.dialect())
        assert processor([1.0, 0.0]) == "[1.0,0.0]"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cache_lookup_logs_safe_database_diagnostic(settings, monkeypatch, caplog):
    handler, _, _ = api_handler()
    app, context, client = await open_gateway(settings, handler)

    class DriverDataError(Exception):
        sqlstate = "22000"

    async def fail_lookup(*args, **kwargs):
        error = CacheUnavailable("Semantic cache lookup failed")
        error.__cause__ = DriverDataError(
            "invalid input for query argument $1: private-prompt-value "
            "(expected list or ndarray)"
        )
        raise error

    try:
        monkeypatch.setattr(app.state.semantic_cache, "lookup", fail_lookup)
        response = await send_completion(client)
        record = next(
            entry
            for entry in caplog.records
            if entry.getMessage().startswith("Semantic cache lookup unavailable")
        )
        assert response.status_code == 200
        assert response.headers["x-tomato-cache"] == "BYPASS"
        assert record.cache_database_error_type == "DriverDataError"
        assert record.cache_database_sqlstate == "22000"
        assert (
            record.cache_database_error_reason
            == "asyncpg_vector_codec_rejected_sqlalchemy_text_binding"
        )
        assert "private-prompt-value" not in caplog.text
    finally:
        await close_gateway(context, client)
