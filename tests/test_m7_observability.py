import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine

from app.auth import generate_api_key
from app.config import Settings
from app.main import create_app
from app.models import ApiKey, Base, RequestTrace, Team, UsageRecord
from app.rate_limiting import InMemoryRateLimiter
from app.trace_worker import TraceWorker
from app.tracing import (
    RequestTraceContext,
    TraceCaptureMiddleware,
    TracePublisher,
)


MODEL_METADATA = [
    {
        "model_id": "test-model",
        "provider": "groq",
        "provider_model_id": "upstream-groq",
        "input_price_per_million_usd": 1,
        "output_price_per_million_usd": 2,
        "initial_latency_ms": 100,
        "quality_score": 0.7,
    },
    {
        "model_id": "gemini-model",
        "provider": "gemini",
        "provider_model_id": "upstream-gemini",
        "input_price_per_million_usd": 1,
        "output_price_per_million_usd": 2,
        "initial_latency_ms": 120,
        "quality_score": 0.8,
    },
]


@pytest.fixture
def settings(tmp_path):
    database_path = (tmp_path / "m7.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://groq.test/v1",
        gateway_api_key="provider-key",
        gateway_client_api_key="m7-client-key",
        gateway_default_model="test-model",
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
        gateway_max_retries=0,
        gateway_usd_to_inr=Decimal("80"),
        gateway_budget_max_output_tokens=32,
        gateway_semantic_cache_enabled=False,
        gateway_trace_publish_retries=0,
        gateway_trace_batch_size=20,
        gemini_base_url="https://gemini.test/v1beta/openai/",
        gemini_api_key="gemini-key",
    )


class MemoryTraceQueue:
    def __init__(self, *, fail_publish=False):
        self.pending = []
        self.processing = []
        self.dead = []
        self.published = []
        self.fail_publish = fail_publish

    async def publish_batch(self, records):
        if self.fail_publish:
            raise RuntimeError("simulated queue outage")
        self.published.extend(records)
        self.pending.extend(json.dumps(record) for record in records)

    async def claim_one(self):
        if not self.pending:
            return None
        message = self.pending.pop(0)
        self.processing.append(message)
        return message

    async def acknowledge(self, message):
        self.processing.remove(message)

    async def recover_processing(self):
        count = len(self.processing)
        self.pending[0:0] = self.processing
        self.processing.clear()
        return count

    async def dead_letter(self, message):
        self.processing.remove(message)
        self.dead.append(message)


def completion_response(content="answer", prompt_tokens=4, completion_tokens=3):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-trace",
            "object": "chat.completion",
            "created": 1,
            "model": "upstream",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


async def open_gateway(settings, handler, queue):
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=InMemoryRateLimiter(),
        trace_queue=queue,
    )
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    )
    return app, lifespan, client


async def close_gateway(lifespan, client):
    await client.aclose()
    await lifespan.__aexit__(None, None, None)


def headers(key="m7-client-key"):
    return {"Authorization": f"Bearer {key}"}


@pytest.mark.asyncio
async def test_trace_worker_persists_idempotently_and_observability_is_team_scoped(
    settings,
):
    queue = MemoryTraceQueue()
    app, lifespan, client = await open_gateway(
        settings, lambda request: completion_response(), queue
    )
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "do not store this prompt"}],
            },
        )
        assert response.status_code == 200
        await app.state.trace_publisher.flush()
        assert len(queue.published) == 1
        event = queue.published[0]
        assert event["team_id"]
        assert event["requested_model"] == "test-model"
        assert event["selected_provider"] == "groq"
        assert event["selected_model"] == "test-model"
        assert event["provider_attempts"] == [
            {"provider": "groq", "model": "test-model", "status": "succeeded"}
        ]
        assert event["http_status"] == 200
        assert event["outcome"] == "succeeded"
        assert event["input_tokens"] == 4
        assert event["output_tokens"] == 3
        assert event["total_tokens"] == 7
        assert "do not store this prompt" not in json.dumps(event)
        assert "answer" not in json.dumps(event)

        worker = TraceWorker(
            app.state.session_factory, queue, settings
        )
        await worker.process_batch()
        queue.pending.append(json.dumps(event))
        await worker.process_batch()
        async with app.state.session_factory() as session:
            trace_count = await session.scalar(
                select(func.count()).select_from(RequestTrace)
            )
            persisted = await session.get(RequestTrace, UUID(event["request_id"]))
        assert trace_count == 1
        assert persisted.input_tokens == 4
        assert persisted.cost_inr == Decimal("0.0008")

        other_key, other_hash = generate_api_key()
        async with app.state.session_factory() as session:
            other_team = Team(slug="other-observability-team")
            session.add(other_team)
            await session.flush()
            session.add(
                ApiKey(
                    team_id=other_team.id,
                    key_hash=other_hash,
                    rpm_limit=10,
                    is_active=True,
                )
            )
            await session.commit()

        own_metrics = await client.get(
            "/api/observability/metrics", headers=headers()
        )
        other_metrics = await client.get(
            "/api/observability/metrics", headers=headers(other_key)
        )
        own_body = own_metrics.json()
        assert own_metrics.status_code == 200
        assert own_body["request_volume"] == 1
        assert own_body["p50_latency_ms"] is not None
        assert own_body["p95_latency_ms"] is not None
        assert own_body["error_rate"] == 0
        assert own_body["token_consumption"] == 7
        assert own_body["inr_spend"] == "0.00080000"
        assert own_body["cache_hit_rate"] is None
        assert own_body["fallback_rate"] == 0
        assert own_body["provider_breakdown"][0]["provider"] == "groq"
        assert other_metrics.status_code == 200
        assert other_metrics.json()["request_volume"] == 0

        listed = await client.get(
            "/api/observability/traces?provider=groq&limit=10",
            headers=headers(),
        )
        assert listed.json()["pagination"]["total"] == 1
        assert listed.json()["traces"][0]["request_id"] == event["request_id"]
        dashboard = await client.get("/observability")
        assert dashboard.status_code == 200
        assert "Tomato AI Observability" in dashboard.text
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_aggregates_estimated_generation_usage(settings):
    queue = MemoryTraceQueue()

    def handler(request):
        response = completion_response()
        body = response.json()
        body.pop("usage")
        return httpx.Response(200, json=body)

    app, lifespan, client = await open_gateway(settings, handler, queue)
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "estimate trace usage"}],
            },
        )
        assert response.status_code == 200
        await app.state.trace_publisher.flush()
        event = queue.published[0]
        assert event["input_tokens"] is None

        worker = TraceWorker(app.state.session_factory, queue, settings)
        await worker.process_batch()
        async with app.state.session_factory() as session:
            persisted = await session.get(RequestTrace, UUID(event["request_id"]))
            record = await session.scalar(select(UsageRecord))

        assert record.usage_basis == "estimated"
        assert persisted.input_tokens == record.estimated_input_tokens
        assert persisted.output_tokens == record.estimated_output_tokens == 32
        assert persisted.total_tokens == record.estimated_total_tokens
        assert persisted.cost_inr == record.estimated_cost_inr
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_publish_failure_does_not_fail_inference(settings):
    queue = MemoryTraceQueue(fail_publish=True)
    app, lifespan, client = await open_gateway(
        settings, lambda request: completion_response(), queue
    )
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        assert response.status_code == 200
        await app.state.trace_publisher.flush()
        assert app.state.trace_publisher.dropped_count == 1
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_records_provider_fallback_and_all_provider_failure(settings):
    queue = MemoryTraceQueue()

    def handler(request):
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        if request.url.host == "groq.test":
            return httpx.Response(500, json={"error": {"message": "upstream failed"}})
        if content == "force total failure":
            return httpx.Response(
                503, json={"error": {"message": "upstream unavailable"}}
            )
        return completion_response("fallback answer")

    app, lifespan, client = await open_gateway(settings, handler, queue)
    try:
        fallback_response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "allow fallback"}],
            },
        )
        assert fallback_response.status_code == 200
        assert fallback_response.headers["x-tomato-provider"] == "gemini"

        failed_response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "force total failure"}
                ],
            },
        )
        assert failed_response.status_code >= 500
        await app.state.trace_publisher.flush()
        assert len(queue.published) == 2
        fallback_trace, failed_trace = queue.published
        assert fallback_trace["fallback"] is True
        assert fallback_trace["selected_provider"] == "gemini"
        assert [attempt["provider"] for attempt in fallback_trace["provider_attempts"]] == [
            "groq",
            "gemini",
        ]
        assert failed_trace["outcome"] == "failed"
        assert failed_trace["fallback"] is True
        assert failed_trace["http_status"] >= 500
        assert all(
            attempt["status"] == "failed"
            for attempt in failed_trace["provider_attempts"]
        )
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_worker_recovers_unacknowledged_messages(settings, tmp_path):
    database_path = (tmp_path / "trace-worker.db").as_posix()
    settings.database_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    queue = MemoryTraceQueue()
    team = Team(slug="trace-worker-team")
    from sqlalchemy.ext.asyncio import async_sessionmaker

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        session.add(team)
        await session.commit()
    trace = RequestTraceContext(uuid4())
    trace.bind(team.id, "test-model")
    trace.set_routing_policy("cheapest")
    trace.response_started(200, [(b"content-type", b"application/json")])
    trace.finish(None)
    message = json.dumps(trace.to_payload())
    queue.processing.append(message)

    worker = TraceWorker(session_factory, queue, settings)
    try:
        assert await queue.recover_processing() == 1
        assert await worker.process_batch() == 1
        async with session_factory() as session:
            stored = await session.get(RequestTrace, trace.request_id)
        assert stored is not None
        assert not queue.processing
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stream_trace_is_published_after_stream_usage_finalizes(settings):
    queue = MemoryTraceQueue()
    stream = (
        'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}\n\n'
        "data: [DONE]\n\n"
    )
    app, lifespan, client = await open_gateway(
        settings,
        lambda request: httpx.Response(
            200, text=stream, headers={"content-type": "text/event-stream"}
        ),
        queue,
    )
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert response.status_code == 200
        assert "data: [DONE]" in response.text
        await app.state.trace_publisher.flush()
        assert len(queue.published) == 1
        trace = queue.published[0]
        assert trace["outcome"] == "succeeded"
        assert trace["total_tokens"] == 7
        assert trace["http_status"] == 200
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_includes_initial_and_repair_usage(settings):
    queue = MemoryTraceQueue()
    replies = iter(
        [
            completion_response("not-json", 3, 2),
            completion_response('{"ok":true}', 4, 3),
        ]
    )
    app, lifespan, client = await open_gateway(
        settings, lambda request: next(replies), queue
    )
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers(),
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "classify this"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                        },
                    },
                },
            },
        )
        assert response.status_code == 200
        await app.state.trace_publisher.flush()
        trace = queue.published[0]
        assert trace["input_tokens"] == 7
        assert trace["output_tokens"] == 5
        assert trace["total_tokens"] == 12
        assert len(trace["provider_attempts"]) == 2
        assert trace["guardrail_outcome"] == "validation_repaired"

        worker = TraceWorker(app.state.session_factory, queue, settings)
        await worker.process_batch()
        async with app.state.session_factory() as session:
            records = list(await session.scalars(select(UsageRecord)))
            persisted = await session.get(
                RequestTrace, UUID(trace["request_id"])
            )
        assert len(records) == 2
        assert persisted.total_tokens == 12
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_trace_capture_marks_cache_hits_and_cancellations():
    class Publisher:
        def __init__(self):
            self.records = []

        def submit(self, record):
            self.records.append(record)
            return True

    publisher = Publisher()
    state = SimpleNamespace(trace_publisher=publisher)
    team_id = uuid4()

    async def cached_app(scope, receive, send):
        trace = scope["state"]["observability_trace"]
        trace.bind(team_id, "test-model")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"x-tomato-cache", b"HIT"),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b'{"choices":[]}',
                "more_body": False,
            }
        )

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        return None

    middleware = TraceCaptureMiddleware(cached_app, app_state=state)
    await middleware(
        {"type": "http", "path": "/v1/chat/completions", "headers": [], "state": {}},
        receive,
        send,
    )
    assert publisher.records[0]["cache_status"] == "HIT"
    assert publisher.records[0]["outcome"] == "succeeded"

    async def cancelled_app(scope, receive, send):
        scope["state"]["observability_trace"].bind(team_id, "test-model")
        raise asyncio.CancelledError

    cancellation_middleware = TraceCaptureMiddleware(
        cancelled_app, app_state=state
    )
    with pytest.raises(asyncio.CancelledError):
        await cancellation_middleware(
            {
                "type": "http",
                "path": "/v1/chat/completions",
                "headers": [],
                "state": {},
            },
            receive,
            send,
        )
    assert publisher.records[1]["outcome"] == "cancelled"
    assert publisher.records[1]["http_status"] == 499
    assert publisher.records[1]["error_code"] == "client_cancelled"
