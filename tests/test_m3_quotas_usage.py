import asyncio
import json
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import Settings
from app.main import create_app
from app.model_catalog import ModelCatalog
from app.models import (
    ApiKey,
    Base,
    Team,
    TeamUsage,
    UsageRecord,
    UsageReservation,
)
from app.rate_limiting import (
    InMemoryRateLimiter,
    RateLimitResult,
    RateLimitUnavailable,
    UpstashRateLimiter,
)
from app.usage import (
    BudgetExceeded,
    UsageAccountant,
    UsageAccountingUnavailable,
    UsageTotals,
    estimate_reservation,
)


MODEL_CONFIG = [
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
    db_path = (tmp_path / "m3.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="provider-secret",
        gateway_client_api_key="legacy-client-secret",
        gateway_default_model="test-model",
        gateway_model_metadata_json=json.dumps(MODEL_CONFIG),
        gateway_max_retries=1,
        gateway_retry_base_seconds=0,
        gateway_retry_max_seconds=0,
        gateway_usd_to_inr=Decimal("80"),
        gateway_budget_max_output_tokens=10,
        gateway_circuit_failure_threshold=20,
        gateway_semantic_cache_enabled=False,
    )


async def prepare_db(settings):
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()


def provider_response(request: httpx.Request):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-usage",
            "object": "chat.completion",
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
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


async def open_gateway(settings, handler=provider_response, limiter=None):
    await prepare_db(settings)
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=limiter or InMemoryRateLimiter(),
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


async def update_legacy_team(settings, *, budget=None, tokens=None, rpm=None):
    engine = create_async_engine(settings.database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        team = await session.scalar(select(Team).where(Team.slug == "legacy-default"))
        key = await session.scalar(select(ApiKey).where(ApiKey.team_id == team.id))
        if budget is not None:
            team.budget_inr = Decimal(str(budget))
        if tokens is not None:
            team.token_budget = tokens
        if rpm is not None:
            key.rpm_limit = rpm
        await session.commit()
    await engine.dispose()


async def completion(client, **kwargs):
    headers = kwargs.pop(
        "headers", {"Authorization": "Bearer legacy-client-secret"}
    )
    return await client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]},
        **kwargs,
    )


@pytest.mark.asyncio
async def test_in_memory_rpm_window_expires_and_isolated_by_api_key():
    now = [0.0]
    limiter = InMemoryRateLimiter(clock=lambda: now[0])
    first, second = uuid4(), uuid4()
    assert (await limiter.consume(first, 1)).allowed
    denied = await limiter.consume(first, 1)
    assert not denied.allowed and denied.retry_after == 60
    assert (await limiter.consume(second, 1)).allowed
    now[0] = 60
    assert (await limiter.consume(first, 1)).allowed


@pytest.mark.asyncio
async def test_upstash_uses_atomic_rest_eval_and_api_key_scoped_key():
    api_key_id = uuid4()
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer redis-token"
        return httpx.Response(200, json={"result": [2, 17]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        limiter = UpstashRateLimiter(client, "https://redis.test/", "redis-token")
        result = await limiter.consume(api_key_id, 10)
    assert result == RateLimitResult(True, 17)
    command = json.loads(requests[0].content)
    assert command[0] == "EVAL"
    assert command[3] == f"tomato:rpm:{api_key_id}"
    assert command[-1] == "60"


@pytest.mark.asyncio
async def test_completion_rpm_rejection_counts_each_request_once(settings):
    settings.gateway_max_retries = 2
    provider_calls = []

    def handler(request):
        provider_calls.append(request)
        if len(provider_calls) <= 2:
            return httpx.Response(500, json={"error": {"message": "retry"}})
        return provider_response(request)

    class CountingLimiter(InMemoryRateLimiter):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def consume(self, api_key_id, limit):
            self.calls += 1
            return await super().consume(api_key_id, limit)

    limiter = CountingLimiter()
    app, context, client = await open_gateway(settings, handler, limiter)
    try:
        await update_legacy_team(settings, rpm=1)
        response = await completion(client)
        assert response.status_code == 200
        limited = await completion(client)
        assert limited.status_code == 429
        assert limited.headers["retry-after"]
        assert limited.json()["error"]["code"] == "rpm_limit_exceeded"
        assert len(provider_calls) == 3
        assert limiter.calls == 2
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "tokens", "code"),
    [
        ("100", 1, "token_budget_exhausted"),
        ("0", 100_000, "inr_budget_exhausted"),
    ],
)
async def test_token_and_inr_budget_exhaustion_fail_before_provider(
    settings, budget, tokens, code
):
    provider_calls = []

    def handler(request):
        provider_calls.append(request)
        return provider_response(request)

    app, context, client = await open_gateway(settings, handler)
    try:
        await update_legacy_team(settings, budget=budget, tokens=tokens)
        response = await completion(client)
        assert response.status_code == 429
        assert response.json()["error"]["code"] == code
        assert not provider_calls
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_concurrent_reservations_cannot_overdraw_token_budget(settings):
    await prepare_db(settings)
    engine = create_async_engine(settings.database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        team = Team(slug="concurrent", budget_inr=Decimal("100"), token_budget=15)
        session.add(team)
        await session.commit()
        team_id = team.id

    accountant = UsageAccountant(factory, settings)
    estimate = type("Estimate", (), {"tokens": 10, "cost_inr": Decimal("0")})()
    ids = [uuid4(), uuid4()]
    results = await asyncio.gather(
        *(
            accountant.reserve(
                request_id,
                request_id,
                team_id,
                15,
                Decimal("100"),
                estimate,
            )
            for request_id in ids
        ),
        return_exceptions=True,
    )
    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, BudgetExceeded) for result in results) == 1
    async with factory() as session:
        usage = await session.get(TeamUsage, team_id)
        assert usage.reserved_tokens == 10
    await engine.dispose()


@pytest.mark.asyncio
async def test_nonstream_usage_is_persisted_exactly_with_decimal_inr_cost(settings):
    app, context, client = await open_gateway(settings)
    try:
        response = await completion(client)
        assert response.status_code == 200
        assert response.json()["usage"]["total_tokens"] == 5
        async with app.state.session_factory() as session:
            record = await session.scalar(select(UsageRecord))
            usage = await session.get(TeamUsage, record.team_id)
            reservation = await session.scalar(
                select(UsageReservation).where(
                    UsageReservation.request_id == record.request_id
                )
            )
        assert record.input_tokens == 3
        assert record.output_tokens == 2
        assert record.total_tokens == 5
        assert record.provider == "groq"
        assert record.model == "test-model"
        assert str(record.request_id) == response.headers["x-request-id"]
        assert record.team_id == usage.team_id
        assert record.api_key_id is not None
        assert record.created_at is not None
        assert record.cost_inr == Decimal("0.00056000")
        assert usage.used_tokens == 5
        assert usage.reserved_tokens == 0
        assert usage.reserved_inr == Decimal("0E-8")
        assert reservation is None
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_reused_request_id_does_not_collide_reservations(settings):
    app, context, client = await open_gateway(settings)
    try:
        headers = {
            "Authorization": "Bearer legacy-client-secret",
            "X-Request-ID": str(uuid4()),
        }
        first = await completion(client, headers=headers)
        second = await completion(client, headers=headers)
        assert first.status_code == second.status_code == 200
        async with app.state.session_factory() as session:
            records = list(await session.scalars(select(UsageRecord)))
            reservations = list(await session.scalars(select(UsageReservation)))
        assert len(records) == 2
        assert records[0].request_id == records[1].request_id
        assert reservations == []
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider"),
    [("test-model", "groq"), ("gemini-model", "gemini")],
)
async def test_stream_usage_is_requested_and_persisted(settings, model, provider):
    if provider == "gemini":
        settings.gateway_model_metadata_json = json.dumps(
            MODEL_CONFIG
            + [
                {
                    **MODEL_CONFIG[0],
                    "model_id": "gemini-model",
                    "provider": "gemini",
                    "provider_model_id": "gemini-upstream",
                }
            ]
        )
    stream = (
        'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}\n\n'
        "data: [DONE]\n\n"
    )
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200, text=stream, headers={"content-type": "text/event-stream"}
        )

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer legacy-client-secret"},
            json={
                "model": model,
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert response.status_code == 200
        assert "data: [DONE]" in response.text
        assert payloads[0]["stream_options"]["include_usage"] is True
        async with app.state.session_factory() as session:
            record = await session.scalar(select(UsageRecord))
        assert record.input_tokens == 4
        assert record.output_tokens == 3
        assert record.total_tokens == 7
        assert record.status == "succeeded"
        assert record.provider == provider
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_retry_and_fallback_attempts_are_accounted_separately(settings):
    settings.gateway_model_metadata_json = json.dumps(
        MODEL_CONFIG
        + [
            {
                **MODEL_CONFIG[0],
                "model_id": "gemini-model",
                "provider": "gemini",
                "provider_model_id": "gemini-upstream",
                "input_price_per_million_usd": 3,
                "output_price_per_million_usd": 4,
            }
        ]
    )
    provider_requests = []

    def handler(request):
        provider_requests.append(request)
        if "provider.test" in str(request.url):
            return httpx.Response(
                500,
                json={
                    "error": {"message": "retry"},
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 1,
                        "total_tokens": 3,
                    },
                },
            )
        return provider_response(request)

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await completion(client)
        assert response.status_code == 200
        assert response.headers["x-tomato-provider"] == "gemini"
        async with app.state.session_factory() as session:
            records = list(
                await session.scalars(
                    select(UsageRecord).order_by(UsageRecord.created_at, UsageRecord.id)
                )
            )
        assert len(provider_requests) == 3
        assert sorted((record.provider, record.status) for record in records) == [
            ("gemini", "succeeded"),
            ("groq", "failed"),
            ("groq", "failed"),
        ]
        failed_attempts = [record for record in records if record.provider == "groq"]
        assert [
            (
                record.input_tokens,
                record.output_tokens,
                record.total_tokens,
                record.usage_basis,
            )
            for record in failed_attempts
        ] == [(2, 1, 3, "provider_reported")] * 2
        assert all(record.usage_basis == "provider_reported" for record in failed_attempts)
        assert next(record for record in records if record.provider == "gemini").total_tokens == 5
        assert sum(record.total_tokens for record in records) == 11
        async with app.state.session_factory() as session:
            usage = await session.scalar(select(TeamUsage))
        assert usage.used_tokens == 11
        assert usage.spent_inr == Decimal("0.00200000")
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_missing_provider_usage_is_estimated_and_labeled(settings):
    def handler(request):
        response = provider_response(request).json()
        response.pop("usage")
        return httpx.Response(200, json=response)

    app, context, client = await open_gateway(settings, handler)
    try:
        assert (await completion(client)).status_code == 200
        async with app.state.session_factory() as session:
            record = await session.scalar(select(UsageRecord))
            usage = await session.get(TeamUsage, record.team_id)
        assert record.input_tokens is None
        assert record.output_tokens is None
        assert record.total_tokens is None
        assert record.cost_inr is None
        assert record.estimated_input_tokens > 0
        assert record.estimated_output_tokens == 10
        assert record.estimated_total_tokens == (
            record.estimated_input_tokens + record.estimated_output_tokens
        )
        assert record.estimated_cost_inr > 0
        assert record.usage_basis == "estimated"
        assert usage.used_tokens == record.estimated_total_tokens
        assert usage.spent_inr == record.estimated_cost_inr
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_partial_provider_usage_is_preserved_and_only_missing_component_estimated(settings):
    def handler(request):
        response = provider_response(request).json()
        response["usage"] = {"prompt_tokens": 4}
        return httpx.Response(200, json=response)

    app, context, client = await open_gateway(settings, handler)
    try:
        assert (await completion(client)).status_code == 200
        async with app.state.session_factory() as session:
            record = await session.scalar(select(UsageRecord))
            usage = await session.get(TeamUsage, record.team_id)
        assert record.input_tokens == 4
        assert record.output_tokens is None
        assert record.total_tokens is None
        assert record.estimated_input_tokens is None
        assert record.estimated_output_tokens == 10
        assert record.estimated_total_tokens == 14
        assert record.cost_inr == Decimal("0.00032000")
        assert record.estimated_cost_inr == Decimal("0.00160000")
        assert record.usage_basis == "mixed"
        assert usage.used_tokens == 14
        assert usage.spent_inr == Decimal("0.00192000")
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_failed_dispatched_attempt_is_estimated_and_reservation_released(settings):
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "invalid"}})

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await completion(client)
        assert response.status_code == 400
        async with app.state.session_factory() as session:
            record = await session.scalar(select(UsageRecord))
            usage = await session.get(TeamUsage, record.team_id)
            reservation = await session.scalar(
                select(UsageReservation).where(
                    UsageReservation.request_id == record.request_id
                )
            )
        assert record.status == "failed"
        assert record.total_tokens is None
        assert record.usage_basis == "estimated"
        assert record.estimated_total_tokens > 0
        assert record.estimated_cost_inr > 0
        assert usage.used_tokens == record.estimated_total_tokens
        assert usage.spent_inr == record.estimated_cost_inr
        assert usage.reserved_tokens == 0
        assert usage.reserved_inr == Decimal("0E-8")
        assert reservation is None
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_redis_failure_fails_closed(settings):
    class FailedLimiter:
        async def consume(self, api_key_id, limit):
            raise RateLimitUnavailable("redis offline")

    app, context, client = await open_gateway(settings, limiter=FailedLimiter())
    try:
        response = await completion(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "quota_unavailable"
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_accounting_database_failure_fails_closed(settings, monkeypatch):
    app, context, client = await open_gateway(settings)
    try:
        async def fail_reserve(*args, **kwargs):
            from app.usage import UsageAccountingUnavailable

            raise UsageAccountingUnavailable("database offline")

        monkeypatch.setattr(app.state.usage_accountant, "reserve", fail_reserve)
        response = await completion(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "usage_accounting_unavailable"
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_unpriced_eligible_model_fails_closed(settings):
    settings.gateway_model_metadata_json = json.dumps(
        [{"model_id": "test-model", "provider": "groq"}]
    )
    provider_calls = []

    def handler(request):
        provider_calls.append(request)
        return provider_response(request)

    app, context, client = await open_gateway(settings, handler)
    try:
        response = await completion(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "model_pricing_unconfigured"
        assert not provider_calls
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_reconciliation_database_failure_returns_503_after_upstream(settings, monkeypatch):
    provider_calls = []

    def handler(request):
        provider_calls.append(request)
        return provider_response(request)

    app, context, client = await open_gateway(settings, handler)
    try:
        async def fail_reconcile(**kwargs):
            from app.usage import UsageAccountingUnavailable

            raise UsageAccountingUnavailable("database offline")

        monkeypatch.setattr(app.state.usage_accountant, "reconcile", fail_reconcile)
        response = await completion(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "usage_accounting_unavailable"
        assert provider_calls
        async with app.state.session_factory() as session:
            reservation = await session.scalar(select(UsageReservation))
        assert reservation is not None
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_usage_reservation_release_for_cancelled_request(settings):
    await prepare_db(settings)
    engine = create_async_engine(settings.database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        team = Team(slug="cancelled", budget_inr=Decimal("100"), token_budget=1000)
        session.add(team)
        await session.commit()
        team_id = team.id
    accountant = UsageAccountant(factory, settings)
    reservation_id = uuid4()
    request_id = uuid4()
    await accountant.reserve(
        reservation_id,
        request_id,
        team_id,
        1000,
        Decimal("100"),
        type("Estimate", (), {"tokens": 20, "cost_inr": Decimal("1.25")})(),
    )
    await accountant.reconcile(
        reservation_id=reservation_id,
        request_id=request_id,
        team_id=team_id,
        api_key_id=uuid4(),
        attempts=[
            {
                "provider": "groq",
                "model": "test-model",
                "status": "cancelled",
                "dispatched": True,
            }
        ],
        final_attempt_index=0,
        totals=None,
        model_by_id=ModelCatalog.from_settings(settings).by_model_id,
        commit_usage=False,
        payload={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
    )
    async with factory() as session:
        usage = await session.get(TeamUsage, team_id)
        reservation = await session.get(UsageReservation, reservation_id)
        record = await session.scalar(
            select(UsageRecord).where(UsageRecord.request_id == request_id)
        )
    assert usage.reserved_tokens == 0
    assert usage.reserved_inr == Decimal("0E-8")
    assert usage.used_tokens > 0
    assert usage.spent_inr > 0
    assert reservation is None
    assert record.status == "cancelled"
    assert record.input_tokens is None
    assert record.usage_basis == "estimated"
    assert record.estimated_cost_inr == usage.spent_inr
    with pytest.raises(UsageAccountingUnavailable):
        await accountant.reconcile(
            reservation_id=reservation_id,
            request_id=request_id,
            team_id=team_id,
            api_key_id=record.api_key_id,
            attempts=[
                {
                    "provider": "groq",
                    "model": "test-model",
                    "status": "cancelled",
                    "dispatched": True,
                }
            ],
            final_attempt_index=0,
            totals=None,
            model_by_id=ModelCatalog.from_settings(settings).by_model_id,
            commit_usage=False,
            payload={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
        )
    async with factory() as session:
        usage = await session.get(TeamUsage, team_id)
        records = list(
            await session.scalars(
                select(UsageRecord).where(UsageRecord.request_id == request_id)
            )
        )
    assert len(records) == 1
    assert usage.used_tokens == record.estimated_total_tokens
    assert usage.spent_inr == record.estimated_cost_inr
    await engine.dispose()


@pytest.mark.asyncio
async def test_simulated_attempt_is_not_charged(settings):
    settings.gateway_model_metadata_json = json.dumps(
        MODEL_CONFIG
        + [
            {
                **MODEL_CONFIG[0],
                "model_id": "gemini-model",
                "provider": "gemini",
                "provider_model_id": "gemini-upstream",
            }
        ]
    )
    app, context, client = await open_gateway(settings)
    try:
        settings.gateway_eval_enabled = True
        response = await completion(
            client,
            headers={
                "Authorization": "Bearer legacy-client-secret",
                "X-Tomato-Chaos": "fail-provider=groq",
            },
        )
        assert response.status_code == 200
        async with app.state.session_factory() as session:
            records = list(await session.scalars(select(UsageRecord)))
            usage = await session.scalar(select(TeamUsage))
        simulated = next(record for record in records if record.status == "simulated_failure")
        assert simulated.usage_basis == "not_attempted"
        assert simulated.estimated_cost_inr is None
        assert usage.used_tokens == 5
        assert usage.spent_inr == Decimal("0.00056000")
    finally:
        await close_gateway(context, client)


@pytest.mark.asyncio
async def test_stream_transport_exception_log_excludes_exception_text(caplog):
    from app.providers.base import ProviderTransportError
    from app.providers.openai_compat import OpenAICompatProvider

    secret_text = "https://provider.test/?api_key=never-log-this"

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadError(secret_text)
            yield b""

        async def aclose(self):
            return None

    async def handler(request):
        return httpx.Response(
            200,
            stream=BrokenStream(),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatProvider(
            client, "https://provider.test/v1", "provider-secret"
        )
        stream = await provider.stream_chat_completion({})
        with pytest.raises(ProviderTransportError):
            async for _ in stream:
                pass

    assert secret_text not in caplog.text
    assert any(
        getattr(record, "exception_type", None) == "ReadError"
        for record in caplog.records
    )


def test_decimal_cost_calculation_does_not_round_through_float(settings):
    catalog = ModelCatalog.from_settings(settings)
    estimate = estimate_reservation(
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": 10},
        [catalog.by_model_id["test-model"]],
        settings,
    )
    assert isinstance(estimate.cost_inr, Decimal)
    assert estimate.cost_inr > 0
