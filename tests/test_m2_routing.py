import asyncio
import json

import httpx
import pytest

from app.circuit_breaker import CircuitBreaker, CircuitState
from app.config import Settings
from app.main import _committed_stream, create_app
from app.model_catalog import ModelCatalog
from app.providers.base import (
    ProviderAdapter,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)
from app.routing import (
    AllProvidersFailedError,
    RoutingDiagnostics,
    RoutingService,
)
from app.rate_limiting import InMemoryRateLimiter


MODEL_METADATA = [
    {
        "model_id": "groq-model",
        "provider": "groq",
        "provider_model_id": "groq-upstream",
        "input_price_per_million_usd": 1,
        "output_price_per_million_usd": 1,
        "initial_latency_ms": 500,
        "quality_score": 0.6,
    },
    {
        "model_id": "gemini-model",
        "provider": "gemini",
        "provider_model_id": "gemini-upstream",
        "input_price_per_million_usd": 10,
        "output_price_per_million_usd": 10,
        "initial_latency_ms": 100,
        "quality_score": 0.95,
    },
]


class FakeProvider(ProviderAdapter):
    def __init__(self, result=None, failures=None, stream_factory=None):
        self.result = result or {"choices": [{"message": {"content": "ok"}}]}
        self.failures = list(failures or [])
        self.payloads = []
        self.stream_factory = stream_factory

    async def chat_completion(self, payload):
        self.payloads.append(payload)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return self.result

    async def stream_chat_completion(self, payload):
        self.payloads.append(payload)
        if self.stream_factory:
            return self.stream_factory()

        async def chunks():
            yield "data: {\"choices\":[]}\n\n"

        return chunks()


def routing_setup(*, retries=0, deadline=2):
    settings = Settings(
        gateway_default_model="groq-model",
        gateway_provider_name="groq",
        gateway_max_retries=retries,
        gateway_request_deadline_seconds=deadline,
        gateway_retry_base_seconds=0,
        gateway_retry_max_seconds=0,
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
        gateway_circuit_failure_threshold=20,
    )
    providers = {"groq": FakeProvider(), "gemini": FakeProvider()}
    catalog = ModelCatalog.from_settings(settings)
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    service = RoutingService(
        settings,
        providers,
        catalog,
        sleep=sleep,
        jitter=lambda low, high: 0,
    )
    return settings, providers, service, sleeps


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("cheapest", "groq-model"),
        ("fastest", "gemini-model"),
        ("best_quality", "gemini-model"),
    ],
)
def test_unknown_and_auto_models_follow_policy(policy, expected):
    _, _, service, _ = routing_setup()
    for name in ("unknown-model", "auto"):
        candidates = service.candidates(
            name, policy, {"messages": [{"role": "user", "content": "Hi"}]}
        )
        assert candidates[0].model_id == expected


def test_known_model_prefers_its_provider_and_rewrites_upstream_model():
    _, providers, service, _ = routing_setup()
    candidates = service.candidates(
        "gemini-model", "cheapest", {"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert candidates[0].provider == "gemini"

    async def run():
        await service.complete(
            {"model": "gemini-model", "messages": [{"role": "user", "content": "Hi"}]},
            "cheapest",
            RoutingDiagnostics("request", "team", "cheapest"),
        )

    asyncio.run(run())
    assert providers["gemini"].payloads[0]["model"] == "gemini-upstream"


def test_candidate_filtering_respects_stream_tool_and_conversation_capabilities():
    settings, providers, _, _ = routing_setup()
    settings.gateway_model_metadata_json = json.dumps(
        [
            {**MODEL_METADATA[0], "supports_tools": False},
            {**MODEL_METADATA[1], "supports_multiturn": False},
        ]
    )
    service = RoutingService(
        settings, providers, ModelCatalog.from_settings(settings)
    )
    candidates = service.candidates(
        "auto",
        "cheapest",
        {
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "tool_calls": [{"id": "call_1"}]},
            ],
        },
    )
    assert candidates == []


@pytest.mark.parametrize(
    "failure",
    [
        ProviderUpstreamError(429, {"error": {"message": "busy"}}),
        ProviderUpstreamError(500, {"error": {"message": "broken"}}),
        ProviderTimeoutError("timeout"),
    ],
)
@pytest.mark.asyncio
async def test_retryable_provider_failure_falls_back(failure):
    _, providers, service, _ = routing_setup()
    providers["groq"].failures = [failure]
    route = await service.complete(
        {"model": "groq-model", "messages": [{"role": "user", "content": "Hi"}]},
        "cheapest",
        RoutingDiagnostics("request", "team", "cheapest"),
    )
    assert route.provider_name == "gemini"
    assert providers["gemini"].payloads[0]["model"] == "gemini-upstream"


@pytest.mark.asyncio
async def test_retries_are_bounded_and_honor_retry_after_within_deadline():
    settings, providers, _, sleeps = routing_setup(retries=2)
    providers["groq"].failures = [
        ProviderUpstreamError(429, {}, {"Retry-After": "0.25"}),
        ProviderUpstreamError(429, {}),
        ProviderUpstreamError(429, {}),
    ]
    service = RoutingService(
        settings,
        providers,
        ModelCatalog.from_settings(settings),
        sleep=lambda delay: _record_sleep(sleeps, delay),
        jitter=lambda low, high: high,
    )
    diagnostics = RoutingDiagnostics("request", "team", "cheapest")
    route = await service.complete(
        {"model": "groq-model", "messages": [{"role": "user", "content": "Hi"}]},
        "cheapest",
        diagnostics,
    )
    assert route.provider_name == "gemini"
    assert diagnostics.retries == 2
    assert sleeps == [0.25, 0]
    assert len(providers["groq"].payloads) == 3


async def _record_sleep(sleeps, delay):
    sleeps.append(delay)


@pytest.mark.asyncio
async def test_non_retryable_client_error_is_not_retried():
    _, providers, service, _ = routing_setup(retries=2)
    providers["groq"].failures = [ProviderUpstreamError(400, {"error": "bad"})]
    diagnostics = RoutingDiagnostics("request", "team", "cheapest")
    with pytest.raises(ProviderUpstreamError):
        await service.complete(
            {"model": "groq-model", "messages": [{"role": "user", "content": "Hi"}]},
            "cheapest",
            diagnostics,
        )
    assert len(providers["groq"].payloads) == 1
    assert diagnostics.retries == 0


@pytest.mark.asyncio
async def test_circuit_opens_half_open_limits_probes_and_recovers():
    now = [0.0]
    breaker = CircuitBreaker(1, 10, 1, clock=lambda: now[0])
    permit = await breaker.try_acquire()
    await breaker.record_failure(permit)
    assert (await breaker.snapshot()).state is CircuitState.OPEN
    assert await breaker.try_acquire() is None
    now[0] = 10
    probe = await breaker.try_acquire()
    assert probe is not None and probe.half_open
    assert await breaker.try_acquire() is None
    await breaker.record_success(probe)
    assert (await breaker.snapshot()).state is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_concurrent_half_open_requests_respect_probe_limit():
    now = [0.0]
    breaker = CircuitBreaker(1, 1, 2, clock=lambda: now[0])
    await breaker.record_failure(await breaker.try_acquire())
    now[0] = 1
    probes = await asyncio.gather(*(breaker.try_acquire() for _ in range(8)))
    assert sum(probe is not None for probe in probes) == 2


@pytest.mark.asyncio
async def test_stream_preflight_failure_falls_back_before_route_is_returned():
    _, providers, service, _ = routing_setup()

    async def broken_stream():
        raise ProviderTransportError("preflight failed")
        yield ""

    providers["groq"].stream_factory = broken_stream
    route = await service.stream(
        {
            "model": "groq-model",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        },
        "cheapest",
        RoutingDiagnostics("request", "team", "cheapest"),
    )
    assert route.provider_name == "gemini"
    assert route.first_chunk.startswith("data:")
    assert len(providers["groq"].payloads) == 1
    await route.breaker.record_success(route.permit)
    await route.iterator.aclose()


@pytest.mark.asyncio
async def test_midstream_failure_emits_sse_error_without_restarting():
    _, providers, service, _ = routing_setup()

    async def broken_stream():
        yield "data: {\"choices\":[]}\n\n"
        raise ProviderTransportError("connection lost")

    providers["groq"].stream_factory = broken_stream
    diagnostics = RoutingDiagnostics("request", "team", "cheapest")
    route = await service.stream(
        {
            "model": "groq-model",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        },
        "cheapest",
        diagnostics,
    )
    chunks = [
        chunk async for chunk in _committed_stream(route, diagnostics)
    ]
    assert len(chunks) == 2
    assert "data: [DONE]" not in chunks[-1]
    assert '"error"' in chunks[-1]
    assert len(providers["gemini"].payloads) == 0
    assert (await route.breaker.snapshot()).failures == 1


@pytest.mark.asyncio
async def test_stream_cancellation_closes_upstream_and_abandons_permit():
    _, providers, service, _ = routing_setup()
    breaker = CircuitBreaker(1, 0, 2)
    await breaker.record_failure(await breaker.try_acquire())
    held_probe = await breaker.try_acquire()
    assert held_probe is not None and held_probe.half_open
    baseline = await breaker.snapshot()
    service.circuits["groq"] = breaker
    closed = asyncio.Event()

    async def cancellable_stream():
        try:
            yield "data: {\"choices\":[]}\n\n"
            await asyncio.Event().wait()
        finally:
            closed.set()

    providers["groq"].stream_factory = cancellable_stream
    route = await service.stream(
        {
            "model": "groq-model",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        },
        "cheapest",
        RoutingDiagnostics("request", "team", "cheapest"),
    )
    stream = _committed_stream(route, RoutingDiagnostics("request", "team", "cheapest"))
    assert await stream.__anext__() == route.first_chunk
    next_chunk = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    next_chunk.cancel()
    with pytest.raises(asyncio.CancelledError):
        await next_chunk
    assert closed.is_set()
    snapshot = await route.breaker.snapshot()
    assert snapshot.failures == baseline.failures
    assert snapshot.half_open_probes == baseline.half_open_probes


@pytest.mark.asyncio
async def test_all_providers_failing_returns_structured_last_error():
    _, providers, service, _ = routing_setup()
    providers["groq"].failures = [ProviderUpstreamError(500, {})]
    providers["gemini"].failures = [ProviderUpstreamError(503, {})]
    with pytest.raises(AllProvidersFailedError) as error:
        await service.complete(
            {"model": "groq-model", "messages": [{"role": "user", "content": "Hi"}]},
            "cheapest",
            RoutingDiagnostics("request", "team", "cheapest"),
        )
    assert error.value.last_error.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chaos_provider", "model_name", "successful_provider"),
    [
        ("groq", "groq-model", "gemini"),
        ("gemini", "gemini-model", "groq"),
    ],
)
async def test_eval_chaos_is_request_scoped_and_falls_back(
    tmp_path, chaos_provider, model_name, successful_provider
):
    database_path = (tmp_path / "chaos.db").as_posix()
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="test-provider-key",
        gateway_client_api_key="test-client-key",
        gateway_default_model="groq-model",
        gemini_api_key="test-gemini-key",
        gateway_eval_enabled=True,
        gateway_semantic_cache_enabled=False,
        gateway_max_retries=1,
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
    )
    completion = {
        "id": "chatcmpl",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    }

    def handler(request: httpx.Request):
        return httpx.Response(200, json=completion)

    from sqlalchemy.ext.asyncio import create_async_engine
    from app.models import Base

    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=InMemoryRateLimiter(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": "Bearer test-client-key",
                    "X-Tomato-Chaos": f"fail-provider={chaos_provider}",
                },
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
        groq_state = await app.state.routing_service.circuits["groq"].snapshot()
        gemini_state = await app.state.routing_service.circuits["gemini"].snapshot()
    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == successful_provider
    assert groq_state.failures == 0
    assert gemini_state.failures == 0
