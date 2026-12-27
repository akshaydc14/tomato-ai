import json
from decimal import Decimal
import time
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import Settings
from app.main import create_app
from app.models import Base, EvaluationJob, PromptVersion, Team, UsageRecord
from app.prompting import TemplateError, render_template
from app.rate_limiting import (
    InMemoryRateLimiter,
    RateLimitResult,
    RateLimiter,
)


MODEL_METADATA = [
    {
        "model_id": "eval-groq",
        "provider": "groq",
        "provider_model_id": "upstream-groq",
        "input_price_per_million_usd": 1,
        "output_price_per_million_usd": 2,
        "initial_latency_ms": 100,
        "quality_score": 0.6,
    },
    {
        "model_id": "eval-gemini",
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
    database_path = (tmp_path / "m6.db").as_posix()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{database_path}",
        gateway_provider_name="groq",
        gateway_base_url="https://groq.test/v1",
        gateway_api_key="groq-provider-secret",
        gateway_client_api_key="m6-client-key",
        gateway_default_model="eval-groq",
        gateway_model_metadata_json=json.dumps(MODEL_METADATA),
        gateway_max_retries=0,
        gateway_usd_to_inr=Decimal("80"),
        gateway_budget_max_output_tokens=16,
        gateway_semantic_cache_enabled=True,
        gateway_eval_enabled=True,
        gateway_eval_rate_limit_deadline_seconds=3,
        gemini_base_url="https://gemini.test/v1beta/openai/",
        gemini_api_key="gemini-provider-secret",
    )


def provider_handler(request: httpx.Request):
    if "embedContent" in str(request.url):
        return httpx.Response(
            200, json={"embedding": {"values": [1.0, 0.0, 0.0]}}
        )
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-m6",
            "object": "chat.completion",
            "created": 100,
            "model": "upstream",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "approved"},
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


async def open_gateway(
    settings,
    handler=provider_handler,
    rate_limiter: RateLimiter | None = None,
):
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(handler),
        rate_limiter=rate_limiter or InMemoryRateLimiter(),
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


def auth_headers(key="m6-client-key"):
    return {"Authorization": f"Bearer {key}"}


async def create_evaluation_job(client, headers, name, examples):
    await client.post(
        "/api/prompts",
        headers=headers,
        json={"name": name, "template": "Classify {{reason}}"},
    )
    await client.post(
        f"/api/prompts/{name}/versions",
        headers=headers,
        json={"template": "New classification: {{reason}}"},
    )
    dataset = await client.post(
        "/api/eval/datasets",
        headers=headers,
        json={"name": f"{name}-dataset", "examples": examples},
    )
    assert dataset.status_code == 201
    job = await client.post(
        "/api/eval/jobs",
        headers=headers,
        json={
            "prompt_name": name,
            "prompt_versions": [1, 2],
            "dataset_id": dataset.json()["id"],
            "models": ["eval-groq", "eval-gemini"],
        },
    )
    assert job.status_code == 202
    return job.json()["id"]


class WindowRateLimiter:
    def __init__(self):
        self._count = 0
        self._retry_not_before = 0.0
        self.calls = 0
        self.denied = 0

    async def consume(self, api_key_id, limit):
        del api_key_id
        self.calls += 1
        now = time.monotonic()
        if self._retry_not_before and now < self._retry_not_before:
            self.denied += 1
            return RateLimitResult(False, 1)
        if self._retry_not_before:
            self._retry_not_before = 0.0
            self._count = 0
        if self._count >= limit:
            self.denied += 1
            self._retry_not_before = now + 1.0
            return RateLimitResult(False, 1)
        self._count += 1
        return RateLimitResult(True, 1)


def test_template_rendering_requires_exact_scalar_variables():
    assert render_template(
        "Classify {{ reason }} for {{customer}}", {"reason": "late", "customer": "A"}
    ) == "Classify late for A"
    with pytest.raises(TemplateError, match="Missing required"):
        render_template("{{name}}", {})
    with pytest.raises(TemplateError, match="Unexpected"):
        render_template("{{name}}", {"name": "A", "extra": "value"})
    with pytest.raises(TemplateError, match="strings, numbers, or booleans"):
        render_template("{{name}}", {"name": ["A"]})
    with pytest.raises(TemplateError, match="invalid placeholder"):
        render_template("{{bad-name}}", {})


@pytest.mark.asyncio
async def test_prompt_registry_is_team_scoped_and_versions_are_immutable(settings):
    app, lifespan, client = await open_gateway(settings)
    try:
        created = await client.post(
            "/api/prompts",
            headers=auth_headers(),
            json={"name": "refund", "template": "Classify {{reason}}"},
        )
        assert created.status_code == 201
        assert created.json()["active_version"] == 1

        added = await client.post(
            "/api/prompts/refund/versions",
            headers=auth_headers(),
            json={"template": "New classification: {{reason}}"},
        )
        assert added.status_code == 201
        assert added.json()["version"] == 2

        second_team = await client.post(
            "/api/eval/team", json={"rpm": 20}, headers={}
        )
        assert second_team.status_code == 200
        hidden = await client.get(
            "/api/prompts/refund",
            headers=auth_headers(second_team.json()["api_key"]),
        )
        assert hidden.status_code == 404

        factory = async_sessionmaker(
            app.state.database_engine, expire_on_commit=False
        )
        async with factory() as session:
            version = await session.scalar(
                select(PromptVersion).where(PromptVersion.version_number == 1)
            )
            version.template = "mutated"
            with pytest.raises(ValueError, match="immutable"):
                await session.commit()
            await session.rollback()
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_evaluation_runs_four_way_without_cache_and_promotion_is_live(
    settings,
):
    provider_models = []
    provider_payloads = []
    embedding_requests = []

    def handler(request: httpx.Request):
        if "embedContent" in str(request.url):
            embedding_requests.append(str(request.url))
            return httpx.Response(
                200, json={"embedding": {"values": [1.0, 0.0, 0.0]}}
            )
        payload = json.loads(request.content)
        provider_models.append(payload["model"])
        provider_payloads.append(payload)
        return provider_handler(request)

    app, lifespan, client = await open_gateway(settings, handler)
    try:
        prompt = await client.post(
            "/api/prompts",
            headers=auth_headers(),
            json={"name": "refund", "template": "Classify {{reason}}"},
        )
        assert prompt.status_code == 201
        second_version = await client.post(
            "/api/prompts/refund/versions",
            headers=auth_headers(),
            json={"template": "New classification: {{reason}}"},
        )
        assert second_version.status_code == 201
        dataset = await client.post(
            "/api/eval/datasets",
            headers=auth_headers(),
            json={
                "name": "refund-cases",
                "examples": [
                    {
                        "input_variables": {"reason": "late delivery"},
                        "expected_output": "Approved",
                    }
                ],
            },
        )
        assert dataset.status_code == 201
        job_response = await client.post(
            "/api/eval/jobs",
            headers=auth_headers(),
            json={
                "prompt_name": "refund",
                "prompt_versions": [1, 2],
                "dataset_id": dataset.json()["id"],
                "models": ["eval-groq", "eval-gemini"],
            },
        )
        assert job_response.status_code == 202
        await app.state.evaluation_worker._queue.join()

        job = await client.get(
            f"/api/eval/jobs/{job_response.json()['id']}", headers=auth_headers()
        )
        body = job.json()
        assert body["status"] == "completed"
        assert len(body["results"]) == 4
        assert {result["model"] for result in body["results"]} == {
            "eval-groq",
            "eval-gemini",
        }
        assert all(result["correct"] for result in body["results"])
        assert all(result["total_tokens"] == 5 for result in body["results"])
        assert all(result["cost_inr"] is not None for result in body["results"])
        assert len(body["metrics"]) == 4
        assert all(
            metric["accuracy"] == 1.0
            and metric["p50_latency_ms"] is not None
            and metric["p95_latency_ms"] is not None
            and metric["total_tokens"] == 5
            for metric in body["metrics"]
        )
        assert sorted(provider_models) == [
            "upstream-gemini",
            "upstream-gemini",
            "upstream-groq",
            "upstream-groq",
        ]
        assert embedding_requests == []

        promotion = await client.post(
            "/api/prompts/refund/promote",
            headers=auth_headers(),
            json={"version": 2},
        )
        assert promotion.status_code == 200
        assert promotion.json()["active_version"] == 2

        completion = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "eval-groq",
                "prompt_name": "refund",
                "prompt_variables": {"reason": "late delivery"},
            },
        )
        assert completion.status_code == 200
        assert provider_models[-1] == "upstream-groq"
        assert provider_payloads[-1]["messages"] == [
            {"role": "user", "content": "New classification: late delivery"}
        ]
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_evaluation_failure_does_not_fallback_to_another_model(settings):
    provider_models = []

    def handler(request: httpx.Request):
        model = json.loads(request.content)["model"]
        provider_models.append(model)
        if model == "upstream-gemini":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return provider_handler(request)

    app, lifespan, client = await open_gateway(settings, handler)
    try:
        await client.post(
            "/api/prompts",
            headers=auth_headers(),
            json={"name": "refund", "template": "Classify {{reason}}"},
        )
        await client.post(
            "/api/prompts/refund/versions",
            headers=auth_headers(),
            json={"template": "New classification: {{reason}}"},
        )
        dataset = await client.post(
            "/api/eval/datasets",
            headers=auth_headers(),
            json={
                "name": "refund-cases",
                "examples": [
                    {
                        "input_variables": {"reason": "late delivery"},
                        "expected_output": "approved",
                    }
                ],
            },
        )
        job_response = await client.post(
            "/api/eval/jobs",
            headers=auth_headers(),
            json={
                "prompt_name": "refund",
                "prompt_versions": [1, 2],
                "dataset_id": dataset.json()["id"],
                "models": ["eval-gemini", "eval-groq"],
            },
        )
        assert job_response.status_code == 202
        await app.state.evaluation_worker._queue.join()

        job = await client.get(
            f"/api/eval/jobs/{job_response.json()['id']}", headers=auth_headers()
        )
        results = job.json()["results"]
        assert job.json()["status"] == "partial"
        assert job.json()["successful_count"] == 2
        assert job.json()["failed_count"] == 2
        assert [row["error_code"] for row in results if row["model"] == "eval-gemini"] == [
            "upstream_error",
            "upstream_error",
        ]
        assert all(row["provider"] is None for row in results if row["model"] == "eval-gemini")
        assert all(row["provider"] == "groq" for row in results if row["model"] == "eval-groq")
        assert provider_models == [
            "upstream-gemini",
            "upstream-groq",
            "upstream-gemini",
            "upstream-groq",
        ]
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_evaluation_routes_are_disabled_when_flag_is_off(settings):
    settings.gateway_eval_enabled = False
    app, lifespan, client = await open_gateway(settings)
    try:
        providers = await client.get("/api/eval/providers")
        datasets = await client.get(
            "/api/eval/datasets", headers=auth_headers()
        )
        assert providers.status_code == 404
        assert datasets.status_code == 404
        assert app.state.evaluation_worker is None
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_worker_persists_unexpected_job_failure(settings):
    app, lifespan, client = await open_gateway(settings)
    try:
        async with app.state.session_factory() as session:
            team = await session.scalar(
                select(Team).where(Team.slug == "legacy-default")
            )
            job = EvaluationJob(
                team_id=team.id,
                dataset_id=uuid4(),
                prompt_version_ids=[],
                model_ids=[],
                status="queued",
            )
            session.add(job)
            await session.commit()
            job_id = job.id

        app.state.evaluation_worker.enqueue(job_id)
        await app.state.evaluation_worker._queue.join()
        response = await client.get(
            f"/api/eval/jobs/{job_id}", headers=auth_headers()
        )
        assert response.status_code == 200
        assert response.json()["status"] == "failed"
        assert response.json()["error_code"] == "evaluation_worker_error"
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_worker_retries_rate_limited_examples_without_duplicate_inference(
    settings,
):
    limiter = WindowRateLimiter()
    provider_models = []

    def handler(request: httpx.Request):
        provider_models.append(json.loads(request.content)["model"])
        return provider_handler(request)

    app, lifespan, client = await open_gateway(
        settings, handler, rate_limiter=limiter
    )
    try:
        created_team = await client.post("/api/eval/team", json={"rpm": 10})
        headers = auth_headers(created_team.json()["api_key"])
        examples = [
            {
                "input_variables": {"reason": f"case {index}"},
                "expected_output": "approved",
            }
            for index in range(6)
        ]
        job_id = await create_evaluation_job(
            client, headers, "rpm-retry", examples
        )
        await app.state.evaluation_worker._queue.join()

        response = await client.get(
            f"/api/eval/jobs/{job_id}", headers=headers
        )
        result = response.json()
        assert result["status"] == "completed"
        assert result["successful_count"] == 24
        assert result["failed_count"] == 0
        assert len(result["results"]) == 24
        assert all(metric["successful_count"] == 6 for metric in result["metrics"])
        assert all(metric["failed_count"] == 0 for metric in result["metrics"])
        assert limiter.calls == 26
        assert limiter.denied == 2
        assert len(provider_models) == 24
        assert provider_models.count("upstream-groq") == 12
        assert provider_models.count("upstream-gemini") == 12
        assert len(
            {
                (
                    row["prompt_version"],
                    row["model"],
                    row["example_id"],
                )
                for row in result["results"]
            }
        ) == 24

        async with app.state.session_factory() as session:
            usage_count = await session.scalar(
                select(func.count()).select_from(UsageRecord)
            )
        assert usage_count == 24
    finally:
        await close_gateway(lifespan, client)


@pytest.mark.asyncio
async def test_rate_limit_deadline_records_partial_results_and_counts(settings):
    settings.gateway_eval_rate_limit_deadline_seconds = 0.05
    limiter = WindowRateLimiter()
    provider_models = []

    def handler(request: httpx.Request):
        provider_models.append(json.loads(request.content)["model"])
        return provider_handler(request)

    app, lifespan, client = await open_gateway(
        settings, handler, rate_limiter=limiter
    )
    try:
        created_team = await client.post("/api/eval/team", json={"rpm": 1})
        headers = auth_headers(created_team.json()["api_key"])
        job_id = await create_evaluation_job(
            client,
            headers,
            "rpm-deadline",
            [
                {
                    "input_variables": {"reason": "late delivery"},
                    "expected_output": "approved",
                }
            ],
        )
        await app.state.evaluation_worker._queue.join()

        response = await client.get(
            f"/api/eval/jobs/{job_id}", headers=headers
        )
        result = response.json()
        assert result["status"] == "partial"
        assert result["successful_count"] == 1
        assert result["failed_count"] == 3
        assert len(result["results"]) == 4
        assert sum(metric["successful_count"] for metric in result["metrics"]) == 1
        assert sum(metric["failed_count"] for metric in result["metrics"]) == 3
        assert sum(metric["accuracy"] or 0 for metric in result["metrics"]) == 1
        assert [row["error_code"] for row in result["results"]].count(
            "rpm_limit_exceeded"
        ) == 3
        assert len(provider_models) == 1

        async with app.state.session_factory() as session:
            usage_count = await session.scalar(
                select(func.count()).select_from(UsageRecord)
            )
        assert usage_count == 1
    finally:
        await close_gateway(lifespan, client)
