import asyncio
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth import TeamAuthContext
from app.config import Settings
from app.guardrails import Guardrails
from app.model_catalog import ModelCatalog
from app.models import (
    ApiKey,
    EvaluationDataset,
    EvaluationExample,
    EvaluationJob,
    EvaluationResult,
    PromptVersion,
    RegisteredPrompt,
    Team,
)
from app.prompting import render_template
from app.providers.base import ProviderTransportError, ProviderUpstreamError
from app.rate_limiting import RateLimitUnavailable, RateLimiter
from app.routing import (
    AllProvidersFailedError,
    NoEligibleModelsError,
    RoutingDiagnostics,
    RoutingService,
)
from app.usage import (
    BudgetExceeded,
    PricingConfigurationError,
    RequestOutputLimitExceeded,
    UsageAccountant,
    UsageTotals,
    apply_output_limit,
    calculate_cost_inr,
    estimate_reservation,
)

logger = logging.getLogger(__name__)


def normalize_evaluation_output(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", normalized, flags=re.UNICODE))


def score_exact_match(expected: str, actual: str) -> bool:
    return normalize_evaluation_output(expected) == normalize_evaluation_output(actual)


@dataclass(frozen=True)
class EvaluationCaseOutcome:
    provider: str | None = None
    actual_output: str | None = None
    is_correct: bool | None = None
    latency_ms: Decimal | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost_inr: Decimal | None = None
    error_code: str | None = None


class EvaluationWorker:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        model_catalog: ModelCatalog,
        routing_service: RoutingService,
        rate_limiter: RateLimiter,
        usage_accountant: UsageAccountant,
        guardrails: Guardrails,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._model_catalog = model_catalog
        self._routing_service = routing_service
        self._rate_limiter = rate_limiter
        self._usage_accountant = usage_accountant
        self._guardrails = guardrails
        self._queue: asyncio.Queue[UUID] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(EvaluationJob)
                    .where(EvaluationJob.status == "running")
                    .values(status="queued", started_at=None)
                )
                queued_ids = list(
                    await session.scalars(
                        select(EvaluationJob.id)
                        .where(EvaluationJob.status == "queued")
                        .order_by(EvaluationJob.created_at)
                    )
                )
        self._task = asyncio.create_task(self._run(), name="tomato-evaluation-worker")
        for job_id in queued_ids:
            self._queue.put_nowait(job_id)

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    def enqueue(self, job_id: UUID) -> None:
        self._queue.put_nowait(job_id)

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._process_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._mark_job_failed(job_id, "evaluation_worker_error")
                logger.error(
                    "Evaluation job failed",
                    extra={
                        "job_id": str(job_id),
                        "error_type": type(exc).__name__,
                    },
                )
            finally:
                self._queue.task_done()

    async def _mark_job_failed(self, job_id: UUID, error_code: str) -> None:
        async with self._session_factory() as session:
            job = await session.get(EvaluationJob, job_id)
            if job is not None:
                job.status = "failed"
                job.error_code = error_code
                job.finished_at = datetime.now(timezone.utc)
                await session.commit()

    async def _process_job(self, job_id: UUID) -> None:
        async with self._session_factory() as session:
            job = await session.get(EvaluationJob, job_id)
            if job is None or job.status not in {"queued", "running"}:
                return
            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            job.error_code = None
            await session.commit()
            team_id = job.team_id
            dataset_id = job.dataset_id
            version_ids = [UUID(value) for value in job.prompt_version_ids]
            model_ids = list(job.model_ids)

        async with self._session_factory() as session:
            dataset = await session.scalar(
                select(EvaluationDataset).where(
                    EvaluationDataset.id == dataset_id,
                    EvaluationDataset.team_id == team_id,
                )
            )
            versions = list(
                await session.scalars(
                    select(PromptVersion)
                    .join(RegisteredPrompt)
                    .where(
                        PromptVersion.id.in_(version_ids),
                        RegisteredPrompt.team_id == team_id,
                    )
                )
            )
            examples = list(
                await session.scalars(
                    select(EvaluationExample)
                    .where(EvaluationExample.dataset_id == dataset_id)
                    .order_by(EvaluationExample.position)
                )
            )
            existing = list(
                await session.scalars(
                    select(EvaluationResult).where(EvaluationResult.job_id == job_id)
                )
            )
        if dataset is None or len(versions) != 2 or not examples:
            raise ValueError("Evaluation job references unavailable team data")
        if any(model_id not in self._model_catalog.by_model_id for model_id in model_ids):
            raise ValueError("Evaluation job references an unregistered model")

        existing_keys = {
            (row.prompt_version_id, row.model_id, row.example_id) for row in existing
        }
        failed_count = sum(1 for row in existing if row.error_code is not None)
        for version in sorted(versions, key=lambda row: row.version_number):
            for model_id in model_ids:
                for example in examples:
                    if (version.id, model_id, example.id) in existing_keys:
                        continue
                    outcome = await self._evaluate_case(
                        job_id, team_id, version, model_id, example
                    )
                    await self._store_outcome(
                        job_id, team_id, version, model_id, example, outcome
                    )
                    if outcome.error_code is not None:
                        failed_count += 1

        async with self._session_factory() as session:
            job = await session.get(EvaluationJob, job_id)
            if job is not None:
                job.status = "partial" if failed_count else "completed"
                job.finished_at = datetime.now(timezone.utc)
                await session.commit()

    async def _load_team_auth(self, team_id: UUID, api_key_id: UUID | None) -> TeamAuthContext | None:
        if api_key_id is None:
            return None
        async with self._session_factory() as session:
            result = await session.execute(
                select(ApiKey, Team)
                .join(Team, ApiKey.team_id == Team.id)
                .where(ApiKey.id == api_key_id, Team.id == team_id)
            )
            row = result.one_or_none()
            if row is None:
                return None
            api_key, team = row
            if not api_key.is_active:
                return None
            return TeamAuthContext(
                team_id=team.id,
                api_key_id=api_key.id,
                rpm_limit=api_key.rpm_limit,
                routing_policy=team.routing_policy,
                budget_inr=team.budget_inr,
                token_budget=team.token_budget,
                blocked_topics=tuple(team.blocked_topics or ()),
            )

    async def _evaluate_case(
        self,
        job_id: UUID,
        team_id: UUID,
        version: PromptVersion,
        model_id: str,
        example: EvaluationExample,
    ) -> EvaluationCaseOutcome:
        try:
            rendered = render_template(version.template, example.input_variables)
        except ValueError:
            return EvaluationCaseOutcome(error_code="invalid_prompt_variables")

        async with self._session_factory() as session:
            job = await session.get(EvaluationJob, job_id)
            api_key_id = job.created_by_api_key_id if job is not None else None
        auth = await self._load_team_auth(team_id, api_key_id)
        if auth is None:
            return EvaluationCaseOutcome(error_code="evaluation_api_key_inactive")
        rate_limit_error = await self._consume_rpm_with_retry(
            auth.api_key_id, auth.rpm_limit
        )
        if rate_limit_error is not None:
            return EvaluationCaseOutcome(error_code=rate_limit_error)

        request_id = uuid4()
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": rendered}],
        }
        if self._guardrails.contains_blocked_topic(payload, auth.blocked_topics):
            return EvaluationCaseOutcome(error_code="blocked_topic")
        payload, _redactions = self._guardrails.redact_payload(payload)
        try:
            apply_output_limit(payload, self._settings)
        except RequestOutputLimitExceeded:
            return EvaluationCaseOutcome(error_code="invalid_output_limit")

        candidates = self._routing_service.candidates(
            model_id, auth.routing_policy, payload
        )
        candidates = [candidate for candidate in candidates if candidate.model_id == model_id]
        if not candidates:
            return EvaluationCaseOutcome(error_code="model_not_eligible")

        reservation_id = uuid4()
        try:
            estimate = estimate_reservation(payload, candidates, self._settings)
            await self._usage_accountant.reserve(
                reservation_id,
                request_id,
                team_id,
                auth.token_budget,
                auth.budget_inr,
                estimate,
            )
        except BudgetExceeded as exc:
            return EvaluationCaseOutcome(error_code=f"{exc.budget}_budget_exceeded")
        except PricingConfigurationError:
            return EvaluationCaseOutcome(error_code="model_pricing_unconfigured")
        diagnostics = RoutingDiagnostics(
            request_id=str(request_id),
            team_id=str(team_id),
            routing_policy=auth.routing_policy,
        )
        started = time.monotonic()
        try:
            route = await self._routing_service.complete(
                payload,
                auth.routing_policy,
                diagnostics,
                allowed_model_ids={model_id},
            )
        except asyncio.CancelledError:
            for attempt in diagnostics.attempts:
                if attempt.get("status") == "in_progress":
                    attempt["status"] = "cancelled"
            await asyncio.shield(
                self._usage_accountant.reconcile(
                    reservation_id=reservation_id,
                    request_id=request_id,
                    team_id=team_id,
                    api_key_id=auth.api_key_id,
                    attempts=diagnostics.attempts,
                    final_attempt_index=None,
                    totals=None,
                    model_by_id=self._model_catalog.by_model_id,
                    commit_usage=bool(diagnostics.attempts),
                    payload=payload,
                )
            )
            raise
        except (
            NoEligibleModelsError,
            AllProvidersFailedError,
            ProviderUpstreamError,
            ProviderTransportError,
        ):
            await self._usage_accountant.reconcile(
                reservation_id=reservation_id,
                request_id=request_id,
                team_id=team_id,
                api_key_id=auth.api_key_id,
                attempts=diagnostics.attempts,
                final_attempt_index=None,
                totals=None,
                model_by_id=self._model_catalog.by_model_id,
                commit_usage=False,
                payload=payload,
            )
            return EvaluationCaseOutcome(error_code="upstream_error")

        usage = route.response.get("usage")
        totals = UsageTotals.from_provider_usage(usage) if isinstance(usage, dict) else None
        await self._usage_accountant.reconcile(
            reservation_id=reservation_id,
            request_id=request_id,
            team_id=team_id,
            api_key_id=auth.api_key_id,
            attempts=diagnostics.attempts,
            final_attempt_index=diagnostics.final_attempt_index,
            totals=totals,
            model_by_id=self._model_catalog.by_model_id,
            commit_usage=True,
            payload=payload,
        )
        elapsed_ms = Decimal(str((time.monotonic() - started) * 1000))
        choices = route.response.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices else None
        actual = message.get("content") if isinstance(message, dict) else None
        if not isinstance(actual, str):
            return EvaluationCaseOutcome(
                provider=route.provider_name,
                latency_ms=elapsed_ms,
                input_tokens=totals.input_tokens if totals else None,
                output_tokens=totals.output_tokens if totals else None,
                total_tokens=totals.total_tokens if totals else None,
                error_code="provider_returned_no_text",
            )
        model = self._model_catalog.by_model_id[route.model.model_id]
        cost = calculate_cost_inr(totals, model, self._settings.gateway_usd_to_inr) if totals else None
        return EvaluationCaseOutcome(
            provider=route.provider_name,
            actual_output=actual,
            is_correct=score_exact_match(example.expected_output, actual),
            latency_ms=elapsed_ms,
            input_tokens=totals.input_tokens if totals else None,
            output_tokens=totals.output_tokens if totals else None,
            total_tokens=totals.total_tokens if totals else None,
            cost_inr=cost,
        )

    async def _consume_rpm_with_retry(
        self, api_key_id: UUID, rpm_limit: int
    ) -> str | None:
        deadline = (
            time.monotonic()
            + self._settings.gateway_eval_rate_limit_deadline_seconds
        )
        while True:
            try:
                result = await self._rate_limiter.consume(api_key_id, rpm_limit)
            except RateLimitUnavailable:
                return "rate_limiter_unavailable"
            if result.allowed:
                return None

            remaining = deadline - time.monotonic()
            retry_after = max(0, result.retry_after)
            if remaining <= 0 or retry_after >= remaining:
                return "rpm_limit_exceeded"
            await asyncio.sleep(retry_after)

    async def _store_outcome(
        self,
        job_id: UUID,
        team_id: UUID,
        version: PromptVersion,
        model_id: str,
        example: EvaluationExample,
        outcome: EvaluationCaseOutcome,
    ) -> None:
        async with self._session_factory() as session:
            session.add(
                EvaluationResult(
                    job_id=job_id,
                    team_id=team_id,
                    prompt_version_id=version.id,
                    model_id=model_id,
                    provider=outcome.provider,
                    example_id=example.id,
                    expected_output=example.expected_output,
                    actual_output=outcome.actual_output,
                    is_correct=outcome.is_correct,
                    latency_ms=outcome.latency_ms,
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                    total_tokens=outcome.total_tokens,
                    cost_inr=outcome.cost_inr,
                    error_code=outcome.error_code,
                )
            )
            await session.commit()


def summarize_evaluation_results(
    results: list[EvaluationResult],
    versions: dict[UUID, int],
) -> list[dict[str, Any]]:
    groups: dict[tuple[UUID, str], list[EvaluationResult]] = {}
    for result in results:
        groups.setdefault((result.prompt_version_id, result.model_id), []).append(result)
    summaries: list[dict[str, Any]] = []
    for (version_id, model_id), rows in groups.items():
        scored = [row for row in rows if row.is_correct is not None]
        latencies = sorted(float(row.latency_ms) for row in rows if row.latency_ms is not None)
        costs = [row.cost_inr for row in rows if row.cost_inr is not None]
        token_values = [row.total_tokens for row in rows if row.total_tokens is not None]
        summaries.append(
            {
                "prompt_version": versions.get(version_id),
                "model": model_id,
                "example_count": len(rows),
                "successful_count": sum(
                    1 for row in rows if row.error_code is None
                ),
                "failed_count": sum(
                    1 for row in rows if row.error_code is not None
                ),
                "scored_count": len(scored),
                "accuracy": (
                    sum(1 for row in scored if row.is_correct) / len(scored)
                    if scored
                    else None
                ),
                "p50_latency_ms": _percentile(latencies, 0.50),
                "p95_latency_ms": _percentile(latencies, 0.95),
                "total_tokens": sum(token_values),
                "total_cost_inr": str(sum(costs, Decimal("0"))),
                "error_count": sum(1 for row in rows if row.error_code is not None),
            }
        )
    summaries.sort(key=lambda row: (row["prompt_version"] or 0, row["model"]))
    return summaries


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    rank = max(0, int((len(values) * percentile + 0.999999999) - 1))
    return round(values[min(rank, len(values) - 1)], 3)
