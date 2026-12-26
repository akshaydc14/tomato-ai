import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.model_catalog import ModelMetadata
from app.models import (
    EmbeddingUsageRecord,
    TeamUsage,
    UsageRecord,
    UsageReservation,
)

_MILLION = Decimal("1000000")
_SSE_SEPARATOR = re.compile(r"\r\n\r\n|\n\n|\r\r")


class BudgetExceeded(Exception):
    def __init__(self, budget: str) -> None:
        self.budget = budget
        super().__init__(f"Team {budget} budget exhausted")


class UsageAccountingUnavailable(RuntimeError):
    pass


class RequestOutputLimitExceeded(Exception):
    pass


class PricingConfigurationError(Exception):
    pass


@dataclass(frozen=True)
class UsageTotals:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None

    @classmethod
    def from_provider_usage(cls, usage: Any) -> "UsageTotals":
        if not isinstance(usage, dict):
            return cls(None, None, None)
        return cls(
            _nonnegative_int(usage.get("prompt_tokens", usage.get("input_tokens"))),
            _nonnegative_int(usage.get("completion_tokens", usage.get("output_tokens"))),
            _nonnegative_int(usage.get("total_tokens")),
        )


class StreamUsageParser:
    def __init__(self) -> None:
        self._buffer = ""
        self.totals: UsageTotals | None = None

    def feed(self, text: str) -> None:
        self._buffer += text
        while separator := _SSE_SEPARATOR.search(self._buffer):
            event = self._buffer[: separator.start()]
            self._buffer = self._buffer[separator.end() :]
            self._read_event(event)

    def finish(self) -> UsageTotals | None:
        if self._buffer:
            self._read_event(self._buffer)
            self._buffer = ""
        return self.totals

    def _read_event(self, event: str) -> None:
        data = "\n".join(
            line[5:].lstrip(" ")
            for line in event.splitlines()
            if line.startswith("data:")
        )
        if not data or data.strip() == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            return
        if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
            self.totals = UsageTotals.from_provider_usage(chunk["usage"])


@dataclass(frozen=True)
class UsageReservationEstimate:
    tokens: int
    cost_inr: Decimal


def _nonnegative_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def apply_output_limit(payload: dict, settings: Settings) -> None:
    requested = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if requested is not None and requested > settings.gateway_budget_max_output_tokens:
        raise RequestOutputLimitExceeded
    if requested is not None and requested < 1:
        raise RequestOutputLimitExceeded
    if requested is None:
        payload["max_tokens"] = settings.gateway_budget_max_output_tokens


def estimate_reservation(
    payload: dict,
    models: list[ModelMetadata],
    settings: Settings,
) -> UsageReservationEstimate:
    if any(not model.has_pricing for model in models):
        raise PricingConfigurationError(
            "Every eligible model requires explicit input and output prices"
        )
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    input_tokens = max(1, len(encoded))
    output_tokens = int(
        payload.get("max_completion_tokens")
        or payload.get("max_tokens")
        or settings.gateway_budget_max_output_tokens
    )
    reserved_tokens = input_tokens + output_tokens
    attempts = max(1, len(models)) * (settings.gateway_max_retries + 1)
    max_cost = Decimal("0")
    for model in models:
        input_price = Decimal(str(model.input_price_per_million_usd))
        output_price = Decimal(str(model.output_price_per_million_usd))
        model_cost = (
            Decimal(input_tokens) * input_price
            + Decimal(output_tokens) * output_price
        ) / _MILLION * settings.gateway_usd_to_inr
        max_cost = max(max_cost, model_cost)
    return UsageReservationEstimate(
        tokens=reserved_tokens * attempts,
        cost_inr=max_cost * attempts,
    )


def calculate_cost_inr(
    totals: UsageTotals, model: ModelMetadata, usd_to_inr: Decimal
) -> Decimal | None:
    if totals.input_tokens is None or totals.output_tokens is None:
        return None
    input_price = Decimal(str(model.input_price_per_million_usd))
    output_price = Decimal(str(model.output_price_per_million_usd))
    return (
        Decimal(totals.input_tokens) * input_price
        + Decimal(totals.output_tokens) * output_price
    ) / _MILLION * usd_to_inr


def estimate_embedding_reservation(text: str, settings: Settings) -> UsageReservationEstimate:
    input_tokens = max(1, len(text.encode("utf-8")))
    cost = (
        Decimal(input_tokens)
        * settings.gateway_embedding_input_price_per_million_usd
        / _MILLION
        * settings.gateway_usd_to_inr
    )
    return UsageReservationEstimate(input_tokens, cost)


def calculate_embedding_cost_inr(
    input_tokens: int, settings: Settings
) -> Decimal:
    return (
        Decimal(input_tokens)
        * settings.gateway_embedding_input_price_per_million_usd
        / _MILLION
        * settings.gateway_usd_to_inr
    )


class UsageAccountant:
    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    async def reserve(
        self,
        reservation_id: UUID,
        request_id: UUID,
        team_id: UUID,
        token_budget: int,
        budget_inr: Decimal,
        estimate: UsageReservationEstimate,
    ) -> None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    await self._ensure_team_usage(session, team_id)
                    reserved = await session.execute(
                        update(TeamUsage)
                        .where(
                            TeamUsage.team_id == team_id,
                            TeamUsage.used_tokens
                            + TeamUsage.reserved_tokens
                            + estimate.tokens
                            <= token_budget,
                            TeamUsage.spent_inr
                            + TeamUsage.reserved_inr
                            + estimate.cost_inr
                            <= budget_inr,
                        )
                        .values(
                            reserved_tokens=TeamUsage.reserved_tokens + estimate.tokens,
                            reserved_inr=TeamUsage.reserved_inr + estimate.cost_inr,
                        )
                        .returning(TeamUsage.team_id)
                    )
                    if reserved.scalar_one_or_none() is None:
                        usage = await session.get(TeamUsage, team_id)
                        if (
                            usage.used_tokens + usage.reserved_tokens + estimate.tokens
                            > token_budget
                        ):
                            raise BudgetExceeded("token")
                        raise BudgetExceeded("inr")
                    session.add(
                        UsageReservation(
                            id=reservation_id,
                            request_id=request_id,
                            team_id=team_id,
                            reserved_tokens=estimate.tokens,
                            reserved_inr=estimate.cost_inr,
                        )
                    )
        except BudgetExceeded:
            raise
        except SQLAlchemyError as exc:
            raise UsageAccountingUnavailable("Could not reserve team budget") from exc

    async def reconcile(
        self,
        *,
        reservation_id: UUID,
        request_id: UUID,
        team_id: UUID,
        api_key_id: UUID,
        attempts: list[dict[str, str]],
        final_attempt_index: int | None,
        totals: UsageTotals | None,
        model_by_id: dict[str, ModelMetadata],
        commit_usage: bool,
    ) -> None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    reservation = await session.get(UsageReservation, reservation_id)
                    if reservation is None:
                        raise UsageAccountingUnavailable(
                            "Usage reservation is missing during reconciliation"
                        )
                    final_usage = totals or UsageTotals(None, None, None)
                    final_cost: Decimal | None = None
                    if (
                        commit_usage
                        and final_attempt_index is not None
                        and final_attempt_index < len(attempts)
                    ):
                        attempt = attempts[final_attempt_index]
                        metadata = model_by_id.get(attempt["model"])
                        if metadata is not None:
                            final_cost = calculate_cost_inr(
                                final_usage, metadata, self._settings.gateway_usd_to_inr
                            )

                    for index, attempt in enumerate(attempts):
                        is_final = (
                            commit_usage
                            and index == final_attempt_index
                            and totals is not None
                        )
                        usage = final_usage if is_final else UsageTotals(None, None, None)
                        cost = final_cost if is_final else None
                        session.add(
                            UsageRecord(
                                request_id=request_id,
                                team_id=team_id,
                                api_key_id=api_key_id,
                                provider=attempt["provider"],
                                model=attempt["model"],
                                input_tokens=usage.input_tokens,
                                output_tokens=usage.output_tokens,
                                total_tokens=usage.total_tokens,
                                cost_inr=cost,
                                status=attempt.get("status", "unknown"),
                            )
                        )

                    charged_tokens = 0
                    charged_cost = Decimal("0")
                    if commit_usage:
                        charged_tokens = (
                            final_usage.total_tokens
                            if final_usage.total_tokens is not None
                            else reservation.reserved_tokens
                        )
                        charged_cost = (
                            final_cost if final_cost is not None else reservation.reserved_inr
                        )
                    await session.execute(
                        update(TeamUsage)
                        .where(TeamUsage.team_id == team_id)
                        .values(
                            used_tokens=TeamUsage.used_tokens + charged_tokens,
                            reserved_tokens=TeamUsage.reserved_tokens
                            - reservation.reserved_tokens,
                            spent_inr=TeamUsage.spent_inr + charged_cost,
                            reserved_inr=TeamUsage.reserved_inr - reservation.reserved_inr,
                        )
                    )
                    await session.delete(reservation)
        except UsageAccountingUnavailable:
            raise
        except SQLAlchemyError as exc:
            raise UsageAccountingUnavailable("Could not reconcile usage") from exc

    async def release(self, reservation_id: UUID, team_id: UUID) -> None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    reservation = await session.get(UsageReservation, reservation_id)
                    if reservation is None:
                        return
                    await session.execute(
                        update(TeamUsage)
                        .where(TeamUsage.team_id == team_id)
                        .values(
                            reserved_tokens=TeamUsage.reserved_tokens
                            - reservation.reserved_tokens,
                            reserved_inr=TeamUsage.reserved_inr - reservation.reserved_inr,
                        )
                    )
                    await session.delete(reservation)
        except SQLAlchemyError as exc:
            raise UsageAccountingUnavailable("Could not release usage reservation") from exc

    async def record_embedding_attempt(
        self,
        *,
        reservation_id: UUID,
        request_id: UUID,
        team_id: UUID,
        api_key_id: UUID,
        model: str,
        estimate: UsageReservationEstimate,
    ) -> None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    session.add(
                        EmbeddingUsageRecord(
                            id=reservation_id,
                            request_id=request_id,
                            team_id=team_id,
                            api_key_id=api_key_id,
                            provider="gemini",
                            model=model,
                            estimated_input_tokens=estimate.tokens,
                            estimated_cost_inr=estimate.cost_inr,
                            usage_basis="pending",
                            status="in_progress",
                        )
                    )
        except SQLAlchemyError as exc:
            raise UsageAccountingUnavailable(
                "Could not persist embedding attempt"
            ) from exc

    async def reconcile_embedding(
        self,
        *,
        reservation_id: UUID,
        request_id: UUID,
        team_id: UUID,
        api_key_id: UUID,
        model: str,
        input_tokens: int | None,
        cost_inr: Decimal | None,
        status: str,
        attempted: bool,
    ) -> None:
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    record = await session.get(EmbeddingUsageRecord, reservation_id)
                    reservation = await session.get(UsageReservation, reservation_id)
                    if reservation is None:
                        if record is not None and record.status != "in_progress":
                            return
                        raise UsageAccountingUnavailable(
                            "Embedding budget reservation is missing"
                        )
                    if record is None:
                        raise UsageAccountingUnavailable(
                            "Embedding usage record is missing"
                        )
                    consumed_tokens = 0
                    consumed_cost = Decimal("0")
                    if attempted:
                        consumed_tokens = (
                            input_tokens
                            if input_tokens is not None
                            else reservation.reserved_tokens
                        )
                        consumed_cost = (
                            cost_inr if cost_inr is not None else reservation.reserved_inr
                        )
                    record.request_id = request_id
                    record.team_id = team_id
                    record.api_key_id = api_key_id
                    record.provider = "gemini"
                    record.model = model
                    record.input_tokens = input_tokens if attempted else None
                    record.cost_inr = cost_inr if attempted else None
                    record.estimated_input_tokens = (
                        reservation.reserved_tokens if attempted else None
                    )
                    record.estimated_cost_inr = (
                        reservation.reserved_inr if attempted else None
                    )
                    record.usage_basis = (
                        "provider_reported"
                        if attempted and input_tokens is not None
                        else "estimated"
                        if attempted
                        else "not_attempted"
                    )
                    record.status = status
                    await session.execute(
                        update(TeamUsage)
                        .where(TeamUsage.team_id == team_id)
                        .values(
                            used_tokens=TeamUsage.used_tokens + consumed_tokens,
                            reserved_tokens=TeamUsage.reserved_tokens
                            - reservation.reserved_tokens,
                            spent_inr=TeamUsage.spent_inr + consumed_cost,
                            reserved_inr=TeamUsage.reserved_inr - reservation.reserved_inr,
                        )
                    )
                    await session.delete(reservation)
        except UsageAccountingUnavailable:
            raise
        except SQLAlchemyError as exc:
            raise UsageAccountingUnavailable(
                "Could not reconcile embedding usage"
            ) from exc

    @staticmethod
    async def _ensure_team_usage(session: AsyncSession, team_id: UUID) -> None:
        dialect = session.bind.dialect.name
        table = TeamUsage.__table__
        values = {"team_id": team_id}
        if dialect == "postgresql":
            statement = pg_insert(table).values(**values).on_conflict_do_nothing(
                index_elements=["team_id"]
            )
        elif dialect == "sqlite":
            statement = sqlite_insert(table).values(**values).on_conflict_do_nothing(
                index_elements=["team_id"]
            )
        else:
            raise UsageAccountingUnavailable(
                f"Atomic usage accounting is unsupported for database {dialect}"
            )
        await session.execute(statement)
