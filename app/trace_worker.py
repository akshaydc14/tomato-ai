import asyncio
import logging
import signal
from collections.abc import Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from pydantic import ValidationError

from app.config import Settings
from app.database import create_database_engine
from app.models import EmbeddingUsageRecord, RequestTrace, UsageRecord
from app.tracing import TracePayload, TraceQueue, UpstashTraceQueue

logger = logging.getLogger(__name__)


class TraceWorker:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        queue: TraceQueue,
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._queue = queue
        self._settings = settings
        self._stop_event = asyncio.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    async def run(self) -> None:
        recovered = False
        retry_number = 0
        while not self._stop_event.is_set():
            if not recovered:
                try:
                    recovered_count = await self._queue.recover_processing()
                    recovered = True
                    retry_number = 0
                    if recovered_count:
                        logger.info(
                            "Recovered unacknowledged trace messages",
                            extra={"message_count": recovered_count},
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        "Trace worker could not recover queue messages",
                        extra={"error_type": type(exc).__name__},
                    )
                    await self._wait_retry(retry_number)
                    retry_number += 1
                    continue

            try:
                processed = await self.process_batch()
                retry_number = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Trace worker batch failed; messages remain unacknowledged",
                    extra={"error_type": type(exc).__name__},
                )
                await self._wait_retry(retry_number)
                retry_number += 1
                continue
            if processed == 0:
                await self._wait(self._settings.gateway_trace_worker_poll_seconds)

    async def process_batch(self) -> int:
        messages: list[str] = []
        for _ in range(self._settings.gateway_trace_batch_size):
            try:
                message = await self._queue.claim_one()
            except Exception:
                if not messages:
                    raise
                break
            if message is None:
                break
            messages.append(message)
        if not messages:
            return 0

        payloads: list[TracePayload] = []
        valid_messages: list[str] = []
        for message in messages:
            try:
                payloads.append(TracePayload.model_validate_json(message))
                valid_messages.append(message)
            except ValidationError as exc:
                logger.warning(
                    "Invalid trace message moved to dead-letter queue",
                    extra={"error_type": type(exc).__name__},
                )
                await self._queue.dead_letter(message)
        if not payloads:
            return len(messages)

        retry_number = 0
        while True:
            try:
                await self._persist(payloads)
                for message in valid_messages:
                    await self._queue.acknowledge(message)
                return len(messages)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Trace persistence or acknowledgement failed; retrying",
                    extra={
                        "request_ids": [str(payload.request_id) for payload in payloads],
                        "error_type": type(exc).__name__,
                    },
                )
                if self._stop_event.is_set():
                    raise
                await self._wait_retry(retry_number)
                retry_number += 1

    async def _persist(self, payloads: Sequence[TracePayload]) -> None:
        request_ids = [payload.request_id for payload in payloads]
        async with self._session_factory() as session:
            async with session.begin():
                generation_usage = await self._generation_usage(session, request_ids)
                embedding_usage = await self._embedding_usage(session, request_ids)
                rows = []
                for payload in payloads:
                    values = payload.model_dump()
                    generation = generation_usage.get(payload.request_id)
                    embedding = embedding_usage.get(payload.request_id)
                    if generation is not None:
                        values["input_tokens"] = generation["input_tokens"]
                        values["output_tokens"] = generation["output_tokens"]
                        values["total_tokens"] = generation["total_tokens"]
                    if embedding is not None:
                        values["embedding_input_tokens"] = embedding["input_tokens"]
                    costs = []
                    if generation is not None and generation["cost_inr"] is not None:
                        costs.append(generation["cost_inr"])
                    if embedding is not None and embedding["cost_inr"] is not None:
                        costs.append(embedding["cost_inr"])
                    if costs:
                        values["cost_inr"] = sum(costs, Decimal("0"))
                    rows.append(values)

                dialect = session.bind.dialect.name
                table = RequestTrace.__table__
                if dialect == "postgresql":
                    statement = postgres_insert(table).values(rows)
                    statement = statement.on_conflict_do_nothing(
                        index_elements=[table.c.request_id]
                    )
                    await session.execute(statement)
                elif dialect == "sqlite":
                    statement = sqlite_insert(table).values(rows)
                    statement = statement.on_conflict_do_nothing(
                        index_elements=[table.c.request_id]
                    )
                    await session.execute(statement)
                else:
                    session.add_all(RequestTrace(**row) for row in rows)

    @staticmethod
    async def _generation_usage(
        session: AsyncSession, request_ids: list[UUID]
    ) -> dict[UUID, dict[str, Any]]:
        result = await session.execute(
            select(
                UsageRecord.request_id,
                func.sum(
                    func.coalesce(UsageRecord.input_tokens, 0)
                    + case(
                        (
                            UsageRecord.total_tokens.is_(None),
                            func.coalesce(UsageRecord.estimated_input_tokens, 0),
                        ),
                        else_=0,
                    )
                ),
                func.sum(
                    func.coalesce(UsageRecord.output_tokens, 0)
                    + case(
                        (
                            UsageRecord.total_tokens.is_(None),
                            func.coalesce(UsageRecord.estimated_output_tokens, 0),
                        ),
                        else_=0,
                    )
                ),
                func.sum(
                    func.coalesce(UsageRecord.total_tokens, 0)
                    + func.coalesce(UsageRecord.estimated_total_tokens, 0)
                ),
                func.sum(
                    func.coalesce(UsageRecord.cost_inr, 0)
                    + func.coalesce(UsageRecord.estimated_cost_inr, 0)
                ),
            )
            .where(UsageRecord.request_id.in_(request_ids))
            .group_by(UsageRecord.request_id)
        )
        return {
            request_id: {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost_inr": cost_inr,
            }
            for request_id, input_tokens, output_tokens, total_tokens, cost_inr in result
        }

    @staticmethod
    async def _embedding_usage(
        session: AsyncSession, request_ids: list[UUID]
    ) -> dict[UUID, dict[str, Any]]:
        selected_cost = case(
            (
                EmbeddingUsageRecord.cost_inr.is_not(None),
                EmbeddingUsageRecord.cost_inr,
            ),
            else_=EmbeddingUsageRecord.estimated_cost_inr,
        )
        result = await session.execute(
            select(
                EmbeddingUsageRecord.request_id,
                func.sum(EmbeddingUsageRecord.input_tokens),
                func.sum(selected_cost),
            )
            .where(
                EmbeddingUsageRecord.request_id.in_(request_ids),
                EmbeddingUsageRecord.usage_basis != "not_attempted",
            )
            .group_by(EmbeddingUsageRecord.request_id)
        )
        return {
            request_id: {"input_tokens": input_tokens, "cost_inr": cost_inr}
            for request_id, input_tokens, cost_inr in result
        }

    async def _wait_retry(self, retry_number: int) -> None:
        delay = min(
            self._settings.gateway_trace_retry_base_seconds * (2**retry_number),
            self._settings.gateway_trace_worker_retry_max_seconds,
        )
        await self._wait(max(delay, 0.01))

    async def _wait(self, delay: float) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass


async def _run_worker() -> None:
    settings = Settings()
    if not settings.upstash_redis_rest_url or not settings.upstash_redis_rest_token:
        raise RuntimeError(
            "UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN are required"
        )
    engine = create_database_engine(settings.database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    stop_event = asyncio.Event()
    try:
        async with httpx.AsyncClient(timeout=settings.gateway_timeout_seconds) as client:
            queue = UpstashTraceQueue(
                client,
                settings.upstash_redis_rest_url,
                settings.upstash_redis_rest_token,
                settings.gateway_trace_queue_name,
            )
            worker = TraceWorker(session_factory, queue, settings)
            loop = asyncio.get_running_loop()
            for signal_name in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(signal_name, stop_event.set)
                except NotImplementedError:
                    signal.signal(
                        signal_name,
                        lambda *_: loop.call_soon_threadsafe(stop_event.set),
                    )
            task = asyncio.create_task(worker.run(), name="tomato-trace-worker")
            await stop_event.wait()
            worker.request_stop()
            await task
    finally:
        await engine.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_run_worker())


if __name__ == "__main__":
    main()
