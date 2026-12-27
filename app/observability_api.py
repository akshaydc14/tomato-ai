from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import case, func, select

from app.api_auth import authenticate_request
from app.models import RequestTrace


def register_observability_routes(app: FastAPI) -> None:
    @app.get("/observability", include_in_schema=False)
    async def observability_dashboard() -> FileResponse:
        dashboard = Path(__file__).parent / "static" / "observability.html"
        return FileResponse(dashboard, media_type="text/html")

    @app.get("/api/observability/traces")
    async def list_traces(
        request: Request,
        start: datetime | None = Query(default=None),
        end: datetime | None = Query(default=None),
        provider: str | None = Query(default=None, max_length=32),
        status: str | None = Query(default=None, max_length=16),
        model: str | None = Query(default=None, max_length=200),
        cache_status: str | None = Query(default=None, max_length=16),
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        conditions = _trace_filters(
            auth.team_id, start, end, provider, status, model, cache_status
        )
        async with request.app.state.session_factory() as session:
            total = await session.scalar(
                select(func.count(RequestTrace.request_id)).where(*conditions)
            )
            traces = list(
                await session.scalars(
                    select(RequestTrace)
                    .where(*conditions)
                    .order_by(RequestTrace.created_at.desc())
                    .offset(offset)
                    .limit(limit)
                )
            )
        return JSONResponse(
            content={
                "traces": [_trace_json(trace) for trace in traces],
                "pagination": {
                    "total": int(total or 0),
                    "limit": limit,
                    "offset": offset,
                },
            }
        )

    @app.get("/api/observability/metrics")
    async def trace_metrics(
        request: Request,
        start: datetime | None = Query(default=None),
        end: datetime | None = Query(default=None),
        provider: str | None = Query(default=None, max_length=32),
        status: str | None = Query(default=None, max_length=16),
        model: str | None = Query(default=None, max_length=200),
        cache_status: str | None = Query(default=None, max_length=16),
    ) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        conditions = _trace_filters(
            auth.team_id, start, end, provider, status, model, cache_status
        )
        non_success = case((RequestTrace.outcome != "succeeded", 1), else_=0)
        cache_lookup = case(
            (RequestTrace.cache_status.in_(("HIT", "MISS")), 1), else_=0
        )
        cache_hit = case((RequestTrace.cache_status == "HIT", 1), else_=0)
        total_tokens = (
            func.coalesce(RequestTrace.total_tokens, 0)
            + func.coalesce(RequestTrace.embedding_input_tokens, 0)
        )
        total_cost = func.coalesce(RequestTrace.cost_inr, Decimal("0"))
        async with request.app.state.session_factory() as session:
            metrics = (
                await session.execute(
                    select(
                        func.count(RequestTrace.request_id),
                        func.sum(non_success),
                        func.sum(total_tokens),
                        func.sum(total_cost),
                        func.sum(cache_hit),
                        func.sum(cache_lookup),
                        func.sum(case((RequestTrace.fallback.is_(True), 1), else_=0)),
                    ).where(*conditions)
                )
            ).one()
            request_count, error_count, tokens, spend, hits, lookups, fallbacks = metrics

            dialect = session.bind.dialect.name
            if dialect == "postgresql":
                percentiles = (
                    await session.execute(
                        select(
                            func.percentile_cont(0.50).within_group(
                                RequestTrace.latency_ms
                            ),
                            func.percentile_cont(0.95).within_group(
                                RequestTrace.latency_ms
                            ),
                        ).where(*conditions, RequestTrace.latency_ms.is_not(None))
                    )
                ).one()
                p50, p95 = percentiles
            else:
                latencies = list(
                    await session.scalars(
                        select(RequestTrace.latency_ms)
                        .where(*conditions, RequestTrace.latency_ms.is_not(None))
                        .order_by(RequestTrace.latency_ms)
                    )
                )
                p50 = _percentile(latencies, 0.50)
                p95 = _percentile(latencies, 0.95)

            provider_label = case(
                (RequestTrace.selected_provider.is_not(None), RequestTrace.selected_provider),
                (RequestTrace.cache_status == "HIT", "cache"),
                else_="unselected",
            )
            provider_rows = (
                await session.execute(
                    select(
                        provider_label,
                        func.count(RequestTrace.request_id),
                        func.sum(non_success),
                        func.sum(total_tokens),
                        func.sum(total_cost),
                    )
                    .where(*conditions)
                    .group_by(provider_label)
                    .order_by(provider_label)
                )
            ).all()

        requests = int(request_count or 0)
        errors = int(error_count or 0)
        return JSONResponse(
            content={
                "request_volume": requests,
                "p50_latency_ms": _number(p50),
                "p95_latency_ms": _number(p95),
                "error_rate": errors / requests if requests else 0.0,
                "token_consumption": int(tokens or 0),
                "inr_spend": str(spend or Decimal("0")),
                "cache_hit_rate": (
                    int(hits or 0) / int(lookups) if lookups else None
                ),
                "fallback_rate": (
                    int(fallbacks or 0) / requests if requests else 0.0
                ),
                "successful_requests": requests - errors,
                "failed_requests": errors,
                "provider_breakdown": [
                    {
                        "provider": row[0],
                        "request_volume": int(row[1] or 0),
                        "error_count": int(row[2] or 0),
                        "token_consumption": int(row[3] or 0),
                        "inr_spend": str(row[4] or Decimal("0")),
                    }
                    for row in provider_rows
                ],
            }
        )


def _trace_filters(
    team_id,
    start: datetime | None,
    end: datetime | None,
    provider: str | None,
    status: str | None,
    model: str | None,
    cache_status: str | None,
) -> list[Any]:
    conditions: list[Any] = [RequestTrace.team_id == team_id]
    if start is not None:
        conditions.append(RequestTrace.created_at >= start)
    if end is not None:
        conditions.append(RequestTrace.created_at < end)
    if provider is not None:
        if provider == "cache":
            conditions.append(RequestTrace.selected_provider.is_(None))
            conditions.append(RequestTrace.cache_status == "HIT")
        else:
            conditions.append(RequestTrace.selected_provider == provider)
    if status is not None:
        conditions.append(RequestTrace.outcome == status)
    if model is not None:
        conditions.append(RequestTrace.requested_model == model)
    if cache_status is not None:
        conditions.append(RequestTrace.cache_status == cache_status)
    return conditions


def _trace_json(trace: RequestTrace) -> dict[str, Any]:
    return {
        "request_id": str(trace.request_id),
        "team_id": str(trace.team_id),
        "timestamp": trace.created_at.isoformat(),
        "requested_model": trace.requested_model,
        "routing_policy": trace.routing_policy,
        "selected_provider": trace.selected_provider,
        "selected_model": trace.selected_model,
        "provider_attempts": trace.provider_attempts,
        "retries": trace.retries,
        "fallback": trace.fallback,
        "fallback_reasons": trace.fallback_reasons,
        "circuit_status": trace.circuit_status,
        "input_tokens": trace.input_tokens,
        "output_tokens": trace.output_tokens,
        "total_tokens": trace.total_tokens,
        "embedding_input_tokens": trace.embedding_input_tokens,
        "cost_inr": str(trace.cost_inr) if trace.cost_inr is not None else None,
        "latency_ms": float(trace.latency_ms) if trace.latency_ms is not None else None,
        "cache_status": trace.cache_status,
        "guardrail_outcome": trace.guardrail_outcome,
        "http_status": trace.http_status,
        "outcome": trace.outcome,
        "error_code": trace.error_code,
    }


def _percentile(values: list[Decimal], percentile: float) -> float | None:
    if not values:
        return None
    rank = max(0, int(len(values) * percentile + 0.999999999) - 1)
    return float(values[min(rank, len(values) - 1)])


def _number(value: Any) -> float | None:
    return float(value) if value is not None else None
