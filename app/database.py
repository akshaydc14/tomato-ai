from collections.abc import Mapping
from typing import Any

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def normalize_database_url(database_url: str) -> tuple[URL, dict[str, Any]]:
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured")

    url = make_url(database_url)
    connect_args: dict[str, Any] = {}
    if url.drivername in {"postgres", "postgresql"}:
        url = url.set(drivername="postgresql+asyncpg")

    if url.drivername == "postgresql+asyncpg":
        query = dict(url.query)
        sslmode = query.pop("sslmode", None)
        ssl = query.pop("ssl", None)
        query.pop("channel_binding", None)
        query["prepared_statement_cache_size"] = "0"
        url = url.set(query=query)
        connect_args.update(
            {
                "ssl": ssl or sslmode or "require",
                "statement_cache_size": 0,
            }
        )

    return url, connect_args


def create_database_engine(
    database_url: str, *, pool_options: Mapping[str, Any] | None = None
) -> AsyncEngine:
    url, connect_args = normalize_database_url(database_url)
    options: dict[str, Any] = {"pool_pre_ping": True}
    if url.drivername == "postgresql+asyncpg":
        options.update(
            {
                "pool_size": 5,
                "max_overflow": 2,
                "pool_timeout": 30,
                "pool_recycle": 300,
            }
        )
    if pool_options:
        options.update(pool_options)
    # SQLAlchemy's Vector type binds text; an asyncpg binary codec rejects that value.
    return create_async_engine(url, connect_args=connect_args, **options)
