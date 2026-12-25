import asyncio

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import Settings
from app.database import create_database_engine, normalize_database_url
from app.models import Base

config = context.config

target_metadata = Base.metadata
settings = Settings()


def run_migrations_offline() -> None:
    url, _ = normalize_database_url(settings.database_url)
    context.configure(
        url=url.render_as_string(hide_password=False),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    url, connect_args = normalize_database_url(settings.database_url)
    if url.drivername == "postgresql+asyncpg":
        engine = create_database_engine(settings.database_url)
    else:
        section = config.get_section(config.config_ini_section, {})
        section["sqlalchemy.url"] = url.render_as_string(hide_password=False)
        engine = async_engine_from_config(
            section,
            prefix="sqlalchemy.",
            poolclass=pool.NullPool,
            connect_args=connect_args,
        )
    try:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
