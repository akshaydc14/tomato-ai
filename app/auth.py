import hashlib
import secrets
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import ApiKey, Team

LEGACY_TEAM_SLUG = "legacy-default"
DEFAULT_RPM_LIMIT = 60
DEFAULT_BUDGET_INR = Decimal("100.00")
DEFAULT_TOKEN_BUDGET = 100_000


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str]:
    raw_key = "tomato_" + secrets.token_urlsafe(32)
    return raw_key, hash_api_key(raw_key)


@dataclass(frozen=True)
class TeamAuthContext:
    team_id: UUID
    api_key_id: UUID
    rpm_limit: int
    routing_policy: str
    budget_inr: Decimal
    token_budget: int
    blocked_topics: tuple[str, ...]


async def resolve_api_key(
    session_factory: async_sessionmaker[AsyncSession], raw_key: str
) -> TeamAuthContext | None:
    async with session_factory() as session:
        result = await session.execute(
            select(ApiKey, Team)
            .join(Team, ApiKey.team_id == Team.id)
            .where(ApiKey.key_hash == hash_api_key(raw_key))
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


async def ensure_legacy_team(
    session_factory: async_sessionmaker[AsyncSession], legacy_key: str
) -> None:
    if not legacy_key:
        return

    async with session_factory() as session:
        team = await session.scalar(select(Team).where(Team.slug == LEGACY_TEAM_SLUG))
        if team is None:
            team = Team(
                slug=LEGACY_TEAM_SLUG,
                routing_policy="cheapest",
                budget_inr=DEFAULT_BUDGET_INR,
                token_budget=DEFAULT_TOKEN_BUDGET,
                blocked_topics=[],
            )
            session.add(team)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                team = await session.scalar(select(Team).where(Team.slug == LEGACY_TEAM_SLUG))
        if team is None:
            raise RuntimeError("Could not create the persistent legacy team")

        key_hash = hash_api_key(legacy_key)
        previous_keys = await session.scalars(
            select(ApiKey).where(
                ApiKey.team_id == team.id,
                ApiKey.key_hash != key_hash,
                ApiKey.is_active.is_(True),
            )
        )
        retired_previous_key = False
        for previous_key in previous_keys:
            previous_key.is_active = False
            retired_previous_key = True
        if retired_previous_key:
            await session.commit()

        api_key = await session.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
        if api_key is None:
            session.add(
                ApiKey(
                    team_id=team.id,
                    key_hash=key_hash,
                    rpm_limit=DEFAULT_RPM_LIMIT,
                    is_active=True,
                )
            )
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                api_key = await session.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
                if api_key is None:
                    raise
                if api_key.team_id != team.id:
                    api_key.team_id = team.id
                    await session.commit()
        elif api_key.team_id != team.id:
            api_key.team_id = team.id
            await session.commit()
