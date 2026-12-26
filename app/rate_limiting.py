import asyncio
import time
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

import httpx


class RateLimitUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    retry_after: int


class RateLimiter(Protocol):
    async def consume(self, api_key_id: UUID, limit: int) -> RateLimitResult: ...


class UpstashRateLimiter:
    _SCRIPT = (
        "local count = redis.call('INCR', KEYS[1]); "
        "if count == 1 then redis.call('EXPIRE', KEYS[1], ARGV[2]); end; "
        "local ttl = redis.call('TTL', KEYS[1]); "
        "return {count, ttl};"
    )

    def __init__(self, client: httpx.AsyncClient, url: str, token: str) -> None:
        self._client = client
        self._url = url.rstrip("/")
        self._token = token

    async def consume(self, api_key_id: UUID, limit: int) -> RateLimitResult:
        if not self._url or not self._token:
            raise RateLimitUnavailable("Upstash Redis REST is not configured")
        try:
            response = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._token}"},
                json=[
                    "EVAL",
                    self._SCRIPT,
                    "1",
                    f"tomato:rpm:{api_key_id}",
                    str(limit),
                    "60",
                ],
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RateLimitUnavailable("Upstash rate-limit request failed") from exc

        if not isinstance(body, dict) or body.get("error") is not None:
            raise RateLimitUnavailable("Upstash returned an invalid rate-limit response")
        result = body.get("result")
        if (
            not isinstance(result, list)
            or len(result) != 2
            or not all(isinstance(value, int) for value in result)
        ):
            raise RateLimitUnavailable("Upstash returned an invalid rate-limit result")
        count, ttl = result
        return RateLimitResult(count <= limit, max(1, ttl))


class InMemoryRateLimiter:
    """Deterministic test/local implementation; production must use Upstash."""

    def __init__(self, *, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = asyncio.Lock()
        self._windows: dict[UUID, tuple[float, int]] = {}

    async def consume(self, api_key_id: UUID, limit: int) -> RateLimitResult:
        async with self._lock:
            now = self._clock()
            expires_at, count = self._windows.get(api_key_id, (now + 60, 0))
            if now >= expires_at:
                expires_at, count = now + 60, 0
            count += 1
            self._windows[api_key_id] = (expires_at, count)
            return RateLimitResult(count <= limit, max(1, int(expires_at - now)))
