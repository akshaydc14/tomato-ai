import asyncio
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True)
class CircuitPermit:
    generation: int
    half_open: bool


@dataclass(frozen=True)
class CircuitSnapshot:
    state: CircuitState
    failures: int
    half_open_probes: int
    retry_after_seconds: float


class CircuitBreakerBackend(Protocol):
    async def try_acquire(self) -> CircuitPermit | None: ...

    async def record_success(self, permit: CircuitPermit) -> None: ...

    async def record_failure(self, permit: CircuitPermit) -> None: ...

    async def abandon(self, permit: CircuitPermit) -> None: ...

    async def snapshot(self) -> CircuitSnapshot: ...


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        cooldown_seconds: float,
        half_open_probe_limit: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._half_open_probe_limit = half_open_probe_limit
        self._clock = clock
        self._lock = asyncio.Lock()
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_probes = 0
        self._generation = 0

    async def try_acquire(self) -> CircuitPermit | None:
        async with self._lock:
            if self._state is CircuitState.OPEN:
                if self._opened_at is None:
                    return None
                if self._clock() - self._opened_at < self._cooldown_seconds:
                    return None
                self._state = CircuitState.HALF_OPEN
                self._half_open_probes = 0

            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_probes >= self._half_open_probe_limit:
                    return None
                self._half_open_probes += 1
                return CircuitPermit(self._generation, half_open=True)

            return CircuitPermit(self._generation, half_open=False)

    async def record_success(self, permit: CircuitPermit) -> None:
        async with self._lock:
            if permit.generation != self._generation:
                return
            if permit.half_open and self._state is CircuitState.HALF_OPEN:
                self._state = CircuitState.CLOSED
                self._opened_at = None
                self._half_open_probes = 0
                self._failures = 0
            elif not permit.half_open and self._state is CircuitState.CLOSED:
                self._failures = 0

    async def record_failure(self, permit: CircuitPermit) -> None:
        async with self._lock:
            if permit.generation != self._generation:
                return
            if permit.half_open and self._state is CircuitState.HALF_OPEN:
                self._open()
                return
            if self._state is CircuitState.CLOSED:
                self._failures += 1
                if self._failures >= self._failure_threshold:
                    self._open()

    async def abandon(self, permit: CircuitPermit) -> None:
        async with self._lock:
            if (
                permit.half_open
                and permit.generation == self._generation
                and self._state is CircuitState.HALF_OPEN
                and self._half_open_probes > 0
            ):
                self._half_open_probes -= 1

    async def snapshot(self) -> CircuitSnapshot:
        async with self._lock:
            retry_after = 0.0
            if self._state is CircuitState.OPEN and self._opened_at is not None:
                retry_after = max(
                    0.0,
                    self._cooldown_seconds - (self._clock() - self._opened_at),
                )
            return CircuitSnapshot(
                state=self._state,
                failures=self._failures,
                half_open_probes=self._half_open_probes,
                retry_after_seconds=retry_after,
            )

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._half_open_probes = 0
        self._generation += 1
