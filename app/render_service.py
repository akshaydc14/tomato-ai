"""Run the Render web gateway and trace worker under one small supervisor."""

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

_POLL_INTERVAL_SECONDS = 0.25
_WORKER_RESTART_BASE_SECONDS = 1.0
_WORKER_RESTART_MAX_SECONDS = 30.0
_WORKER_STABLE_SECONDS = 60.0
_CHILD_SHUTDOWN_TIMEOUT_SECONDS = 30.0


def _commands(environment: Mapping[str, str]) -> tuple[list[str], list[str]]:
    try:
        port = int(environment.get("PORT", "8000"))
    except ValueError as exc:
        raise RuntimeError("PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise RuntimeError("PORT must be between 1 and 65535")

    python = sys.executable
    gateway = [
        python,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
    ]
    worker = [python, "-m", "app.trace_worker"]
    return gateway, worker


def supervise(
    stop_event: threading.Event,
    *,
    environment: Mapping[str, str] | None = None,
    process_factory: Callable[..., Any] | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    child_environment = dict(os.environ if environment is None else environment)
    gateway_command, worker_command = _commands(child_environment)
    spawn = process_factory or subprocess.Popen
    monotonic = clock or time.monotonic
    wait = sleep or time.sleep

    gateway = _start_process(spawn, gateway_command, child_environment, "gateway")
    if gateway is None:
        return 1

    worker = None
    worker_started_at: float | None = None
    restart_at = monotonic()
    restart_delay = _WORKER_RESTART_BASE_SECONDS
    result = 0
    try:
        while not stop_event.is_set():
            gateway_status = gateway.poll()
            if gateway_status is not None:
                logger.error(
                    "Gateway process exited; stopping supervised service",
                    extra={"exit_code": gateway_status},
                )
                result = 1
                break

            now = monotonic()
            if worker is not None:
                worker_status = worker.poll()
                if worker_status is not None:
                    if (
                        worker_started_at is not None
                        and now - worker_started_at >= _WORKER_STABLE_SECONDS
                    ):
                        restart_delay = _WORKER_RESTART_BASE_SECONDS
                    logger.error(
                        "Trace worker exited; scheduling restart",
                        extra={
                            "exit_code": worker_status,
                            "restart_delay_seconds": restart_delay,
                        },
                    )
                    worker = None
                    worker_started_at = None
                    restart_at = now + restart_delay
                    restart_delay = min(
                        restart_delay * 2, _WORKER_RESTART_MAX_SECONDS
                    )

            if worker is None and now >= restart_at:
                worker = _start_process(
                    spawn, worker_command, child_environment, "trace worker"
                )
                if worker is None:
                    restart_at = now + restart_delay
                    restart_delay = min(
                        restart_delay * 2, _WORKER_RESTART_MAX_SECONDS
                    )
                else:
                    worker_started_at = now
                    logger.info("Trace worker process started")

            wait(_POLL_INTERVAL_SECONDS)
    finally:
        _stop_children(
            (gateway, worker),
            timeout_seconds=_CHILD_SHUTDOWN_TIMEOUT_SECONDS,
            clock=monotonic,
        )

    return result


def _start_process(
    process_factory: Callable[..., Any],
    command: Sequence[str],
    environment: Mapping[str, str],
    process_name: str,
) -> Any | None:
    try:
        return process_factory(
            list(command),
            env=dict(environment),
            stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        logger.error(
            "Could not start supervised child process",
            extra={"process": process_name, "error_type": type(exc).__name__},
        )
        return None


def _stop_children(
    children: Sequence[Any | None],
    *,
    timeout_seconds: float,
    clock: Callable[[], float],
) -> None:
    active = [child for child in children if child is not None]
    for child in active:
        if child.poll() is None:
            try:
                child.terminate()
            except OSError as exc:
                logger.warning(
                    "Could not signal supervised child process",
                    extra={"error_type": type(exc).__name__},
                )

    deadline = clock() + timeout_seconds
    for child in active:
        if child.poll() is not None:
            continue
        try:
            child.wait(timeout=max(0.0, deadline - clock()))
        except subprocess.TimeoutExpired:
            logger.warning("Child did not stop gracefully; terminating it")
            child.kill()
            try:
                child.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                logger.error("Child remained alive after forced termination")


def main() -> int:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
    stop_event = threading.Event()

    def request_shutdown(signum: int, _frame: Any) -> None:
        logger.info("Shutdown requested", extra={"signal": signum})
        stop_event.set()

    handled_signals = (signal.SIGINT, signal.SIGTERM)
    previous_handlers = {
        signum: signal.signal(signum, request_shutdown)
        for signum in handled_signals
    }
    try:
        return supervise(stop_event)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
