import threading

from app.render_service import _commands, supervise


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


class FakeProcess:
    def __init__(self, *, exit_code=None, exit_on_poll=None):
        self.exit_code = exit_code
        self.exit_on_poll = exit_on_poll
        self.poll_count = 0
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        self.poll_count += 1
        if self.exit_on_poll is not None and self.poll_count >= self.exit_on_poll:
            return self.exit_code
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True
        return self.exit_code


def test_render_commands_use_render_port_and_independent_processes():
    gateway, worker = _commands({"PORT": "12345"})

    assert gateway[1:4] == ["-m", "uvicorn", "app.main:app"]
    assert gateway[-2:] == ["--port", "12345"]
    assert worker[1:] == ["-m", "app.trace_worker"]


def test_supervisor_restarts_failed_worker_and_gracefully_stops_children():
    stop_event = threading.Event()
    clock = FakeClock()
    gateway_process = FakeProcess()
    worker_processes = []

    def start_process(command, **kwargs):
        assert "UPSTASH_REDIS_REST_TOKEN" in kwargs["env"]
        if "uvicorn" in command:
            return gateway_process
        worker = FakeProcess(
            exit_code=1 if not worker_processes else None,
            exit_on_poll=1 if not worker_processes else None,
        )
        worker_processes.append(worker)
        return worker

    def sleep(delay):
        clock.sleep(delay)
        if len(worker_processes) == 2:
            stop_event.set()

    result = supervise(
        stop_event,
        environment={
            "PORT": "8000",
            "UPSTASH_REDIS_REST_TOKEN": "test-token",
        },
        process_factory=start_process,
        clock=clock,
        sleep=sleep,
    )

    assert result == 0
    assert len(worker_processes) == 2
    assert clock.now >= 1.0
    assert gateway_process.terminated
    assert gateway_process.waited
    assert worker_processes[1].terminated
    assert worker_processes[1].waited


def test_gateway_exit_fails_supervisor_and_stops_worker():
    stop_event = threading.Event()
    gateway_process = FakeProcess(exit_code=0, exit_on_poll=2)
    worker_process = FakeProcess()

    def start_process(command, **kwargs):
        if "uvicorn" in command:
            return gateway_process
        return worker_process

    result = supervise(
        stop_event,
        environment={"PORT": "8000"},
        process_factory=start_process,
        sleep=lambda _delay: None,
    )

    assert result == 1
    assert worker_process.terminated
