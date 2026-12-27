import pytest


@pytest.fixture(autouse=True)
def disable_external_redis_for_tests(monkeypatch):
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "")
