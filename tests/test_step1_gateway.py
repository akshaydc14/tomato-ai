"""Offline tests for the Step 1 gateway.

Smoke test with a running gateway and configured provider:
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dev-ignored")
    print(client.chat.completions.create(model="ignored", messages=[{"role": "user", "content": "Hi"}]))
"""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        gateway_provider_name="groq",
        gateway_base_url="https://provider.test/v1",
        gateway_api_key="test-key",
        gateway_client_api_key="test-client-key",
        gateway_default_model="test-model",
        gemini_api_key="gemini-test-key",
        gateway_eval_enabled=False,
    )


async def request_gateway(
    settings: Settings,
    handler,
    method: str = "POST",
    url: str = "/v1/chat/completions",
    **kwargs,
):
    kwargs.setdefault("headers", {"Authorization": "Bearer test-client-key"})
    app = create_app(settings, upstream_transport=httpx.MockTransport(handler))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(method, url, **kwargs)


@pytest.mark.asyncio
async def test_non_streaming_completion_forwards_payload_and_headers(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.headers["Content-Type"] == "application/json"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json=completion)

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}], "future_sdk_field": True},
    )
    assert response.status_code == 200
    assert response.json() == completion
    assert response.headers["X-Tomato-Provider"] == "groq"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-key"}, {"Authorization": "Basic test-client-key"}],
)
async def test_chat_completions_reject_missing_or_invalid_client_key(
    settings: Settings, headers: dict[str, str]
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        pytest.fail("Unauthenticated request reached the provider")

    response = await request_gateway(
        settings,
        upstream,
        headers=headers,
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_chat_completions_fail_closed_when_client_key_is_unconfigured() -> None:
    settings = Settings(gateway_client_api_key="")

    def upstream(request: httpx.Request) -> httpx.Response:
        pytest.fail("Request reached the provider without configured gateway authentication")

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "authentication_not_configured"


@pytest.mark.asyncio
async def test_gemini_model_routes_to_gemini_compatible_endpoint(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-gemini",
        "object": "chat.completion",
        "created": 4,
        "model": "gemini-3.5-flash-lite",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}],
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        assert request.headers["Authorization"] == "Bearer gemini-test-key"
        assert json.loads(request.content)["model"] == "gemini-3.5-flash-lite"
        return httpx.Response(200, json=completion)

    response = await request_gateway(
        settings,
        upstream,
        json={
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"
    assert response.json() == completion


@pytest.mark.asyncio
async def test_gemini_streaming_tool_call_uses_gemini_route(settings: Settings) -> None:
    stream = (
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
        "data: [DONE]\n\n"
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["tools"][0]["function"]["name"] == "lookup"
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    response = await request_gateway(
        settings,
        upstream,
        json={
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Use lookup"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"
    assert '"tool_calls"' in response.text
    assert "data: [DONE]" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "unregistered-model"])
async def test_unknown_and_auto_models_use_configured_default_route(
    settings: Settings, model: str
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://provider.test/v1/chat/completions"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={"model": "test-model", "choices": []})

    response = await request_gateway(
        settings,
        upstream,
        json={"model": model, "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "groq"


@pytest.mark.asyncio
async def test_auto_uses_gemini_when_configured_as_default_route(settings: Settings) -> None:
    settings = settings.model_copy(
        update={
            "gateway_provider_name": "gemini",
            "gateway_default_model": "gemini-3.5-flash-lite",
        }
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        assert json.loads(request.content)["model"] == "gemini-3.5-flash-lite"
        return httpx.Response(200, json={"model": "gemini-3.5-flash-lite", "choices": []})

    response = await request_gateway(
        settings,
        upstream,
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "gemini"


@pytest.mark.asyncio
async def test_eval_provider_registry_is_opt_in(settings: Settings) -> None:
    disabled = await request_gateway(
        settings,
        lambda request: pytest.fail("Eval endpoint should not call an upstream"),
        method="GET",
        url="/api/eval/providers",
    )
    assert disabled.status_code == 404

    enabled_settings = settings.model_copy(update={"gateway_eval_enabled": True})
    enabled = await request_gateway(
        enabled_settings,
        lambda request: pytest.fail("Eval endpoint should not call an upstream"),
        method="GET",
        url="/api/eval/providers",
    )
    assert enabled.status_code == 200
    assert enabled.json() == {"providers": ["groq", "gemini"]}


@pytest.mark.asyncio
async def test_non_streaming_tool_calls_are_preserved(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "created": 2,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    response = await request_gateway(
        settings,
        lambda request: httpx.Response(200, json=completion),
        json={"messages": [{"role": "user", "content": "Use lookup"}]},
    )
    assert response.json() == completion


@pytest.mark.asyncio
async def test_official_async_openai_sdk_works_with_gateway_base_url(settings: Settings) -> None:
    completion = {
        "id": "chatcmpl-sdk",
        "object": "chat.completion",
        "created": 3,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Tomato"},
                "finish_reason": "stop",
            }
        ],
    }
    app = create_app(
        settings,
        upstream_transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=completion)
        ),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as http_client:
            async with AsyncOpenAI(
                base_url="http://gateway.test/v1",
                api_key="test-client-key",
                http_client=http_client,
            ) as client:
                result = await client.chat.completions.create(
                    model="test-model", messages=[{"role": "user", "content": "Hi"}]
                )
    assert result.choices[0].message.content == "Hello from Tomato"


@pytest.mark.asyncio
async def test_streaming_forwards_sse_tool_call_delta_and_done(settings: Settings) -> None:
    stream = (
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Use lookup"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert '"tool_calls"' in response.text
    assert '"finish_reason":"tool_calls"' in response.text
    assert "data: [DONE]" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500])
async def test_upstream_errors_preserve_status_and_openai_shape(settings: Settings, status_code: int) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"message": "provider busy", "type": "rate_limit_error", "code": "busy"}},
        )

    response = await request_gateway(
        settings, upstream, json={"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert response.status_code == status_code
    assert response.json() == {
        "error": {"message": "provider busy", "type": "rate_limit_error", "code": "busy"}
    }


@pytest.mark.asyncio
async def test_streaming_upstream_error_is_returned_before_stream_starts(settings: Settings) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    response = await request_gateway(
        settings,
        upstream,
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert response.status_code == 429
    assert response.json() == {
        "error": {"message": "slow down", "type": "upstream_error", "code": None}
    }


@pytest.mark.asyncio
async def test_plain_text_upstream_error_is_structured(settings: Settings) -> None:
    response = await request_gateway(
        settings,
        lambda request: httpx.Response(502, text="provider unavailable"),
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 502
    assert response.json() == {
        "error": {
            "message": "provider unavailable",
            "type": "upstream_error",
            "code": None,
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_type", "expected_status"),
    [(httpx.ConnectError, 502), (httpx.ReadTimeout, 504)],
)
async def test_provider_transport_errors_map_to_gateway_status(
    settings: Settings, exception_type: type[httpx.HTTPError], expected_status: int
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        raise exception_type("provider connection failed", request=request)

    response = await request_gateway(
        settings, upstream, json={"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert response.status_code == expected_status
    assert response.json()["error"]["type"] in {"upstream_error", "upstream_timeout"}
