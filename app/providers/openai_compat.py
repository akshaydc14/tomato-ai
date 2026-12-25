import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import (
    ProviderAdapter,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)

logger = logging.getLogger(__name__)


class OpenAICompatProvider(ProviderAdapter):
    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    async def _error_body(response: httpx.Response) -> Any:
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError):
            return response.text

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(self._url, headers=self._headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Provider request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderTransportError("Could not reach provider") from exc

        if response.is_error:
            raise ProviderUpstreamError(response.status_code, await self._error_body(response))
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise ProviderTransportError("Provider returned invalid JSON") from exc

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        stream_context = self._client.stream(
            "POST", self._url, headers=self._headers, json=payload
        )
        try:
            response = await stream_context.__aenter__()
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Provider request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderTransportError("Could not reach provider") from exc

        if response.is_error:
            await response.aread()
            body = await self._error_body(response)
            await stream_context.__aexit__(None, None, None)
            raise ProviderUpstreamError(response.status_code, body)

        async def forward() -> AsyncIterator[str]:
            try:
                async for text in response.aiter_text():
                    yield text
            except httpx.TimeoutException as exc:
                logger.warning("Provider stream timed out")
                yield _sse_error("upstream_timeout", "Provider stream timed out")
            except httpx.HTTPError as exc:
                logger.warning("Provider stream transport failed", extra={"error": str(exc)})
                yield _sse_error("upstream_error", "Provider stream failed")
            finally:
                await stream_context.__aexit__(None, None, None)

        return forward()


def _sse_error(error_type: str, message: str) -> str:
    return f"data: {json.dumps({'error': {'message': message, 'type': error_type, 'code': None}})}\n\n"
