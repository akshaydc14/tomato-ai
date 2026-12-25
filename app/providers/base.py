from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
from collections.abc import Mapping


class ProviderError(Exception):
    """Base exception for errors that can be translated into OpenAI-style responses."""


class ProviderUpstreamError(ProviderError):
    def __init__(
        self,
        status_code: int,
        body: Any,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.headers = dict(headers or {})
        super().__init__(f"Provider returned HTTP {status_code}")


class ProviderTransportError(ProviderError):
    pass


class ProviderTimeoutError(ProviderTransportError):
    pass


class ProviderAdapter(ABC):
    @abstractmethod
    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return one non-streaming chat completion from the provider."""

    @abstractmethod
    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """Forward the provider's server-sent event stream."""

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.chat_completion(payload)

    async def stream_complete(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        async for chunk in await self.stream_chat_completion(payload):
            yield chunk
