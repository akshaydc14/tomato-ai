import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.providers.base import (
    ProviderAdapter,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUpstreamError,
)

logger = logging.getLogger(__name__)
_SSE_EVENT_SEPARATOR = re.compile(r"\r\n\r\n|\n\n|\r\r")


class OpenAICompatProvider(ProviderAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        *,
        normalize_gemini_stream: bool = False,
    ) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._normalize_gemini_stream = normalize_gemini_stream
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
            raise ProviderUpstreamError(
                response.status_code, await self._error_body(response), response.headers
            )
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
            raise ProviderUpstreamError(response.status_code, body, response.headers)

        async def forward() -> AsyncIterator[str]:
            try:
                source: AsyncIterator[str] = response.aiter_text()
                if self._normalize_gemini_stream:
                    source = _normalize_gemini_sse(source)
                async for text in source:
                    yield text
            except httpx.TimeoutException as exc:
                logger.warning("Provider stream timed out")
                raise ProviderTimeoutError("Provider stream timed out") from exc
            except httpx.HTTPError as exc:
                logger.warning(
                    "Provider stream transport failed",
                    extra={"exception_type": type(exc).__name__},
                )
                raise ProviderTransportError("Provider stream failed") from exc
            finally:
                await stream_context.__aexit__(None, None, None)

        return forward()


@dataclass
class _GeminiChoiceState:
    next_tool_index: int = 0
    id_to_index: dict[str, int] = field(default_factory=dict)
    name_to_index: dict[str, int] = field(default_factory=dict)
    slot_to_index: dict[int, int] = field(default_factory=dict)
    active_index: int | None = None
    emitted_tool_calls: bool = False


class _GeminiSSENormalizer:
    def __init__(self) -> None:
        self._choice_states: dict[int, _GeminiChoiceState] = {}

    def normalize_event(self, event: str) -> str:
        lines = event.splitlines()
        data_lines = [line[5:].lstrip(" ") for line in lines if line.startswith("data:")]
        if not data_lines:
            return f"{event}\n\n"

        data = "\n".join(data_lines)
        if data.strip() != "[DONE]":
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                return f"{event}\n\n"
            self._normalize_chunk(chunk)
            data = json.dumps(chunk, separators=(",", ":"), ensure_ascii=False)

        output_lines: list[str] = []
        inserted_data = False
        for line in lines:
            if line.startswith("data:"):
                if not inserted_data:
                    output_lines.append(f"data: {data}")
                    inserted_data = True
            else:
                output_lines.append(line)
        return "\n".join(output_lines) + "\n\n"

    def _normalize_chunk(self, chunk: Any) -> None:
        if not isinstance(chunk, dict) or not isinstance(chunk.get("choices"), list):
            return

        for choice in chunk["choices"]:
            if not isinstance(choice, dict):
                continue
            choice_index = choice.get("index", 0)
            if not isinstance(choice_index, int) or isinstance(choice_index, bool):
                choice_index = 0
            state = self._choice_states.setdefault(choice_index, _GeminiChoiceState())

            delta = choice.get("delta")
            if isinstance(delta, dict):
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    state.emitted_tool_calls = True
                    used_names: set[str] = set()
                    for position, tool_call in enumerate(tool_calls):
                        if not isinstance(tool_call, dict):
                            continue
                        index = tool_call.get("index")
                        if (
                            not isinstance(index, int)
                            or isinstance(index, bool)
                            or index < 0
                        ):
                            index = self._tool_call_index(
                                tool_call,
                                position,
                                len(tool_calls),
                                used_names,
                                state,
                            )
                            tool_call["index"] = index
                        else:
                            state.next_tool_index = max(state.next_tool_index, index + 1)
                        state.active_index = index
                        call_id = tool_call.get("id")
                        if isinstance(call_id, str) and call_id:
                            state.id_to_index[call_id] = index
                        function = tool_call.get("function")
                        if isinstance(function, dict):
                            name = function.get("name")
                            if isinstance(name, str) and name:
                                state.name_to_index.setdefault(name, index)
                                used_names.add(name)

            if choice.get("finish_reason") == "stop" and state.emitted_tool_calls:
                choice["finish_reason"] = "tool_calls"

    @staticmethod
    def _tool_call_index(
        tool_call: dict[str, Any],
        position: int,
        call_count: int,
        used_names: set[str],
        state: _GeminiChoiceState,
    ) -> int:
        call_id = tool_call.get("id")
        if isinstance(call_id, str) and call_id in state.id_to_index:
            return state.id_to_index[call_id]

        function = tool_call.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name and name not in used_names:
            known_index = state.name_to_index.get(name)
            if known_index is not None:
                return known_index

        if (
            not isinstance(call_id, str)
            and not (isinstance(name, str) and name)
            and call_count == 1
            and state.active_index is not None
        ):
            return state.active_index

        if call_count > 1 and position in state.slot_to_index:
            return state.slot_to_index[position]

        index = state.next_tool_index
        state.next_tool_index += 1
        if call_count > 1:
            state.slot_to_index[position] = index
        return index


async def _normalize_gemini_sse(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    normalizer = _GeminiSSENormalizer()
    buffer = ""
    async for text in chunks:
        buffer += text
        while separator := _SSE_EVENT_SEPARATOR.search(buffer):
            event = buffer[: separator.start()]
            buffer = buffer[separator.end() :]
            if event:
                yield normalizer.normalize_event(event)
    if buffer:
        yield normalizer.normalize_event(buffer)


def sse_error(error_type: str, message: str) -> str:
    return f"data: {json.dumps({'error': {'message': message, 'type': error_type, 'code': None}})}\n\n"
