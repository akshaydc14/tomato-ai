# Tomato AI Gateway

Tomato AI is an OpenAI-compatible FastAPI gateway for Groq and Google Gemini. Both use the shared OpenAI-compatible adapter, including non-streaming chat completions, tool calls, and SSE streaming.

## Provider routing

- `openai/gpt-oss-120b` routes to Groq.
- `gemini-3.5-flash-lite` routes to Gemini.
- An omitted, unknown, or `auto` model deterministically uses `GATEWAY_PROVIDER_NAME` and `GATEWAY_DEFAULT_MODEL`.
- Both provider adapters are initialized during application startup and share the managed HTTP client.

## Configuration and running

Copy `.env.example` to `.env` and configure the Groq key (`GATEWAY_API_KEY`), Gemini key (`GEMINI_API_KEY`), and separate incoming client key (`GATEWAY_CLIENT_API_KEY`). Set `GATEWAY_BASE_URL` / `GEMINI_BASE_URL` and the default model values only when overriding their documented defaults. Never commit `.env`.

Run locally with `uvicorn app.main:app --reload`. Send `Authorization: Bearer <GATEWAY_CLIENT_API_KEY>` to `/v1/chat/completions`. `/health` is unauthenticated for deployment health checks. If the client key is missing, chat requests fail closed with HTTP 503.

Set `GATEWAY_EVAL_ENABLED=true` to enable `GET /api/eval/providers`. When enabled, it returns:

```json
{
  "providers": ["groq", "gemini"]
}
```

For Render, set `GATEWAY_API_KEY`, `GEMINI_API_KEY`, and `GATEWAY_CLIENT_API_KEY` as separate secrets. Also configure `GATEWAY_PROVIDER_NAME=groq`, `GATEWAY_DEFAULT_MODEL=openai/gpt-oss-120b`, `GATEWAY_BASE_URL=https://api.groq.com/openai/v1`, `GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `GEMINI_DEFAULT_MODEL=gemini-3.5-flash-lite`, `GATEWAY_TIMEOUT_SECONDS=60.0`, `GATEWAY_EVAL_ENABLED=false`, and `LOG_LEVEL=INFO` as needed.

Run the offline checks with `pip install -e ".[test]"` followed by `pytest`. These tests use mocked upstreams and do not require live provider credentials.