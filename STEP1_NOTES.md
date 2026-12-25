# Step 1: OpenAI-Compatible Gateway

This step adds a FastAPI endpoint that forwards OpenAI-shaped chat completion requests to one configured OpenAI-compatible provider. The endpoint supports ordinary JSON responses, tool calls, and SSE streaming, while retaining the upstream error status and returning an OpenAI-style error object.

The provider adapter is the boundary for later steps: routing, caching, policy, and telemetry can be layered around a stable completion/streaming interface without binding endpoint behavior directly to a provider SDK. The shared `httpx.AsyncClient` is created and closed by the FastAPI lifespan.

Configure the provider through environment variables (copy `.env.example` to `.env` and set its key), then run `uvicorn app.main:app --reload`. Run the offline checks with `pip install -e ".[test]"` followed by `pytest`.

AI-assisted edits were verified with the included offline ASGI integration tests; no live provider credentials or requests are required for that test suite.