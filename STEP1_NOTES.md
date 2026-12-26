# Tomato AI Gateway

Tomato AI is an OpenAI-compatible FastAPI gateway for Groq and Google Gemini, with persistent teams and per-team API keys backed by Neon PostgreSQL.

## Provider routing

- `openai/gpt-oss-120b` routes to Groq.
- `gemini-3.5-flash-lite` routes to Gemini.
- Unknown model names (including `auto`) are ordered using the authenticated team's routing policy.
- Known models prefer their registered provider, with eligible models from the catalog available as fallbacks.
- Both provider adapters are initialized during application startup and share the managed HTTP client.
- Routing policies are stored per team: `cheapest` (default), `fastest`, or `best_quality`. Optional model prices, cold-start latency, quality, and capability metadata are configured through `GATEWAY_MODEL_METADATA_JSON`.

## Routing resilience

The gateway retries upstream 429/5xx responses, connection failures, and timeouts with bounded exponential backoff, jitter, `Retry-After` handling, and an overall request deadline. It then falls back to the next eligible model. Per-provider in-memory circuit breakers prevent repeated calls during failures; because state is local to one process, use a shared store before deploying multiple instances or workers.

Streaming validates the upstream stream before committing downstream SSE headers. If the stream fails after commitment, the gateway emits an SSE error and does not restart generation. `X-Tomato-Chaos: fail-provider=<groq|gemini>` is available only with `GATEWAY_EVAL_ENABLED=true` and simulates request-scoped failures without affecting circuit state.

See [README.md](./README.md) for the complete M2 configuration reference and Render deployment variables.

## Configuration and running

Copy `.env.example` to `.env` and set `DATABASE_URL` to your Neon connection string, plus the Groq key (`GATEWAY_API_KEY`), Gemini key (`GEMINI_API_KEY`), and legacy incoming key (`GATEWAY_CLIENT_API_KEY`). The SQLAlchemy async engine converts standard PostgreSQL URLs to `asyncpg`, requires TLS, uses a small pre-pinged pool, and disables prepared statement caching for compatibility with Neon poolers. Never commit `.env`.

Apply schema migrations before starting the service:

```powershell
alembic upgrade head
uvicorn app.main:app --reload
```

On Render, use `alembic upgrade head` as the Pre-Deploy Command and `uvicorn app.main:app --host 0.0.0.0 --port $PORT` as the Start Command. Send a team's generated API key as `Authorization: Bearer <api_key>` to `/v1/chat/completions`. `/health` remains unauthenticated. At startup, the configured `GATEWAY_CLIENT_API_KEY` is SHA-256 hashed and associated with the persistent `legacy-default` team, preserving existing clients. New keys are generated with cryptographic randomness; only their hashes are stored.

Apply `alembic upgrade head` after deploying the M3 migration. Configure `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`; completion requests fail closed if Redis quota checks or PostgreSQL budget accounting are unavailable. RPM uses one atomic Redis fixed-window increment per authenticated completion request. Team budget reservations and per-attempt usage records are stored in PostgreSQL. Provider-reported usage remains nullable when missing; INR calculations use catalog USD prices and the configured `GATEWAY_USD_TO_INR` conversion factor. See [README.md](./README.md) for output-cap, reservation, pricing, and operational limitations.

Set `GATEWAY_EVAL_ENABLED=true` to enable `GET /api/eval/providers`. When enabled, it returns:

```json
{
  "providers": ["groq", "gemini"]
}
```

With the same flag enabled, `POST /api/eval/team` accepts an optional body:

```json
{"rpm": 60, "budget_inr": 100, "blocked_topics": []}
```

The body may be omitted or empty. Defaults are RPM 60, budget ₹100, token budget 100,000, routing policy `cheapest`, and no blocked topics. `routing_policy` may be set to `cheapest`, `fastest`, or `best_quality`; `token_budget` may also be supplied. The endpoint returns the generated secret once as `{"api_key":"..."}`. Save it securely; it cannot be recovered from the database.

For Render, configure `DATABASE_URL`, `GATEWAY_API_KEY`, `GEMINI_API_KEY`, and `GATEWAY_CLIENT_API_KEY` as secrets. Also configure `GATEWAY_PROVIDER_NAME=groq`, `GATEWAY_DEFAULT_MODEL=openai/gpt-oss-120b`, `GATEWAY_BASE_URL=https://api.groq.com/openai/v1`, `GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `GEMINI_DEFAULT_MODEL=gemini-3.5-flash-lite`, `GATEWAY_TIMEOUT_SECONDS=60.0`, `GATEWAY_EVAL_ENABLED=false` (or `true` for evaluation), and `LOG_LEVEL=INFO` as needed.

Run tests with `pip install -e ".[test]"` followed by `pytest`. Tests use temporary SQLite databases and mocked upstream providers; they do not require live credentials.