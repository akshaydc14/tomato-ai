# Tomato AI Gateway

Tomato AI is an OpenAI-compatible FastAPI gateway for Groq and Google Gemini, with persistent teams and per-team API keys backed by Neon PostgreSQL.

## Provider routing

- `openai/gpt-oss-120b` routes to Groq.
- `gemini-3.5-flash-lite` routes to Gemini.
- An omitted, unknown, or `auto` model deterministically uses `GATEWAY_PROVIDER_NAME` and `GATEWAY_DEFAULT_MODEL`.
- Both provider adapters are initialized during application startup and share the managed HTTP client.
- Routing policies are stored per team: `cheapest` (default), `fastest`, or `best_quality`.

## Configuration and running

Copy `.env.example` to `.env` and set `DATABASE_URL` to your Neon connection string, plus the Groq key (`GATEWAY_API_KEY`), Gemini key (`GEMINI_API_KEY`), and legacy incoming key (`GATEWAY_CLIENT_API_KEY`). The SQLAlchemy async engine converts standard PostgreSQL URLs to `asyncpg`, requires TLS, uses a small pre-pinged pool, and disables prepared statement caching for compatibility with Neon poolers. Never commit `.env`.

Apply schema migrations before starting the service:

```powershell
alembic upgrade head
uvicorn app.main:app --reload
```

On Render, use `alembic upgrade head` as the Pre-Deploy Command and `uvicorn app.main:app --host 0.0.0.0 --port $PORT` as the Start Command. Send a team's generated API key as `Authorization: Bearer <api_key>` to `/v1/chat/completions`. `/health` remains unauthenticated. At startup, the configured `GATEWAY_CLIENT_API_KEY` is SHA-256 hashed and associated with the persistent `legacy-default` team, preserving existing clients. New keys are generated with cryptographic randomness; only their hashes are stored.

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