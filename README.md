# Tomato AI

Tomato AI is an OpenAI-compatible FastAPI gateway with Groq and Gemini
providers, PostgreSQL-backed teams and API keys, policy-based model routing,
and bounded retry/fallback behavior.

## Local setup

1. Create a virtual environment and install the package:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[test]"
   ```

2. Copy `.env.example` to `.env` and configure database and provider secrets.
   `GATEWAY_API_KEY` is the Groq credential used upstream; `GEMINI_API_KEY` is
   the Gemini credential. `GATEWAY_CLIENT_API_KEY` is the legacy incoming
   client credential and is distinct from both provider credentials.

3. Apply database migrations and start the API:

   ```powershell
   alembic upgrade head
   uvicorn app.main:app --reload
   ```

The default chat endpoint is `POST /v1/chat/completions`. Send a team key in
`Authorization: Bearer <api_key>`. `/health` is unauthenticated.
Configure `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` before serving
completion requests; missing or unavailable Redis fails quota checks closed
with HTTP 503.

When `GATEWAY_EVAL_ENABLED=true`, `POST /api/eval/team` creates a persistent
team and returns its one-time plaintext API key. The empty request uses the
schema defaults: 60 RPM, the default budget, no blocked topics, and the
`cheapest` routing policy. `GET /api/eval/providers` returns exactly
`{"providers":["groq","gemini"]}`. Keep evaluation endpoints disabled in
production unless they are intentionally needed.

## Routing and model metadata

The team `routing_policy` may be `cheapest`, `fastest`, or `best_quality`.
Known model IDs prefer their registered provider. Unknown IDs (including
`auto`) use the team's policy. Eligible models are filtered for request
capabilities, then ranked in deterministic order. Retries are bounded by the
request deadline; after retry exhaustion the gateway tries the next eligible
model. The successful provider is reported in `X-Tomato-Provider`.

`GATEWAY_MODEL_METADATA_JSON` optionally overrides the default model catalog.
Each entry supports:

```json
{
  "model_id": "my-model",
  "provider": "groq",
  "provider_model_id": "provider-model-id",
  "input_price_per_million_usd": 0.15,
  "output_price_per_million_usd": 0.6,
  "initial_latency_ms": 700,
  "quality_score": 0.85,
  "supports_streaming": true,
  "supports_tools": true,
  "supports_multiturn": true,
  "supports_tool_results": true,
  "supports_system_messages": true,
  "supports_vision": false
}
```

The `model_id` is the public routing name and `provider_model_id` is sent
upstream. Prices and quality are operator-configured estimates, not live
provider quotes or benchmark results. Cheapest routing estimates input tokens
from message size and uses the requested output limit. Fastest routing uses
configured cold-start latency and in-memory EWMA observations.

## Resilience and limitations

- Retryable upstream responses are HTTP 429 and 5xx, plus connection failures
  and timeouts. Backoff is exponential with jitter and honors `Retry-After`
  when it fits the overall request deadline.
- Independent in-memory circuit breakers use CLOSED, OPEN, and HALF_OPEN
  states. They are suitable for the current single-instance deployment; state
  is not shared across multiple workers or instances and is lost on restart.
  Use a shared store such as Redis before scaling horizontally.
- Streaming establishes and validates the upstream stream before returning
  downstream SSE headers, allowing fallback only before response commitment.
  Once any downstream chunk is sent, a later upstream failure is reported as
  an SSE error and generation is not restarted.
- The opt-in chaos header is exactly
  `X-Tomato-Chaos: fail-provider=<groq|gemini>`. It is available only when
  `GATEWAY_EVAL_ENABLED=true`, simulates a request-scoped failure, and does
  not affect global circuit state.
- Diagnostics log request/team IDs, routing policy, providers attempted,
  retry/fallback details, latency, and circuit states. They do not include
  prompts or credentials.

## Rate limits, budgets, and usage

- RPM is enforced per API key using an atomic Upstash Redis REST Lua script.
  The fixed window is 60 seconds. Each authenticated completion request
  consumes one count; internal provider retries and fallbacks do not consume
  extra RPM. Redis failures and missing Redis configuration fail closed.
- Team token and INR budgets are enforced through atomic PostgreSQL reservations
  in `team_usage`. `usage_reservations` tracks in-flight allowances, and
  `usage_records` stores one row per provider attempt, including its status.
  Reservation updates use conditional SQL updates in one transaction, so
  concurrent requests cannot reserve the same remaining budget.
- A request reserves a conservative token ceiling based on UTF-8 serialized
  request size plus the requested output maximum. If `max_tokens` or
  `max_completion_tokens` is omitted,
  Tomato AI applies `GATEWAY_BUDGET_MAX_OUTPUT_TOKENS` (default 4096); requests
  over this cap are rejected with HTTP 400. The reservation covers configured
  retries and eligible fallback models, then unused allowance is released when
  provider usage is available.
- Both streaming and non-streaming requests persist provider-reported input,
  output, and total token fields when returned. Streaming requests set
  `stream_options.include_usage=true`. Missing counts stay SQL `NULL`; they are
  never fabricated. For successful responses with missing usage, the
  reservation is conservatively charged against the budget, while the usage
  row continues to show unknown counts and cost.
- INR costs use decimal arithmetic with each model's configured USD input and
  output prices (`*_price_per_million_usd`) and `GATEWAY_USD_TO_INR`. The
  built-in catalog prices are estimates and must be updated to match actual
  provider pricing. Every custom eligible model needs both price fields or
  budgeted requests fail closed with HTTP 503. Explicit zero prices are treated
  as free. The conversion factor is operator-configured, not a live exchange-
  rate feed. Exact costs are recorded only when both input and output usage
  are reported.
- Failed generation requests and cancellations release unused generation
  reservations and retain attempt rows with nullable token/cost fields.
  Providers do not consistently report usage for failed or interrupted calls,
  so those calls cannot be reliably charged as actual spend. A database outage during reservation or
  reconciliation returns/fails the request closed; a failed reconciliation
  can leave its reservation in place and may require operational cleanup.
- Budget counters and usage ledgers require migration `0002_usage_accounting`.
  Existing team budgets remain the configured ceilings; prior usage before
  this migration is not backfilled.

## Semantic response cache

The semantic cache is enabled by default and can be disabled with
`GATEWAY_SEMANTIC_CACHE_ENABLED=false`. On eligible requests, Tomato AI calls
Gemini's `embedContent` API using `GEMINI_API_KEY`, searches the pgvector
column in Neon by cosine distance, and returns a response only when similarity
meets `GATEWAY_SEMANTIC_CACHE_THRESHOLD` (default `0.95`). A candidate must also
pass a local verification check before its response can be reused. Entries expire after
`GATEWAY_SEMANTIC_CACHE_TTL_SECONDS` (default `3600`). Configure the embedding
model and output size with `GEMINI_EMBEDDING_MODEL` and
`GEMINI_EMBEDDING_DIMENSIONS`; changing either keeps old entries from matching.
The Neon `vector` extension must be enabled before applying migrations.

Caching is limited to single user-turn text requests, optionally preceded by
one system message. Tool calls, multi-turn, multimodal, and requests with
unrecognized fields bypass the cache. A hit must match the same team, model,
routing policy, system instruction, and generation parameters. Cache hits
retain RPM enforcement, are marked with `X-Tomato-Cache: HIT`, and omit the
original generation's usage object because no generation provider was called.
Misses and bypasses are marked `MISS` and `BYPASS`; cache hits do not set
`X-Tomato-Provider`.

Semantic hit verification compares hashed compatibility features from the
stored prompt with the incoming prompt. It rejects conflicts in detected
entities, numeric values, dates, units, or negation, and requires strong lexical
anchor overlap for non-exact matches. Exact normalized prompts remain eligible,
and clear paraphrases that preserve these features can still hit. The
`rejected_semantic_matches` counter and reason counts are included in cache
diagnostics. Prompt text is not added to the cache table; only hashes of the
verification features are stored. Existing cache rows have no verification
metadata and are deliberately treated as misses until naturally expired.

This is a conservative lexical safeguard, not full natural-language
understanding: entity/date/unit recognition is heuristic, and valid paraphrases
with little shared vocabulary may miss. Ambiguous matches are sent through
normal generation; no extra LLM call is made to verify a cache candidate.

Embedding calls are recorded in `embedding_usage_records`, separately from
generation-provider attempts in `usage_records`; filtering `usage_records` for
embedding model names will not find embedding rows. Each embedding ledger row is
created before the Gemini request and then reconciled. `input_tokens` and
`cost_inr` contain actual-token-based accounting when Gemini reports usage;
`estimated_input_tokens` and `estimated_cost_inr` retain the conservative
request estimate, and `usage_basis` labels it as provider-reported, estimated,
or not attempted. When Gemini omits token usage, the estimate is charged to the
team budget without presenting it as provider-reported usage. A request that
was sent but fails or is cancelled is charged conservatively at the estimate
because billing cannot be determined; a request not sent (for example, missing
Gemini credentials) is not charged. Rows are persisted as `in_progress` before
the request; a process interruption can leave the estimate reserved and the
row pending until operational reconciliation. The estimate treats UTF-8 input
bytes as a token ceiling. `GATEWAY_EMBEDDING_INPUT_PRICE_PER_MILLION_USD` and
`GATEWAY_USD_TO_INR` determine estimated costs; this price is an operator-
configured assumption, not a live price feed. Cache hits and misses both
perform and account for their embedding call. Cache misses continue through
the normal generation reservation and routing pipeline. Embedding or cache
infrastructure failures fail open to generation, but quota/accounting failures
remain fail-closed.

Cache hit/miss counts, hit rate, similarity, and lookup latency are maintained
in process and included in cache lookup diagnostics. The current pgvector
lookup is an exact cosine scan without an approximate index; it may need an
indexing/partitioning strategy as cache volume grows. Cache hooks run before
embedding, lookup, and storage so guardrails can be inserted ahead of those
operations.

Migration `0003_semantic_cache` creates the embedding usage ledger and cache
table; `0004_embedding_usage_estimates` adds estimate and accounting-basis
columns; `0005_semantic_cache_verification` adds nullable verification
metadata. Apply pending migrations with `alembic upgrade head` after configuring
`DATABASE_URL` and enabling pgvector in Neon. Historical rows without reported
tokens are marked `estimated_legacy` when they were successful, but their
original estimate amounts were not persisted and cannot be reconstructed.

## Guardrails

Guardrails run before cache eligibility, embedding, and provider inference.
Prompt strings are redacted for Indian phone numbers, email addresses, Aadhaar
number patterns, and PAN numbers, using `[PHONE]`, `[EMAIL]`, `[AADHAAR]`, and
`[PAN]` placeholders. Redaction counts are logged without prompt text. Inputs
that needed redaction bypass semantic caching so distinct sensitive inputs
cannot collide after being replaced by the same placeholder. Team
`blocked_topics` are matched case-insensitively after Unicode normalization
and whitespace/punctuation normalization; a match returns HTTP 400 with
`error.code=blocked_topic` before any embedding or generation request.

Chat completions accept OpenAI-compatible `response_format` values
`{"type":"json_object"}` and `{"type":"json_schema","json_schema":{...}}`.
Generated content is parsed and validated locally with `jsonschema`. A failed
validation triggers exactly one internally accounted repair completion through
the existing provider routing pipeline; that repair does not consume another
client RPM request. If it still fails, Tomato AI returns a structured HTTP 502
error. Schema-constrained streams are buffered until validation/repair finishes,
then emitted as SSE so invalid JSON is never sent. Ordinary streams remain
incremental. Cache compatibility includes the exact response format and a
guardrail-version marker; cache hits are rechecked against response guardrails.
Responses are sanitized before storage; raw PII is never persisted in the
semantic cache.

Guardrail counters (PII type counts, blocked requests, validation failures,
repair attempts, and repair successes) are maintained in process at
`app.state.guardrail_metrics`. This is not a distributed metrics backend.
Detection uses format patterns rather than authoritative identity validation,
so operators should not treat redaction as a substitute for data minimization
or access controls. No additional environment variables are required; these
guardrails are enabled by default.

## Tests

Run the offline suite (no provider credentials or external API calls needed):

```powershell
python -m pytest
```

## Render deployment

- **Build command:** `pip install .`
- **Pre-deploy command:** `alembic upgrade head`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Configure these Render environment variables:

| Variable | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Yes | Neon PostgreSQL connection URL; TLS/pooler settings are handled by the async SQLAlchemy engine. |
| `UPSTASH_REDIS_REST_URL` | Yes | Upstash Redis REST endpoint for per-key RPM enforcement. |
| `UPSTASH_REDIS_REST_TOKEN` | Yes | Upstash Redis REST bearer token. |
| `GATEWAY_API_KEY` | Yes for Groq | Groq upstream API credential. |
| `GEMINI_API_KEY` | Yes for Gemini | Gemini upstream API credential. |
| `GATEWAY_CLIENT_API_KEY` | Yes for legacy clients | Incoming legacy client key; generated team keys are separate. |
| `GATEWAY_PROVIDER_NAME` | No | Default provider name; defaults to `groq`. |
| `GATEWAY_BASE_URL` | No | Groq OpenAI-compatible endpoint. |
| `GATEWAY_DEFAULT_MODEL` | No | Default public model ID; defaults to `openai/gpt-oss-120b`. |
| `GEMINI_BASE_URL` | No | Gemini OpenAI-compatible endpoint. |
| `GEMINI_DEFAULT_MODEL` | No | Gemini model ID. |
| `GEMINI_EMBEDDING_BASE_URL` | No | Gemini REST API base URL for `embedContent`. |
| `GEMINI_EMBEDDING_MODEL` | No | Gemini embedding model; defaults to `gemini-embedding-001`. |
| `GEMINI_EMBEDDING_DIMENSIONS` | No | Embedding output dimensions; defaults to `768`. |
| `GATEWAY_SEMANTIC_CACHE_ENABLED` | No | Enable semantic cache; defaults to `true`. |
| `GATEWAY_SEMANTIC_CACHE_THRESHOLD` | No | Minimum cosine similarity; defaults to `0.95`. |
| `GATEWAY_SEMANTIC_CACHE_TTL_SECONDS` | No | Cache entry TTL; defaults to `3600`. |
| `GATEWAY_EMBEDDING_INPUT_PRICE_PER_MILLION_USD` | No | Configured Gemini embedding input price assumption. |
| `GATEWAY_TIMEOUT_SECONDS` | No | Upstream HTTP timeout. |
| `GATEWAY_EVAL_ENABLED` | No | Set `false` in production unless evaluation endpoints/chaos testing are required. |
| `GATEWAY_MODEL_METADATA_JSON` | No | Optional JSON model catalog override. |
| `GATEWAY_MAX_RETRIES` | No | Retries per provider, in addition to the first attempt. |
| `GATEWAY_RETRY_BASE_SECONDS` | No | Exponential backoff base. |
| `GATEWAY_RETRY_MAX_SECONDS` | No | Maximum backoff delay. |
| `GATEWAY_REQUEST_DEADLINE_SECONDS` | No | Overall routing deadline. |
| `GATEWAY_CIRCUIT_FAILURE_THRESHOLD` | No | Consecutive/retry failure threshold before opening a provider circuit. |
| `GATEWAY_CIRCUIT_COOLDOWN_SECONDS` | No | Time before an open circuit permits probes. |
| `GATEWAY_CIRCUIT_HALF_OPEN_PROBES` | No | Maximum concurrent recovery probes. |
| `GATEWAY_LATENCY_EWMA_ALPHA` | No | EWMA smoothing factor for fastest routing. |
| `GATEWAY_USD_TO_INR` | No | Configured USD-to-INR conversion factor for cost accounting. |
| `GATEWAY_BUDGET_MAX_OUTPUT_TOKENS` | No | Default output-token cap/reservation ceiling; default `4096`. |
| `LOG_LEVEL` | No | Application log level. |

Do not commit `.env` or put provider credentials in source control. Rotate any
credential that has been exposed.
