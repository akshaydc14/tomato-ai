# Tomato AI

Tomato AI is an OpenAI-compatible FastAPI gateway with Groq and Gemini
providers, PostgreSQL-backed teams and API keys, policy-based model routing,
and bounded retry/fallback behavior.

## Submission status (M1–M8)

| Milestone | Status | What is present | Important qualification |
| --- | --- | --- | --- |
| M1 Gateway | Complete | OpenAI-compatible chat completions, team API keys, SSE and tools through Groq and Gemini adapters. | Provider-specific live behavior depends on upstream accounts and model support; automated provider tests are mocked. |
| M2 Routing and resilience | Complete for one instance | Three routing policies, capability filtering, bounded retries, fallback, circuit breakers, and request-scoped chaos testing. | Circuit state and latency observations are in memory and do not coordinate across instances. |
| M3 Budgets and usage | Partial | RPM limits, atomic reservations, per-attempt actual usage, and explicit conservative estimates for dispatched attempts with missing usage. | Unknown-usage charges are estimates, not provider invoices; the built-in prices and byte-based input estimate need operator validation. |
| M4 Semantic cache | Partial | Team-isolated pgvector cache, compatibility checks, TTL, and semantic conflict verification. | Match verification is heuristic; the current exact vector scan has no ANN index, so residual false-hit risk and scale limits remain. |
| M5 Guardrails | Complete with pattern-based detection | Indian PII redaction, blocked topics, schema validation and one repair attempt. | Pattern matching is not a guarantee of detecting every PII representation. |
| M6 Prompt registry and evals | Partial | Team-scoped immutable versions, datasets, four-way jobs, metrics, and promotion. | The worker runs in-process; multi-instance job claiming and exactly-once external inference are not provided. |
| M7 Observability | Partial | Async trace publishing, Redis queue, PostgreSQL persistence, APIs and dashboard. | A bounded in-memory buffer can drop traces when publishing repeatedly fails or the buffer fills. |
| M8 Refund agent | Complete as a reference app; hosted URL pending | Persistent mock orders locally, deterministic eligibility, explicit confirmation, idempotency, tool loop and UI. | The hosted agent URL was not supplied or live-verified. Hosted SQLite on Render Free is ephemeral. |

These statuses describe the checked-in implementation, not a claim that every
external service or deployment is currently healthy. See
[ARCHITECTURE.md](./ARCHITECTURE.md) for components, request flows, and scale
trade-offs.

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

## Test Logins and Evaluator Access

The supplied gateway deployment URL is
<https://tomato-ai-hvkt.onrender.com>. To create a temporary team key for
testing, the deployed gateway must have `GATEWAY_EVAL_ENABLED=true`, a working
PostgreSQL migration, and its normal Redis/provider configuration. The team
creation endpoint is intentionally gated by that flag and returns the new
plaintext key once; keep it in a shell variable and do not paste it into source
control, tickets, or logs. Anyone who can reach this endpoint while the flag is
enabled can create a test team, so turn it off when evaluator access is no
longer needed.

PowerShell example (uses a small disposable test budget; inference can incur
provider charges):

```powershell
$base = "https://tomato-ai-hvkt.onrender.com"
$team = Invoke-RestMethod -Method Post `
  -Uri "$base/api/eval/team" `
  -ContentType "application/json" `
  -Body '{"rpm":10,"budget_inr":5,"blocked_topics":[]}'
$env:TOMATO_API_KEY = $team.api_key

Invoke-RestMethod -Method Get -Uri "$base/api/eval/providers"
Invoke-RestMethod -Method Post `
  -Uri "$base/v1/chat/completions" `
  -Headers @{ Authorization = "Bearer $env:TOMATO_API_KEY" } `
  -ContentType "application/json" `
  -Body '{"model":"auto","messages":[{"role":"user","content":"Reply with READY"}]}'
```

### Refund-agent public demo

- **Hosted app:** <https://tomato-refund-agent-ln4u.onrender.com>
- **Public demo access token:** `tomato-demo-2026`

The demo token is intentionally public for evaluator access. It is not a
provider credential and is not the gateway team API key. The refund app uses
the token for its UI/API access check; the gateway API key remains server-side
in the refund service's Render environment. Private Groq/Gemini provider
credentials belong only in the gateway service environment and must never be
copied into this README or the refund app.

**Deployment action required:** on 2026-12-27, the hosted `/api/orders`
returned HTTP 200 both without a token and with the public token. The live
Render service therefore does not currently enforce the token. Set
`TOMATO_REFUND_DEMO_TOKEN=tomato-demo-2026` in the refund-agent Render service
and redeploy before evaluator access; then verify that `/api/orders` returns
401 without the header and 200 with it. The checked-in app now defaults to this
token and does not disable authentication for an empty setting.

The refund application uses a dedicated gateway team. While
`GATEWAY_EVAL_ENABLED=true` on the gateway, create that team once with limited
RPM, INR and token budgets:

```powershell
$gateway = "https://tomato-ai-hvkt.onrender.com"
$refundTeam = Invoke-RestMethod -Method Post `
  -Uri "$gateway/api/eval/team" `
  -ContentType "application/json" `
  -Body '{"rpm":10,"budget_inr":25,"token_budget":100000}'
# Store this returned key as TOMATO_TEAM_API_KEY in the refund-agent Render service.
# Do not print it, commit it, or use a general evaluator team's key here.
```

All orders and refunds are simulated in the demo database; no real commerce,
payment processor, or customer account is contacted. The gateway team limits
bound inference spend and request rate, while the public demo token only gates
the reference app's HTTP endpoints.

`GET /api/eval/providers` returns the provider names accepted by
`X-Tomato-Chaos: fail-provider=<name>`. To exercise chaos tests, send that
header on the completion request while evaluation mode remains enabled. Do not
send real customer data through an evaluation deployment.

## Deployment URLs and live verification

| Service | URL | Verification |
| --- | --- | --- |
| Gateway | <https://tomato-ai-hvkt.onrender.com> | Supplied deployment URL. On 2026-12-27, the health and root URL checks made while preparing this submission returned HTTP 502; recheck before evaluator use. |
| Swagger / OpenAPI | <https://tomato-ai-hvkt.onrender.com/docs> and <https://tomato-ai-hvkt.onrender.com/openapi.json> | Routes are provided by FastAPI; live reachability was not confirmed. |
| Observability dashboard | <https://tomato-ai-hvkt.onrender.com/observability> | Route is implemented; live reachability was not confirmed. |
| Refund agent | <https://tomato-refund-agent-ln4u.onrender.com> | GET `/health` and `/` returned HTTP 200 on 2026-12-27; unauthenticated `/api/orders` also returned 200, so token enforcement requires the Render update above. Chat inference was not live-tested. |

The verification notes above distinguish code/test evidence from live service
evidence. The automated test suite does not call real providers or prove that
Neon, Upstash, or Render is healthy.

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
- Every dispatched generation attempt has its own `usage_records` row,
  including retries, fallback, provider errors, timeouts, and cancellations.
  Streaming requests set `stream_options.include_usage=true`; parsed final
  usage is attributed to that stream attempt. Provider-reported input, output,
  and total fields are retained when available. Missing fields remain `NULL`
  in the actual columns and are represented separately in
  `estimated_input_tokens`, `estimated_output_tokens`,
  `estimated_total_tokens`, and `estimated_cost_inr`.
- `usage_basis` labels a row `provider_reported`, `mixed`, `estimated`, or
  `not_attempted`. If usage is partial, only missing components are estimated;
  actual components are not charged a second time. Dispatched calls with
  unknown usage use serialized request bytes as a conservative input-token
  estimate and the requested output maximum as the output estimate. Simulated
  chaos failures and attempts that never reached the provider are not billed.
  Reservations cover the maximum configured retry/fallback envelope; actual
  usage and estimates for dispatched attempts are charged once, then unused
  reservation is released.
- INR costs use decimal arithmetic with each model's configured USD input and
  output prices (`*_price_per_million_usd`) and `GATEWAY_USD_TO_INR`. The
  built-in catalog prices are estimates and must be updated to match actual
  provider pricing. Every custom eligible model needs both price fields or
  budgeted requests fail closed with HTTP 503. Explicit zero prices are treated
  as free. The conversion factor is operator-configured, not a live exchange-
  rate feed. `cost_inr` contains the priced provider-reported components;
  `estimated_cost_inr` contains only the cost of components whose usage was
  missing.
- A provider may omit usage on a failed or interrupted request, or may not
  report billable work in its error response. Such dispatched attempts are
  charged a conservative estimate and clearly marked, which can overstate or
  understate the provider invoice. Provider-reported values take precedence
  for reported components. This ledger is internal budget accounting, not an
  invoice reconciliation system. A database outage during reconciliation can
  leave a reservation for operational cleanup.
- Run `alembic upgrade head` to apply generation-attempt estimate columns in
  migration `0009_usage_attempt_cost` (and any earlier pending migrations).
  Existing usage rows are not retroactively estimated or backfilled.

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

## Prompt registry and evaluation (M6)

Named prompts are scoped to the authenticated team. Creating a prompt creates
its first immutable version; adding a version never edits an existing version.
The active version is resolved from PostgreSQL for each completion, so
promotion takes effect without restarting the gateway. Templates accept only
`{{variable_name}}` placeholders and JSON scalar values. Missing or extra
variables are rejected; templates are rendered by literal substitution, never
evaluated as code. Rendered prompt content goes through the existing M5 topic
and PII guardrails before cache lookup or inference.

Authenticated prompt APIs:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/prompts` | Create a prompt and its initial active version |
| `GET` | `/api/prompts` | List the caller's team prompts |
| `GET` | `/api/prompts/{name}` | Retrieve a team's prompt and active version |
| `POST` | `/api/prompts/{name}/versions` | Add an immutable version |
| `GET` | `/api/prompts/{name}/versions` | List versions |
| `POST` | `/api/prompts/{name}/promote` | Promote an evaluated version atomically |
| `GET` | `/api/prompts/{name}/promotions` | List promotion history |

Completion requests may replace or augment `messages` using
`prompt_name`, optional `prompt_version`, and `prompt_variables`. If no version
is specified, the currently active version is loaded for each request.
Prompt-only calls may omit `messages`.

Evaluation APIs and the background worker are enabled only when
`GATEWAY_EVAL_ENABLED=true`. They provide team-scoped datasets, asynchronous
jobs, per-example results, and aggregated accuracy, p50/p95 latency, token, and
INR-cost metrics. A job compares exactly two prompt versions across exactly two
registered models on the same dataset. Evaluation bypasses semantic-cache
lookup and storage and restricts routing to the selected model, so cross-model
fallback cannot undermine the comparison. Requests still pass through topic
guardrails, RPM enforcement, budget reservation, provider retries, and usage
accounting. The deterministic scorer applies Unicode NFKC normalization,
case-folding, and whitespace/token normalization before exact comparison.
When a per-key RPM check rejects a case, the worker waits asynchronously for
the limiter's `Retry-After` interval and retries admission before performing
inference. It does not reserve budget, call a provider, or write usage while
waiting. `GATEWAY_EVAL_RATE_LIMIT_DEADLINE_SECONDS` bounds that wait per
example (default 300 seconds, maximum 3600); if the window does not open in
time, the example is recorded with `rpm_limit_exceeded`. Completed jobs have
status `completed`; jobs with per-example failures have status `partial`, and
job and prompt/model metrics report `successful_count` and `failed_count`
alongside accuracy. Worker-level failures remain `failed`.

Apply the M6 database migration after the preceding migrations:

```powershell
python -m pip install -e .
alembic upgrade head
```

For a local demonstration, configure `.env`, set `GATEWAY_EVAL_ENABLED=true`,
start the gateway, and run the following from the repository root in
PowerShell. Use a team API key (for example, one created by the gated
`POST /api/eval/team` endpoint), and ensure at least two models are registered
in `GATEWAY_MODEL_METADATA_JSON`.

```powershell
$base = "http://127.0.0.1:8000"
$headers = @{ Authorization = "Bearer $env:TOMATO_API_KEY" }
$sample = Get-Content .\examples\refund-evaluation.json -Raw | ConvertFrom-Json
$jsonHeaders = $headers.Clone()
$jsonHeaders["Content-Type"] = "application/json"

$promptBody = @{
  name = $sample.prompt.name
  template = $sample.prompt.template
} | ConvertTo-Json -Depth 20
Invoke-RestMethod -Method Post -Uri "$base/api/prompts" -Headers $jsonHeaders -Body $promptBody

$versionBody = @{ template = $sample.version.template } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/api/prompts/$($sample.prompt.name)/versions" -Headers $jsonHeaders -Body $versionBody

$datasetBody = $sample.dataset | ConvertTo-Json -Depth 20
$dataset = Invoke-RestMethod -Method Post -Uri "$base/api/eval/datasets" -Headers $jsonHeaders -Body $datasetBody
$models = (Invoke-RestMethod -Method Get -Uri "$base/api/eval/models" -Headers $headers).models
$jobBody = @{
  prompt_name = $sample.prompt.name
  prompt_versions = @(1, 2)
  dataset_id = $dataset.id
  models = @($models[0].id, $models[1].id)
} | ConvertTo-Json -Depth 10
$job = Invoke-RestMethod -Method Post -Uri "$base/api/eval/jobs" -Headers $jsonHeaders -Body $jobBody

do {
  Start-Sleep -Seconds 1
  $result = Invoke-RestMethod -Method Get -Uri "$base/api/eval/jobs/$($job.id)" -Headers $headers
} while ($result.status -in @("queued", "running"))
$result.metrics | Format-Table
$result.results | Format-Table prompt_version, model, expected_output, actual_output, correct, cost_inr

# Promotion is allowed only after the selected version has evaluation results.
Invoke-RestMethod -Method Post -Uri "$base/api/prompts/$($sample.prompt.name)/promote" -Headers $jsonHeaders -Body (@{ version = 2 } | ConvertTo-Json)
```

Revision `0006_prompt_registry_evaluations` creates prompt/version and
promotion history tables, datasets/examples, and persistent evaluation
jobs/results. Revision `0007_eval_rpm_retry` allows the
`partial` job state. PostgreSQL triggers protect prompt versions from direct
`UPDATE`/`DELETE`; SQLite migration triggers support local migration testing.
Use the existing model catalog override to register the models you want
compared; the evaluation rate-limit retry deadline is configurable separately.

The evaluation worker currently runs in-process as a single worker per gateway
instance. Jobs and results persist and queued/running jobs are recovered at
startup, but multiple gateway instances do not coordinate job claims; run one
instance when evaluation is enabled until a distributed queue/lease mechanism
is introduced. Evaluation cases are executed sequentially, consume an RPM slot
each, and cannot force the provider to return deterministic or correct outputs.

## Observability and trace worker (M7)

Authenticated completions emit metadata-only traces. The request path places
each trace into a bounded in-process buffer without waiting for Redis or
PostgreSQL. A background publisher batches trace records into the Upstash
Redis list named by `GATEWAY_TRACE_QUEUE_NAME`. The independently run
`app.trace_worker` claims messages into a processing list, persists batches in
PostgreSQL, then acknowledges them. If the worker stops before acknowledgement,
the next worker startup returns unacknowledged messages to the pending queue.
PostgreSQL `request_id` uniqueness and conflict-safe inserts make redelivery
idempotent.

Trace fields include request/team identifiers, timestamps, requested and
selected model/provider, routing attempts, retries and fallback details,
circuit states, provider-reported tokens, embedding tokens and INR cost,
latency, cache and guardrail outcomes, HTTP status, and a safe error code.
Raw prompts, completions, PII, and credentials are not included. Usage and
embedding ledgers are aggregated by request ID by the worker, so repair
completions and retries are represented without adding database work to the
inference response path. Missing provider token counts remain missing.

Observability failures are fail-open for inference. Publisher queue overflow
or exhausted Redis publish retries drop the affected in-memory trace and log
only request IDs/error types. Once published, traces remain in Redis until the
worker persists and acknowledges them. The worker retries database/ack failures
with bounded exponential delay; malformed messages go to the queue's dead
letter list.

Authenticated APIs:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/observability/traces` | Team-scoped trace listing with time, provider, outcome, model, cache, and pagination filters |
| `GET` | `/api/observability/metrics` | Request volume, p50/p95 latency, error/token/cost totals, cache-hit/fallback rates, and provider breakdown |
| `GET` | `/observability` | Lightweight browser dashboard |

The dashboard prompts for a team API key and uses it only for same-origin API
requests; it does not save the key in local storage. Migrations are applied
with the same command as the gateway:

```powershell
alembic upgrade head
```

Run the independent worker locally from the repository root with the same
`.env` containing `DATABASE_URL`, `UPSTASH_REDIS_REST_URL`, and
`UPSTASH_REDIS_REST_TOKEN`:

```powershell
python -m app.trace_worker
```

### Single free Render web service

The repository's [render.yaml](./render.yaml) defines a free web service. When
creating it from the Blueprint, provide the secret values for `DATABASE_URL`,
`GATEWAY_API_KEY`, `GATEWAY_CLIENT_API_KEY`, `GEMINI_API_KEY`, and the two
Upstash REST credentials. The gateway and worker inherit the same environment,
including `GATEWAY_TRACE_QUEUE_NAME`, so they use the same Redis database and
queue.

The configured Render start command is:

```text
python -m app.render_service
```

The supervisor runs Uvicorn and `app.trace_worker` as separate child processes
inside the web service. It reads Render's `PORT`, restarts an exited worker
using capped exponential backoff, and exits nonzero if the gateway exits so
Render can restart the service. On SIGTERM/SIGINT it signals both children,
waits up to 30 seconds for graceful shutdown, then terminates any child that
remains. Child output is inherited by Render's service logs.

Apply `alembic upgrade head` before deploying the service. The worker remains
independently executable with `python -m app.trace_worker` for a future
dedicated worker deployment.

This combined setup has important limitations:

- Run exactly one web-service instance. Every replica would start a worker,
  while processing-list recovery is designed for a single consumer and has no
  distributed lease coordination.
- On Render's free plan, service suspension pauses both processes. Redis keeps
  already-published traces pending until the service wakes; the gateway's
  in-memory publisher buffer is still volatile until its Redis publish
  succeeds.
- The processes share the service's CPU and memory. The supervisor restarts a
  worker that exits, but does not detect a worker that is alive and stuck.
- This is process supervision, not independent service health management. A
  gateway exit restarts both processes through Render; a worker exit alone
  restarts only that child.

## Refund agent reference application (M8)

`examples/refund_agent` is a separate FastAPI demo application. Its only model
endpoint is the Tomato AI OpenAI-compatible `POST /v1/chat/completions` API;
it sends the configured team key from the server, never from the browser. Set
`TOMATO_GATEWAY_URL`, `TOMATO_TEAM_API_KEY`, and `TOMATO_AGENT_MODEL`. The model
can be `auto` or any model ID registered in the gateway catalog, including
models routed to Groq or Gemini. Consequently normal gateway routing, budgets,
guardrails, and traces apply.
`TOMATO_GATEWAY_URL` may be the gateway origin or an API base ending in `/v1`;
the reference app normalizes both forms to `/v1/chat/completions`.

Run it locally after starting the gateway:

```powershell
$env:TOMATO_GATEWAY_URL = "http://127.0.0.1:8000/v1"
$env:TOMATO_TEAM_API_KEY = "<team API key>"
$env:TOMATO_REFUND_DEMO_TOKEN = "tomato-demo-2026"
$env:TOMATO_AGENT_MODEL = "auto"
python -m uvicorn examples.refund_agent.main:app --host 127.0.0.1 --port 8001 --reload
```

Open `http://127.0.0.1:8001`. The SQLite order database is created at
`examples/refund_agent/data/refund_orders.sqlite3` and is seeded idempotently;
override the location with `TOMATO_REFUND_DB_PATH`. The demo scenarios are:

- `ORD-1001`: damaged item delivered within 30 days; click the explicit refund
  confirmation button before the agent can initiate it.
- `ORD-1002`: defective item delivered more than 30 days ago; rejected by the
  deterministic application policy.
- `ORD-9999`: nonexistent order.
- After confirming `ORD-1001`, use **Duplicate refund attempt** to demonstrate
  that the existing refund ID is returned without creating a second refund.

Refund eligibility is determined in application code from the reason category
and delivery date. The browser's confirmation button posts an explicit,
order-bound confirmation; the agent's tool arguments alone cannot authorize a
refund. Refund initiation uses a SQLite write transaction and persists an
idempotent refund ID. The chat loop appends each complete assistant tool-call
message as returned by the gateway, including provider-specific fields such as
Gemini thought signatures, before appending tool results.
All sample orders, eligibility decisions, refund IDs, and refund status changes
are simulated in the demo database; no real customer, order, or payment system
is contacted.

For a $0 hosted demo, create a separate Render **Free** web service from the
same repository, if the account has free-service capacity:

```text
Build command: pip install .
Start command: python -m uvicorn examples.refund_agent.main:app --host 0.0.0.0 --port $PORT
Health check: /health
```

Set `TOMATO_GATEWAY_URL` to the existing gateway's public `/v1` URL, set
`TOMATO_TEAM_API_KEY` to the dedicated refund-team key created above, set
`TOMATO_REFUND_DEMO_TOKEN` to the public value `tomato-demo-2026`, and set
`TOMATO_AGENT_MODEL` to `auto` or a registered model. The demo token is public
and distinct from both the private provider credentials and the gateway team
key. Configure `TOMATO_GATEWAY_URL=https://tomato-ai-hvkt.onrender.com/v1`.
On the gateway service, set `REFUND_AGENT_URL` to
`https://tomato-refund-agent-ln4u.onrender.com` so the landing page links to
the app. These settings reuse the existing gateway, Neon, and Upstash services
and require no paid hosting plan. Render's free filesystem is ephemeral,
however: the SQLite demo database can reset on redeploy or instance
replacement. Use the local SQLite setup when persistent demo state across
deployments is required. The hosted demo sleeps with the free service and
shares that service's free-tier quota.

Render environment settings to verify/update:

- **Gateway service:** `REFUND_AGENT_URL=https://tomato-refund-agent-ln4u.onrender.com`.
  Keep `GATEWAY_EVAL_ENABLED=true` while creating the dedicated team and while
  evaluator chaos hooks are needed.
- **Refund-agent service:** `TOMATO_GATEWAY_URL=https://tomato-ai-hvkt.onrender.com/v1`,
  `TOMATO_TEAM_API_KEY=<dedicated team key>`,
  `TOMATO_REFUND_DEMO_TOKEN=tomato-demo-2026`, and
  `TOMATO_AGENT_MODEL=auto`.

## Tests

Install test dependencies and run the offline suite (no provider credentials or
external API calls needed):

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
```

The checked-in automated suite uses mocked provider and Redis HTTP calls and
SQLite test databases. On 2026-12-27, the full suite passed with 145 tests
after the evaluator-access regression tests were added. It does not claim successful live
provider inference. Manually performed configuration, deployment, provider
tests, or other operator checks should be recorded separately and only when
actually completed.

## Render deployment

- **Build command:** `pip install .`
- **Database migration:** run `alembic upgrade head` as a one-off migration
  before the first start and whenever a migration is introduced. The checked-in
  `render.yaml` does not automatically run this command.
- **Start command:** `python -m app.render_service`
- **Health check:** `/health`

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
| `GATEWAY_EVAL_RATE_LIMIT_DEADLINE_SECONDS` | No | Per-example bounded async wait for an RPM window; defaults to `300`, maximum `3600`. |
| `GATEWAY_TRACE_QUEUE_NAME` | No | Upstash Redis list prefix for pending, processing, and dead-letter trace queues. |
| `GATEWAY_TRACE_BUFFER_SIZE` | No | Maximum in-process trace records waiting for Redis; default `1000`. |
| `GATEWAY_TRACE_BATCH_SIZE` | No | Publisher/worker batch size; default `100`. |
| `GATEWAY_TRACE_PUBLISH_RETRIES` | No | Bounded attempts to publish an in-memory batch to Redis; default `3`. |
| `GATEWAY_TRACE_RETRY_BASE_SECONDS` | No | Initial publisher/worker exponential retry delay; default `0.25`. |
| `GATEWAY_TRACE_WORKER_POLL_SECONDS` | No | Idle trace worker polling interval; default `1`. |
| `GATEWAY_TRACE_WORKER_RETRY_MAX_SECONDS` | No | Maximum delay for worker persistence/ack retries; default `30`. |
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
| `TOMATO_GATEWAY_URL` | Refund demo | Public gateway origin or `/v1` API base, set on the separate refund-demo service. |
| `TOMATO_TEAM_API_KEY` | Refund demo | Team credential used server-side to call Tomato AI; never put it in browser code. |
| `TOMATO_REFUND_DEMO_TOKEN` | Refund demo | Public evaluator token; set to `tomato-demo-2026`. This is not a private credential. |
| `TOMATO_AGENT_MODEL` | Refund demo | `auto` or a registered public model ID; defaults to `auto`. |
| `TOMATO_REFUND_DB_PATH` | Refund demo | SQLite database file path; defaults inside `examples/refund_agent/data`. |
| `REFUND_AGENT_URL` | Gateway landing page | Public refund-agent URL: `https://tomato-refund-agent-ln4u.onrender.com`. |

Do not commit `.env` or put provider credentials in source control. Rotate any
credential that has been exposed.

## AI usage log

- ChatGPT assisted with architecture planning, implementation guidance,
  debugging, and verification strategy.
- Codex assisted with implementation, regression tests, debugging, and code
  audits.
- I performed configuration, deployment, live testing, and iterative
  validation.

This log records the stated division of work. It does not imply that every
deployed endpoint was live-verified during the final documentation changes.
