# Tomato AI architecture

This document describes the checked-in implementation. It distinguishes
single-instance behavior from capabilities that would need distributed
coordination before horizontal scaling.

## System architecture

```mermaid
flowchart LR
    Client[Product teams / OpenAI SDK] -->|Bearer team API key| Gateway[FastAPI gateway<br/>/v1/chat/completions]
    Gateway -->|async SQLAlchemy| Postgres[(Neon PostgreSQL<br/>teams, keys, usage, prompts, evals, traces)]
    Gateway -->|REST Lua RPM + trace list| Redis[(Upstash Redis)]
    Gateway -->|OpenAI-compatible APIs| Groq[Groq]
    Gateway -->|OpenAI-compatible APIs| Gemini[Gemini]
    Gateway -->|embedContent| Gemini
    Redis --> TraceWorker[Independent trace worker]
    TraceWorker -->|batch insert / idempotent request_id| Postgres
    Gateway -. in-process queue .-> EvalWorker[Evaluation worker]
    EvalWorker -->|same routing, quota, budget and usage services| Groq
    EvalWorker --> Gemini
    RefundUI[Browser] --> RefundApp[Separate refund-agent FastAPI app]
    RefundApp -->|OpenAI-compatible API + team key| Gateway
    RefundApp --> Orders[(SQLite mock orders)]
    Browser[Team operator] -->|team-authenticated requests| ControlPlane[Prompt, dataset, eval, observability APIs]
    ControlPlane --- Gateway
    Browser --> Dashboard[Observability dashboard]
    Dashboard -->|same-origin authenticated APIs| Gateway
```

### Service boundaries

| Boundary | Responsibilities | Persistence / dependencies |
| --- | --- | --- |
| **Gateway data plane** (`app.main`) | OpenAI-compatible chat completions, auth, guardrails, quotas, cache path, provider routing, response handling, trace capture. | Neon/PostgreSQL through async SQLAlchemy; Upstash REST; Groq and Gemini. |
| **Control plane** (`app.control_plane`) | Team-scoped prompt versions, evaluation datasets/jobs/results, prompt promotion. | PostgreSQL. APIs are part of the gateway process, not a separately deployed admin service. |
| **Evaluation worker** (`app.evaluation`) | Sequentially executes persisted evaluation jobs through the gateway routing, quota and accounting components. | In-process `asyncio` queue plus PostgreSQL job state. |
| **Trace publisher and worker** (`app.tracing`, `app.trace_worker`) | Bounded asynchronous publish buffer, Redis queue, batched and idempotent trace persistence. | In-process buffer → Upstash Redis → PostgreSQL. Worker may run independently. |
| **Refund reference app** (`examples/refund_agent`) | Chat UI, tool loop, explicit refund confirmation, deterministic policy and idempotent mock refund writes. | Separate FastAPI process; SQLite mock orders; calls the gateway for all model inference. |
| **Providers** (`app.providers`) | Provider-specific HTTP and SSE compatibility behind the adapter interface. | Groq and Gemini endpoints; credentials are runtime configuration only. |

`render.yaml` starts the gateway and trace worker as separate child processes
under one supervisor. Evaluation currently remains inside each gateway process.
The refund app is a separate service that must be deployed and configured
separately.

## Data model

```mermaid
erDiagram
    TEAMS ||--o{ API_KEYS : owns
    TEAMS ||--|| TEAM_USAGE : budgets
    TEAMS ||--o{ USAGE_RESERVATIONS : reserves
    TEAMS ||--o{ USAGE_RECORDS : incurs
    API_KEYS ||--o{ USAGE_RECORDS : attributed_to
    TEAMS ||--o{ EMBEDDING_USAGE_RECORDS : incurs
    TEAMS ||--o{ SEMANTIC_CACHE_ENTRIES : isolates
    TEAMS ||--o{ REGISTERED_PROMPTS : owns
    REGISTERED_PROMPTS ||--o{ PROMPT_VERSIONS : versions
    REGISTERED_PROMPTS ||--o{ PROMPT_PROMOTIONS : promotes
    TEAMS ||--o{ EVALUATION_DATASETS : owns
    EVALUATION_DATASETS ||--o{ EVALUATION_EXAMPLES : contains
    TEAMS ||--o{ EVALUATION_JOBS : submits
    EVALUATION_JOBS ||--o{ EVALUATION_RESULTS : records
    PROMPT_VERSIONS ||--o{ EVALUATION_RESULTS : evaluated_as
    EVALUATION_EXAMPLES ||--o{ EVALUATION_RESULTS : evaluated_on
    TEAMS ||--o{ REQUEST_TRACES : observes
```

- **Tenancy and limits:** `teams` carries routing policy, INR/token ceilings,
  and blocked topics. `api_keys` stores a hash, active state, and RPM limit.
- **Atomic usage:** `team_usage` stores consumed and reserved counters;
  `usage_reservations` represents in-flight ceilings; `usage_records` stores
  every dispatched completion provider attempt, including actual and
  estimated token/cost fields plus a usage basis. `embedding_usage_records`
  separately records Gemini embedding usage and estimate basis.
- **Cache:** `semantic_cache_entries` stores team, vector, embedding model and
  dimensions, compatibility fields, response, verification-feature hashes,
  and expiry. It does not store raw prompt text.
- **Prompts and evals:** `registered_prompts` points at an active version;
  immutable `prompt_versions` store templates. Datasets/examples, persistent
  jobs/results, and promotion history are team scoped.
- **Tracing:** `request_traces` is keyed by request ID for duplicate-safe
  persistence and indexed for team/time/provider/outcome queries.
- **Refund demo:** the example's separate SQLite schema stores sample orders
  and idempotent mock refund status; it is not gateway production state.

Schema evolution is managed by Alembic revisions `0001` through `0009`.
Neon must have the pgvector extension enabled before the semantic-cache
migrations are applied.

## Completion request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant R as Upstash
    participant DB as PostgreSQL
    participant E as Gemini embeddings
    participant P as Provider router
    participant L as Groq / Gemini
    participant Q as Trace queue
    participant W as Trace worker

    C->>G: POST /v1/chat/completions + Bearer key
    G->>G: Create request trace context
    G->>DB: Resolve active key and team configuration
    G->>R: Atomic per-key RPM increment (once)
    G->>G: Resolve registered prompt; apply blocked-topic and PII guardrails
    opt Eligible semantic-cache request
        G->>DB: Reserve embedding budget
        G->>E: Embed redacted single-turn text
        E-->>G: Vector and optional reported token count
        G->>DB: Reconcile embedding attempt
        G->>DB: Team- and compatibility-scoped cosine search
        G->>G: Verify entities, numbers, dates, units, negation, anchors
    end
    alt Accepted cache hit
        G-->>C: OpenAI-compatible JSON or SSE + X-Tomato-Cache: HIT
    else Miss or cache bypass
        G->>DB: Atomically reserve bounded generation budget
        G->>P: Rank eligible models by team policy
        loop Retry within deadline, then next candidate
            P->>P: Acquire provider circuit permit
            P->>L: Rewrite public model ID and call provider
            L-->>P: Completion, stream, or retryable failure
        end
        opt JSON-schema validation failed once
            G->>P: One repair completion; reconcile its usage
        end
        G->>DB: Reconcile reservation and persist usage rows
        G-->>C: OpenAI-compatible response / SSE + actual provider header
    end
    G->>Q: Enqueue metadata-only trace asynchronously
    Q-->>W: Worker claims pending trace
    W->>DB: Idempotent batch persistence by request_id
    W->>Q: Acknowledge only after successful persistence
```

The diagram omits error branches for clarity. Authenticated completion RPM is
consumed once before prompt rendering, cache lookup, and provider attempts.
Embedding and generation budget reservations are separate. Cache and embedding
failures fall back to normal inference, while quota/accounting failures fail
closed.

## Routing, retry, and circuit behavior

`ModelCatalog` filters unsupported request capabilities before ranking. A
registered model prefers its registered provider; unknown IDs, including
`auto`, are resolved using the authenticated team's configured policy.
`cheapest` estimates cost from serialized message size and the output limit;
`fastest` ranks configured cold-start latency and in-process EWMA observations;
`best_quality` ranks configured quality scores. Those metadata are operator
inputs, not live model benchmarks or live price feeds.

For each provider candidate, the router obtains a permit from that provider's
breaker, sends the provider-specific model ID, and applies bounded retry with
exponential backoff/jitter. HTTP 429, 5xx, connection errors and timeouts are
retryable; `Retry-After` is used when it fits the overall deadline. Exhausted
attempts move to the next eligible candidate. Ordinary non-retryable upstream
client errors are returned rather than retried.

The breaker is guarded by an async lock and is independent per provider:

1. **CLOSED:** requests are admitted; retryable failures increment the failure
   count; success clears it. Threshold crossing opens the circuit.
2. **OPEN:** requests are skipped until cooldown expires.
3. **HALF_OPEN:** at most the configured number of recovery probes are admitted.
   Success closes and resets the breaker; probe failure reopens it.

Chaos injection is accepted only with evaluation mode enabled. The named
provider is simulated as failed for that request's retries; those simulated
failures do not update global breaker state.

State is deliberately in memory for the documented single-instance deployment.
It is not shared across worker processes/instances and is lost on restart.

## Semantic-cache correctness

Eligibility is deliberately narrow: one user text turn, optionally preceded by
one system instruction, with supported fields only. Tool and multi-turn
requests bypass the cache. A cache entry is scoped by team, public model,
routing policy, system instruction, generation parameters, embedding model,
dimensions, and TTL. Redacted input bypasses caching to avoid collisions
between distinct PII values replaced with the same placeholder.

The pgvector query uses cosine distance and the configured threshold (default
`0.95`). A candidate also needs compatible stored verification metadata.
Normalized exact matches are accepted; non-exact matches compare hashed
features for detected entities, numbers, dates, units, and negation and require
strong lexical anchor overlap. Any feature conflict or uncertain match is
rejected and proceeds to generation. No LLM is called to verify a cache hit.
Old cache rows without verification metadata are misses.

This is a heuristic guard against false reuse, not semantic proof. Ambiguous
language, unrecognized entity/date formats, or paraphrases with little shared
vocabulary can cause false misses or residual false-hit risk. Threshold tuning
cannot replace domain-specific correctness tests.

## Quotas and usage accounting

Upstash runs one atomic fixed-window Lua increment keyed by API-key ID for each
authenticated completion. PostgreSQL conditional updates reserve team token
and INR budget before inference so simultaneous requests cannot use the same
remaining allowance. Usage costs use decimal arithmetic with configured
USD-per-million model prices and a configured USD-to-INR factor.

Each provider dispatch gets one `usage_records` row. Successful responses,
stream usage chunks, and standard usage fields in provider error bodies retain
provider-reported token counts. For missing components, reconciliation stores
separate estimated fields and marks the row `mixed` or `estimated`. A dispatched
attempt with no usage counts uses UTF-8 serialized request bytes as the input
estimate and the configured output limit as the output estimate. A reported
component is never estimated or charged again. Retry, fallback, failed, and
cancelled attempts all settle independently; simulated chaos and attempts
rejected before dispatch are marked `not_attempted` and are not charged.

Reconciliation atomically persists the attempt rows, adds the sum of actual
and estimated tokens/cost to `team_usage`, and releases unused reservation.
Trace aggregates include both actual and estimated charges; the detailed
`usage_records` ledger preserves the basis per attempt.

**Accounting limitations:** estimates use byte counts, output caps, and
operator-configured prices rather than provider invoice data. They are
conservative safeguards and may differ from actual billable usage. Historical
generation rows are not retrospectively estimated by migration `0009`; a
reconciliation outage can leave a reservation for operational cleanup.

## Prompt evaluation and promotion

Prompt CRUD, immutable versions, datasets, and jobs are PostgreSQL-backed and
team scoped. Templates substitute JSON scalar values only; no template code is
evaluated. The worker evaluates the two requested prompt versions across the
two requested registered models using the same dataset, bypasses semantic
cache, pins each case to its selected model, and uses the existing quota,
guardrail, budget, retry, and usage pipeline. Results include normalized exact
match, latency, usage, cost, and errors. Promotion updates the active version
in a transaction without a gateway restart.

The worker is an in-process sequential queue. Startup recovers queued/running
job state, but multiple gateway instances do not coordinate claims. A crash
between provider inference/accounting and result persistence can repeat an
external inference on restart; unique result rows alone do not provide
exactly-once provider execution.

## Asynchronous tracing

Gateway middleware finalizes metadata-only traces for completed, failed,
streamed, cached, and cancelled requests. A bounded in-process queue and
publisher batch to Upstash outside response inference work. The trace worker
claims messages into a processing list, validates them, persists batches with
`request_id` conflict protection, and acknowledges after persistence. On
startup it recovers unacknowledged processing messages; malformed messages go
to a dead-letter list.

Trace publishing is best-effort until a record is in Redis. If the in-memory
buffer fills or bounded publication retries are exhausted, telemetry is
dropped and inference continues. Traces exclude prompts, completions, PII, and
credentials. The worker and gateway currently share one Render free web service
under process supervision; this is not independent health management.

## Engineering trade-offs and 10x bottlenecks

- **Small deployable footprint:** FastAPI, managed PostgreSQL, Redis REST, and
  two provider adapters keep the demo operable without Kafka or a separate
  database server. The trade-off is reliance on external managed-service
  availability and free-tier limits.
- **Single-instance state:** circuit breakers, latency EWMA, guardrail/cache
  counters, evaluation queueing, and trace buffering are local. At multiple
  replicas, routing decisions and local metrics diverge, and evaluation jobs
  need a distributed claim/lease system.
- **Likely first pressure points at 10x:** synchronous per-request Redis quota
  calls; PostgreSQL reservation/reconciliation transactions and connection
  pool limits; exact pgvector scans as cache entries accumulate; trace-worker
  throughput and shared CPU; and provider rate limits/latency. These are
  expected bottlenecks from the design, **not measured load-test results**.
- **Backpressure and durability:** bounded trace buffering prevents unbounded
  memory use but permits drops before Redis publication. A durable outbox or
  direct durable queue with carefully bounded request impact would improve
  delivery guarantees.
- **Free hosting trade-offs:** Render Free may sleep and shares CPU between
  gateway and trace worker. Refund-demo SQLite is ephemeral on that platform.
  Keep the evaluation worker to one gateway instance until distributed job
  leasing is implemented.
- **No performance claims:** no 50-concurrent-stream test or provider-excluded
  gateway p95 overhead benchmark is included. Do not infer one from unit tests.
