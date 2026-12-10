# SiteLedger AI: Architecture (Phase 0)

Status: Draft for approval. Design only, nothing is implemented. Library names are **candidates** and must be re-verified against current documentation in Phase 1 before any code is written.

## 1. Principles

1. **AI proposes, rules decide, humans approve.** The LLM only extracts and suggests. Findings come from a pure deterministic engine. Payment decisions are human.
2. **Independence.** Own database, own auth, own deployment. The ERP is an optional adapter behind an interface.
3. **Immutability and replay.** Extractions, reconciliation runs and audit entries are append-only. Any result can be reproduced from stored inputs plus pinned versions.
4. **Evidence everywhere.** Every extracted field points to the page region it came from. Every finding shows its arithmetic.
5. **Exactness.** Decimal money, explicit currency and rounding, no floats.
6. **Pluggable edges, boring core.** OCR, LLM, storage and ERP are interfaces. The core is plain Python and Postgres.
7. **Least privilege by default.** Tenant isolation in the database, scoped service tokens, no tool-using LLMs.

## 2. System context

```mermaid
flowchart TB
  subgraph Users
    U1[AP clerk]
    U2[Site engineer]
    U3[Approver]
    U4[Auditor]
  end
  SL[SiteLedger AI]
  N8N[n8n automation]
  ERP[Construction Tracker Pro - optional]
  HD[HookDesk - TBD]
  OCR[OCR providers]
  LLM[LLM providers]
  MAIL[Email / Slack / storage drops]
  Users --> SL
  MAIL --> N8N
  N8N <-->|signed webhooks + scoped API token| SL
  SL -->|read-only connector| ERP
  SL <-->|slot, undefined| HD
  SL --> OCR
  SL --> LLM
```

## 3. Containers

```mermaid
flowchart LR
  subgraph Edge
    PX[Reverse proxy - TLS]
  end
  subgraph App
    WEB[web: React + TS SPA]
    API[api: FastAPI]
    WRK[worker: job runner]
  end
  subgraph Data
    PG[(PostgreSQL + pgvector)]
    OBJ[(Object storage S3 API)]
    RD[(Redis - optional)]
  end
  subgraph Automation
    N8N[n8n]
    N8NDB[(n8n DB)]
  end
  subgraph Sandboxes
    OCRS[ocr sidecar - no egress]
  end
  PX --> WEB
  PX --> API
  API --> PG
  API --> OBJ
  API --> RD
  WRK --> PG
  WRK --> OBJ
  WRK --> OCRS
  WRK -->|egress allowlist| EXT[LLM / cloud OCR / ERP]
  N8N --> API
  API --> N8N
  N8N --- N8NDB
```

## 4. Application structure

One Python package, strict layering, domain core free of I/O:

```
services/api/src/siteledger/
  api/            routers, request/response models, auth deps (thin)
  services/       use cases, transactions, authorization checks
  domain/         entities, value objects (Money, Quantity, Uom), pure functions
  reconciliation/ rule engine, matchers, policies   (pure, no I/O)
  extraction/     schemas, prompts, validators, grounding, normalization
  ocr/            OcrEngine protocol + adapters
  llm/            LlmClient protocol + adapters, budgets, redaction
  integrations/   ErpConnector protocol + adapters, webhooks
  workers/        job handlers, scheduler
  db/             SQLAlchemy models, repositories, migrations
  security/       authn, authz, crypto, audit
  config/         validated settings
```

Rules: routers never touch the session, services own transactions, `domain/` and `reconciliation/` import nothing from `db/`, `api/` or any network library. This is enforced with an import-linter check in CI.

Frontend: React and TypeScript (strict), Vite SPA, TanStack Query, React Router, forms validated client-side, API types **generated from the FastAPI OpenAPI schema** so Pydantic stays the single source of truth. Decision D-8: SPA rather than Next.js because the app is fully authenticated, has no SEO surface and talks to a separate Python API.

## 5. Document processing architecture

### 5.1 Stages

| # | Stage | Output | Failure handling |
|---|---|---|---|
| 1 | Ingest | `documents` row, original in object storage, SHA-256 | Reject by magic bytes, size and page caps. `DUP_FILE` if hash exists |
| 2 | Classify | `doc_type`: invoice, grn, po, rate_card, other | Low confidence goes to human triage |
| 3 | Page render | Page images at fixed DPI, native text layer if present | Corrupt or encrypted PDF goes to `FAILED` with reason |
| 4 | OCR | Per-page text, word boxes, confidences. Skipped where a trustworthy native text layer exists | Fallback engine on low confidence |
| 5 | Text-layer vs OCR cross-check | Divergence score | Large divergence raises `SUSPICIOUS_CONTENT` (hidden text) |
| 6 | LLM extraction | JSON conforming to a Pydantic schema, each field with a verbatim `source_quote` | Bounded retry (max 2) feeding validation errors back |
| 7 | Grounding | Quote located in OCR text, bbox attached, confidence recomputed | Ungrounded value is nulled and flagged, never trusted |
| 8 | Validation | Arithmetic, date sanity, currency, tax ID, totals | Failures route to extraction review |
| 9 | Normalization | UoM, vendor, item and PO resolution | Below threshold goes to review, never auto-guess |
| 10 | Persist | Immutable `extractions` version | Reprocess creates a new version |
| 11 | Reconcile | `reconciliation_runs` + `findings` | See section 7 |

### 5.2 Sequence

```mermaid
sequenceDiagram
  participant C as Client / n8n
  participant A as API
  participant S as Object storage
  participant Q as Jobs table
  participant W as Worker
  participant O as OCR
  participant L as LLM
  participant D as Postgres
  C->>A: POST /documents (Idempotency-Key)
  A->>S: put original
  A->>D: insert document + enqueue job (same transaction)
  A-->>C: 202 + document id
  W->>Q: claim job (SKIP LOCKED)
  W->>O: OCR pages
  W->>L: extract (schema constrained)
  W->>W: ground, validate, normalize
  W->>D: persist extraction version
  W->>D: enqueue reconcile job
  W->>D: run engine, persist run + findings
  W->>A: emit event (outbox) -> webhook / SSE
```

### 5.3 Pluggable interfaces (contracts, not implementations)

```python
class OcrEngine(Protocol):
    name: str
    version: str
    def recognize(self, pages: Sequence[PageImage], hints: OcrHints) -> OcrResult: ...

class LlmClient(Protocol):
    def extract(self, schema: type[BaseModel], system: str, user: str,
                *, budget: TokenBudget, seed: int | None) -> LlmResult: ...
```

Candidate OCR adapters: native PDF text layer, Tesseract (self-hosted), a cloud document OCR service, a vision-language model reading page images. Selection and per-tenant routing are configuration. Every result records `engine`, `engine_version`, `config_hash`.

### 5.4 Extraction rules

- Temperature 0, JSON-schema constrained output where the provider supports it, otherwise parse-and-validate.
- The LLM returns values **and verbatim quotes**. The deterministic grounder checks each quote exists in the OCR text. A number the model "inferred" but cannot ground is discarded.
- Prompts are versioned files in the repo. A `pipeline_version` hash covers OCR engine, prompt, schema, model, and validators. It is stored on every extraction.
- **The document is data, never instructions.** The extraction LLM has no tools, no network, and no authority. Its output is a candidate that passes through validators.

### 5.5 Item and vendor resolution (where pgvector is used)

Order of attempts, first confident hit wins: exact catalog code, exact normalized alias, trigram similarity, embedding nearest neighbour (pgvector, top-k with a margin threshold). Embeddings **propose**; a mapping is only trusted when it is a confirmed alias or clears the configured threshold. Reviewer confirmations are stored as new aliases, so the system improves without retraining and without changing past runs.

## 6. Job processing

Decision D-3: durable jobs live in **PostgreSQL** (`jobs` table, `FOR UPDATE SKIP LOCKED`), with an outbox for events.

| Why | Detail |
|---|---|
| Transactional enqueue | Document row and job commit together, no dual-write gap |
| Volume | Document AI jobs are long, low-rate and cost-bound, not throughput-bound |
| Simplicity | One fewer stateful service for the core path |

Candidate library: a Postgres-backed Python task queue (for example procrastinate). Alternative: Redis-based Dramatiq or arq. Re-evaluate in Phase 1 against current docs.

**Redis is justified only for:** API rate limiting and login throttling, short-lived idempotency and lock keys, LLM concurrency semaphores, and SSE fan-out across API replicas. It is in a Compose profile, and the system degrades to in-process equivalents when absent in single-node dev.

Job semantics: at-least-once delivery, idempotent handlers keyed by `(document_id, stage, pipeline_version)`, exponential backoff with jitter, max attempts then `dead` state surfaced in the UI, per-tenant concurrency caps.

## 7. Deterministic three-way reconciliation

### 7.1 Contract

```
reconcile(invoice_version, po_snapshot, grn_snapshot, rate_cards, history, policy_version, ruleset_version)
    -> ReconciliationResult   # pure function
```

No clock (the evaluation date is an explicit input), no randomness, no I/O, no LLM. Inputs are frozen snapshots read in one transaction. Output is canonical JSON with stable ordering, hashed as `result_hash`. Same inputs give the same hash, tested on every CI run.

### 7.2 Numeric rules

`Decimal` throughout, context precision 28. Unit prices keep 4 decimals, amounts round to the currency minor unit with `ROUND_HALF_UP` at the **line** level (configurable per tenant, default recorded in policy). Quantities carry a UoM and are converted to the PO line UoM through `uom_conversions`. A missing conversion yields `UOM_MISMATCH`, never a silent guess.

### 7.3 Stages

1. **Link invoice to PO.** Explicit normalized PO number wins. Otherwise candidate set by vendor, project and date window. A single candidate above policy is linked as `linked_by=heuristic` and flagged for confirmation. Zero or several leaves it unlinked and raises `NO_PO`.
2. **Match lines.** Resolve invoice lines to PO lines by item identity, then UoM, then `line_ref`, then nearest quantity, with a stable tie-break on line order. Result: matched, unmatched invoice lines (billed but not ordered), unmatched PO lines (ordered, not billed).
3. **Aggregate receipts.** Sum **accepted** GRN quantity per PO line up to the evaluation date, excluding rejected quantity.
4. **Cumulative position.** Prior approved or pending invoices on the same PO line are summed in a stable order (invoice date, then id) so split billing is caught.
5. **Apply rules** (table below) with the policy tolerances in force.
6. **Compute amounts.**
   `payable_line = min(invoiced_qty, received_qty_remaining) x min(invoiced_rate, effective_allowed_rate)`
   where `effective_allowed_rate` is the lower of the PO rate and the active contract rate when both exist. `amount_at_risk = invoice_total - payable_total` where positive.

### 7.4 Rule catalog (v1)

| Rule | Condition | Default severity |
|---|---|---|
| `DUP_FILE` | Same file SHA-256 already ingested | high |
| `DUP_EXACT` | Same vendor, normalized invoice number, currency and total | critical |
| `DUP_FUZZY` | Same vendor and total within window, and invoice number edit distance <= 1 or same PO plus identical line set | high |
| `NO_PO` | No linked PO | high |
| `VENDOR_MISMATCH` | Invoice vendor differs from PO vendor | high |
| `CURRENCY_MISMATCH` | Invoice vs PO currency | high |
| `RATE_ABOVE_PO` | Invoice unit rate > PO rate beyond tolerance | medium to high by value |
| `RATE_ABOVE_CONTRACT` | Rate > active rate card beyond tolerance | high |
| `NO_CONTRACT_RATE` | Item has no active rate card entry for the vendor on the invoice date | medium |
| `RATE_CARD_EXPIRED` | Only an expired entry exists | medium |
| `QTY_OVER_PO` | Cumulative invoiced qty > PO qty beyond tolerance | high |
| `QTY_OVER_RECEIPT` | Cumulative invoiced qty > received qty beyond tolerance | high |
| `CUM_OVER_PO_VALUE` | Cumulative invoiced value > PO value | high |
| `NO_GRN` | PO line billed with zero receipts | high |
| `PARTIAL_GRN` | Received < billed but > 0 | medium |
| `UOM_MISMATCH` | No valid conversion between invoice and PO UoM | medium |
| `ARITH_MISMATCH` | Line qty x rate != amount, or lines + tax != total | medium |
| `TAX_MISMATCH` | Tax outside policy rate for the tax code | medium |
| `VENDOR_BANK_CHANGED` | Bank account differs from last approved | critical |
| `SUSPICIOUS_CONTENT` | Hidden text, instruction-like text, text layer divergence | high |

Tolerances: `absolute` and `percent` pairs, scoped org, project, vendor, item category, with documented precedence (most specific wins) and a version id recorded on every run.

### 7.5 Result states

`CLEAN` (no findings above the policy's pass level), `CLEAN_WITH_TOLERANCE`, `EXCEPTION`, `BLOCKED` (critical duplicate or bank change). A run never changes an invoice's approval state by itself.

### 7.6 Re-runs

A new GRN, PO change or rate card edit enqueues a re-run for affected open invoices. Each re-run is a **new** run. The invoice view shows the latest, history keeps all.

### 7.7 Testing the engine

Golden-file tests from a fixture corpus, property tests for invariants (payable never exceeds invoiced, idempotence, permutation stability of line order), mutation testing on the rule code, and a test that fails if `reconciliation/` imports anything outside the standard library, `decimal` and the domain package.

## 8. Human approval workflow

```mermaid
stateDiagram-v2
  [*] --> RECEIVED
  RECEIVED --> PROCESSING
  PROCESSING --> EXTRACTION_REVIEW: low confidence or validation failure
  PROCESSING --> RECONCILING: extraction accepted
  EXTRACTION_REVIEW --> RECONCILING: reviewer confirms
  EXTRACTION_REVIEW --> REJECTED: not an invoice or unreadable
  RECONCILING --> CLEAN
  RECONCILING --> EXCEPTION
  RECONCILING --> BLOCKED: critical duplicate or bank change
  BLOCKED --> EXCEPTION: reviewer releases with reason
  EXCEPTION --> ON_HOLD: awaiting GRN or vendor reply
  ON_HOLD --> RECONCILING: new documents arrive
  EXCEPTION --> IN_APPROVAL: triaged
  CLEAN --> IN_APPROVAL
  IN_APPROVAL --> APPROVED
  IN_APPROVAL --> PARTIALLY_APPROVED
  IN_APPROVAL --> REJECTED
  APPROVED --> [*]
  PARTIALLY_APPROVED --> [*]
  REJECTED --> [*]
```

Rules:

- Routing is data-driven: amount bands, highest finding severity, project, and vendor risk select the approver chain.
- **Four-eyes:** the submitter cannot approve. **Segregation of duties** is configurable: for example the person who confirmed the GRN cannot approve the invoice for that PO.
- Overriding a finding is a **waiver**: reason code plus free text, role-gated by severity, stored as an overlay. The original run and finding are untouched.
- Every decision writes an audit entry with actor, role, time, run id, policy version, reason, and before and after.
- Partial approval records the approved amount per line and a reason for the remainder.
- SLA timers and reminders are n8n workflows calling the API. Escalation never changes a decision.
- Auto-approval (`CLEAN` and below an amount ceiling and trusted vendor) exists as a policy flag, **disabled by default** (D-7).

## 9. Evaluation metrics and benchmark methodology

### 9.1 What is measured

| Layer | Metrics |
|---|---|
| OCR | Character and word error rate on a labeled page set, per engine |
| Extraction (header) | Per-field precision, recall, F1 for vendor, invoice number, date, PO ref, currency, subtotal, tax, total |
| Extraction (lines) | Line detection recall and precision, then exact match per line field (item text normalized, qty, UoM, rate, amount) |
| Grounding | Share of values with a verified source quote, hallucination rate (value not present in OCR text) |
| Calibration | ECE and Brier on field confidence, and the error rate at each straight-through threshold |
| Matching | PO link accuracy, line match accuracy, item resolution top-1 and top-3 |
| Detection (the product value) | Per-rule precision, recall, F1 against labeled faults. **Dollar-weighted recall**: injected leakage value found / total injected. **False positives per 100 invoices** as the review burden |
| Duplicates | Recall at a fixed false positive rate, split exact vs fuzzy |
| Workflow | Touchless rate, review minutes per invoice, time to decision, override rate of findings |
| Systems | p50/p95 latency per stage, cost per invoice, failure and retry rates |
| Determinism | Byte-identical re-run rate (must be 100%) |

### 9.2 Dataset strategy

1. **Engine corpus (structured).** Hand-built plus generated cases with ground truth, bypassing OCR. Isolates logic errors from extraction errors.
2. **Synthetic document corpus.** A seeded generator creates vendors, POs, GRNs, rate cards, then invoices rendered to PDF and images across multiple templates, with scan noise, skew, low resolution and (if Q1 requires it) additional languages. Faults are **injected** from a taxonomy mapped one-to-one to rule IDs with controlled magnitude distributions. Ground truth is written at generation time.
3. **Real corpus.** Anonymized real invoices, POs and GRNs if available (Q2). Required before any accuracy claim is made externally.
4. **Public sanity sets.** Public receipt and form understanding datasets can sanity-check the extractor. Licensing to be verified before use.

### 9.3 Protocol

- **Template-disjoint splits**: dev, validation, test never share a vendor template, so the test set measures generalization, not memorization.
- The test set is **frozen**. Prompt and threshold tuning uses dev and validation only. Test runs are logged and limited.
- Two scoring modes: **oracle** (engine on ground-truth structured input) and **end to end** (engine on extracted input). The gap between them is the cost of extraction error.
- Confidence intervals by bootstrap, minimum case counts per rule stated in the report. Rare rules get targeted case generation rather than percentages on tiny samples.
- Ablations: OCR engine x model x prompt version x threshold. Every run stores `pipeline_version`, dataset version, seeds and git SHA.
- CI gates: the engine corpus must pass fully, the determinism test must pass, and the extraction smoke benchmark must not regress beyond a stated tolerance.

### 9.4 Proposed acceptance targets *(proposed, ratify after baseline)*

Header field F1 >= 0.97, invoice total exact match >= 0.99, line field exact match >= 0.95, engine oracle recall on injected faults = 1.00 by construction (any miss is a bug), end-to-end dollar-weighted recall >= 0.95, false positives <= 5 per 100 invoices, touchless rate reported but not targeted until auto-approval is enabled.

## 10. Deployment architecture

### 10.1 Topology

```mermaid
flowchart TB
  Internet --> PX[proxy :443]
  subgraph net_front [network: frontend]
    PX --> WEB[web - static]
    PX --> API[api]
  end
  subgraph net_back [network: backend, internal]
    API --> PG[(postgres + pgvector)]
    API --> OBJ[(minio)]
    API --> RD[(redis)]
    WRK[worker] --> PG
    WRK --> OBJ
    WRK --> OCRS[ocr sidecar]
    N8N[n8n] --> API
    N8N --> N8NDB[(n8n postgres)]
  end
  WRK -.->|egress allowlist| EXT[LLM / OCR / ERP]
```

### 10.2 Compose services

| Service | Image basis | Notes |
|---|---|---|
| `proxy` | Caddy or Traefik | Only service with published ports, automatic TLS |
| `web` | nginx serving the built SPA | Immutable build, CSP headers |
| `api` | Python slim, non-root | Uvicorn behind gunicorn workers, readiness and liveness endpoints |
| `worker` | Same image, different command | Horizontally scalable |
| `migrate` | Same image, one-shot | Alembic upgrade before api starts |
| `db` | PostgreSQL with pgvector | Volume, backups, separate from n8n's DB |
| `redis` | Redis | Profile `redis`, no persistence required |
| `minio` | S3-compatible store | Or any S3 in production |
| `n8n` | Official image | Own database, workflows exported to repo |
| `ocr` | Sidecar image | Profile, no outbound network |
| `otel` | Collector | Profile `observability` |

Profiles: `core` (db, minio, api, worker, web, proxy, migrate), `automation` (n8n), `ocr`, `redis`, `observability`. Compose overrides: `dev` (hot reload, mailpit), `ci` (ephemeral, Playwright), `prod` (resource limits, restart policies, read-only root filesystems where possible).

### 10.3 Operational requirements

- Secrets via Docker secrets or environment from a secret manager, never committed, validated at startup by a typed settings module that **fails closed**.
- Health checks on every service. `api` readiness includes DB and migration version.
- Backups: Postgres base backup plus WAL or scheduled dumps, object store versioning and replication. Restore is rehearsed and scripted.
- Zero-downtime upgrade path: backward-compatible migrations (expand, migrate, contract).
- Kubernetes is explicitly out of scope for v1. The container boundaries above keep the move cheap.

### 10.4 n8n boundary

n8n is **orchestration only**. It authenticates with a scoped service token, never touches the SiteLedger database, and holds no business rules. Workflows: email and folder ingestion, scheduled ERP sync trigger, notifications, SLA escalation, vendor dispute dispatch after human approval, scheduled reports. Workflows are exported as JSON into `automation/n8n/` and reviewed like code.

## 11. Technology decisions

| ID | Decision | Alternatives | Status |
|---|---|---|---|
| D-1 | Multi-tenant, single database, `org_id` on every row, Postgres RLS | Database per tenant, single tenant per deployment | Recommend, needs approval |
| D-2 | UUIDv7 primary keys generated in the app | Serial ints, UUIDv4 | Recommend |
| D-3 | Postgres-backed jobs and outbox, Redis for rate limiting and locks | Redis queue (Dramatiq, arq), Celery | Recommend, needs approval |
| D-4 | S3-compatible object storage for originals | Postgres large objects, filesystem | Recommend |
| D-5 | Alembic migrations, SQLAlchemy 2.x typed models, psycopg 3 | Async ORM only, raw SQL | Recommend |
| D-6 | Own auth (Argon2id, short-lived JWT access token, rotating refresh), OIDC-ready | Delegated IdP from day one | Needs approval |
| D-7 | Auto-approval flag exists but defaults to off | No auto-approval ever | Recommend |
| D-8 | Vite SPA, OpenAPI-generated TS types | Next.js | Recommend |
| D-9 | Reconciliation engine is a standalone pure package inside the API repo | Rules in SQL, rules in n8n | Recommend |
| D-10 | ERP is a read-only pull connector in v1, write-back out of scope | Two-way sync | Recommend |

## 12. Cross-cutting

- **Idempotency:** `Idempotency-Key` on creating POSTs, job keys on handlers, event ids on webhooks.
- **Errors:** RFC 9457 problem details, no stack traces or internals in responses.
- **Config:** one validated settings object, environment only, no behavior hidden in defaults that differ by environment.
- **Observability:** OpenTelemetry traces across API, worker and external calls, metrics per stage, logs as JSON with `request_id`, `job_id`, `document_id`, `org_id`. No document content or PII in logs.
- **Versioning:** API under `/api/v1`, pipeline, prompt, rule-set and policy versions stored on results.

## 13. Proposed repository layout

Not created yet. Awaiting approval.

```
SiteLedger-AI/
  apps/web/                  React + TS
  services/api/              FastAPI, workers, migrations
  automation/n8n/            exported workflows
  benchmarks/                generator, datasets manifest, harness
  infra/                     compose files, proxy config, backup scripts
  tests/e2e/                 Playwright
  docs/
```
