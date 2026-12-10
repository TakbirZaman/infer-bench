# SiteLedger AI: Database Design (Phase 0)

Status: Draft for approval. This is a design specification. No migration exists yet, and the SQL below illustrates the critical constraints, not a complete schema.

## 1. Principles

1. **Independent.** SiteLedger has its own PostgreSQL database and credentials. No shared schema, no cross-database foreign keys, no reads of the ERP database.
2. **Tenant isolation in the database.** Every tenant-owned table has `org_id`, and Row-Level Security enforces it independently of application code (D-1).
3. **Immutable facts, versioned interpretations.** Documents, extractions, reconciliation runs, findings and audit entries are append-only.
4. **Exact money.** `NUMERIC(18,4)` for amounts, rates and quantities, a 3-letter ISO 4217 `currency` next to every amount. No floats.
5. **Everything provenance-tagged.** Rows that come from an external system carry `source`, `external_id`, `content_hash`, `observed_at`.

Stack: PostgreSQL 16 or later, `pgvector`, `pg_trgm`, `btree_gist`, `citext`. SQLAlchemy 2.x typed models, Alembic migrations, psycopg 3. UUIDv7 primary keys generated in the application for index locality (D-2).

## 2. Entity relationship overview

```mermaid
erDiagram
  ORGANIZATIONS ||--o{ MEMBERSHIPS : has
  USERS ||--o{ MEMBERSHIPS : joins
  ORGANIZATIONS ||--o{ PROJECTS : owns
  ORGANIZATIONS ||--o{ VENDORS : owns
  VENDORS ||--o{ VENDOR_ALIASES : known_as
  VENDORS ||--o{ VENDOR_BANK_ACCOUNTS : pays_to
  ORGANIZATIONS ||--o{ ITEMS : catalogs
  ITEMS ||--o{ ITEM_ALIASES : known_as
  VENDORS ||--o{ RATE_CARDS : contracts
  RATE_CARDS ||--o{ RATE_CARD_ITEMS : prices
  PROJECTS ||--o{ PURCHASE_ORDERS : raises
  VENDORS ||--o{ PURCHASE_ORDERS : supplies
  PURCHASE_ORDERS ||--o{ PO_LINES : contains
  PURCHASE_ORDERS ||--o{ GOODS_RECEIPTS : fulfilled_by
  GOODS_RECEIPTS ||--o{ GRN_LINES : contains
  VENDORS ||--o{ INVOICES : bills
  INVOICES ||--o{ INVOICE_LINES : contains
  DOCUMENTS ||--o{ DOCUMENT_PAGES : has
  DOCUMENTS ||--o{ OCR_RESULTS : produces
  DOCUMENTS ||--o{ EXTRACTIONS : yields
  EXTRACTIONS ||--o| INVOICES : materializes
  INVOICES ||--o{ RECONCILIATION_RUNS : checked_by
  RECONCILIATION_RUNS ||--o{ FINDINGS : raises
  FINDINGS ||--o{ FINDING_WAIVERS : overridden_by
  INVOICES ||--o{ APPROVAL_REQUESTS : routed_to
  APPROVAL_REQUESTS ||--o{ APPROVAL_DECISIONS : receives
  ORGANIZATIONS ||--o{ AUDIT_LOG : records
  ORGANIZATIONS ||--o{ ERP_CONNECTIONS : integrates
  ERP_CONNECTIONS ||--o{ ERP_SYNC_RUNS : runs
```

## 3. Tables

Common columns on every tenant table, omitted below: `id uuid pk`, `org_id uuid not null`, `created_at timestamptz`, `updated_at timestamptz` (except append-only tables), `created_by uuid`.

### 3.1 Identity and access

| Table | Key columns | Notes |
|---|---|---|
| `organizations` | `name`, `default_currency`, `locale`, `settings jsonb`, `retention_days` | Tenant root. No `org_id` |
| `users` | `email citext unique`, `password_hash` (Argon2id), `mfa_secret_enc`, `status` | Global identity, linked by membership |
| `memberships` | `org_id`, `user_id`, `role`, `project_scope uuid[]` null = all | Roles: `org_admin, procurement_manager, approver, ap_clerk, site_engineer, auditor` |
| `api_clients` | `name`, `token_hash`, `scopes text[]`, `expires_at`, `last_used_at` | Service principals for n8n and connectors. Token shown once, stored hashed |
| `sessions` | `user_id`, `refresh_hash`, `family_id`, `expires_at`, `revoked_at` | Rotating refresh tokens with reuse detection |

### 3.2 Master data

| Table | Key columns | Notes |
|---|---|---|
| `projects` | `code`, `name`, `status`, `budget amount`, `currency`, `manager_membership_id`, `source`, `external_id` | Manual, imported, or ERP synced. Unique `(org_id, code)` |
| `vendors` | `legal_name`, `tax_id`, `status`, `risk_flag` | Unique `(org_id, tax_id)` where present |
| `vendor_aliases` | `vendor_id`, `alias_normalized`, `confirmed_by`, `source` | Trigram index. Confirmed aliases drive resolution |
| `vendor_bank_accounts` | `vendor_id`, `account_enc`, `account_fingerprint`, `valid_from`, `approved_by`, `approved_at` | Encrypted at rest. Fingerprint (HMAC) used for comparison and `VENDOR_BANK_CHANGED` |
| `items` | `code`, `name`, `category`, `base_uom` | Item catalog |
| `item_aliases` | `item_id`, `alias_text`, `alias_normalized`, `embedding vector(N)`, `embedding_model`, `confirmed` | HNSW index on `embedding`. Dimension `N` and model are configuration, see 6.2 |
| `uoms`, `uom_conversions` | `from_uom, to_uom, factor numeric(18,8)`, optional `item_id` | Item-specific conversions override global ones |

### 3.3 Commercial documents

| Table | Key columns | Constraints |
|---|---|---|
| `rate_cards` | `vendor_id`, `project_id` null, `name`, `currency`, `status` | |
| `rate_card_items` | `rate_card_id`, `item_id`, `uom`, `unit_rate`, `valid_during daterange`, `min_qty`, `max_qty` | **Exclusion constraint:** no overlapping validity for the same card, item, UoM (`btree_gist`) |
| `purchase_orders` | `po_number`, `po_number_normalized`, `vendor_id`, `project_id`, `currency`, `status`, `order_date`, `total_value`, `source`, `external_id` | Unique `(org_id, po_number_normalized)` |
| `po_lines` | `po_id`, `line_no`, `item_id`, `description`, `uom`, `quantity`, `unit_rate`, `amount` | `CHECK (quantity >= 0 AND unit_rate >= 0)`, unique `(po_id, line_no)` |
| `goods_receipts` | `grn_number`, `po_id`, `project_id`, `received_at`, `received_by`, `status`, `document_id` | Unique `(org_id, grn_number)` |
| `grn_lines` | `grn_id`, `po_line_id`, `quantity_received`, `quantity_accepted`, `quantity_rejected`, `uom`, `condition_notes` | `CHECK (quantity_accepted + quantity_rejected <= quantity_received)` |
| `invoices` | `vendor_id`, `invoice_number`, `invoice_number_normalized`, `invoice_date`, `currency`, `subtotal`, `tax_total`, `total`, `po_id` null, `po_link_method`, `status`, `extraction_id`, `payable_total`, `amount_at_risk` | **No unique constraint on the duplicate key.** Duplicates are stored and flagged, not rejected. Indexed on `(org_id, vendor_id, invoice_number_normalized, currency, total)` |
| `invoice_lines` | `invoice_id`, `line_no`, `po_line_id`, `item_id`, `description`, `uom`, `quantity`, `unit_rate`, `amount`, `tax_amount` | |

`invoices.status` and its derived totals are a **projection** of the latest reconciliation run and approval state. They can always be rebuilt from the append-only tables.

### 3.4 Document pipeline

| Table | Key columns | Notes |
|---|---|---|
| `documents` | `doc_type`, `source`, `original_filename`, `mime`, `size_bytes`, `sha256`, `storage_key`, `page_count`, `status`, `submitted_by` | Unique `(org_id, sha256)` is **not** enforced. A repeat upload creates a row flagged `DUP_FILE` so the event is auditable |
| `document_pages` | `document_id`, `page_no`, `image_key`, `width`, `height`, `dpi` | |
| `ocr_results` | `document_id`, `page_no`, `engine`, `engine_version`, `config_hash`, `text`, `words jsonb`, `mean_confidence` | Append-only |
| `extractions` | `document_id`, `version`, `pipeline_version`, `model`, `prompt_version`, `schema_version`, `raw jsonb`, `fields jsonb` (value, confidence, evidence), `validation jsonb`, `status`, `parent_version` | **Immutable.** Human corrections create `version+1` with `parent_version` set. Unique `(document_id, version)` |
| `jobs` | `queue`, `kind`, `payload jsonb`, `idempotency_key`, `state`, `attempts`, `max_attempts`, `run_after`, `locked_by`, `locked_until`, `last_error` | Claimed with `FOR UPDATE SKIP LOCKED`. Unique `(queue, idempotency_key)` |
| `outbox_events` | `event_type`, `payload jsonb`, `published_at` | Same transaction as the change that caused it |

### 3.5 Reconciliation and workflow

| Table | Key columns | Notes |
|---|---|---|
| `policies` | `scope_type`, `scope_id`, `version`, `tolerances jsonb`, `rounding`, `approval_matrix jsonb`, `effective_from` | Versioned, never edited in place |
| `reconciliation_runs` | `invoice_id`, `extraction_id`, `policy_id`, `ruleset_version`, `inputs_hash`, `result_hash`, `result jsonb`, `outcome`, `payable_total`, `amount_at_risk`, `evaluated_at`, `triggered_by` | **Append-only.** `inputs_hash` lets us detect no-op reruns |
| `reconciliation_line_results` | `run_id`, `invoice_line_id`, `po_line_id`, `matched_qty`, `received_qty`, `cumulative_invoiced_qty`, `allowed_rate`, `payable_amount` | |
| `findings` | `run_id`, `invoice_id`, `invoice_line_id` null, `rule_id`, `severity`, `amount_at_risk`, `evidence jsonb`, `explanation` | Append-only, tied to a run |
| `finding_waivers` | `finding_fingerprint`, `invoice_id`, `reason_code`, `reason_text`, `waived_by`, `waived_at` | Overlay, fingerprint stable across runs so a waiver survives a re-run only if the evidence is unchanged |
| `approval_requests` | `invoice_id`, `run_id`, `chain jsonb`, `status`, `due_at` | |
| `approval_decisions` | `request_id`, `step`, `decided_by`, `decision`, `approved_amount`, `reason`, `decided_at` | Append-only |
| `comments` | `subject_type`, `subject_id`, `body`, `author_id` | |
| `audit_log` | `seq bigserial`, `occurred_at`, `actor_type`, `actor_id`, `action`, `subject_type`, `subject_id`, `before jsonb`, `after jsonb`, `request_id`, `prev_hash`, `row_hash` | **Append-only, hash chained**, see 5.3 |

### 3.6 Integration and evaluation

| Table | Key columns | Notes |
|---|---|---|
| `erp_connections` | `kind`, `base_url`, `credentials_enc`, `scope jsonb`, `status`, `last_success_at` | Credentials encrypted with an envelope key |
| `erp_sync_runs` | `connection_id`, `started_at`, `finished_at`, `status`, `stats jsonb`, `error` | |
| `erp_budget_snapshots`, `erp_material_snapshots` | `connection_id`, `external_id`, `raw jsonb`, `content_hash`, `first_seen`, `last_seen`, `stale_since` | Context only, never joined into reconciliation inputs as a PO |
| `external_refs` | `entity_type`, `entity_id`, `system`, `external_id` | Unique `(org_id, system, entity_type, external_id)` |
| `webhook_endpoints`, `webhook_deliveries` | URL, secret ref, event filters, attempts, status | Outbound |
| `integration_events` | `source`, `event_id`, `payload jsonb`, `received_at`, `processed_at` | Inbound inbox, unique `(source, event_id)` for replay protection |
| `idempotency_keys` | `key`, `request_hash`, `response jsonb`, `expires_at` | |
| `eval.*` schema | `datasets`, `cases`, `runs`, `results`, `metrics` | Separate schema, never read by product code paths |

## 4. Indexing plan

| Purpose | Index |
|---|---|
| Duplicate detection | btree `(org_id, vendor_id, invoice_number_normalized, currency, total)`, btree `(org_id, vendor_id, total, invoice_date)` |
| Fuzzy invoice number | `pg_trgm` GIN on `invoice_number_normalized` |
| PO linking | btree `(org_id, po_number_normalized)`, `(org_id, vendor_id, project_id, order_date)` |
| Cumulative position | btree `po_lines(po_id)`, `invoice_lines(po_line_id)` |
| Rate lookup | GiST `(rate_card_id, item_id, uom, valid_during)` |
| Alias resolution | `pg_trgm` GIN on alias text, HNSW (cosine) on `item_aliases.embedding` |
| Queue | partial btree `jobs (queue, run_after) WHERE state = 'queued'` |
| Review queues | partial btree on `invoices (org_id, status)` for open states |
| Audit | btree `(org_id, subject_type, subject_id, seq)` |

No partitioning in v1. `audit_log` and `jobs` are the first partition candidates (monthly) if volume demands it.

## 5. Integrity and security in the database

### 5.1 Row-Level Security

```sql
-- illustrative
ALTER TABLE invoices ENABLE ROW LEVEL SECURITY;
ALTER TABLE invoices FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON invoices
  USING (org_id = current_setting('app.org_id')::uuid)
  WITH CHECK (org_id = current_setting('app.org_id')::uuid);
```

The API sets `app.org_id` with `SET LOCAL` at the start of each transaction from the authenticated principal. The application connects as a role that is **not** the table owner and has no `BYPASSRLS`. Migrations run under a separate owner role. A missing setting fails closed (the cast errors, no rows). CI includes tests that attempt cross-tenant reads and writes through every repository.

### 5.2 Immutability

`BEFORE UPDATE OR DELETE` triggers raise on `extractions`, `ocr_results`, `reconciliation_runs`, `reconciliation_line_results`, `findings`, `approval_decisions`, `audit_log`. The application role also lacks `UPDATE` and `DELETE` privileges on these tables, so the trigger is the second layer.

### 5.3 Tamper-evident audit

Each `audit_log` row stores `prev_hash` and `row_hash = SHA-256(prev_hash || canonical_json(row))`, computed in a trigger under a per-tenant advisory lock to serialize the chain. A scheduled verification job walks the chain and alerts on a break. Periodic chain-head checkpoints can be exported to object storage with object lock.

### 5.4 Sensitive columns

Bank accounts and ERP credentials are encrypted at the application layer with an envelope key (data key per row or table, key-encryption key from the secret manager). Comparison uses a keyed HMAC fingerprint, never plaintext equality.

## 6. Vector search (pgvector)

1. **Purpose is narrow:** propose item and vendor matches from messy invoice text, and retrieve prior human corrections. It never decides a financial outcome by itself.
2. **Dimension and model are configuration.** Each embedding row stores `embedding_model`. A model change means a background re-embed into new rows and an index swap, never an in-place rewrite. Queries filter on `embedding_model` and `org_id`.
3. HNSW with cosine distance, combined with trigram and exact matching in a ranked candidate query. A match below the margin threshold is surfaced to a human.
4. Embeddings contain item descriptions only, never prices or bank data.

## 7. Money, time, text

- Currency per row. Cross-currency comparison is a `CURRENCY_MISMATCH` finding, never an implicit conversion.
- `timestamptz` in UTC, business dates as `date`. The reconciliation evaluation date is an explicit input stored on the run.
- Normalized text columns (`*_normalized`) are produced by one versioned function: Unicode NFKC, case fold, strip punctuation and leading zeros where defined. The function version is recorded so normalization changes are explicit.

## 8. Retention and deletion

Per-tenant `retention_days` governs documents, OCR text and prompt logs. Audit and reconciliation records are retained longer by policy. A deletion request tombstones content and keeps hashes and decision metadata so the audit chain remains valid.

## 9. Migrations and environments

Alembic, forward-only in production, expand then migrate then contract for zero-downtime changes. Every migration ships with a test that applies it to a database containing representative data. Seed data for demos lives in a separate, explicitly named script that **refuses to run when `ENVIRONMENT=production`**.

## 10. Open items

| # | Item |
|---|---|
| DB-1 | Embedding model and dimension, which depends on provider approval (Q4) |
| DB-2 | Final role names and whether `project_scope` needs a join table at scale |
| DB-3 | Single database with RLS vs one database per tenant for regulated customers (D-1) |
