# SiteLedger AI: ERP Integration Audit and Connector Contracts (Phase 0)

## 1. Scope and method

| | |
|---|---|
| Subject | Construction Tracker Pro ("ConstructTrack Pro" in `package.json`, `schema.sql`) |
| Source inspected | `https://github.com/TakbirZaman/Construction-Tracker`, branch `main`, commit `9f7c383b7c66f35448c4ea28db30f8de3e3a5442` (2026-12-03, "Merge security and feature hardening"), 28 commits |
| Local copy | `D:\Projects\Construction-Tracker-Pro` was **not accessible** to this audit. If it differs from the commit above, this document must be re-validated against it |
| Access mode | Read-only shallow clone into a scratch directory. No ERP file modified, no package installed, no code executed, **no live endpoint contacted** |
| Read in full | `server.js`, `db/index.js`, `routes/*`, `middleware/*`, `controllers/{auth,materials,budget,projects}Controller.js`, `schema.sql`, `render.yaml`, CI config, `frontend/src/api/index.js`, helper scripts (head) |
| Skimmed or targeted grep only | `tasksController.js`, `dashboardController.js`, `usersController.js` (role and password handling only), frontend feature components |

Evidence tags: `[V]` verified in source with reference, `[I]` inferred, `[U]` unknown.

## 2. ERP summary

| Aspect | Finding |
|---|---|
| Runtime | Node 18+, Express 4, ES modules `[V]` `backend/package.json` |
| Data access | Raw `pg` with parameterized SQL. `drizzle-orm` is listed as a dependency but never imported, and the README's "Drizzle" claim is inaccurate `[V]` grep |
| Database | PostgreSQL. Schema created by `runMigrations()` on every start `[V]` `db/index.js:74-154` and mirrored in `schema.sql` |
| Frontend | React with Vite, Tailwind, axios, JWT in `localStorage` `[V]` `frontend/src/api/index.js:10` |
| Deployment | Render web service, health check `GET /api/health` `[V]` `render.yaml` |
| Real-time | WebSocket at `/ws` `[V]` `server.js`. See section 3.3 |
| Tests | None. CI runs `node --check` and a frontend build only `[V]` `.github/workflows/ci.yml` |
| Docs / OpenAPI | None `[V]` |

## 3. Verified API inventory

All routes are under `/api`. `auth` = valid Bearer JWT. Roles are `admin`, `manager`, `worker`.

### 3.1 Endpoints

| Method and path | Access | Notes |
|---|---|---|
| `GET /health` | Public | `{status, timestamp, clients}` |
| `POST /auth/login` | Public, 20 req / 15 min | Returns `{token, user}` |
| `POST /auth/register` | Public | Always creates role `worker`. Password min 12 |
| `GET /auth/me` | auth | |
| `PUT /auth/change-password` | auth | |
| `GET /users` | admin | |
| `GET /users/workers` | manager, admin | Role in (worker, manager), active only |
| `GET/POST/PUT/DELETE /users[/:id]` | admin | Delete is soft (`is_active=false`) |
| `GET /projects/stats` | auth | Scoped by role, see defect E-7 |
| `GET /projects` | auth | Full list, **no pagination**, optional `?status=` |
| `GET /projects/:id` | auth + project access | |
| `POST /projects` | manager, admin | |
| `PUT /projects/:id` | manager, admin + access | |
| `DELETE /projects/:id` | admin + access | |
| `GET /projects/:projectId/materials` | manager, admin + project access | Computed `quantity_remaining`, `usage_percentage`, `total_cost`, `stock_status` |
| `GET /projects/:projectId/materials/summary` | same | |
| `GET /projects/:projectId/materials/:id` | same | |
| `POST/PUT/DELETE /projects/:projectId/materials[/:id]` | same | |
| `GET /projects/:projectId/budget` | manager, admin + project access | |
| `GET /projects/:projectId/budget/summary` | same | Includes `byCategory` |
| `POST/PUT/DELETE /projects/:projectId/budget[/:id]` | same | |
| `GET/POST/PUT/DELETE /projects/:projectId/tasks[...]`, `GET /tasks/my` | auth, task rules | Not procurement relevant |
| `GET /dashboard/stats` | auth | |

Sources: `server.js:198-206`, `routes/*.js`, nested mounts at `routes/projects.js:22-24`. Materials and budget **are** reachable, only nested under a project.

### 3.2 Not present `[V]`

No pagination or `updated_since` filter on any list endpoint (only `LIMIT 5` in dashboard aggregates). No API versioning, no OpenAPI, no API keys, no service accounts, no webhooks, no bulk endpoints, no file or attachment endpoints.

### 3.3 WebSocket

`/ws` requires an allowed `Origin` and a JWT passed as the second `Sec-WebSocket-Protocol` value after `bearer` `[V]` `server.js` upgrade handler. `broadcast()` is exported (`server.js:149`) but **is called nowhere in the repository**, and the frontend `WSContext` handles no event types `[V]` grep. Conclusion: the ERP emits **no events** today. A connector must not rely on it.

## 4. Entities available

| ERP table | Columns relevant to SiteLedger | Procurement relevance |
|---|---|---|
| `projects` | `id, name, status, budget NUMERIC(15,2), start_date, end_date, location, manager_id, created_by` | Project master, budget ceiling, approver hint (`manager_id`) |
| `materials` | `id, project_id, name, unit, quantity_ordered, quantity_used, unit_cost, supplier (free text), notes, created_at, updated_at` | **Planned procurement line per project.** Closest thing to a PO line, but no PO header, no document number, no vendor FK |
| `budget_entries` | `id, project_id, category (labor/materials/equipment/overhead/other), description, planned_cost, actual_cost, date, notes` | Budget context and planned vs actual |
| `tasks` | `project_id, title, status, assigned_to, due_date` | Not used by SiteLedger |
| `users` | `id, name, email, role, employee_id, department, location` | Identity only. **Not synced** (privacy, and `GET /users` is admin-only) |

### Not available in the ERP `[V]`

| Needed by SiteLedger | ERP status |
|---|---|
| Vendor master | **Absent.** `materials.supplier` is a free-text string |
| Purchase order header and lines | **Absent** |
| Goods receipt / delivery confirmation | **Absent.** `quantity_used` is consumption, **not** receipt. It must never be treated as delivered quantity |
| Invoices | **Absent** |
| Rate cards or contract prices | **Absent.** `unit_cost` is a single per-project figure |
| Item catalog, UoM conversions | **Absent.** `unit` is free text |
| Currency, tax | **Absent.** All money is a bare `NUMERIC`, currency unknown |
| Attachments | **Absent** |

**Consequence.** The ERP can supply projects, budget context and a rough expected-materials list. It cannot supply the PO, receipt, or rate-card legs of the three-way match. SiteLedger therefore owns POs, GRNs, vendors and rate cards, populated by import, manual entry, or n8n, and uses the ERP as optional context (decision Q5).

## 5. Authentication and authorization

### 5.1 Mechanism `[V]`

- Login `POST /auth/login` with email and password, bcrypt compare (`authController.js`).
- Token: JWT **HS256**, payload `{userId, iat, exp}`, `expiresIn: '7d'` (`authController.js:6`). No `iss`, `aud`, `jti`, no refresh token, no revocation list.
- Every request re-reads the user row and rejects inactive users (`middleware/auth.js`), so deactivation takes effect immediately even though tokens live 7 days.
- Verification pins `algorithms: ['HS256']` (`auth.js:13`). Secret must be at least 32 chars or the server refuses to start (`server.js`).

### 5.2 Authorization `[V]`

| Role | Project visibility (`middleware/projectAccess.js`) |
|---|---|
| admin | All projects |
| manager | Projects where `manager_id` or `created_by` equals the user |
| worker | Projects with at least one task assigned to the user |

Materials and budget additionally require `manager` or `admin` (`routes/projects.js:23-24`). There is **no read-only role**.

### 5.3 Rate limits `[V]`

`/api/auth`: 20 requests per 15 minutes. `/api`: 200 requests per 15 minutes (`server.js:171-198`), keyed by client IP by default. `app.set('trust proxy', ...)` is **not** set. `[I]` Behind Render's proxy, all clients may share one bucket, which would make a connector compete with end users. Verify before go-live.

### 5.4 Implications for the integration identity

| Option | Result |
|---|---|
| Dedicated `manager` user | Sees only projects it manages or created, can read materials and budget, but **also has write access**. Cannot be read-only |
| Dedicated `admin` user | Sees everything, full write and user management. Too broad |
| Reuse a human account | Rejected. Shared credentials, 7-day tokens, no audit separation |

Recommended interim: a dedicated manager-role account per ERP tenant, assigned only to the projects that should sync, credentials stored encrypted in SiteLedger, re-login on 401, never shared with humans. Permanent fix is an ERP-side read-only integration role (CR-1), which is a separate change requiring its own approval.

SSO between the two products is **not** proposed: the ERP's HS256 shared-secret tokens cannot be validated by a separate product without sharing the signing secret.

## 6. Gap analysis

| SiteLedger need | ERP offers | Gap | Resolution |
|---|---|---|---|
| Project list | `GET /projects` | None | Map to SiteLedger `projects` |
| Project budget | `projects.budget`, `budget_entries` | No currency | Tenant default currency setting |
| Expected material lines | `materials` | No PO identity, no vendor FK | Use as **context only**, never as a PO |
| PO header and lines | None | Total | SiteLedger owns, via import |
| Receipts | None | Total | SiteLedger owns, GRN capture at site |
| Vendors | Free text | Resolution needed | Fuzzy resolve `supplier` to vendor aliases with human confirmation |
| Rate cards | None | Total | SiteLedger owns |
| Change detection | None | No `updated_since`, no events | Poll full list, diff by content hash, using `updated_at` |
| Machine auth | User login only | No API keys, no read-only role | Interim manager account, CR-1 later |
| Write-back | `POST budget` exists | No idempotency key, no invoice reference | Out of scope for v1 |
| Throughput | 200 req / 15 min | Tight for many projects | Sync budget, section 7.4 |

## 7. Connector contract

### 7.1 Interface (contract only, not implemented)

```python
class ErpCapabilities(BaseModel):
    incremental_sync: bool      # False for Construction Tracker Pro today
    event_push: bool            # False
    purchase_orders: bool       # False
    goods_receipts: bool        # False
    vendors: bool               # False
    rate_cards: bool            # False
    writeback: bool             # False

class ErpConnector(Protocol):
    kind: str                                   # "construction_tracker_pro"
    def capabilities(self) -> ErpCapabilities: ...
    def health(self) -> HealthStatus: ...
    def list_projects(self, *, cursor: str | None = None) -> Page[ErpProject]: ...
    def list_budget_entries(self, project_ref: str) -> Page[ErpBudgetEntry]: ...
    def list_material_lines(self, project_ref: str) -> Page[ErpMaterialLine]: ...
    # Optional, raise CapabilityNotSupported when absent:
    def list_purchase_orders(self, *, since: datetime | None) -> Page[ErpPurchaseOrder]: ...
    def list_goods_receipts(self, *, since: datetime | None) -> Page[ErpGoodsReceipt]: ...
```

Normalized DTOs carry `external_id` (string), `raw` (original JSON), `content_hash`, `observed_at`. Money is `Decimal` plus an explicit `currency` from tenant config.

### 7.2 Construction Tracker Pro adapter mapping

| ERP source | DTO | SiteLedger target |
|---|---|---|
| `GET /projects` item | `ErpProject` | `projects` (+ `external_refs`) |
| `projects.manager_id` + `manager_name` | hint | Suggested approver mapping, **confirmed manually** (emails are not exposed to managers) |
| `GET /projects/:id/budget` | `ErpBudgetEntry` | `erp_budget_snapshots` |
| `GET /projects/:id/materials` | `ErpMaterialLine` | `erp_material_snapshots` (context, never a PO) |
| `materials.supplier` | vendor hint | `vendor_alias_candidates` for human confirmation |

### 7.3 Sync algorithm

```mermaid
sequenceDiagram
  participant N as n8n schedule
  participant A as SiteLedger API
  participant W as Worker
  participant E as ERP API
  N->>A: POST /integrations/erp/{id}/sync
  A->>W: enqueue sync job
  W->>E: login (if token missing or 401)
  W->>E: GET /projects
  loop projects in scope, rate budget respected
    W->>E: GET budget, GET materials
  end
  W->>W: hash rows, diff vs last snapshot, mark missing as last_seen stale
  W->>A: persist snapshots + sync_run summary
  A-->>N: webhook erp.sync.completed
```

### 7.4 Rate budget and resilience

- Cost per sync: `1 + 2 x P` requests for `P` in-scope projects. With the observed limit of 200 per 15 minutes, the connector self-limits to **at most 100 requests per window** (half the budget) and slices large project sets across windows.
- Honor `429` and standard `RateLimit-*` response headers, exponential backoff with jitter, circuit breaker after repeated failures, a sync-run record with per-project status.
- Timeouts on every call, no redirects to other hosts, TLS verification **on**.
- Deletions are inferred from absence across two consecutive successful syncs, then soft-marked, never hard-deleted.
- Content hash per row detects change because no `updated_since` exists.

### 7.5 Error taxonomy

`AUTH_FAILED`, `FORBIDDEN_PROJECT`, `RATE_LIMITED`, `UPSTREAM_UNAVAILABLE`, `SCHEMA_DRIFT` (response fails DTO validation, sync halts and alerts), `CAPABILITY_NOT_SUPPORTED`.

### 7.6 Contract testing

A mock ERP server implements the **verified** contract in section 3, with recorded fixtures. Contract tests run in CI against the mock only. The live Render deployment is never used for tests.

## 8. Integration modes

| Mode | Needs ERP changes | Phase |
|---|---|---|
| A. CSV/XLSX and API import of POs, GRNs, vendors, rate cards | No | 2 |
| B. Read-only pull connector (projects, budget, material lines) | No (interim account) | 6 |
| C. n8n orchestrated schedule, alerts, file drops | No | 5 |
| D. ERP pushes events or exposes POs and receipts | Yes (CR-3, CR-4) | Future, separate approval |

## 9. Prerequisites before connecting any real ERP environment

These come from SECURITY section 8 and are gating items for Phase 6, not for Phases 1 to 5.

1. Rotate the database credential and JWT secret that are committed in `render.yaml` (E-1).
2. Stop the startup routine that re-creates demo accounts and resets their passwords (E-2).
3. Create the dedicated integration account and remove demo accounts from any environment SiteLedger will touch.
4. Confirm the rate limiter's client keying behind the proxy (section 5.3).

## 10. Optional ERP change requests

**Not performed. The ERP was not modified.** Listed so you can approve them separately.

| ID | Change | Benefit |
|---|---|---|
| CR-1 | Read-only `integration` role and API keys | Least privilege, no shared human credentials |
| CR-2 | Pagination and `updated_since` on list endpoints | Efficient incremental sync |
| CR-3 | Vendor, PO and goods-receipt entities and endpoints (or keep them in SiteLedger) | Native three-way inputs |
| CR-4 | Emit events using the existing `broadcast` hook, or signed webhooks | Near real-time sync |
| CR-5 | Fix SQL placeholder defect (E-7) | Correct non-admin aggregates |
| CR-6 | Secrets and demo-account remediation (E-1, E-2) | Closes critical exposure |

## 11. HookDesk

**Status: unknown.** No repository or description was supplied, and nothing in the ERP references it `[V]` a case-insensitive search of the inspected tree found no mention. That says nothing about what HookDesk is.

SiteLedger reserves an **integration slot** with these generic properties until HookDesk is understood:

- Inbound: signed webhook endpoint (HMAC-SHA256 with timestamp and replay window) accepting events into an `integration_events` inbox.
- Outbound: signed webhook deliveries from the outbox with retries and per-endpoint secrets.
- Identity: a service principal with a scoped token.

To design anything beyond this I need: what HookDesk does, its interfaces (REST, webhooks, queue), its auth model, its data model, and the repository location. Do not assume it is a ticketing system, a webhook relay, or anything else until confirmed.
