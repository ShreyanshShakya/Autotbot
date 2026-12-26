# Autobot HTTP API Reference

This document describes the current FastAPI HTTP surface under `/api/v1`, including
authentication, chat, approvals, Google Workspace connections, and health checks.
The approval lifecycle details below originated in milestone M1.2D; that label is
historical and does not describe the full current application.

- **Base path:** `/api/v1`
- **Content type:** `application/json`
- **Authentication:** Protected chat, approval, and Workspace-connection routes require an Autobot JWT bearer token. Google sign-in and Workspace OAuth callbacks are provider redirects; the health route is public. Development token issuance is disabled outside development mode.
- **Interactive docs:** `/docs`, `/redoc`, and the schema at `/openapi.json`
- **Source:** `backend/app/api/` and `backend/app/main.py`

## Endpoint overview

| Area | Method | Path | Authentication / purpose |
|---|---|---|---|
| Health | GET | `/api/v1/health` | Public liveness response |
| OIDC sign-in | GET | `/api/v1/auth/google/authorize` | Starts Google sign-in; sets a per-flow browser-binding cookie |
| OIDC callback | GET | `/api/v1/auth/google/callback` | Google redirect; validates state, nonce, browser binding, and ID token |
| Session exchange | POST | `/api/v1/auth/exchange` | Exchanges a one-time OIDC handoff code for an Autobot bearer session |
| Current user | GET | `/api/v1/auth/me` | Authenticated identity and role |
| Logout | POST | `/api/v1/auth/logout` | Revokes the authenticated session |
| Development token | POST | `/api/v1/auth/token` | Development only; disabled in staging/production |
| Chat | POST | `/api/v1/chat` | Authenticated agent request; supports `Idempotency-Key` |
| Conversation | GET | `/api/v1/chat/{conversation_id}` | Retrieves a conversation owned by the caller |
| Approval | POST | `/api/v1/approvals` | Creates a pending approval request |
| Pending approvals | GET | `/api/v1/approvals/pending` | Lists the caller's pending requests |
| Approval detail | GET | `/api/v1/approvals/{approval_id}` | Retrieves an owned approval |
| Approve / reject / execute | POST | `/api/v1/approvals/{approval_id}/approve`, `/reject`, `/execute` | Owner-only approval lifecycle actions |
| Workspace consent | GET | `/api/v1/integrations/google/auth` | Authenticated redirect to Google's OAuth consent |
| Workspace consent URL | POST | `/api/v1/integrations/google/authorize` | Authenticated request returning a short-lived authorization URL |
| Workspace callback | GET | `/api/v1/integrations/google/callback` | Google redirect; validates OAuth state and persists encrypted credentials |
| Google connections | GET | `/api/v1/integrations/google/connections` | Lists the caller's connected accounts |
| Disconnect Google | DELETE | `/api/v1/integrations/google/connections/{connection_id}` | Disconnects only a connection owned by the caller |

The table is an endpoint index, not a complete schema reference. Use the live
OpenAPI document for exact request/response schemas and status codes.

For approval-domain semantics, transaction boundaries, and failure handling see
[`docs/approval-engine.md`](approval-engine.md). For security boundaries and abuse
cases see [the threat model](threat-model.md).

## Authentication and Session Lifecycle

- `GET /api/v1/auth/google/authorize` starts Google OIDC sign-in. It creates
  state and nonce values and binds the flow to a per-flow HttpOnly browser cookie.
- `GET /api/v1/auth/google/callback` validates the browser binding, state,
  nonce, issuer, audience, authorized party where applicable, signature, expiry,
  and verified email. It provisions or resolves the internal user and redirects
  to the configured frontend with a short-lived, one-time handoff code.
- `POST /api/v1/auth/exchange` consumes the handoff code exactly once and
  issues a JWT backed by a persistent `user_sessions` row.
- `POST /api/v1/auth/logout` revokes the current server-side session.
- `GET /api/v1/auth/me` returns the active account identity and database role.
- `POST /api/v1/auth/token` remains development-only; it is disabled outside
  development mode.

The handoff code store is in-process and therefore requires a single backend
worker. Replace it with shared atomic storage before multi-worker deployment.
The Streamlit frontend keeps the bearer token in its server-side session state;
durable browser-refresh restoration is not currently provided.

Production requires HTTPS for both the Google OIDC redirect URI and the
configured `AUTH_FRONTEND_URL`. Handoff responses use `Cache-Control:
no-store`, `Pragma: no-cache`, and `Referrer-Policy: no-referrer`.

## Application Lifecycle and Shared Resources

`create_app()` in `backend/app/main.py` accepts optional `settings` and `registry`
arguments for tests and embedding. Its FastAPI lifespan:

1. Initializes one SQLite `Database` (creating/migrating the schema) and one set of
   approval, audit, and execution repositories.
2. Constructs one `ApprovalService` and one `ExecutionCoordinator` using the app's
   `ToolRegistry`, and stores the shared instances on `app.state`.
3. Closes the database on shutdown (including if startup fails).

Routes obtain these shared instances through `get_approval_service` and
`get_execution_coordinator` in `backend/app/api/dependencies.py`. No route opens a
per-request database connection or constructs a service/coordinator. Tests can
replace the dependencies with `app.dependency_overrides`.

The built-in fallback registry includes mock tools (`calculate`,
`get_system_info`, `create_note`). `calculate` and `get_system_info` are `READ`/`NONE`
tools and are rejected by approval creation with `409 tool_policy_error`; `create_note`
is `WRITE`/`HUMAN` and is usable with the approval workflow. It simulates note creation
and does not contact external services. When Google Workspace integration is configured,
the authenticated chat flow builds a user-scoped registry for the connected account;
the available tools depend on that user's connection state and granted scopes.

## Data Model

### Approval statuses

| Status | Meaning |
|---|---|
| `pending` | Awaiting an approve/reject decision; may expire |
| `approved` | Human-approved and eligible for one execution attempt; may expire |
| `rejected` | Terminal decision; cannot be approved or executed |
| `expired` | Terminal due-expiry outcome; cannot be decided or executed |
| `executing` | Atomically claimed by the coordinator; tool invocation is underway or a prior crash left this state |
| `completed` | Terminal success with `execution_result` persisted |
| `failed` | Terminal confirmed no-side-effect failure with sanitized `execution_error` |
| `requires_reconciliation` | Terminal ambiguous outcome with sanitized `execution_error` and `reconciliation_notes` |

### Approval response object

All approval endpoints return this schema (`ApprovalResponse`, `extra="forbid"`):

```json
{
  "id": "0f8e5b52d8c14a17",
  "tool_name": "create_note",
  "arguments": {"title": "Meeting notes", "body": "Follow up"},
  "status": "pending",
  "created_at": "2026-12-20T12:00:00",
  "updated_at": "2026-12-20T12:00:00",
  "expires_at": null,
  "execution_result": null,
  "execution_error": null,
  "executed_at": null,
  "reconciliation_notes": null
}
```

| Field | Type | Notes |
|---|---|---|
| `id` | string | 16-character lowercase hex identifier |
| `tool_name` | string | Registered tool captured at creation |
| `arguments` | object | Validated JSON arguments; stored immutable in the domain and returned as an independent copy |
| `status` | string | One of the statuses above |
| `created_at` | datetime | UTC timestamp |
| `expires_at` | datetime or null | Optional expiry; the request expires when `expires_at <= now` |
| `execution_result` | any JSON or null | Tool result data for `completed` requests |
| `execution_error` | string or null | Sanitized error for `failed` or `requires_reconciliation` requests |
| `executed_at` | datetime or null | Set after the claim when execution starts |
| `reconciliation_notes` | string or null | Sanitized notes for `requires_reconciliation` |

Timestamps are serialized as naive UTC ISO 8601 strings (no timezone suffix).
`actor` and `details` are never returned in the response; they are audit context only.

## Endpoints

| Method | Path | Success | Purpose |
|---|---|---|---|
| `POST` | `/api/v1/approvals` | `201` | Create a pending approval request |
| `GET` | `/api/v1/approvals/pending` | `200` | Expire due pending requests and list unexpired pending requests |
| `GET` | `/api/v1/approvals/{approval_id}` | `200` | Retrieve an approval request |
| `POST` | `/api/v1/approvals/{approval_id}/approve` | `200` | Approve a pending request |
| `POST` | `/api/v1/approvals/{approval_id}/reject` | `200` | Reject a pending request |
| `POST` | `/api/v1/approvals/{approval_id}/execute` | `200` | Execute an approved request exactly once |
| `GET` | `/api/v1/health` | `200` | Existing service health check |

### Request schemas

All request bodies and query parameters are strictly validated with Pydantic v2.
Unknown fields are rejected (`extra="forbid"`). Values must be finite,
JSON-compatible data (no `NaN`/`Infinity`).

#### `ApprovalCreateRequest` (`POST /api/v1/approvals`)

| Field | Type | Required | Constraints |
|---|---|---|---|
| `tool_name` | string | yes | 1–128 characters, non-blank; must name a registered tool |
| `arguments` | object | no | Defaults to `{}`; validated against the tool's schema and stored immutable |
| `actor` | string or null | no | 1–200 characters, non-blank; self-asserted audit label |
| `expires_at` | datetime string or null | no | ISO 8601; must be later than the server's current UTC time; naive values are treated as UTC |
| `details` | object or null | no | JSON audit context; sanitized and cannot override trusted metadata |

Trusted permission metadata (`permission`, `approval_requirement`), lifecycle fields
(`status`, `id`, timestamps, `execution_result`, etc.), and any other unknown field
are rejected with `422 request_validation_error`. The service reads permission and
approval metadata from the registered tool.

#### `ApprovalActionRequest` (approve, reject, execute)

The body is optional for all three action endpoints. When supplied, it accepts only:

| Field | Type | Required | Constraints |
|---|---|---|---|
| `actor` | string or null | no | 1–200 characters, non-blank; self-asserted audit label |
| `details` | object or null | no | JSON audit context; sanitized and cannot override trusted metadata |

#### Query parameters (`GET /api/v1/approvals/pending`)

| Parameter | Type | Default | Constraints |
|---|---|---|---|
| `limit` | integer | `100` | `1 <= limit <= 100` |
| `offset` | integer | `0` | `offset >= 0` |

#### Path parameter (`{approval_id}`)

A non-empty string of 1–64 characters. Normal identifiers are 16-character
lowercase hex strings; malformed but structurally valid identifiers are looked up
and return `404 approval_not_found`. Identifiers longer than 64 characters fail path
validation with `422 request_validation_error`.

### `POST /api/v1/approvals`

Validates the tool and arguments, derives trusted metadata from the registry, and
atomically persists a `pending` request with its `created` audit event.

```http
POST /api/v1/approvals
Content-Type: application/json
```

```json
{
  "tool_name": "create_note",
  "arguments": {"title": "Meeting notes", "body": "Follow up with the team"},
  "actor": "requester@example.com",
  "expires_at": "2027-01-01T00:00:00Z",
  "details": {"source": "web"}
}
```

Response `201 Created`:

```json
{
  "id": "0f8e5b52d8c14a17",
  "tool_name": "create_note",
  "arguments": {"title": "Meeting notes", "body": "Follow up with the team"},
  "status": "pending",
  "created_at": "2026-12-20T12:00:00",
  "updated_at": "2026-12-20T12:00:00",
  "expires_at": "2027-01-01T00:00:00",
  "execution_result": null,
  "execution_error": null,
  "executed_at": null,
  "reconciliation_notes": null
}
```

Possible errors: `422 request_validation_error`, `422 validation_error` (tool argument
or expiry validation), `404 tool_not_found`, `409 tool_policy_error`, `500 internal_error`.

### `GET /api/v1/approvals/pending`

Expires all due `pending` requests (via `ApprovalService.list_pending` ->
`expire_due`) and returns unexpired `pending` requests ordered by
`(created_at, id)` ascending.

```http
GET /api/v1/approvals/pending?limit=50&offset=0
```

Response `200 OK` (`ApprovalListResponse`):

```json
{
  "items": [
    {
      "id": "0f8e5b52d8c14a17",
      "tool_name": "create_note",
      "arguments": {"title": "Meeting notes", "body": "Follow up with the team"},
      "status": "pending",
      "created_at": "2026-12-20T12:00:00",
      "updated_at": "2026-12-20T12:00:00",
      "expires_at": null,
      "execution_result": null,
      "execution_error": null,
      "executed_at": null,
      "reconciliation_notes": null
    }
  ],
  "limit": 50,
  "offset": 0
}
```

Possible errors: `422 request_validation_error`, `500 internal_error`.

### `GET /api/v1/approvals/{approval_id}`

Returns the persisted current state. The route calls `ApprovalService.get_by_id()`
and maps a `None` result to `404 approval_not_found`.

Possible errors: `404 approval_not_found`, `422 request_validation_error`,
`500 internal_error`.

### `POST /api/v1/approvals/{approval_id}/approve`

Transitions a `pending`, unexpired request to `approved`, appends an `approved` audit
event, and records the supplied actor/details. If the request is already due, expiry
is persisted first and the response is `409 approval_expired`. Repeating an already
applied decision (for example approving an already `approved` request) returns
`409 conflict` with `current_status`; any other non-pending state returns
`409 invalid_state_transition` with `from_status` and `to_status`.

```http
POST /api/v1/approvals/0f8e5b52d8c14a17/approve
Content-Type: application/json
```

```json
{"actor": "reviewer@example.com", "details": {"comment": "Looks good"}}
```

Response `200 OK`: the updated `ApprovalResponse` with `"status": "approved"`.

Possible errors: `404 approval_not_found`, `409 approval_expired`, `409 conflict`,
`409 invalid_state_transition`, `422 request_validation_error`, `500 internal_error`.

### `POST /api/v1/approvals/{approval_id}/reject`

Transitions a `pending`, unexpired request to `rejected` with a `rejected` audit
event. Due requests are expired first and return `409 approval_expired`; repeating an
already applied rejection returns `409 conflict`, and other non-pending states return
`409 invalid_state_transition`.

Response `200 OK`: the updated `ApprovalResponse` with `"status": "rejected"`.

Possible errors: `404 approval_not_found`, `409 approval_expired`, `409 conflict`,
`409 invalid_state_transition`, `422 request_validation_error`, `500 internal_error`.

### `POST /api/v1/approvals/{approval_id}/execute`

Calls `ExecutionCoordinator.execute()`, which:

1. Loads the request (`404 approval_not_found` if missing).
2. Persists expiry for a due `pending` or `approved` request (`409 approval_expired`);
   refuses `expired` requests; rejects `executing` with `409 conflict` and other
   non-approved states with `409 invalid_state_transition`.
3. Re-resolves the tool (`404 tool_not_found` if unregistered) and revalidates its
   policy metadata, the created audit metadata, and the persisted arguments.
4. Atomically claims the request (`approved -> executing`, execution record, and
   `execution_claimed` audit event in one transaction).
5. Rechecks the registry snapshot after the claim, invokes the tool outside any
   database transaction, and persists exactly one outcome.

```http
POST /api/v1/approvals/0f8e5b52d8c14a17/execute
Content-Type: application/json
```

```json
{"actor": "runner@example.com", "details": {"channel": "api"}}
```

Response `200 OK` on success: the `ApprovalResponse` with `"status": "completed"`,
`execution_result` containing the serialized tool result, and `executed_at` set.

Outcome mapping:

| Tool outcome | Persisted status | HTTP response |
|---|---|---|
| Success result serialized and its `completed` transition persisted | `completed` | `200` approval |
| `ConfirmedNoSideEffectError` or `ToolResult(success=False, confirmed_no_side_effect=True)` | `failed` | `409 execution_failed` |
| Ambiguous outcome, registry mutation after claim, unexpected exception, or `completed` persistence failure; reconciliation persisted | `requires_reconciliation` | `409 reconciliation_required` with `details.recorded = true` |
| Ambiguous outcome whose reconciliation record could not be persisted | stays `executing` | `500 reconciliation_required` with `details.recorded = false` |

No automatic retries occur. Repeating `execute` on a terminal state returns
`409 invalid_state_transition`; repeating on an `executing` request returns
`409 conflict`; the tool is not invoked again.

Possible errors: `404 approval_not_found`, `404 tool_not_found`,
`409 tool_policy_error`, `409 invalid_state_transition`, `409 conflict`,
`409 approval_expired`, `409 execution_failed`, `409 reconciliation_required`,
`500 reconciliation_required`, `422 validation_error`, `422 request_validation_error`,
`500 internal_error`.

## Error Envelope and Codes

Every error response uses the `ErrorResponse` schema:

```json
{
  "error": {
    "code": "approval_not_found",
    "message": "Approval request not found",
    "details": {"approval_id": "0000000000000000"}
  }
}
```

- `code` is a stable `ErrorCode` enum value suitable for client branching.
- `message` is a safe, bounded human-readable summary.
- `details` is a JSON object containing only allowlisted safe scalar context.
- Error responses never include stack traces, exception class names, SQL, database
  paths, raw request bodies, raw input values, or secrets. `422` request validation
  details contain only `loc`, `msg`, and `type` for each sanitized validation error
  (up to 50 entries). Execution failures use fixed messages and never echo exception
  text. Audit details and persisted `execution_error`/`reconciliation_notes` are
  sanitized/redacted by the service/coordinator.

| Code | HTTP status | When |
|---|---|---|
| `request_validation_error` | `422` | Pydantic request body, path, or query validation failure, including malformed JSON, unknown fields, non-finite numbers, and invalid pagination |
| `validation_error` | `422` | Domain validation through the service/coordinator (tool arguments, expiry in the past, persisted-argument/schema revalidation) |
| `approval_not_found` | `404` | Missing approval in get, decision, or execute operations; `details.approval_id` |
| `tool_not_found` | `404` | Unknown tool at creation/execution or tool unregistered before execution; `details.tool_name` |
| `tool_policy_error` | `409` | Tool approval policy violation, metadata mismatch, or registry mutation detected during validation; safe details may include `reason`, `tool_name` |
| `invalid_state_transition` | `409` | Lifecycle transition not allowed from the current state; `details.from_status`, `details.to_status` |
| `conflict` | `409` | Concurrent/conflicting state change (for example duplicate approve, repeated reject, already executing); `details.approval_id`, `details.current_status` |
| `approval_expired` | `409` | Due/expired approval; `details.approval_id`, `details.current_status` |
| `execution_failed` | `409` | Confirmed no-side-effect tool failure persisted as `failed`; `details.approval_id`, optional `details.tool_name` |
| `reconciliation_required` | `409` or `500` | Ambiguous outcome requiring manual reconciliation; `409` when recorded (`details.recorded: true`), `500` when the reconciliation record could not be persisted (`details.recorded: false`); may include `details.tool_name` |
| `internal_error` | `500` | Unexpected exception or persistence/application error that is not more specifically mapped; fixed message, empty `details` |
| `not_found` | `404` | Unknown HTTP route; empty `details` |
| `method_not_allowed` | `405` | Known route with unsupported HTTP method; empty `details` |
| `http_error` | other `HTTPException` status | Framework HTTP exception without a more specific code/mapping |

Examples:

```json
{
  "error": {
    "code": "tool_policy_error",
    "message": "Tool 'calculate' does not require human approval",
    "details": {"reason": "approval_not_required", "tool_name": "calculate"}
  }
}
```

```json
{
  "error": {
    "code": "reconciliation_required",
    "message": "Tool execution outcome requires manual reconciliation",
    "details": {
      "approval_id": "0f8e5b52d8c14a17",
      "recorded": true,
      "tool_name": "create_note"
    }
  }
}
```

## Lifecycle, Expiry, Audit, and Security Notes

- **Server clock only:** HTTP routes do not accept a caller-supplied clock. Expiry is
  evaluated using the server's current UTC time (including `expires_at <= now`).
- **No expire endpoint:** There is no `POST .../expire` route. Due `pending` requests
  are expired by `GET /api/v1/approvals/pending`; due `pending`/`approved` requests are
  expired by approve/reject/execute as described above. No background scheduler,
  timer, or worker exists.
- **Trusted metadata:** `permission` and `approval_requirement` are derived from the
  `ToolRegistry`, recorded in the `created` audit event, and rechecked at execution.
  They cannot be supplied or overridden via HTTP. Caller `details` cannot override
  trusted fields or redaction.
- **Audit trail:** Each successful create/decision/expiry/claim/outcome writes an
  append-only audit event in the same transaction as the state change. The HTTP
  `actor` is an unauthenticated, self-asserted label for audit correlation only.
- **Serialization safety:** Domain arguments are deep-frozen; responses construct
  independent copies. Persistence records are never returned directly.
- **Concurrency:** Decision and execution transitions are guarded in SQLite
  transactions (`BEGIN IMMEDIATE`). Competing approve calls yield one `200` and one
  `409`; an approved request can be claimed and executed at most once.
- **OpenAPI:** `/openapi.json` documents the six approval routes plus health, strict
  request/response schemas, custom `ErrorResponse` models for `404`/`409`/`422`/`500`,
  query bounds, and bearer-token security for protected routes.

## Google Workspace Integration

Google Workspace authorization is separate from Google OIDC sign-in. The backend
uses a user-scoped OAuth authorization-code flow with persistent, single-use state,
PKCE (S256), encrypted credentials, and refresh-token handling.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/integrations/google/auth` | Redirect the authenticated user to Google consent |
| `POST` | `/api/v1/integrations/google/authorize` | Return a no-store authorization URL |
| `GET` | `/api/v1/integrations/google/callback` | Validate state, exchange the code, and persist the connection |
| `GET` | `/api/v1/integrations/google/connections` | List the current user's non-secret connection metadata |
| `DELETE` | `/api/v1/integrations/google/connections/{connection_id}` | Revoke the current user's connection |

Connection lookup and disconnection are owner-scoped. Refresh and access tokens are
encrypted at rest; connection responses never return credentials. Disconnect marks
the local connection revoked before attempting best-effort revocation at Google.

The request-scoped agent registry exposes these Google tools for the authenticated
Autobot user:

- **Gmail:** `search_emails`, `get_email`, `get_email_thread`, `create_email_draft`.
- **Calendar:** `list_calendar_events`, `get_calendar_event`,
  `create_calendar_event`, `update_calendar_event`, `delete_calendar_event`.
- **Sheets:** `list_spreadsheets`, `get_spreadsheet_metadata`,
  `read_sheet_range`, `search_sheet_data`, `write_sheet_range`.

Search/read operations execute without an approval prompt. Draft creation, Calendar
event creation/update/deletion, and Sheets range writes are registered as
`WRITE + HUMAN`; the approval engine must approve the exact persisted arguments
before the tool is invoked. Gmail sending is deliberately not exposed: creating a
draft does not send an email.

List operations expose Google page tokens so the agent can continue through large
mailboxes, calendars, and spreadsheet collections. The default Workspace consent
requests Gmail read/compose, Calendar read/owned-event write, Drive spreadsheet
metadata read, and Sheets read/write scopes. Existing
connections that lack the Sheets write scope must reconnect and grant it before
`write_sheet_range` can execute. OAuth consent, API enablement, and Google app
verification/testing status depend on the external Google Cloud project and are
not established by mocked CI tests.

## Current Scope and Limitations

- **Authentication is enabled.** Protected routes validate JWT bearer tokens and
  enforce user ownership. The development token-issuance flow is not suitable for
  production identity or public deployment. The health endpoint is intentionally
  public.
- **Approval and chat APIs are integrated.** The authenticated chat endpoint
  persists owner-scoped conversations, supports the optional `Idempotency-Key`
  header, and returns pending approval metadata. The frontend retrieves persisted
  conversation history through `GET /api/v1/chat/{conversation_id}`.
- **Google Workspace operations are backend-integrated.** Authenticated OAuth connection management and per-user Gmail, Calendar, and Sheets tools are available to the agent. The Streamlit connection-management UX remains a separate frontend task.
- **No frontend database access.** The Streamlit application communicates only
  through the HTTP API. Persistence and lifecycle policy remain backend-owned.
- **No automatic retries or crash recovery for an approval in `executing`.**
  Ambiguous external outcomes remain in `requires_reconciliation` (or `executing`
  if recording reconciliation itself failed) and must not be retried blindly.

For chat request/response fields and conversation ownership, see
`backend/app/api/routes/chat.py` and the generated OpenAPI schema at `/openapi.json`.
