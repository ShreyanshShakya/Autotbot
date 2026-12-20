# Approval Engine: Application Service and Execution Coordination (M1.2C)

M1.2C adds the application layer on top of the M1.2A approval domain models and the
M1.2B SQLite repositories. It provides two components:

- `ApprovalService` (`backend/app/approval/service.py`) — creates, retrieves, lists,
  decides, and expires approval requests.
- `ExecutionCoordinator` (`backend/app/approval/execution.py`) — revalidates an approved
  request, claims it atomically, executes its tool exactly once, and persists the outcome.

M1.2C intentionally stops before HTTP routes, an approval inbox UI, or orchestrator
integration. Those integration points belong to M1.2D.

## Responsibilities

| Component | Responsibility |
|-----------|----------------|
| `ApprovalService` | Validate tool metadata and arguments, persist `PENDING` requests with trusted permission metadata, list pending requests deterministically, approve/reject, expire due requests, propagate actor/audit context. |
| `ExecutionCoordinator` | Re-resolve the tool, revalidate policy metadata and stored arguments, enforce expiry, atomically claim an `APPROVED` request, execute the tool outside any DB transaction, and persist `COMPLETED`, `FAILED`, or `REQUIRES_RECONCILIATION`. |
| `ApprovalRepository` / `ExecutionRepository` | Own all lifecycle SQL and transactions. Service and coordinator delegate state changes to these repositories; they do not duplicate persistence logic. |
| `ToolRegistry` / `BaseTool` | Authoritative source of tool names, permission/approval metadata, schemas, and argument validation. |
| `AuditRepository` | Append-only audit trail. Creation, decision, expiry, claim, and outcome events are written in the same transaction as the corresponding state change. |

### `ApprovalService`

- `create(tool_name, arguments, ...)` resolves the tool from `ToolRegistry`, verifies that
  its declared permission and approval metadata agree with its schema, applies the
  conservative permission policy, validates JSON-compatible arguments through
  `ApprovalRequest` freezing and `BaseTool.validate_arguments`, and persists a `PENDING`
  request plus its `created` audit event atomically.
- The creation audit event records trusted `permission` and `approval_requirement` values
  taken from the registered tool. Caller-supplied `details` can add context, but cannot
  override those fields, `tool_name`, or sensitive-value redaction.
- `get_by_id` retrieves a request or returns `None`.
- `list_pending` first expires due `PENDING` requests (`expire_due`, with optional audit
  actor), then returns unexpired pending requests ordered by `created_at ASC,
  approval_id ASC`. Pagination is validated (`limit >= 1`, `offset >= 0`).
- `approve` and `reject` read the current state, expire a due `PENDING` request first
  (persisting `EXPIRED` plus audit and then raising `ApprovalExpiredError`), and otherwise
  perform a conditional transition guarded by status and expiry.
- `expire` transitions a due `PENDING` request to `EXPIRED`; `expire_due` bulk-expires all
  due pending requests. Both are caller-driven operations.

### `ExecutionCoordinator`

`execute(approval_id, actor=..., now=..., details=...)` runs these steps in order:

1. Normalize `now` to naive UTC and load the request. A missing request raises
   `ApprovalNotFoundError`.
2. Check state and expiry before touching the tool:
   - `APPROVED` and unexpired: continue.
   - `APPROVED` but at/after `expires_at`: raise `ApprovalExpiredError` without claiming.
   - `EXECUTING`: raise `ConflictError` (`already executing`).
   - `EXPIRED`: raise `ApprovalExpiredError`.
   - `PENDING` and due: persist `EXPIRED` with the caller's actor/details and raise
     `ApprovalExpiredError`.
   - Any other state: raise `InvalidStateTransitionError`.
3. Resolve the tool again from `ToolRegistry` (`ToolNotFoundError` when removed) and
   revalidate its schema, permission, and approval metadata. The request must still require
   human approval, and the permission/approval values captured on the `created` audit
   event must still match the registered tool.
4. Revalidate the persisted arguments against the tool's current schema. The validated
   result must serialize canonically to the same value that was persisted; otherwise the
   schema changed and execution is refused (`ValidationError`). The arguments passed to
   `tool.execute()` are always the revalidated persisted arguments, never caller input.
5. Atomically claim the request via `ExecutionRepository.claim`. The claim updates the
   approval row to `EXECUTING`, creates the `execution_records` row, and appends the
   `execution_claimed` audit event in one `BEGIN IMMEDIATE` transaction.
6. Only after the claim transaction commits, invoke `tool.execute(validated_arguments)`.
   No database transaction or connection is held while the tool runs.
7. Persist the outcome in a repository transaction that updates both the approval row and
   the execution record row and appends the matching audit event.

## Lifecycle

```
PENDING ──approve──▶ APPROVED ──claim──▶ EXECUTING ──success──▶ COMPLETED
   │                                           ├────confirmed failure──▶ FAILED
   ├──reject──▶ REJECTED                       └────uncertain outcome───▶ REQUIRES_RECONCILIATION
   └──expire──▶ EXPIRED
```

- `PENDING -> EXPIRED` is allowed only when `expires_at <= now`. It is triggered by
  `expire`, `expire_due`, `list_pending` (bulk expiry), due `approve`/`reject`, or the
  coordinator's pre-check for a due pending request.
- `APPROVED -> EXECUTING` is allowed by `ExecutionRepository.claim` only while unexpired.
  An approved request that passes its expiry is rejected at claim time; the state machine
  has no `APPROVED -> EXPIRED` transition, so its status stays `APPROVED` but it can never
  be claimed.
- `EXECUTING -> COMPLETED | FAILED | REQUIRES_RECONCILIATION` are the only forward paths.
- `COMPLETED`, `FAILED`, `REJECTED`, `EXPIRED`, and `REQUIRES_RECONCILIATION` are terminal.
- `EXECUTING` is never treated as available for a new claim.

## Permission Policy and Revalidation

The M1.1 conservative policy is preserved exactly:

- Only `ToolPermission.READ` combined with `ToolApproval.NONE` is auto-executing.
- Every other combination (`READ + HUMAN/AUTO`, `WRITE + any`, `ADMIN + any`) requires
  human approval. `ApprovalService.create` refuses tools that auto-execute with
  `ToolPolicyError`.
- `ApprovalService.create` rejects caller-supplied `permission` or
  `approval_requirement` metadata that does not match the registered tool.

At execution time the coordinator is deliberately stricter than creation time:

- The tool must still exist in the registry and its name, schema, permission, and approval
  metadata must remain internally consistent.
- The current policy must still classify the tool as requiring human approval.
- The trusted permission snapshot written to the `created` audit event must still match
  the current registered metadata. Missing, malformed, or drifted metadata raises
  `ToolPolicyError` before any claim or side effect.
- The persisted arguments must pass `BaseTool.validate_arguments` with the current schema
  and validate to the same canonical JSON value. A schema type, default, required-field,
  or enum change that alters validation is rejected with `ValidationError`.

## Claims and Transaction Boundaries

- Lifecycle operations in `ApprovalRepository` and `ExecutionRepository` each use a
  single SQLite `BEGIN IMMEDIATE` transaction. `ExecutionCoordinator` never wraps a tool
  call in a database transaction.
- `ExecutionRepository.claim` guards the update with both `approval_status = 'approved'`
  and `(expires_at IS NULL OR expires_at > ?)`, inserts the execution record, and appends
  the `execution_claimed` audit event in the same transaction. The SQLite write lock
  serializes competing claims; at most one succeeds.
- If claim persistence fails (for example, an audit insert failure), the transaction rolls
  back: the approval stays `APPROVED`, no execution record exists, the tool is not
  invoked, and the caller may retry.
- Concurrent execution attempts observe either `ConflictError` (`already executing`) or
  the single winning execution; the fake-tool invocation counter proves the tool is called
  once.
- Completion, confirmed failure, and reconciliation each update `approval_requests`,
  `execution_records`, and `audit_events` in one transaction, so the two lifecycle tables
  cannot diverge on commit.

## Failure Versus Reconciliation

| Situation | Persisted state | Raised error |
|-----------|-----------------|--------------|
| Validation, policy, tool lookup, state, or expiry failure before claim | Request unchanged (except due pending expiry) | Specific error (`ToolNotFoundError`, `ToolPolicyError`, `ValidationError`, `InvalidStateTransitionError`, `ConflictError`, `ApprovalExpiredError`) |
| Claim persistence failure | Remains `APPROVED`; no execution record | `PersistenceError` |
| Confirmed tool failure: `ToolError` raised, or `ToolResult(success=False)` returned | `FAILED` with sanitized error, `executed_at`, audit `failed` | `ExecutionError`; no retry |
| Unexpected exception from `tool.execute()`, unrecognized return type, or successful result that cannot be serialized | `REQUIRES_RECONCILIATION` with sanitized error/notes, audit `reconciliation_required` | `ReconciliationRequiredError` with `details["recorded"] is True`; no retry |
| Successful tool result, but persisting `COMPLETED` fails | Attempts to persist `REQUIRES_RECONCILIATION`; if that succeeds, state is `REQUIRES_RECONCILIATION`; if it also fails, state remains `EXECUTING` | `ReconciliationRequiredError` with `recorded` `True` or `False`; no retry |
| Confirmed failure but persisting `FAILED` fails | Rolled back; state remains `EXECUTING` | `PersistenceError`; no retry |

- Confirmed failures are outcomes the tool explicitly reported; they are persisted as
  `FAILED` and surfaced as `ExecutionError`.
- Ambiguous outcomes may have caused external side effects. They are never retried
  automatically. When persistence works, the request is moved to the terminal
  `REQUIRES_RECONCILIATION` state with notes; when persistence itself fails, the caller
  receives `ReconciliationRequiredError(recorded=False)` while the row remains
  `EXECUTING`.
- A failed or reconciled request cannot be re-executed by the coordinator. A retry after
  a terminal failure requires a new approval request.

## Restart Behavior

All approval and execution state, including arguments, results, errors, reconciliation
notes, and append-only audit events, is persisted in SQLite:

- `COMPLETED`, `FAILED`, `REJECTED`, `EXPIRED`, and `REQUIRES_RECONCILIATION` remain
  terminal across restarts; calling `execute` again raises `InvalidStateTransitionError`
  and does not invoke the tool.
- `EXECUTING` rows are never automatically reclaimed or retried after a restart. A new
  `execute` call raises `ConflictError`. If a process crashed or was cancelled between
  the claim commit and outcome persistence, an operator must verify external side effects
  and record reconciliation explicitly (for example with
  `ExecutionRepository.requires_reconciliation` on the `EXECUTING` row); there is no
  automatic recovery worker in M1.2C.
- Audit order, actors, and redacted details survive reopening the database.

## Caller-Driven Expiry

There is no background scheduler or timer in M1.2C. Callers supply `now` (defaulting to
current naive UTC) when invoking service or coordinator operations:

- `expire_due` bulk-expires all due pending requests.
- `list_pending` calls `expire_due` before listing.
- `approve`/`reject` expire a due pending request before rejecting the decision.
- `execute` expires a due pending request and raises before any tool work; an expired
  approved request is refused before claim.
- `ExecutionRepository.claim` enforces expiry again inside its transaction and SQL
  predicate, closing the race where a request expires between coordinator pre-check and
  claim.
- A request without `expires_at` never expires. A request expires at the boundary
  `expires_at <= now`.

## Diagnostics and Error Safety

- Errors use the existing hierarchy: `ApprovalError` base; `ConflictError` (and
  `ApprovalExpiredError` subclass) for state conflicts/expiry; `ToolPolicyError` for
  permission/metadata policy; `InvalidStateTransitionError`; `ApprovalNotFoundError`;
  `ToolNotFoundError`; `ValidationError`; `ExecutionError`; `ReconciliationRequiredError`;
  and `PersistenceError` for storage failures.
- Repository errors never expose raw SQLite messages; provider/SQLite exception text is
  not copied into raised messages or audit records.
- Tool failure and reconciliation diagnostics are sanitized before persistence and error
  creation: control characters and excess whitespace are normalized, bearer/basic
  credentials, URL userinfo, and `password`/`secret`/`token`/`api_key`-style assignments
  are redacted, and messages are bounded to 500 characters.
- Audit detail keys matching sensitive markers are already redacted by the M1.2A
  `AuditEvent` validator. Actor values are audit labels supplied by callers.

## Limitations

- `actor` is a caller-supplied label, not an authenticated identity.
- There is no background expiry scheduler, retry worker, or reconciliation process.
- Expiry is checked before claim and inside the claim transaction; a long-running tool
  that starts before expiry is not interrupted if the request expires during execution.
- Cancellation (`asyncio.CancelledError`) or process loss during `tool.execute()` leaves
  the request `EXECUTING`; no automatic retry occurs.
- The in-process registry is not locked against concurrent tool replacement between
  revalidation and claim; the claim itself still guarantees at most one execution.
- The diagnostic sanitizer is pattern-based best-effort redaction, not full data-loss
  prevention or PII detection.
- Concurrency guarantees rely on SQLite write serialization for a single database; this
  is not a distributed execution lock.

## Deferred to M1.2D

M1.2C does not add API routes or schemas, request authentication/authorization, an
approval inbox UI, or orchestrator integration. M1.2D should expose and call
`ApprovalService` and `ExecutionCoordinator` rather than reimplementing policy,
validation, claiming, or persistence, and must not bypass the coordinator's revalidation
and atomic claim.
