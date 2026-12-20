# Approval Engine: Application Service and Execution Coordination (M1.2C)

M1.2C adds the application layer on top of the M1.2A approval domain models and the
M1.2B SQLite repositories. It provides two components:

- `ApprovalService` (`backend/app/approval/service.py`) — creates, retrieves, lists,
  decides, and expires approval requests.
- `ExecutionCoordinator` (`backend/app/approval/execution.py`) — revalidates an approved
  request, enforces expiry, claims it atomically, executes its tool exactly once, and
  persists the outcome.

M1.2C intentionally stops before HTTP routes, an approval inbox UI, or orchestrator
integration. Those integration points belong to M1.2D.

## Responsibilities

| Component | Responsibility |
|-----------|----------------|
| `ApprovalService` | Validate tool metadata and arguments, persist `PENDING` requests with trusted permission metadata, list pending requests deterministically, approve/reject, expire due requests, propagate actor/audit context. |
| `ExecutionCoordinator` | Re-resolve the tool and capture a registry generation/identity snapshot, revalidate policy metadata and stored arguments, enforce expiry, atomically claim an `APPROVED` request, recheck the validated snapshot immediately before invocation, execute the tool outside any DB transaction, and persist `COMPLETED`, `FAILED`, or `REQUIRES_RECONCILIATION`. |
| `ApprovalRepository` / `ExecutionRepository` | Own all lifecycle SQL and transactions. Service and coordinator delegate state changes to these repositories; they do not duplicate persistence logic. |
| `ToolRegistry` / `BaseTool` | Authoritative source of tool names, permission/approval metadata, schemas, argument validation, and registry generation. `BaseTool` documents the confirmed versus ambiguous failure contract. |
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
- `get_by_id` is an optional read-only lookup: it returns the request or `None` when the
  identifier is absent and never raises `ApprovalNotFoundError`. Operations that require
  an existing request (`approve`, `reject`, `expire`, and coordinator `execute`) raise
  `ApprovalNotFoundError` instead. M1.2D HTTP adapters should map that exception to
  HTTP 404 without changing the service contract; no HTTP routes exist in M1.2C.
- `list_pending` first expires due `PENDING` requests (`expire_due`, with optional audit
  actor), then returns unexpired pending requests ordered by `created_at ASC,
  approval_id ASC`. Pagination is validated (`limit >= 1`, `offset >= 0`).
- `approve` and `reject` load the current state (raising `ApprovalNotFoundError` when
  absent), expire a due `PENDING` request first (persisting `EXPIRED` plus audit and then
  raising `ApprovalExpiredError`), and otherwise perform a conditional transition guarded
  by status and expiry.
- `expire` transitions a due `PENDING` or `APPROVED` request to `EXPIRED`. The conditional
  status/expiry update and its `expired` audit event commit in one `BEGIN IMMEDIATE`
  transaction. A repeated call on an already expired request raises
  `ApprovalExpiredError` without changing state or appending another audit event.
  `expire_due` preserves the existing bulk behavior and expires all due pending requests.
  Both operations are caller-driven.

### `ExecutionCoordinator`

`execute(approval_id, actor=..., now=..., details=...)` runs these steps in order:

1. Normalize `now` to naive UTC and load the request. A missing request raises
   `ApprovalNotFoundError`; the optional `get_by_id` lookup is left unchanged.
2. Check state and expiry before touching the tool:
   - `APPROVED` and unexpired: continue.
   - `APPROVED` but at/after `expires_at`: atomically persist `EXPIRED` with the caller's
     actor/details and audit event, then raise `ApprovalExpiredError`. If another caller
     already persisted expiry, no duplicate audit is written.
   - `EXECUTING`: raise `ConflictError` (`already executing`).
   - `EXPIRED`: raise `ApprovalExpiredError`.
   - `PENDING` and due: persist `EXPIRED` with the caller's actor/details and raise
     `ApprovalExpiredError`.
   - Any other state: raise `InvalidStateTransitionError`.
3. Resolve the tool again from `ToolRegistry` (`ToolNotFoundError` when removed), capture
   its generation and identity, and revalidate its schema, permission, and approval
   metadata. The request must still require human approval, and the permission/approval
   values captured on the `created` audit event must still match the registered tool.
   Registry mutation during the validation audit lookup raises `ToolPolicyError`
   (`reason=registry_changed`) before any claim or side effect.
4. Revalidate the persisted arguments against the tool's current schema. The validated
   result must serialize canonically to the same value that was persisted; otherwise the
   schema changed and execution is refused (`ValidationError`). The arguments passed to
   `tool.execute()` are always the revalidated persisted arguments, never caller input.
5. Recheck the registry generation/identity and tool definition snapshot, then atomically
   claim the request via `ExecutionRepository.claim`. The claim updates the approval row
   to `EXECUTING`, creates the `execution_records` row, and appends the
   `execution_claimed` audit event in one `BEGIN IMMEDIATE` transaction.
6. Only after the claim transaction commits, recheck the registry generation/identity and
   the tool's current permission, approval, schema, and argument validation without
   holding a database transaction. If a removal, replacement, permission change, or schema
   change occurred during the claim await, the tool is not invoked; the coordinator
   persists `REQUIRES_RECONCILIATION` with a sanitized diagnostic and raises
   `ReconciliationRequiredError`.
7. When the snapshot is unchanged, invoke `tool.execute(validated_arguments)`. No database
   transaction or connection is held while the tool runs; registry and definition checks
   are synchronous in-process operations with no I/O.
8. Persist the outcome in a repository transaction that updates both the approval row and
   the execution record row and appends the matching audit event.

## Lifecycle

```
PENDING ──approve──▶ APPROVED ──claim──▶ EXECUTING ──success──▶ COMPLETED
   │                    │                      ├──confirmed failure──▶ FAILED
   │                    │                      └──uncertain outcome──▶ REQUIRES_RECONCILIATION
   ├──reject──▶ REJECTED
   └──expire──▶ EXPIRED ◀──expire── APPROVED
```

- `PENDING -> EXPIRED` is allowed only when `expires_at <= now`. It is triggered by
  `expire`, `expire_due`, `list_pending` (bulk expiry), due `approve`/`reject`, or the
  coordinator's pre-check for a due pending request.
- `APPROVED -> EXPIRED` is allowed only when `expires_at <= now`. The transition and its
  `expired` audit event commit atomically in the same conditional transaction. It is
  triggered by `ApprovalService.expire` and by the coordinator's pre-check for a due
  approved request, which persists expiry before raising `ApprovalExpiredError`.
- `APPROVED -> EXECUTING` is allowed by `ExecutionRepository.claim` only while status is
  `approved` and the request is unexpired. `claim` independently enforces state and
  `expires_at <= now`, so a race between expiry and execution is resolved by SQLite write
  serialization: either expiry wins (`EXPIRED`, expiry audit, no execution record) or
  claim wins (`EXECUTING`, claim audit, expiry cannot overwrite it). Repeated expiry is
  safe and does not add duplicate audit events.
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
- Registry removal, replacement, or any mutation increments `ToolRegistry.generation`;
  the coordinator checks both generation and captured tool identity. Tool metadata or
  schema changes are revalidated after claim and immediately before invocation.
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
  call or registry access in a database transaction.
- `ApprovalRepository.expire` guards the update by current status (`pending` or `approved`),
  `expires_at IS NOT NULL`, and `expires_at <= now`, and appends the `expired` audit event
  in the same transaction. An audit failure rolls back the transition.
- `ExecutionRepository.claim` guards the update with both `approval_status = 'approved'`
  and `(expires_at IS NULL OR expires_at > ?)`, inserts the execution record, and appends
  the `execution_claimed` audit event in the same transaction. The SQLite write lock
  serializes competing claims and concurrent expiry; at most one transition succeeds.
- If claim persistence fails (for example, an audit insert failure), the transaction rolls
  back: the approval stays `APPROVED`, no execution record exists, the tool is not
  invoked, and the caller may retry.
- Concurrent execution attempts observe either `ConflictError` (`already executing`) or
  the single winning execution; the fake-tool invocation counter proves the tool is called
  once. A concurrent expiry/execution race has exactly one winner and matching audit
  transition.
- Completion, confirmed failure, and reconciliation each update `approval_requests`,
  `execution_records`, and `audit_events` in one transaction, so the two lifecycle tables
  cannot diverge on commit.

## Failure Versus Reconciliation

| Situation | Persisted state | Raised error |
|-----------|-----------------|--------------|
| Validation, policy, tool lookup, state, or expiry failure before claim | Request unchanged (except due pending/approved expiry, which is persisted) | Specific error (`ToolNotFoundError`, `ToolPolicyError`, `ValidationError`, `InvalidStateTransitionError`, `ConflictError`, `ApprovalExpiredError`) |
| Registry mutation during validation or before claim | Remains `APPROVED`; no execution record | `ToolPolicyError` (`reason=registry_changed`) |
| Claim persistence failure | Remains `APPROVED`; no execution record | `PersistenceError` |
| Registry removal/replacement or tool permission/schema change detected after claim, before invocation | `REQUIRES_RECONCILIATION` with sanitized error/notes, audit `reconciliation_required`; tool not invoked | `ReconciliationRequiredError` with `details["recorded"] is True`; no retry |
| Confirmed no-side-effect failure: `ConfirmedNoSideEffectError` raised, or `ToolResult(success=False, confirmed_no_side_effect=True)` returned | `FAILED` with sanitized error, `executed_at`, audit `failed` | `ExecutionError`; no retry |
| Generic `ToolError` raised, including timeouts/connection/parsing failures | `REQUIRES_RECONCILIATION` with sanitized error/notes, audit `reconciliation_required` | `ReconciliationRequiredError` with `recorded` `True`; no retry |
| Unexpected exception from `tool.execute()`, unconfirmed `ToolResult(success=False)`, unrecognized return type, or successful result that cannot be serialized | `REQUIRES_RECONCILIATION` with sanitized error/notes, audit `reconciliation_required` | `ReconciliationRequiredError` with `details["recorded"] is True`; no retry |
| Cancellation (`asyncio.CancelledError`) during `tool.execute()` | Attempts to persist `REQUIRES_RECONCILIATION`; if persistence fails, remains `EXECUTING` | Re-raises `asyncio.CancelledError`; no retry |
| Successful tool result, but persisting `COMPLETED` fails | Attempts to persist `REQUIRES_RECONCILIATION`; if that succeeds, state is `REQUIRES_RECONCILIATION`; if it also fails, state remains `EXECUTING` | `ReconciliationRequiredError` with `recorded` `True` or `False`; no retry |
| Confirmed failure but persisting `FAILED` fails | Rolled back; state remains `EXECUTING` | `PersistenceError`; no retry |

- Only an explicit confirmed no-side-effect signal permits a terminal `FAILED` outcome.
  Generic `ToolResult(success=False)` is ambiguous by default unless the tool sets
  `confirmed_no_side_effect=True`, which is rejected when `success=True`.
- `ConfirmedNoSideEffectError` is a narrowly scoped `ToolError` subclass. A generic
  `ToolError` does not imply that no external effect occurred; it, unexpected exceptions,
  timeouts, connection/parsing errors, unknown return types, unconfirmed unsuccessful
  results, and cancellation uncertainty are treated as ambiguous.
- Ambiguous outcomes may have caused external side effects. They are never retried
  automatically, and there are no retry queues or provider idempotency mechanisms. When
  persistence works, the request is moved to the terminal `REQUIRES_RECONCILIATION` state
  with notes; when persistence itself fails, the caller receives
  `ReconciliationRequiredError(recorded=False)` while the row remains `EXECUTING`.
- A failed or reconciled request cannot be re-executed by the coordinator. A retry after
  a terminal failure requires a new approval request.

## Restart Behavior

All approval and execution state, including arguments, results, errors, reconciliation
notes, and append-only audit events, is persisted in SQLite:

- `COMPLETED`, `FAILED`, `REJECTED`, `EXPIRED`, and `REQUIRES_RECONCILIATION` remain
  terminal across restarts; calling `execute` again raises `InvalidStateTransitionError`
  and does not invoke the tool.
- An `EXPIRED` approved request remains `EXPIRED` after reopen, cannot be claimed, and
  repeated expiry does not append another audit event.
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

- `expire_due` bulk-expires all due pending requests (pending behavior preserved).
- `list_pending` calls `expire_due` before listing.
- `approve`/`reject` expire a due pending request before rejecting the decision.
- `expire` atomically transitions a due pending or approved request to `EXPIRED`.
- `execute` persists expiry for a due pending or approved request and raises
  `ApprovalExpiredError` before any tool work; an already expired request is refused
  before claim. The coordinator tolerates a concurrent expiry winner without duplicate
  audit events.
- `ExecutionRepository.claim` independently enforces status and expiry inside its
  transaction and SQL predicate, closing the race where a request expires between the
  coordinator pre-check and claim.
- Concurrent expiry and claim are serialized; exactly one valid outcome wins and its
  audit event reflects the winning transition.
- A request without `expires_at` never expires. A request expires at the boundary
  `expires_at <= now`.

## Diagnostics and Error Safety

- Errors use the existing hierarchy: `ApprovalError` base; `ConflictError` (and
  `ApprovalExpiredError` subclass) for state conflicts/expiry; `ToolPolicyError` for
  permission/metadata policy; `InvalidStateTransitionError`; `ApprovalNotFoundError`;
  `ToolNotFoundError`; `ValidationError`; `ExecutionError`;
  `ReconciliationRequiredError`; and `PersistenceError` for storage failures. Tool
  failures use `ToolError` and its explicit `ConfirmedNoSideEffectError` subclass.
- `ApprovalService.get_by_id()` returns `None` for a missing request, while mutation
  operations and coordinator `execute` raise `ApprovalNotFoundError`. M1.2D HTTP adapters
  should map `ApprovalNotFoundError` to HTTP 404.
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
- `expire_due` bulk expiry remains pending-only; due approved requests expire through
  `expire` or the coordinator pre-check and claim enforcement.
- Expiry is checked before claim and inside the claim transaction; a long-running tool
  that starts before expiry is not interrupted if the request expires during execution.
- Cancellation lingers only if reconciliation persistence fails; process loss during
  `tool.execute()` leaves the request `EXECUTING` and no automatic retry occurs.
- Registry generation/identity and post-claim definition revalidation prevent a removed,
  replaced, or mutated tool from executing in the supported single-event-loop process.
  They are not a cross-process registry lock, and a tool can still change external state
  after its own `execute()` begins.
- The diagnostic sanitizer is pattern-based best-effort redaction, not full data-loss
  prevention or PII detection.
- Concurrency guarantees rely on SQLite write serialization for a single database; this
  is not a distributed execution lock.

## Deferred to M1.2D

M1.2C does not add API routes or schemas, request authentication/authorization, an
approval inbox UI, or orchestrator integration. M1.2D should expose and call
`ApprovalService` and `ExecutionCoordinator` rather than reimplementing policy,
validation, claiming, or persistence, and must not bypass the coordinator's revalidation
and atomic claim. Preserve `ApprovalService.get_by_id()` returning `None` for optional
lookups and map `ApprovalNotFoundError` from operations requiring an existing request
(including coordinator `execute`) to HTTP 404.
