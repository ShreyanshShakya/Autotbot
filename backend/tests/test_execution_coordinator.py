"""Tests for safe approved tool execution coordination."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.approval.execution import (
    ExecutionCoordinator,
    _permission_snapshot,
    _sanitize_diagnostic,
)
from app.approval.models import (
    ApprovalRequest,
    ApprovalStatus,
    ExecutionStatus,
)
from app.approval.service import ApprovalService
from app.core.config import Settings
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ConfirmedNoSideEffectError,
    ConflictError,
    ExecutionError,
    InvalidStateTransitionError,
    ReconciliationRequiredError,
    ToolError,
    ToolNotFoundError,
    ToolPolicyError,
    ValidationError,
)
from app.database import Database, PersistenceError
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditEventRecord, AuditRepository
from app.repositories.execution_repository import ExecutionRepository
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)
from app.tools.registry import ToolRegistry

BASE_TIME = datetime(2026, 7, 1, 9, 0, 0)


@pytest.fixture
async def database(tmp_path: Path) -> AsyncGenerator[Database, None]:
    """Create an initialized temporary database."""
    db = Database(tmp_path / "execution-coordinator.db")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


def _default_schema_arguments() -> dict[str, ToolArgumentSchema]:
    return {
        "title": ToolArgumentSchema(type="string", description="Title", required=True),
        "priority": ToolArgumentSchema(type="string", description="Priority", default="normal"),
    }


class FakeApprovalTool(BaseTool):
    """Approval-gated fake tool that counts invocations and allows behavior injection."""

    def __init__(
        self,
        name: str = "write_note",
        *,
        permission: ToolPermission = ToolPermission.WRITE,
        approval: ToolApproval = ToolApproval.HUMAN,
        schema_arguments: dict[str, ToolArgumentSchema] | None = None,
        schema_permission: ToolPermission | None = None,
        schema_approval: ToolApproval | None = None,
    ) -> None:
        self._name = name
        self._permission = permission
        self._approval = approval
        self.schema_arguments = (
            schema_arguments if schema_arguments is not None else _default_schema_arguments()
        )
        self._schema_permission = schema_permission
        self._schema_approval = schema_approval
        self.invocations = 0
        self.calls: list[dict[str, Any]] = []
        self.result_data: Any = {"note_id": "note-1", "status": "created"}
        self.execute_impl: Callable[[dict[str, Any]], Awaitable[Any]] | None = None
        self.execution_hook: Callable[[dict[str, Any]], Awaitable[None]] | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Write a note"

    @property
    def permission(self) -> ToolPermission:
        return self._permission

    @property
    def approval(self) -> ToolApproval:
        return self._approval

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments=self.schema_arguments,
            permission=(
                self._schema_permission if self._schema_permission is not None else self.permission
            ),
            approval=(
                self._schema_approval if self._schema_approval is not None else self.approval
            ),
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations += 1
        self.calls.append(arguments)
        if self.execution_hook is not None:
            await self.execution_hook(arguments)
        if self.execute_impl is not None:
            return cast(ToolResult, await self.execute_impl(arguments))
        return ToolResult(success=True, data=self.result_data)


@dataclass
class Harness:
    """Application and persistence components wired to a real database."""

    database: Database
    tool: FakeApprovalTool
    registry: ToolRegistry
    approvals: ApprovalRepository
    executions: ExecutionRepository
    audits: AuditRepository
    service: ApprovalService
    coordinator: ExecutionCoordinator


def _harness(database: Database, tool: FakeApprovalTool | None = None) -> Harness:
    active_tool = tool if tool is not None else FakeApprovalTool()
    registry = ToolRegistry()
    registry.register(active_tool)
    approvals = ApprovalRepository(database)
    executions = ExecutionRepository(database)
    audits = AuditRepository(database)
    service = ApprovalService(approvals, registry)
    coordinator = ExecutionCoordinator(approvals, executions, audits, registry)
    return Harness(
        database=database,
        tool=active_tool,
        registry=registry,
        approvals=approvals,
        executions=executions,
        audits=audits,
        service=service,
        coordinator=coordinator,
    )


async def _approved(
    harness: Harness,
    *,
    arguments: Mapping[str, Any] | None = None,
    now: datetime = BASE_TIME,
    expires_at: datetime | None = None,
) -> ApprovalRequest:
    created = await harness.service.create(
        "write_note",
        arguments if arguments is not None else {"title": "Plan"},
        actor="requester",
        now=now,
        expires_at=expires_at,
    )
    return await harness.service.approve(
        created.id,
        actor="reviewer",
        now=now + timedelta(seconds=1),
    )


async def _audit_trigger(database: Database, name: str, condition: str) -> None:
    async with database.connection() as connection:
        await connection.execute(
            f"""
            CREATE TRIGGER {name}
            BEFORE INSERT ON audit_events
            WHEN {condition}
            BEGIN
                SELECT RAISE(ABORT, 'simulated audit write failure');
            END
            """
        )


async def _drop_trigger(database: Database, name: str) -> None:
    async with database.connection() as connection:
        await connection.execute(f"DROP TRIGGER {name}")


def _event(event_type: str, details: dict[str, Any] | None) -> AuditEventRecord:
    return AuditEventRecord(
        id=f"{abs(hash((event_type, repr(details)))) % (16**16):016x}",
        approval_request_id="0123456789abcdef",
        event_type=event_type,
        details=details,
        created_at=BASE_TIME,
    )


class TestDiagnosticsAndPermissionSnapshot:
    """Diagnostic sanitization and persisted permission metadata parsing."""

    def test_sanitize_diagnostic_redacts_credentials_and_normalizes_text(self) -> None:
        raw = (
            "  provider\x00 failure\tpassword=hunter2 token: abc "
            "Authorization: Bearer secret123 basic dXNlcjpwYXNz "
            "https://user:pass@example.com/path?api_key=querysecret  "
        )

        cleaned = _sanitize_diagnostic(raw)

        assert "\x00" not in cleaned
        assert "hunter2" not in cleaned
        assert "secret123" not in cleaned
        assert "dXNlcjpwYXNz" not in cleaned
        assert "user:pass" not in cleaned
        assert "querysecret" not in cleaned
        assert "[REDACTED]" in cleaned
        assert cleaned.startswith("provider failure")

    def test_sanitize_diagnostic_truncates_and_handles_empty_text(self) -> None:
        assert _sanitize_diagnostic("   \n\t  ") == ""
        truncated = _sanitize_diagnostic("a" * 600)
        assert len(truncated) == 500
        assert truncated.endswith("...")
        assert _sanitize_diagnostic("safe message") == "safe message"

    def test_permission_snapshot_reads_creation_metadata(self) -> None:
        events = [
            _event("approved", None),
            _event("created", {"permission": "write", "approval_requirement": "human"}),
        ]
        permission, approval = _permission_snapshot(events, "write_note")
        assert permission == ToolPermission.WRITE
        assert approval == ToolApproval.HUMAN

    def test_tool_result_requires_explicit_confirmation_for_no_side_effect(self) -> None:
        assert ToolResult(success=False, error="failed").confirmed_no_side_effect is False
        confirmed = ToolResult(success=False, error="failed", confirmed_no_side_effect=True)
        assert confirmed.confirmed_no_side_effect is True
        with pytest.raises(PydanticValidationError, match="confirmed_no_side_effect"):
            ToolResult(success=True, confirmed_no_side_effect=True)

    @pytest.mark.parametrize(
        ("events", "message", "reason"),
        [
            ([], "no creation audit metadata", "metadata_missing"),
            ([_event("approved", None)], "no creation audit metadata", "metadata_missing"),
            ([_event("created", None)], "missing or invalid", "metadata_invalid"),
            ([_event("created", {})], "lacks persisted permission metadata", "metadata_missing"),
            (
                [_event("created", {"permission": "write"})],
                "missing or invalid",
                "metadata_invalid",
            ),
            (
                [_event("created", {"permission": 5, "approval_requirement": "human"})],
                "missing or invalid",
                "metadata_invalid",
            ),
            (
                [_event("created", {"permission": "root", "approval_requirement": "human"})],
                "metadata is invalid",
                "metadata_invalid",
            ),
        ],
    )
    def test_permission_snapshot_rejects_invalid_metadata(
        self,
        events: list[AuditEventRecord],
        message: str,
        reason: str,
    ) -> None:
        with pytest.raises(ToolPolicyError, match=message) as exc:
            _permission_snapshot(events, "write_note")
        assert exc.value.details["reason"] == reason


class TestSuccessfulExecution:
    """Approved execution persists canonical arguments, result, and audit outside a transaction."""

    async def test_execute_success_runs_tool_outside_transaction_and_persists_result(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        created = await harness.service.create(
            "write_note",
            {"title": "Plan"},
            actor="requester",
            now=BASE_TIME,
        )
        approved = await harness.service.approve(
            created.id,
            actor="reviewer",
            now=BASE_TIME + timedelta(seconds=1),
        )
        assert approved.status == ApprovalStatus.APPROVED
        observations: dict[str, Any] = {}

        async def observe(arguments: dict[str, Any]) -> None:
            observations["arguments"] = dict(arguments)
            observations["active_connection"] = database._active_connection.get()
            loaded = await ApprovalRepository(database).get_by_id(created.id)
            record = await ExecutionRepository(database).get_execution(created.id)
            observations["approval_status"] = loaded.status if loaded is not None else None
            observations["execution_status"] = record.status if record is not None else None

        harness.tool.execution_hook = observe
        harness.tool.result_data = {"note_id": "n-1", "nested": {"ok": True}, "items": [1, 2]}
        execution_time = BASE_TIME + timedelta(minutes=5)

        completed = await harness.coordinator.execute(
            created.id,
            actor="worker-1",
            now=execution_time,
            details={"worker": "queue-a", "api_key": "secret-key"},
        )

        assert observations == {
            "arguments": {"title": "Plan", "priority": "normal"},
            "active_connection": None,
            "approval_status": ApprovalStatus.EXECUTING,
            "execution_status": ExecutionStatus.EXECUTING,
        }
        assert harness.tool.invocations == 1
        assert harness.tool.calls == [{"title": "Plan", "priority": "normal"}]
        assert completed.status == ApprovalStatus.COMPLETED
        assert completed.execution_result == harness.tool.result_data
        assert completed.execution_error is None
        assert completed.executed_at == execution_time
        assert completed.updated_at == execution_time
        assert dict(completed.arguments) == {"title": "Plan", "priority": "normal"}

        loaded = await harness.approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.COMPLETED
        assert loaded.execution_result == harness.tool.result_data
        record = await harness.executions.get_execution(created.id)
        assert record is not None
        assert record.status == ExecutionStatus.COMPLETED
        assert record.result == harness.tool.result_data
        assert record.completed_at == execution_time
        assert record.started_at == execution_time

        events = await harness.audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "completed",
        ]
        assert events[2].actor == "worker-1"
        assert events[2].previous_status == ApprovalStatus.APPROVED
        assert events[2].new_status == ApprovalStatus.EXECUTING
        assert events[2].details == {
            "tool_name": "write_note",
            "worker": "queue-a",
            "api_key": "[REDACTED]",
        }
        assert events[3].actor == "worker-1"
        assert events[3].previous_status == ApprovalStatus.EXECUTING
        assert events[3].new_status == ApprovalStatus.COMPLETED
        assert events[3].details == {
            "tool_name": "write_note",
            "worker": "queue-a",
            "api_key": "[REDACTED]",
        }

    async def test_execute_success_allows_none_result_and_future_expiry(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(
            harness,
            expires_at=BASE_TIME + timedelta(hours=1),
        )
        harness.tool.result_data = None

        completed = await harness.coordinator.execute(
            approved.id,
            now=BASE_TIME + timedelta(minutes=5),
        )

        assert completed.status == ApprovalStatus.COMPLETED
        assert completed.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None and record.status == ExecutionStatus.COMPLETED
        assert record.result is None


class TestConfirmedFailures:
    """Only explicit no-side-effect failures persist FAILED without retries."""

    async def test_confirmed_no_side_effect_error_is_sanitized_persisted_and_not_retried(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            raise ConfirmedNoSideEffectError(
                "upstream rejected password=hunter2",
                "write_note",
            )

        harness.tool.execute_impl = fail
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ExecutionError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "delivery-secret"},
            )

        assert exc.value.approval_id == approved.id
        assert exc.value.details == {"tool_name": "write_note"}
        assert "password=[REDACTED]" in str(exc.value)
        assert "hunter2" not in str(exc.value)
        assert "delivery-secret" not in str(exc.value)
        assert harness.tool.invocations == 1

        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.FAILED
        assert loaded.execution_error == "upstream rejected password=[REDACTED]"
        assert loaded.execution_result is None
        assert loaded.executed_at == execution_time
        assert loaded.updated_at == execution_time
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.FAILED
        assert record.error == "upstream rejected password=[REDACTED]"
        assert record.completed_at == execution_time
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "failed",
        ]
        assert events[-1].actor == "worker-1"
        assert events[-1].previous_status == ApprovalStatus.EXECUTING
        assert events[-1].new_status == ApprovalStatus.FAILED
        assert events[-1].details == {
            "tool_name": "write_note",
            "api_key": "[REDACTED]",
        }

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1
        assert len(await harness.audits.get_events_by_approval_id(approved.id)) == len(events)

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (None, "Tool reported a confirmed no-side-effect failure"),
            ("   ", "Tool execution failed"),
            ("provider rejected api_key=secret-value", "provider rejected api_key=[REDACTED]"),
        ],
    )
    async def test_confirmed_unsuccessful_tool_result_is_persisted_as_failed(
        self,
        database: Database,
        error: str | None,
        expected: str,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            return ToolResult(
                success=False,
                error=error,
                confirmed_no_side_effect=True,
            )

        harness.tool.execute_impl = fail

        with pytest.raises(ExecutionError) as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details == {"tool_name": "write_note"}
        assert str(exc.value).endswith(f"Tool execution failed: {expected}")
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.FAILED
        assert loaded.execution_error == expected
        assert loaded.execution_result is None
        assert harness.tool.invocations == 1


class TestAmbiguousOutcomes:
    """Ambiguous outcomes persist REQUIRES_RECONCILIATION and never auto-retry."""

    async def test_generic_tool_error_requires_reconciliation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            raise ToolError("upstream failed password=hunter2", "write_note")

        harness.tool.execute_impl = fail
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "delivery-secret"},
            )

        expected_error = (
            "Tool raised ToolError during execution; external outcome is uncertain: "
            "upstream failed password=[REDACTED]"
        )
        assert exc.value.approval_id == approved.id
        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert "hunter2" not in str(exc.value)
        assert "delivery-secret" not in str(exc.value)
        assert harness.tool.invocations == 1

        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == expected_error
        assert loaded.reconciliation_notes == (
            "Verify external side effects before attempting any retry."
        )
        assert loaded.execution_result is None
        assert loaded.executed_at == execution_time
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        assert record.error == expected_error
        assert record.reconciliation_notes == loaded.reconciliation_notes
        assert record.completed_at == execution_time
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "reconciliation_required",
        ]
        assert events[-1].actor == "worker-1"
        assert events[-1].previous_status == ApprovalStatus.EXECUTING
        assert events[-1].new_status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert events[-1].details == {
            "tool_name": "write_note",
            "api_key": "[REDACTED]",
        }
        assert "hunter2" not in str(events[-1].details)

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1
        assert len(await harness.audits.get_events_by_approval_id(approved.id)) == len(events)

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (
                None,
                "Tool reported an unsuccessful result without confirming that no side "
                "effects occurred; outcome is uncertain",
            ),
            ("   ", "Execution outcome is uncertain"),
            ("provider rejected api_key=secret-value", "provider rejected api_key=[REDACTED]"),
        ],
    )
    async def test_unconfirmed_unsuccessful_tool_result_requires_reconciliation(
        self,
        database: Database,
        error: str | None,
        expected: str,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            return ToolResult(success=False, error=error)

        harness.tool.execute_impl = fail
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(approved.id, now=execution_time)

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == expected
        assert loaded.reconciliation_notes == (
            "Verify external side effects before attempting any retry."
        )
        assert loaded.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert events[-1].event_type == "reconciliation_required"

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1

    async def test_cancelled_tool_execution_persists_reconciliation_and_does_not_retry(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        started = asyncio.Event()

        async def wait_until_cancelled(_arguments: dict[str, Any]) -> None:
            started.set()
            await asyncio.Event().wait()

        harness.tool.execution_hook = wait_until_cancelled
        execution_time = BASE_TIME + timedelta(minutes=1)
        task = asyncio.create_task(
            harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "cancellation-secret"},
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)

        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool execution was cancelled; external outcome is uncertain"
        )
        assert loaded.reconciliation_notes == (
            "Verify external side effects before attempting any retry."
        )
        assert loaded.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "reconciliation_required",
        ]
        assert events[-1].details == {
            "tool_name": "write_note",
            "api_key": "[REDACTED]",
        }

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1
        assert len(await harness.audits.get_events_by_approval_id(approved.id)) == len(events)

    async def test_unexpected_tool_exception_requires_reconciliation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def explode(_arguments: dict[str, Any]) -> ToolResult:
            raise RuntimeError("provider stack trace token=raw-secret SELECT * FROM notes")

        harness.tool.execute_impl = explode
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"token": "context-secret"},
            )

        assert exc.value.approval_id == approved.id
        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert "raw-secret" not in str(exc.value)
        assert "SELECT" not in str(exc.value)
        assert "context-secret" not in str(exc.value)
        assert harness.tool.invocations == 1

        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool raised RuntimeError during execution; external outcome is uncertain"
        )
        assert loaded.reconciliation_notes == (
            "Verify external side effects before attempting any retry."
        )
        assert loaded.execution_result is None
        assert loaded.executed_at == execution_time
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        assert record.error == loaded.execution_error
        assert record.reconciliation_notes == loaded.reconciliation_notes
        assert record.completed_at == execution_time
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "reconciliation_required",
        ]
        assert events[-1].actor == "worker-1"
        assert events[-1].previous_status == ApprovalStatus.EXECUTING
        assert events[-1].new_status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert events[-1].details == {
            "tool_name": "write_note",
            "token": "[REDACTED]",
        }
        assert "raw-secret" not in str(events[-1].details)

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1
        assert len(await harness.audits.get_events_by_approval_id(approved.id)) == len(events)

    async def test_unrecognized_result_object_requires_reconciliation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def wrong_type(_arguments: dict[str, Any]) -> Any:
            return {"success": True, "data": {"note_id": "fake"}}

        harness.tool.execute_impl = wrong_type

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool returned an unrecognized result object; outcome is uncertain"
        )
        assert loaded.reconciliation_notes == (
            "Verify external side effects before attempting any retry."
        )
        assert harness.tool.invocations == 1

    async def test_non_serializable_success_result_requires_reconciliation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def bad_result(_arguments: dict[str, Any]) -> ToolResult:
            return ToolResult(success=True, data={"bad": object()})

        harness.tool.execute_impl = bad_result

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool succeeded but returned a result that could not be serialized"
        )
        assert loaded.reconciliation_notes == (
            "The external action may have completed; reconcile manually without automatically "
            "retrying."
        )
        assert loaded.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None and record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        assert harness.tool.invocations == 1
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events][-1] == "reconciliation_required"


class TestPersistenceFailures:
    """Persistence failures at claim, completion, and failure boundaries are safe."""

    async def test_claim_persistence_failure_keeps_approval_retryable_without_side_effects(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        await _audit_trigger(database, "fail_claim_audit", "NEW.event_type = 'execution_claimed'")
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(PersistenceError) as exc:
            await harness.coordinator.execute(approved.id, actor="worker-1", now=execution_time)

        assert "simulated audit write failure" not in str(exc.value)
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED
        assert await harness.executions.get_execution(approved.id) is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved"]

        await _drop_trigger(database, "fail_claim_audit")
        completed = await harness.coordinator.execute(
            approved.id,
            actor="worker-1",
            now=execution_time,
        )
        assert completed.status == ApprovalStatus.COMPLETED
        assert harness.tool.invocations == 1
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "completed",
        ]

    async def test_complete_persistence_failure_marks_reconciliation_when_possible(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        await _audit_trigger(database, "fail_completed_audit", "NEW.event_type = 'completed'")
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "secret-value"},
            )

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert "simulated audit write failure" not in str(exc.value)
        assert "secret-value" not in str(exc.value)
        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool execution completed but its result could not be persisted"
        )
        assert loaded.reconciliation_notes == (
            "The external action may have completed; reconcile manually without automatically "
            "retrying."
        )
        assert loaded.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        assert record.error == loaded.execution_error
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "reconciliation_required",
        ]
        assert events[-1].actor == "worker-1"
        assert "secret-value" not in str(events[-1].details)

    async def test_complete_and_reconciliation_persistence_failure_is_reported_safely(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        await _audit_trigger(
            database,
            "fail_finish_audit",
            "NEW.event_type IN ('completed', 'reconciliation_required')",
        )
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(approved.id, actor="worker-1", now=execution_time)

        assert exc.value.details == {"tool_name": "write_note", "recorded": False}
        assert "could not be persisted for reconciliation" in str(exc.value)
        assert "simulated audit write failure" not in str(exc.value)
        assert isinstance(exc.value.__cause__, PersistenceError)
        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXECUTING
        assert loaded.execution_result is None
        assert loaded.execution_error is None
        assert loaded.reconciliation_notes is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.EXECUTING
        assert record.completed_at is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]

        with pytest.raises(ConflictError, match="already executing"):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1

    async def test_ambiguous_failure_reconciliation_persistence_failure_leaves_executing(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            raise ToolError("connection dropped after request was sent", "write_note")

        harness.tool.execute_impl = fail
        await _audit_trigger(
            database,
            "fail_reconciliation_audit",
            "NEW.event_type = 'reconciliation_required'",
        )
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "secret-value"},
            )

        assert exc.value.details == {"tool_name": "write_note", "recorded": False}
        assert "could not be persisted for reconciliation" in str(exc.value)
        assert "simulated audit write failure" not in str(exc.value)
        assert "secret-value" not in str(exc.value)
        assert isinstance(exc.value.__cause__, PersistenceError)
        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXECUTING
        assert loaded.execution_error is None
        assert loaded.reconciliation_notes is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.EXECUTING
        assert record.completed_at is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]

        with pytest.raises(ConflictError, match="already executing"):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1

    async def test_confirmed_failure_persistence_failure_propagates_persistence_error(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)

        async def fail(_arguments: dict[str, Any]) -> ToolResult:
            raise ConfirmedNoSideEffectError("confirmed upstream rejection", "write_note")

        harness.tool.execute_impl = fail
        await _audit_trigger(database, "fail_failed_audit", "NEW.event_type = 'failed'")
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(PersistenceError) as exc:
            await harness.coordinator.execute(approved.id, actor="worker-1", now=execution_time)

        assert "simulated audit write failure" not in str(exc.value)
        assert harness.tool.invocations == 1
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXECUTING
        assert loaded.execution_error is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None and record.status == ExecutionStatus.EXECUTING
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]

        with pytest.raises(ConflictError, match="already executing"):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 1


class TestStatusAndExpiryGuards:
    """Request state and expiry checks prevent unapproved or late execution."""

    async def test_missing_request_raises_not_found(self, database: Database) -> None:
        harness = _harness(database)
        missing_id = "ffffffffffffffff"
        assert await harness.service.get_by_id(missing_id) is None
        with pytest.raises(ApprovalNotFoundError):
            await harness.coordinator.execute(missing_id)
        assert harness.tool.invocations == 0
        assert await harness.executions.get_execution(missing_id) is None
        assert await harness.audits.get_events_by_approval_id(missing_id) == []

    async def test_pending_request_cannot_execute(self, database: Database) -> None:
        harness = _harness(database)
        created = await harness.service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
        )

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(created.id, now=BASE_TIME + timedelta(seconds=1))

        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.PENDING
        assert await harness.executions.get_execution(created.id) is None

    async def test_due_pending_request_expires_before_execution(self, database: Database) -> None:
        harness = _harness(database)
        expiry = BASE_TIME + timedelta(minutes=1)
        created = await harness.service.create(
            "write_note",
            {"title": "Plan"},
            actor="requester",
            now=BASE_TIME,
            expires_at=expiry,
        )

        with pytest.raises(ApprovalExpiredError, match="has expired") as exc:
            await harness.coordinator.execute(
                created.id,
                actor="worker-1",
                now=expiry,
                details={"reason": "late", "api_key": "secret"},
            )

        assert exc.value.current_status == ApprovalStatus.EXPIRED.value
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        events = await harness.audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[-1].actor == "worker-1"
        assert events[-1].details == {
            "tool_name": "write_note",
            "reason": "late",
            "api_key": "[REDACTED]",
        }

    async def test_expired_status_is_rejected_without_side_effects(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        expiry = BASE_TIME + timedelta(minutes=1)
        created = await harness.service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )
        await harness.service.expire(created.id, actor="sweeper", now=expiry)

        with pytest.raises(ApprovalExpiredError, match="already expired") as exc:
            await harness.coordinator.execute(created.id, now=expiry + timedelta(minutes=1))

        assert exc.value.current_status == ApprovalStatus.EXPIRED.value
        assert harness.tool.invocations == 0
        events = await harness.audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]

    @pytest.mark.parametrize("lateness", [timedelta(0), timedelta(minutes=5)])
    async def test_approved_request_expiring_before_claim_is_persisted_expired(
        self,
        database: Database,
        lateness: timedelta,
    ) -> None:
        harness = _harness(database)
        expiry = BASE_TIME + timedelta(minutes=10)
        approved = await _approved(harness, expires_at=expiry)
        claim_time = expiry + lateness

        with pytest.raises(ApprovalExpiredError, match="has expired") as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=claim_time,
                details={"api_key": "expiry-secret"},
            )

        assert exc.value.current_status == ApprovalStatus.EXPIRED.value
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXPIRED
        assert loaded.executed_at is None
        assert loaded.updated_at == claim_time
        assert await harness.executions.get_execution(approved.id) is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved", "expired"]
        assert events[-1].actor == "worker-1"
        assert events[-1].previous_status == ApprovalStatus.APPROVED
        assert events[-1].new_status == ApprovalStatus.EXPIRED
        assert events[-1].details == {
            "tool_name": "write_note",
            "api_key": "[REDACTED]",
        }

        with pytest.raises(ApprovalExpiredError, match="already expired"):
            await harness.coordinator.execute(
                approved.id,
                now=claim_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 0
        repeated_events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in repeated_events] == [
            "created",
            "approved",
            "expired",
        ]

    async def test_executing_request_conflicts_without_reinvoking_tool(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        await harness.executions.claim(
            approved.id,
            actor="worker-1",
            now=BASE_TIME + timedelta(minutes=1),
        )

        with pytest.raises(ConflictError, match="already executing") as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-2",
                now=BASE_TIME + timedelta(minutes=2),
            )

        assert exc.value.current_status == ApprovalStatus.EXECUTING.value
        assert harness.tool.invocations == 0
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]

    async def test_terminal_requests_are_not_executable(self, database: Database) -> None:
        harness = _harness(database)
        terminal: list[ApprovalRequest] = []

        approved_completed = await _approved(harness)
        await harness.executions.claim(approved_completed.id, now=BASE_TIME + timedelta(minutes=1))
        terminal.append(
            await harness.executions.complete(
                approved_completed.id,
                {"done": True},
                now=BASE_TIME + timedelta(minutes=2),
            )
        )

        approved_failed = await _approved(harness)
        await harness.executions.claim(approved_failed.id, now=BASE_TIME + timedelta(minutes=1))
        terminal.append(
            await harness.executions.fail(
                approved_failed.id,
                "provider rejected request",
                now=BASE_TIME + timedelta(minutes=2),
            )
        )

        rejected = await harness.service.create(
            "write_note",
            {"title": "Rejected"},
            now=BASE_TIME,
        )
        terminal.append(
            await harness.service.reject(rejected.id, now=BASE_TIME + timedelta(minutes=1))
        )

        approved_reconciliation = await _approved(harness)
        await harness.executions.claim(
            approved_reconciliation.id, now=BASE_TIME + timedelta(minutes=1)
        )
        terminal.append(
            await harness.executions.requires_reconciliation(
                approved_reconciliation.id,
                error="uncertain outcome",
                now=BASE_TIME + timedelta(minutes=2),
            )
        )

        assert {item.status for item in terminal} == {
            ApprovalStatus.COMPLETED,
            ApprovalStatus.FAILED,
            ApprovalStatus.REJECTED,
            ApprovalStatus.REQUIRES_RECONCILIATION,
        }
        for item in terminal:
            events_before = await harness.audits.get_events_by_approval_id(item.id)
            with pytest.raises(InvalidStateTransitionError):
                await harness.coordinator.execute(
                    item.id,
                    now=BASE_TIME + timedelta(minutes=5),
                )
            loaded = await harness.approvals.get_by_id(item.id)
            assert loaded is not None and loaded.status == item.status
            events_after = await harness.audits.get_events_by_approval_id(item.id)
            assert [event.event_type for event in events_after] == [
                event.event_type for event in events_before
            ]
        assert harness.tool.invocations == 0


class TestRevalidation:
    """Persisted tool, schema, arguments, and permission metadata are revalidated."""

    async def test_missing_registered_tool_blocks_execution(self, database: Database) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        harness.registry.unregister("write_note")

        with pytest.raises(ToolNotFoundError, match="write_note"):
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved"]

    async def test_policy_change_to_auto_execute_blocks_execution(self, database: Database) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        replacement = FakeApprovalTool(permission=ToolPermission.READ, approval=ToolApproval.NONE)
        harness.registry.unregister("write_note")
        harness.registry.register(replacement)

        with pytest.raises(ToolPolicyError, match="no longer requires human approval") as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details["reason"] == "policy_changed"
        assert replacement.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED

    async def test_permission_change_since_creation_blocks_execution(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        harness.tool._permission = ToolPermission.ADMIN

        with pytest.raises(ToolPolicyError, match="permission metadata changed") as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details["reason"] == "metadata_changed"
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED

    async def test_invalid_schema_after_creation_blocks_execution(self, database: Database) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        harness.tool._schema_permission = ToolPermission.READ

        with pytest.raises(ToolPolicyError, match="schema permission metadata conflicts") as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details["reason"] == "metadata_mismatch"
        assert harness.tool.invocations == 0

    async def test_missing_persisted_permission_metadata_blocks_execution(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        request = ApprovalRequest(
            id="0123456789abcdef",
            tool_name="write_note",
            arguments={"title": "Plan", "priority": "normal"},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        await harness.approvals.create(request)
        await harness.approvals.approve(request.id, now=BASE_TIME + timedelta(seconds=1))

        with pytest.raises(ToolPolicyError, match="lacks persisted permission metadata") as exc:
            await harness.coordinator.execute(request.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details["reason"] == "metadata_missing"
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(request.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED

    async def test_schema_type_change_blocks_argument_revalidation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        harness.tool.schema_arguments = {
            "title": ToolArgumentSchema(type="integer", description="Title", required=True),
            "priority": ToolArgumentSchema(
                type="string",
                description="Priority",
                default="normal",
            ),
        }

        with pytest.raises(ValidationError, match="Stored arguments are no longer valid"):
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert harness.tool.invocations == 0
        assert await harness.executions.get_execution(approved.id) is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved"]

    async def test_registry_mutation_during_validation_lookup_blocks_execution(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        replacement = FakeApprovalTool()
        original = harness.audits.get_events_by_approval_id

        async def mutate_then_read(*args: Any, **kwargs: Any) -> list[AuditEventRecord]:
            harness.registry.unregister("write_note")
            harness.registry.register(replacement)
            return await original(*args, **kwargs)

        monkeypatch.setattr(harness.audits, "get_events_by_approval_id", mutate_then_read)

        with pytest.raises(
            ToolPolicyError, match="changed in the registry during validation"
        ) as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details["reason"] == "registry_changed"
        assert harness.tool.invocations == 0
        assert replacement.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED
        assert await harness.executions.get_execution(approved.id) is None

    @pytest.mark.parametrize("replacement_tool", [None, FakeApprovalTool()])
    async def test_registry_removal_or_replacement_during_claim_never_invokes_tool(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
        replacement_tool: FakeApprovalTool | None,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        original_claim = harness.executions.claim

        async def mutate_after_claim(*args: Any, **kwargs: Any) -> ApprovalRequest:
            claimed = await original_claim(*args, **kwargs)
            harness.registry.unregister("write_note")
            if replacement_tool is not None:
                harness.registry.register(replacement_tool)
            return claimed

        monkeypatch.setattr(harness.executions, "claim", mutate_after_claim)
        execution_time = BASE_TIME + timedelta(minutes=1)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
                details={"api_key": "registry-secret"},
            )

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert "registry-secret" not in str(exc.value)
        assert harness.tool.invocations == 0
        if replacement_tool is not None:
            assert replacement_tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool registry or definition changed after validation; the tool was not invoked"
        )
        assert loaded.execution_result is None
        assert loaded.executed_at == execution_time
        record = await harness.executions.get_execution(approved.id)
        assert record is not None
        assert record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "reconciliation_required",
        ]
        assert events[-1].details == {
            "tool_name": "write_note",
            "api_key": "[REDACTED]",
        }
        assert harness.tool.invocations == 0

        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                now=execution_time + timedelta(minutes=1),
            )
        assert harness.tool.invocations == 0
        if replacement_tool is not None:
            assert replacement_tool.invocations == 0

    @pytest.mark.parametrize("mutation", ["permission", "schema", "schema_permission", "policy"])
    async def test_tool_definition_changes_during_claim_never_invoke_tool(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        original_claim = harness.executions.claim

        async def mutate_after_claim(*args: Any, **kwargs: Any) -> ApprovalRequest:
            claimed = await original_claim(*args, **kwargs)
            if mutation == "permission":
                harness.tool._permission = ToolPermission.ADMIN
            elif mutation == "schema":
                harness.tool.schema_arguments["title"].type = "integer"
            elif mutation == "schema_permission":
                harness.tool._schema_permission = ToolPermission.READ
            else:
                harness.tool._permission = ToolPermission.READ
                harness.tool._approval = ToolApproval.NONE
            return claimed

        monkeypatch.setattr(harness.executions, "claim", mutate_after_claim)

        with pytest.raises(ReconciliationRequiredError) as exc:
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert exc.value.details == {"tool_name": "write_note", "recorded": True}
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert loaded.execution_error == (
            "Tool registry or definition changed after validation; the tool was not invoked"
        )
        assert loaded.execution_result is None
        record = await harness.executions.get_execution(approved.id)
        assert record is not None and record.status == ExecutionStatus.REQUIRES_RECONCILIATION
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert events[-1].event_type == "reconciliation_required"

    async def test_schema_default_change_blocks_argument_revalidation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        harness.tool.schema_arguments["new_option"] = ToolArgumentSchema(
            type="string",
            description="Added later",
            default="added",
        )

        with pytest.raises(ValidationError, match="schema changed"):
            await harness.coordinator.execute(approved.id, now=BASE_TIME + timedelta(minutes=1))

        assert harness.tool.invocations == 0
        assert await harness.executions.get_execution(approved.id) is None


class TestConcurrency:
    """Concurrent execution attempts claim once and invoke the tool once."""

    async def test_concurrent_execute_claims_once_and_invokes_tool_once(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        started = asyncio.Event()
        release = asyncio.Event()

        async def pause_in_tool(_arguments: dict[str, Any]) -> None:
            started.set()
            await release.wait()

        harness.tool.execution_hook = pause_in_tool
        execution_time = BASE_TIME + timedelta(minutes=1)
        task = asyncio.create_task(
            harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=execution_time,
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            loaded = await harness.approvals.get_by_id(approved.id)
            assert loaded is not None and loaded.status == ApprovalStatus.EXECUTING
            record = await harness.executions.get_execution(approved.id)
            assert record is not None and record.status == ExecutionStatus.EXECUTING
            assert loaded.execution_result is None

            with pytest.raises(ConflictError, match="already executing"):
                await harness.coordinator.execute(
                    approved.id,
                    actor="worker-2",
                    now=execution_time + timedelta(seconds=1),
                )
            assert harness.tool.invocations == 1

            release.set()
            result = await asyncio.wait_for(task, timeout=2)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

        assert result.status == ApprovalStatus.COMPLETED
        assert harness.tool.invocations == 1
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "completed",
        ]
        assert all(event.actor != "worker-2" for event in events[2:])

    async def test_concurrent_execute_calls_have_single_winner_and_invocation(
        self,
        database: Database,
    ) -> None:
        harness = _harness(database)
        approved = await _approved(harness)
        started = asyncio.Event()
        release = asyncio.Event()

        async def pause_in_tool(_arguments: dict[str, Any]) -> None:
            started.set()
            await release.wait()

        harness.tool.execution_hook = pause_in_tool
        execution_time = BASE_TIME + timedelta(minutes=1)
        tasks = [
            asyncio.create_task(
                harness.coordinator.execute(
                    approved.id,
                    actor=worker,
                    now=execution_time + timedelta(milliseconds=index),
                )
            )
            for index, worker in enumerate(("worker-1", "worker-2"))
        ]
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            done, pending = await asyncio.wait(
                tasks,
                timeout=2,
                return_when=asyncio.FIRST_COMPLETED,
            )
            assert len(done) == 1
            loser = done.pop()
            with pytest.raises(ConflictError, match="already executing"):
                await loser
            assert len(pending) == 1
            winner_task = pending.pop()
            release.set()
            winner = await asyncio.wait_for(winner_task, timeout=2)
        finally:
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

        assert winner.status == ApprovalStatus.COMPLETED
        assert harness.tool.invocations == 1
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "completed",
        ]
        assert sum(event.event_type == "execution_claimed" for event in events) == 1

    async def test_concurrent_due_approved_execution_persists_single_expiry(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = _harness(database)
        expiry = BASE_TIME + timedelta(minutes=10)
        approved = await _approved(harness, expires_at=expiry)
        original_expire = harness.approvals.expire
        release = asyncio.Event()
        calls = 0

        async def coordinated_expire(*args: Any, **kwargs: Any) -> ApprovalRequest:
            nonlocal calls
            calls += 1
            if calls == 2:
                release.set()
            await release.wait()
            return await original_expire(*args, **kwargs)

        monkeypatch.setattr(harness.approvals, "expire", coordinated_expire)
        results = await asyncio.gather(
            harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=expiry,
                details={"api_key": "expiry-secret"},
            ),
            harness.coordinator.execute(approved.id, actor="worker-2", now=expiry),
            return_exceptions=True,
        )

        assert calls == 2
        assert all(isinstance(result, ApprovalExpiredError) for result in results)
        assert all(
            "has expired" in str(result)
            for result in results
            if isinstance(result, ApprovalExpiredError)
        )
        assert all(
            result.current_status == ApprovalStatus.EXPIRED.value
            for result in results
            if isinstance(result, ApprovalExpiredError)
        )
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        assert await harness.executions.get_execution(approved.id) is None
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved", "expired"]
        assert events[-1].previous_status == ApprovalStatus.APPROVED
        assert events[-1].new_status == ApprovalStatus.EXPIRED
        assert "expiry-secret" not in str(events[-1].details)

    async def test_concurrent_due_pending_execution_persists_single_expiry(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = _harness(database)
        expiry = BASE_TIME + timedelta(minutes=10)
        created = await harness.service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )
        original_expire = harness.approvals.expire
        release = asyncio.Event()
        calls = 0

        async def coordinated_expire(*args: Any, **kwargs: Any) -> ApprovalRequest:
            nonlocal calls
            calls += 1
            if calls == 2:
                release.set()
            await release.wait()
            return await original_expire(*args, **kwargs)

        monkeypatch.setattr(harness.approvals, "expire", coordinated_expire)
        results = await asyncio.gather(
            harness.coordinator.execute(created.id, now=expiry),
            harness.coordinator.execute(created.id, now=expiry),
            return_exceptions=True,
        )

        assert calls == 2
        assert all(isinstance(result, ApprovalExpiredError) for result in results)
        assert harness.tool.invocations == 0
        loaded = await harness.approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        events = await harness.audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]


class TestRestartBehavior:
    """Persisted state survives restart without automatic retries of unsafe states."""

    async def test_completed_request_remains_completed_after_restart(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "restart-completed.db"
        database = Database(path)
        await database.initialize()
        try:
            harness = _harness(database)
            approved = await _approved(harness)
            completed = await harness.coordinator.execute(
                approved.id,
                actor="worker-1",
                now=BASE_TIME + timedelta(minutes=1),
            )
            result = completed.execution_result
        finally:
            await database.close()

        restarted_db = Database(path)
        await restarted_db.initialize()
        try:
            restarted = _harness(restarted_db)
            loaded = await restarted.approvals.get_by_id(approved.id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.COMPLETED
            assert loaded.execution_result == result
            assert dict(loaded.arguments) == {"title": "Plan", "priority": "normal"}
            with pytest.raises(InvalidStateTransitionError):
                await restarted.coordinator.execute(
                    approved.id,
                    now=BASE_TIME + timedelta(minutes=2),
                )
            assert restarted.tool.invocations == 0
            events = await restarted.audits.get_events_by_approval_id(approved.id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
                "completed",
            ]
        finally:
            await restarted_db.close()

    async def test_executing_request_is_not_reclaimed_after_restart(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "restart-executing.db"
        database = Database(path)
        await database.initialize()
        try:
            harness = _harness(database)
            approved = await _approved(harness)
            await harness.executions.claim(
                approved.id,
                actor="worker-1",
                now=BASE_TIME + timedelta(minutes=1),
            )
        finally:
            await database.close()

        restarted_db = Database(path)
        await restarted_db.initialize()
        try:
            restarted = _harness(restarted_db)
            with pytest.raises(ConflictError, match="already executing"):
                await restarted.coordinator.execute(
                    approved.id,
                    actor="worker-2",
                    now=BASE_TIME + timedelta(minutes=2),
                )
            assert restarted.tool.invocations == 0
            loaded = await restarted.approvals.get_by_id(approved.id)
            assert loaded is not None and loaded.status == ApprovalStatus.EXECUTING
            record = await restarted.executions.get_execution(approved.id)
            assert record is not None and record.status == ExecutionStatus.EXECUTING
            events = await restarted.audits.get_events_by_approval_id(approved.id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
            ]
        finally:
            await restarted_db.close()

    async def test_reconciliation_request_is_not_retried_after_restart(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "restart-reconciliation.db"
        database = Database(path)
        await database.initialize()
        try:
            harness = _harness(database)
            approved = await _approved(harness)

            async def explode(_arguments: dict[str, Any]) -> ToolResult:
                raise RuntimeError("connection dropped after request was sent")

            harness.tool.execute_impl = explode
            with pytest.raises(ReconciliationRequiredError):
                await harness.coordinator.execute(
                    approved.id,
                    actor="worker-1",
                    now=BASE_TIME + timedelta(minutes=1),
                )
        finally:
            await database.close()

        restarted_db = Database(path)
        await restarted_db.initialize()
        try:
            restarted = _harness(restarted_db)
            with pytest.raises(InvalidStateTransitionError):
                await restarted.coordinator.execute(
                    approved.id,
                    actor="worker-2",
                    now=BASE_TIME + timedelta(minutes=2),
                )
            assert restarted.tool.invocations == 0
            loaded = await restarted.approvals.get_by_id(approved.id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
            events = await restarted.audits.get_events_by_approval_id(approved.id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
                "reconciliation_required",
            ]
        finally:
            await restarted_db.close()


class TestExecutionTimeoutRecovery:
    @pytest.mark.asyncio
    async def test_approved_write_timeout_requires_reconciliation_and_is_not_retried(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        harness = _harness(database)

        async def slow_write(_arguments: dict[str, Any]) -> None:
            await asyncio.sleep(2)

        harness.tool.execution_hook = slow_write
        monkeypatch.setattr(
            "app.approval.execution.get_settings",
            lambda: Settings(tool_execution_timeout_seconds=1),
        )
        approved = await _approved(harness)

        with pytest.raises(ReconciliationRequiredError) as exc_info:
            await harness.coordinator.execute(
                approved.id,
                actor="worker-timeout",
                now=BASE_TIME + timedelta(minutes=1),
            )
        # The public error message is intentionally generic; the original
        # timeout remains available as the chained cause for diagnostics.
        assert isinstance(exc_info.value.__cause__, TimeoutError)

        loaded = await harness.approvals.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert harness.tool.invocations == 1
        with pytest.raises(InvalidStateTransitionError):
            await harness.coordinator.execute(
                approved.id,
                actor="worker-retry",
                now=BASE_TIME + timedelta(minutes=2),
            )
        assert harness.tool.invocations == 1
        events = await harness.audits.get_events_by_approval_id(approved.id)
        assert events[-1].event_type == "reconciliation_required"
