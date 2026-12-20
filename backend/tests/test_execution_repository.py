"""Tests for atomic execution claim and completion persistence."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.approval.models import ApprovalRequest, ApprovalStatus, AuditEvent, ExecutionStatus
from app.core.exceptions import ApprovalNotFoundError, ConflictError, InvalidStateTransitionError
from app.database import Database, PersistenceError, SerializationError
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository
from app.repositories.execution_repository import ExecutionRecord, ExecutionRepository

BASE_TIME = datetime(2026, 4, 1, 9, 0, 0)
APPROVAL_ID = "0123456789abcdef"


@pytest.fixture
async def database(tmp_path: Path) -> AsyncGenerator[Database, None]:
    """Create an initialized temporary database."""
    db = Database(tmp_path / "execution.db")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


async def _approved_request(database: Database, approval_id: str = APPROVAL_ID) -> ApprovalRequest:
    approvals = ApprovalRepository(database)
    request = ApprovalRequest(
        id=approval_id,
        tool_name="create_note",
        arguments={"title": "Plan"},
        created_at=BASE_TIME,
        updated_at=BASE_TIME,
    )
    await approvals.create(request, actor="requester")
    return await approvals.approve(approval_id, actor="reviewer", now=BASE_TIME)


class TestClaim:
    """Atomic claim transitions and safeguards."""

    async def test_claim_success_persists_execution_and_audit(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        claim_time = BASE_TIME + timedelta(seconds=5)

        claimed = await repository.claim(
            APPROVAL_ID,
            actor="worker-1",
            now=claim_time,
            details={"worker": "queue-a", "api_key": "secret"},
        )

        assert claimed.status == ApprovalStatus.EXECUTING
        assert claimed.executed_at == claim_time
        assert claimed.updated_at == claim_time
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert isinstance(record, ExecutionRecord)
        assert record.status.value == "executing"
        assert record.started_at == claim_time
        assert record.completed_at is None
        assert record.result is None
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]
        claim_event = events[-1]
        assert claim_event.actor == "worker-1"
        assert claim_event.previous_status == ApprovalStatus.APPROVED
        assert claim_event.new_status == ApprovalStatus.EXECUTING
        assert claim_event.details == {
            "tool_name": "create_note",
            "worker": "queue-a",
            "api_key": "[REDACTED]",
        }

    async def test_claim_missing_and_invalid_statuses(self, database: Database) -> None:
        repository = ExecutionRepository(database)
        with pytest.raises(ApprovalNotFoundError):
            await repository.claim("ffffffffffffffff")

        approvals = ApprovalRepository(database)
        request = ApprovalRequest(
            id="aaaaaaaaaaaaaaaa",
            tool_name="create_note",
            arguments={},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        await approvals.create(request)
        with pytest.raises(InvalidStateTransitionError):
            await repository.claim(request.id)
        assert await repository.get_execution(request.id) is None
        loaded = await approvals.get_by_id(request.id)
        assert loaded is not None and loaded.status == ApprovalStatus.PENDING

    async def test_duplicate_claim_conflicts_without_side_effects(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))

        with pytest.raises(ConflictError, match="already executing"):
            await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=2))

        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert [event.event_type for event in events].count("execution_claimed") == 1
        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.executed_at == BASE_TIME + timedelta(seconds=1)

    async def test_claim_rolls_back_when_audit_fails(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)

        async def fail_append(*args: Any, **kwargs: Any) -> AuditEvent:
            raise RuntimeError("audit failed")

        monkeypatch.setattr(repository._audit, "append_event", fail_append)
        with pytest.raises(RuntimeError):
            await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))

        monkeypatch.undo()
        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.APPROVED
        assert loaded.executed_at is None
        assert await repository.get_execution(APPROVAL_ID) is None
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert [event.event_type for event in events] == ["created", "approved"]

    async def test_claim_uses_normalized_utc_for_aware_timestamp(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        offset = timezone(timedelta(hours=-4))
        aware = datetime(2026, 4, 1, 5, 0, 5, tzinfo=offset)
        claimed = await repository.claim(APPROVAL_ID, now=aware)
        expected = BASE_TIME + timedelta(seconds=5)
        assert claimed.executed_at == expected
        assert claimed.updated_at == expected
        assert claimed.executed_at is not None and claimed.executed_at.tzinfo is None


class TestCompletion:
    """Completion, failure, and reconciliation terminal transitions."""

    async def test_complete_persists_result_and_audit(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        result = {"note_id": "n-1", "items": [1, {"ok": True}], "text": "done"}
        completed_at = BASE_TIME + timedelta(seconds=3)

        completed = await repository.complete(
            APPROVAL_ID,
            result,
            actor="worker-1",
            now=completed_at,
        )

        assert completed.status == ApprovalStatus.COMPLETED
        assert completed.updated_at == completed_at
        assert completed.executed_at == BASE_TIME + timedelta(seconds=1)
        assert completed.execution_result == result
        assert completed.execution_error is None
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert record.status.value == "completed"
        assert record.completed_at == completed_at
        assert record.result == result
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
            "completed",
        ]
        assert events[-1].previous_status == ApprovalStatus.EXECUTING
        assert events[-1].new_status == ApprovalStatus.COMPLETED
        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.status == ApprovalStatus.COMPLETED
        assert loaded.execution_result == result

    async def test_complete_rejects_non_json_result_without_state_change(
        self, database: Database
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))

        with pytest.raises(SerializationError):
            await repository.complete(APPROVAL_ID, {"bad": {1, 2}})

        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.status == ApprovalStatus.EXECUTING
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert record.status.value == "executing"
        assert record.completed_at is None

    async def test_complete_requires_executing_state(self, database: Database) -> None:
        repository = ExecutionRepository(database)
        with pytest.raises(ApprovalNotFoundError):
            await repository.complete("ffffffffffffffff", {"ok": True})

        approvals = ApprovalRepository(database)
        request = ApprovalRequest(
            id="aaaaaaaaaaaaaaaa",
            tool_name="create_note",
            arguments={},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        await approvals.create(request)
        with pytest.raises(InvalidStateTransitionError):
            await repository.complete(request.id, {"ok": True})

        await _approved_request(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        await repository.complete(APPROVAL_ID, {"ok": True}, now=BASE_TIME + timedelta(seconds=2))
        with pytest.raises(ConflictError, match="already completed"):
            await repository.complete(
                APPROVAL_ID, {"ok": False}, now=BASE_TIME + timedelta(seconds=3)
            )
        loaded = await approvals.get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.execution_result == {"ok": True}

    async def test_complete_audit_failure_rolls_back_both_tables(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))

        async def fail_append(*args: Any, **kwargs: Any) -> AuditEvent:
            raise RuntimeError("audit failed")

        monkeypatch.setattr(repository._audit, "append_event", fail_append)
        with pytest.raises(RuntimeError):
            await repository.complete(
                APPROVAL_ID, {"ok": True}, now=BASE_TIME + timedelta(seconds=2)
            )

        monkeypatch.undo()
        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXECUTING
        assert loaded.execution_result is None
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert record.status.value == "executing"
        assert record.completed_at is None
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert [event.event_type for event in events] == [
            "created",
            "approved",
            "execution_claimed",
        ]

    async def test_complete_rolls_back_when_execution_row_is_missing(
        self, database: Database
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        async with database.connection() as connection:
            await connection.execute(
                "DELETE FROM execution_records WHERE approval_id = ?", (APPROVAL_ID,)
            )

        with pytest.raises(ConflictError, match="not in an executing state"):
            await repository.complete(APPROVAL_ID, {"ok": True})

        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.EXECUTING
        assert loaded.execution_result is None

    async def test_fail_persists_error_and_audit(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        failed_at = BASE_TIME + timedelta(seconds=2)

        failed = await repository.fail(
            APPROVAL_ID,
            "Tool returned an error",
            actor="worker-1",
            now=failed_at,
        )

        assert failed.status == ApprovalStatus.FAILED
        assert failed.execution_error == "Tool returned an error"
        assert failed.execution_result is None
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert record.status.value == "failed"
        assert record.error == "Tool returned an error"
        assert record.completed_at == failed_at
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert events[-1].event_type == "failed"
        assert events[-1].new_status == ApprovalStatus.FAILED

        with pytest.raises(ConflictError, match="already failed"):
            await repository.fail(APPROVAL_ID, "again")
        with pytest.raises(InvalidStateTransitionError):
            await repository.complete(APPROVAL_ID, {"ok": True})

    async def test_fail_rejects_blank_error(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        with pytest.raises(ValueError, match="blank"):
            await repository.fail(APPROVAL_ID, "   ")
        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.status == ApprovalStatus.EXECUTING

    async def test_requires_reconciliation_persists_uncertain_outcome(
        self, database: Database
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        resolution_time = BASE_TIME + timedelta(seconds=4)

        marked = await repository.requires_reconciliation(
            APPROVAL_ID,
            error="Timeout after request was sent",
            notes="Check Google Calendar for the created event",
            actor="worker-1",
            now=resolution_time,
        )

        assert marked.status == ApprovalStatus.REQUIRES_RECONCILIATION
        assert marked.execution_error == "Timeout after request was sent"
        assert marked.reconciliation_notes == "Check Google Calendar for the created event"
        assert marked.execution_result is None
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        assert record.status.value == "requires_reconciliation"
        assert record.reconciliation_notes == "Check Google Calendar for the created event"
        assert record.error == "Timeout after request was sent"
        events = await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)
        assert events[-1].event_type == "reconciliation_required"
        assert events[-1].new_status == ApprovalStatus.REQUIRES_RECONCILIATION

        with pytest.raises(ConflictError, match="already requires_reconciliation"):
            await repository.requires_reconciliation(APPROVAL_ID, notes="again")
        with pytest.raises(InvalidStateTransitionError):
            await repository.fail(APPROVAL_ID, "late failure")

    async def test_requires_reconciliation_allows_only_notes_or_only_error(
        self, database: Database
    ) -> None:
        await _approved_request(database, "aaaaaaaaaaaaaaaa")
        await _approved_request(database, "bbbbbbbbbbbbbbbb")
        repository = ExecutionRepository(database)
        await repository.claim("aaaaaaaaaaaaaaaa", now=BASE_TIME + timedelta(seconds=1))
        await repository.claim("bbbbbbbbbbbbbbbb", now=BASE_TIME + timedelta(seconds=1))

        notes_only = await repository.requires_reconciliation(
            "aaaaaaaaaaaaaaaa", notes="Needs manual review"
        )
        error_only = await repository.requires_reconciliation(
            "bbbbbbbbbbbbbbbb", error="Ambiguous response"
        )
        assert notes_only.execution_error is None
        assert notes_only.reconciliation_notes == "Needs manual review"
        assert error_only.execution_error == "Ambiguous response"
        assert error_only.reconciliation_notes is None

    async def test_requires_reconciliation_validates_optional_text(
        self, database: Database
    ) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        with pytest.raises(ValueError, match="blank"):
            await repository.requires_reconciliation(APPROVAL_ID, error=" ")
        with pytest.raises(ValueError, match="blank"):
            await repository.requires_reconciliation(APPROVAL_ID, notes=" ")

    async def test_get_execution_missing_returns_none(self, database: Database) -> None:
        assert await ExecutionRepository(database).get_execution("ffffffffffffffff") is None

    async def test_corrupt_execution_record_rejected_safely(self, database: Database) -> None:
        await _approved_request(database)
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                """
                INSERT INTO execution_records (
                    approval_id, status, started_at
                ) VALUES (?, ?, ?)
                """,
                (APPROVAL_ID, "not-a-status", "2026-04-01T09:00:00.000000"),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        with pytest.raises(PersistenceError):
            await ExecutionRepository(database).get_execution(APPROVAL_ID)

    async def test_execution_record_is_immutable_value(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        record = await repository.get_execution(APPROVAL_ID)
        assert record is not None
        with pytest.raises(ValidationError):
            record.error = "mutated"  # type: ignore[misc]


class TestExecutionRecordValidation:
    """ExecutionRecord invariants reject malformed persisted rows."""

    def test_rejects_non_executable_status(self) -> None:
        with pytest.raises(ValidationError):
            ExecutionRecord(
                approval_id="0123456789abcdef",
                status=ExecutionStatus.PENDING,
                started_at=BASE_TIME,
            )

    def test_rejects_inconsistent_timestamps_and_metadata(self) -> None:
        invalid_cases = [
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.COMPLETED,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME - timedelta(seconds=1),
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.EXECUTING,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME,
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.COMPLETED,
                "started_at": BASE_TIME,
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.EXECUTING,
                "started_at": BASE_TIME,
                "result": {"not": "allowed"},
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.FAILED,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME,
                "error": "   ",
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.COMPLETED,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME,
                "error": "not allowed",
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.FAILED,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME,
            },
            {
                "approval_id": "0123456789abcdef",
                "status": ExecutionStatus.COMPLETED,
                "started_at": BASE_TIME,
                "completed_at": BASE_TIME,
                "reconciliation_notes": "not allowed",
            },
        ]
        for payload in invalid_cases:
            with pytest.raises(ValidationError):
                ExecutionRecord.model_validate(payload)


class TestExecutionFailurePaths:
    """Constraint, corruption, and sanitized error behavior."""

    async def test_claim_existing_execution_row_conflicts_and_rolls_back(
        self, database: Database
    ) -> None:
        await _approved_request(database)
        timestamp = "2026-04-01T09:00:00.000000"
        async with database.connection() as connection:
            await connection.execute(
                """
                INSERT INTO execution_records (
                    approval_id, status, started_at, completed_at
                ) VALUES (?, ?, ?, ?)
                """,
                (APPROVAL_ID, "completed", timestamp, timestamp),
            )

        with pytest.raises(ConflictError, match="already exists"):
            await ExecutionRepository(database).claim(APPROVAL_ID)

        loaded = await ApprovalRepository(database).get_by_id(APPROVAL_ID)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED

    async def test_get_execution_missing_table_error_is_sanitized(self, database: Database) -> None:
        async with database.connection() as connection:
            await connection.execute(
                "ALTER TABLE execution_records RENAME TO execution_records_archived"
            )
        with pytest.raises(PersistenceError):
            await ExecutionRepository(database).get_execution(APPROVAL_ID)

    async def test_corrupt_result_json_is_rejected_safely(self, database: Database) -> None:
        await _approved_request(database)
        repository = ExecutionRepository(database)
        await repository.claim(APPROVAL_ID, now=BASE_TIME + timedelta(seconds=1))
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                "UPDATE execution_records SET result_json = ? WHERE approval_id = ?",
                ("{broken-json", APPROVAL_ID),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        with pytest.raises(PersistenceError):
            await repository.get_execution(APPROVAL_ID)
