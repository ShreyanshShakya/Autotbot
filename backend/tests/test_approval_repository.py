"""Tests for persistent approval request lifecycle operations."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.approval.models import ApprovalRequest, ApprovalStatus, AuditEvent
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ConflictError,
    InvalidStateTransitionError,
)
from app.database import (
    Database,
    DuplicateRecordError,
    PersistenceError,
    SerializationError,
)
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository

BASE_TIME = datetime(2026, 3, 1, 12, 0, 0)


@pytest.fixture
async def database(tmp_path: Path) -> AsyncGenerator[Database, None]:
    """Create an initialized temporary database."""
    db = Database(tmp_path / "approvals.db")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


def _make_request(
    approval_id: str = "0123456789abcdef",
    *,
    created_at: datetime = BASE_TIME,
    expires_at: datetime | None = None,
) -> ApprovalRequest:
    return ApprovalRequest(
        id=approval_id,
        tool_name="create_note",
        arguments={"title": "Plan", "tags": ["a", "b"], "nested": {"n": 1}},
        created_at=created_at,
        updated_at=created_at,
        expires_at=expires_at,
    )


class TestCreateAndLoad:
    """Creation, duplicate handling, and validated reconstruction."""

    async def test_create_and_get_round_trip_preserves_immutable_arguments(
        self, database: Database
    ) -> None:
        repository = ApprovalRepository(database)
        original = _make_request(expires_at=BASE_TIME + timedelta(hours=1))
        original_args = original.arguments
        stored = await repository.create(original, actor="requester")

        assert stored.id == original.id
        assert stored.status == ApprovalStatus.PENDING
        assert stored.tool_name == original.tool_name
        loaded = await repository.get_by_id(original.id)
        assert loaded is not None
        assert loaded.model_dump() == stored.model_dump()
        assert loaded.arguments["nested"] == {"n": 1}
        with pytest.raises(TypeError):
            loaded.arguments["new"] = "value"  # type: ignore[index]
        with pytest.raises(TypeError):
            loaded.arguments["nested"]["n"] = 2  # type: ignore[index]
        assert loaded.arguments["tags"] == ("a", "b")
        assert original_args["nested"] == {"n": 1}
        assert loaded.created_at.tzinfo is None
        assert loaded.expires_at == BASE_TIME + timedelta(hours=1)

        events = await AuditRepository(database).get_events_by_approval_id(original.id)
        assert [event.event_type for event in events] == ["created"]
        assert events[0].actor == "requester"
        assert events[0].new_status == ApprovalStatus.PENDING
        assert events[0].previous_status is None
        assert events[0].details == {"tool_name": "create_note"}

    async def test_aware_timestamps_are_normalized_to_utc(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        offset = timezone(timedelta(hours=5, minutes=30))
        aware_created = datetime(2026, 3, 1, 17, 30, 0, tzinfo=offset)
        request = ApprovalRequest(
            id="1111111111111111",
            tool_name="create_note",
            arguments={},
            created_at=aware_created,
            updated_at=aware_created,
        )
        await repository.create(request)

        loaded = await repository.get_by_id("1111111111111111")
        assert loaded is not None
        assert loaded.created_at == BASE_TIME
        assert loaded.created_at.tzinfo is None
        assert loaded.updated_at == BASE_TIME

    async def test_duplicate_create_is_rejected_without_overwrite(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        first = _make_request()
        await repository.create(first)
        duplicate = ApprovalRequest(
            id=first.id,
            tool_name="other_tool",
            arguments={"x": 1},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )

        with pytest.raises(DuplicateRecordError) as exc_info:
            await repository.create(duplicate)

        assert exc_info.value.record_type == "Approval request"
        assert exc_info.value.record_id == first.id
        loaded = await repository.get_by_id(first.id)
        assert loaded is not None
        assert loaded.tool_name == "create_note"
        events = await AuditRepository(database).get_events_by_approval_id(first.id)
        assert len(events) == 1

    async def test_missing_request_returns_none(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        assert await repository.get_by_id("ffffffffffffffff") is None

    async def test_non_json_result_is_rejected_before_insert(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        request = ApprovalRequest(
            id="2222222222222222",
            tool_name="create_note",
            arguments={},
            status=ApprovalStatus.COMPLETED,
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
            executed_at=BASE_TIME,
            execution_result={"bad": object()},
        )
        with pytest.raises(SerializationError):
            await repository.create(request)
        assert await repository.get_by_id(request.id) is None

    async def test_create_rolls_back_when_audit_append_fails(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repository = ApprovalRepository(database)

        async def fail_append(*args: Any, **kwargs: Any) -> AuditEvent:
            raise RuntimeError("audit unavailable")

        monkeypatch.setattr(repository._audit, "append_event", fail_append)
        with pytest.raises(RuntimeError):
            await repository.create(_make_request())

        monkeypatch.undo()
        assert await repository.get_by_id("0123456789abcdef") is None
        stored = await repository.create(_make_request())
        assert stored.id == "0123456789abcdef"
        assert len(await AuditRepository(database).get_events_by_approval_id(stored.id)) == 1

    async def test_corrupt_stored_approval_is_rejected_safely(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, tool_name, arguments_json, approval_status,
                    execution_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "3333333333333333",
                    "tool",
                    "{not-json",
                    "pending",
                    "pending",
                    "2026-03-01T12:00:00.000000",
                    "2026-03-01T12:00:00.000000",
                ),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        with pytest.raises(SerializationError):
            await repository.get_by_id("3333333333333333")

    async def test_inconsistent_execution_status_is_rejected(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, tool_name, arguments_json, approval_status,
                    execution_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "4444444444444444",
                    "tool",
                    "{}",
                    "pending",
                    "completed",
                    "2026-03-01T12:00:00.000000",
                    "2026-03-01T12:00:00.000000",
                ),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        with pytest.raises(PersistenceError):
            await repository.get_by_id("4444444444444444")


class TestListPending:
    """Deterministic pending listing and expiry filtering."""

    async def test_list_pending_excludes_expired_and_orders_deterministically(
        self, database: Database
    ) -> None:
        repository = ApprovalRepository(database)
        await repository.create(
            _make_request("aaaaaaaaaaaaaaaa", created_at=BASE_TIME - timedelta(minutes=1))
        )
        await repository.create(_make_request("bbbbbbbbbbbbbbbb", created_at=BASE_TIME))
        await repository.create(_make_request("cccccccccccccccc", created_at=BASE_TIME))
        await repository.create(
            _make_request(
                "dddddddddddddddd",
                created_at=BASE_TIME - timedelta(minutes=2),
                expires_at=BASE_TIME + timedelta(minutes=5),
            )
        )
        await repository.create(
            _make_request(
                "eeeeeeeeeeeeeeee",
                created_at=BASE_TIME - timedelta(minutes=3),
                expires_at=BASE_TIME,
            )
        )
        approved = await repository.create(
            _make_request(
                "ffffffffffffffff",
                created_at=BASE_TIME - timedelta(minutes=4),
            )
        )
        await repository.approve(approved.id, now=BASE_TIME)

        pending_now = await repository.list_pending(now=BASE_TIME)
        assert [item.id for item in pending_now] == [
            "dddddddddddddddd",
            "aaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbb",
            "cccccccccccccccc",
        ]
        pending_with_expired = await repository.list_pending(now=BASE_TIME, include_expired=True)
        assert [item.id for item in pending_with_expired] == [
            "eeeeeeeeeeeeeeee",
            "dddddddddddddddd",
            "aaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbb",
            "cccccccccccccccc",
        ]
        page = await repository.list_pending(now=BASE_TIME, limit=2, offset=1)
        assert [item.id for item in page] == [
            "aaaaaaaaaaaaaaaa",
            "bbbbbbbbbbbbbbbb",
        ]

    async def test_list_pending_validates_pagination(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        with pytest.raises(ValueError):
            await repository.list_pending(limit=0)
        with pytest.raises(ValueError):
            await repository.list_pending(offset=-1)


class TestLifecycleTransitions:
    """Approve, reject, expire, conflicts, and audit atomicity."""

    async def test_approve_updates_status_and_appends_audit(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request())
        approval_time = BASE_TIME + timedelta(minutes=10)

        approved = await repository.approve(
            "0123456789abcdef",
            actor="reviewer",
            now=approval_time,
            details={"reason": "looks good", "token": "secret-token"},
        )

        assert approved.status == ApprovalStatus.APPROVED
        assert approved.updated_at == approval_time
        assert approved.executed_at is None
        loaded = await repository.get_by_id(approved.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED
        events = await AuditRepository(database).get_events_by_approval_id(approved.id)
        assert [
            (event.event_type, event.previous_status, event.new_status) for event in events
        ] == [
            ("created", None, ApprovalStatus.PENDING),
            ("approved", ApprovalStatus.PENDING, ApprovalStatus.APPROVED),
        ]
        assert events[1].actor == "reviewer"
        assert events[1].details == {
            "tool_name": "create_note",
            "reason": "looks good",
            "token": "[REDACTED]",
        }

    async def test_reject_updates_status_and_appends_audit(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request())
        rejection_time = BASE_TIME + timedelta(minutes=5)

        rejected = await repository.reject("0123456789abcdef", actor="reviewer", now=rejection_time)

        assert rejected.status == ApprovalStatus.REJECTED
        assert rejected.updated_at == rejection_time
        events = await AuditRepository(database).get_events_by_approval_id(rejected.id)
        assert [event.event_type for event in events] == ["created", "rejected"]
        assert events[-1].previous_status == ApprovalStatus.PENDING
        assert events[-1].new_status == ApprovalStatus.REJECTED

    async def test_expire_requires_due_expiry_timestamp(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request(expires_at=BASE_TIME + timedelta(minutes=10)))
        with pytest.raises(ConflictError, match="not yet expired"):
            await repository.expire("0123456789abcdef", now=BASE_TIME + timedelta(minutes=9))
        still_pending = await repository.get_by_id("0123456789abcdef")
        assert still_pending is not None and still_pending.status == ApprovalStatus.PENDING

        expired_at = BASE_TIME + timedelta(minutes=10)
        expired = await repository.expire("0123456789abcdef", now=expired_at)
        assert expired.status == ApprovalStatus.EXPIRED
        assert expired.updated_at == expired_at
        events = await AuditRepository(database).get_events_by_approval_id(expired.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[-1].new_status == ApprovalStatus.EXPIRED

    @pytest.mark.parametrize(
        "lateness",
        [timedelta(0), timedelta(minutes=5)],
    )
    async def test_approved_request_expires_at_and_after_boundary(
        self,
        database: Database,
        lateness: timedelta,
    ) -> None:
        repository = ApprovalRepository(database)
        expiry = BASE_TIME + timedelta(minutes=10)
        await repository.create(_make_request(expires_at=expiry))
        await repository.approve(
            "0123456789abcdef",
            actor="reviewer",
            now=BASE_TIME + timedelta(minutes=1),
        )
        expired_at = expiry + lateness

        expired = await repository.expire(
            "0123456789abcdef",
            actor="sweeper",
            now=expired_at,
            details={"reason": "timeout", "api_key": "secret"},
        )

        assert expired.status == ApprovalStatus.EXPIRED
        assert expired.updated_at == expired_at
        assert expired.executed_at is None
        events = await AuditRepository(database).get_events_by_approval_id(expired.id)
        assert [event.event_type for event in events] == ["created", "approved", "expired"]
        assert events[-1].actor == "sweeper"
        assert events[-1].previous_status == ApprovalStatus.APPROVED
        assert events[-1].new_status == ApprovalStatus.EXPIRED
        assert events[-1].details == {
            "tool_name": "create_note",
            "reason": "timeout",
            "api_key": "[REDACTED]",
        }

        with pytest.raises(ApprovalExpiredError, match="already expired"):
            await repository.expire(expired.id, now=expired_at + timedelta(minutes=1))
        loaded = await repository.get_by_id(expired.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        unchanged_events = await AuditRepository(database).get_events_by_approval_id(expired.id)
        assert [event.event_type for event in unchanged_events] == [
            "created",
            "approved",
            "expired",
        ]

    async def test_approved_expiry_rolls_back_when_audit_fails(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repository = ApprovalRepository(database)
        expiry = BASE_TIME + timedelta(minutes=10)
        approved_at = BASE_TIME + timedelta(minutes=1)
        await repository.create(_make_request(expires_at=expiry))
        approved = await repository.approve(
            "0123456789abcdef",
            now=approved_at,
        )

        async def fail_append(*args: Any, **kwargs: Any) -> AuditEvent:
            raise RuntimeError("audit insert failed")

        monkeypatch.setattr(repository._audit, "append_event", fail_append)
        with pytest.raises(RuntimeError):
            await repository.expire("0123456789abcdef", now=expiry)

        monkeypatch.undo()
        loaded = await repository.get_by_id(approved.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.APPROVED
        assert loaded.updated_at == approved_at
        events = await AuditRepository(database).get_events_by_approval_id(approved.id)
        assert [event.event_type for event in events] == ["created", "approved"]

    async def test_expire_without_timestamp_conflicts(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request())
        with pytest.raises(ConflictError, match="not yet expired"):
            await repository.expire("0123456789abcdef", now=BASE_TIME + timedelta(days=1))

    async def test_approval_and_rejection_check_expiry(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(
            _make_request(
                "aaaaaaaaaaaaaaaa",
                expires_at=BASE_TIME + timedelta(minutes=1),
            )
        )
        await repository.create(
            _make_request(
                "bbbbbbbbbbbbbbbb",
                expires_at=BASE_TIME + timedelta(minutes=1),
            )
        )
        after_expiry = BASE_TIME + timedelta(minutes=1)
        with pytest.raises(ConflictError, match="expired"):
            await repository.approve("aaaaaaaaaaaaaaaa", now=after_expiry)
        with pytest.raises(ConflictError, match="expired"):
            await repository.reject("bbbbbbbbbbbbbbbb", now=after_expiry)
        for approval_id in ("aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"):
            loaded = await repository.get_by_id(approval_id)
            assert loaded is not None and loaded.status == ApprovalStatus.PENDING

    async def test_missing_and_duplicate_lifecycle_operations(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        with pytest.raises(ApprovalNotFoundError):
            await repository.approve("ffffffffffffffff")
        with pytest.raises(ApprovalNotFoundError):
            await repository.reject("ffffffffffffffff")
        with pytest.raises(ApprovalNotFoundError):
            await repository.expire("ffffffffffffffff")
        assert await repository.expire_due(now=BASE_TIME) == []

        await repository.create(_make_request())
        await repository.approve("0123456789abcdef", now=BASE_TIME)
        with pytest.raises(ConflictError, match="already approved"):
            await repository.approve("0123456789abcdef", now=BASE_TIME)
        with pytest.raises(InvalidStateTransitionError):
            await repository.reject("0123456789abcdef", now=BASE_TIME)
        with pytest.raises(ConflictError, match="not yet expired"):
            await repository.expire("0123456789abcdef", now=BASE_TIME + timedelta(days=1))

    async def test_rejected_request_cannot_be_expired_or_approved(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request(expires_at=BASE_TIME + timedelta(minutes=1)))
        await repository.reject("0123456789abcdef", now=BASE_TIME)
        with pytest.raises(InvalidStateTransitionError):
            await repository.expire("0123456789abcdef", now=BASE_TIME + timedelta(minutes=2))
        with pytest.raises(InvalidStateTransitionError):
            await repository.approve("0123456789abcdef", now=BASE_TIME + timedelta(minutes=2))

        await repository.create(
            _make_request(
                "9999999999999999",
                expires_at=BASE_TIME + timedelta(minutes=1),
            )
        )
        await repository.expire("9999999999999999", now=BASE_TIME + timedelta(minutes=2))
        with pytest.raises(ConflictError, match="already expired"):
            await repository.expire("9999999999999999", now=BASE_TIME + timedelta(minutes=2))

    async def test_transition_rolls_back_when_audit_fails(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request())

        async def fail_append(*args: Any, **kwargs: Any) -> AuditEvent:
            raise RuntimeError("audit insert failed")

        monkeypatch.setattr(repository._audit, "append_event", fail_append)
        with pytest.raises(RuntimeError):
            await repository.approve("0123456789abcdef", now=BASE_TIME + timedelta(minutes=1))

        monkeypatch.undo()
        loaded = await repository.get_by_id("0123456789abcdef")
        assert loaded is not None
        assert loaded.status == ApprovalStatus.PENDING
        assert loaded.updated_at == BASE_TIME
        events = await AuditRepository(database).get_events_by_approval_id(loaded.id)
        assert [event.event_type for event in events] == ["created"]

    async def test_expire_due_bulk_expires_only_due_pending(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(
            _make_request("aaaaaaaaaaaaaaaa", expires_at=BASE_TIME + timedelta(minutes=1))
        )
        await repository.create(
            _make_request("bbbbbbbbbbbbbbbb", expires_at=BASE_TIME + timedelta(minutes=5))
        )
        await repository.create(
            _make_request("cccccccccccccccc", expires_at=BASE_TIME + timedelta(minutes=1))
        )
        await repository.approve("cccccccccccccccc", now=BASE_TIME)
        due = await repository.expire_due(now=BASE_TIME + timedelta(minutes=2))

        assert [item.id for item in due] == ["aaaaaaaaaaaaaaaa"]
        assert due[0].status == ApprovalStatus.EXPIRED
        future = await repository.get_by_id("bbbbbbbbbbbbbbbb")
        assert future is not None and future.status == ApprovalStatus.PENDING
        approved = await repository.get_by_id("cccccccccccccccc")
        assert approved is not None and approved.status == ApprovalStatus.APPROVED
        events = await AuditRepository(database).get_events_by_approval_id("aaaaaaaaaaaaaaaa")
        assert [event.event_type for event in events] == ["created", "expired"]

    async def test_transition_preserves_monotonic_updated_at(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        await repository.create(_make_request())
        later = BASE_TIME + timedelta(hours=1)
        approved = await repository.approve("0123456789abcdef", now=later)
        assert approved.updated_at == later

    async def test_invalid_updated_timestamp_rejected_by_model(self) -> None:
        with pytest.raises(ValidationError):
            ApprovalRequest(
                id="aaaaaaaaaaaaaaaa",
                tool_name="tool",
                arguments={},
                created_at=BASE_TIME,
                updated_at=BASE_TIME - timedelta(seconds=1),
            )

    async def test_database_constraints_reject_orphan_audit(self, database: Database) -> None:
        async with database.transaction(immediate=True) as connection:
            with pytest.raises(sqlite3.IntegrityError):
                await connection.execute(
                    """
                    INSERT INTO audit_events (
                        event_id, approval_id, event_type, created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        "1234567890abcdef",
                        "ffffffffffffffff",
                        "created",
                        "2026-03-01T12:00:00.000000",
                    ),
                )


class TestRepositoryFailurePaths:
    """Validation failures, corrupt rows, and sanitized database errors."""

    async def test_repository_exposes_bound_database(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        assert repository.database is database

    async def test_mutated_request_is_revalidated_before_persisting(
        self, database: Database
    ) -> None:
        repository = ApprovalRepository(database)
        request = _make_request()
        object.__setattr__(request, "tool_name", "   ")

        with pytest.raises(SerializationError):
            await repository.create(request)
        assert await repository.get_by_id(request.id) is None

    async def test_database_constraint_integrity_error_is_sanitized(
        self, database: Database
    ) -> None:
        async with database.connection() as connection:
            await connection.execute(
                """
                CREATE TRIGGER reject_approval_insert
                BEFORE INSERT ON approval_requests
                BEGIN
                    SELECT RAISE(ABORT, 'simulated check constraint failure');
                END
                """
            )
        with pytest.raises(PersistenceError):
            await ApprovalRepository(database).create(_make_request())

    async def test_missing_table_errors_are_sanitized(self, database: Database) -> None:
        async with database.connection() as connection:
            await connection.execute(
                "ALTER TABLE approval_requests RENAME TO approval_requests_archived"
            )
        repository = ApprovalRepository(database)
        with pytest.raises(PersistenceError):
            await repository.create(_make_request())
        with pytest.raises(PersistenceError):
            await repository.get_by_id("0123456789abcdef")
        with pytest.raises(PersistenceError):
            await repository.list_pending()

    async def test_corrupt_arguments_and_validation_errors_are_rejected(
        self, database: Database
    ) -> None:
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, tool_name, arguments_json, approval_status,
                    execution_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "aaaaaaaaaaaaaaaa",
                    "tool",
                    "[]",
                    "pending",
                    "pending",
                    "2026-03-01T12:00:00.000000",
                    "2026-03-01T12:00:00.000000",
                ),
            )
            await connection.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, tool_name, arguments_json, approval_status,
                    execution_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "bbbbbbbbbbbbbbbb",
                    "   ",
                    "{}",
                    "pending",
                    "pending",
                    "2026-03-01T12:00:00.000000",
                    "2026-03-01T12:00:00.000000",
                ),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        repository = ApprovalRepository(database)
        with pytest.raises(SerializationError):
            await repository.get_by_id("aaaaaaaaaaaaaaaa")
        with pytest.raises(PersistenceError):
            await repository.get_by_id("bbbbbbbbbbbbbbbb")

    async def test_initial_terminal_request_round_trips(self, database: Database) -> None:
        repository = ApprovalRepository(database)
        completed_at = BASE_TIME + timedelta(seconds=5)
        request = ApprovalRequest(
            id="cccccccccccccccc",
            tool_name="create_note",
            arguments={"nested": [1, 2]},
            status=ApprovalStatus.COMPLETED,
            created_at=BASE_TIME,
            updated_at=completed_at,
            executed_at=completed_at,
            execution_result={"ok": True},
        )
        stored = await repository.create(request)
        loaded = await repository.get_by_id(stored.id)
        assert loaded is not None
        assert loaded.status == ApprovalStatus.COMPLETED
        assert loaded.executed_at == completed_at
        assert loaded.execution_result == {"ok": True}
