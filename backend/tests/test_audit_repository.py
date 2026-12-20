"""Tests for append-only audit event persistence."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.approval.models import ApprovalStatus, AuditEvent
from app.core.exceptions import ApprovalNotFoundError
from app.database import Database, DuplicateRecordError, PersistenceError, SerializationError
from app.database.serialization import serialize_timestamp
from app.repositories.audit_repository import AuditEventRecord, AuditRepository

APPROVAL_ID = "0123456789abcdef"


@pytest.fixture
async def database(tmp_path: Path) -> AsyncGenerator[Database, None]:
    """Create an initialized temporary database."""
    db = Database(tmp_path / "audit.db")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


async def _seed_approval(database: Database, approval_id: str = APPROVAL_ID) -> None:
    timestamp = serialize_timestamp(datetime(2026, 1, 1, 12, 0, 0))
    async with database.connection() as connection:
        await connection.execute(
            """
            INSERT INTO approval_requests (
                approval_id, tool_name, arguments_json, approval_status,
                execution_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                "create_note",
                "{}",
                "pending",
                "pending",
                timestamp,
                timestamp,
            ),
        )


class TestAuditRepository:
    """Append, retrieval, ordering, sanitization, and integrity behavior."""

    async def test_append_and_retrieve_event(self, database: Database) -> None:
        """An audit event round-trips with lifecycle context fields."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(
            approval_request_id=APPROVAL_ID,
            event_type="approved",
            details={"user": "alice", "note": "ok"},
        )

        stored = await repository.append_event(
            event,
            actor="reviewer-1",
            previous_status=ApprovalStatus.PENDING,
            new_status=ApprovalStatus.APPROVED,
        )

        assert isinstance(stored, AuditEvent)
        assert isinstance(stored, AuditEventRecord)
        assert stored.id == event.id
        assert stored.actor == "reviewer-1"
        assert stored.previous_status == ApprovalStatus.PENDING
        assert stored.new_status == ApprovalStatus.APPROVED

        events = await repository.get_events_by_approval_id(APPROVAL_ID)
        assert len(events) == 1
        retrieved = events[0]
        assert retrieved.id == event.id
        assert retrieved.approval_request_id == APPROVAL_ID
        assert retrieved.event_type == "approved"
        assert retrieved.details == {"user": "alice", "note": "ok"}
        assert retrieved.actor == "reviewer-1"
        assert retrieved.previous_status == ApprovalStatus.PENDING
        assert retrieved.new_status == ApprovalStatus.APPROVED
        assert retrieved.created_at == event.created_at

    async def test_optional_details_and_actor(self, database: Database) -> None:
        """Events without actor or details persist and retrieve as None."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(approval_request_id=APPROVAL_ID, event_type="created")

        stored = await repository.append_event(event)
        events = await repository.get_events_by_approval_id(APPROVAL_ID)

        assert stored.actor is None
        assert stored.details is None
        assert [(item.event_type, item.details, item.actor) for item in events] == [
            ("created", None, None)
        ]

    async def test_events_ordered_chronologically_then_by_sequence(
        self, database: Database
    ) -> None:
        """Equal timestamps use deterministic insertion order."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        base = datetime(2026, 1, 2, 12, 0, 0)
        events = [
            AuditEvent(
                approval_request_id=APPROVAL_ID,
                event_type="approved",
                created_at=base + timedelta(seconds=1),
            ),
            AuditEvent(
                approval_request_id=APPROVAL_ID,
                event_type="created",
                created_at=base,
            ),
            AuditEvent(
                approval_request_id=APPROVAL_ID,
                event_type="rejected",
                created_at=base,
            ),
        ]
        for event in events:
            await repository.append_event(event)

        retrieved = await repository.get_events_by_approval_id(APPROVAL_ID)

        assert [item.event_type for item in retrieved] == ["created", "rejected", "approved"]
        assert [item.id for item in retrieved] == [events[1].id, events[2].id, events[0].id]

    async def test_details_are_resanitized_before_storage(self, database: Database) -> None:
        """Mutated event details cannot persist raw sensitive values."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(
            approval_request_id=APPROVAL_ID,
            event_type="approved",
            details={"user": "alice"},
        )
        assert event.details is not None
        event.details["arguments"] = {"path": "/secret-value"}
        event.details["nested"] = {"password": "hunter2", "safe": True}

        stored = await repository.append_event(event)

        assert stored.details == {
            "user": "alice",
            "arguments": "[REDACTED]",
            "nested": {"password": "[REDACTED]", "safe": True},
        }
        async with database.connection() as connection:
            row = await (
                await connection.execute(
                    "SELECT details_json FROM audit_events WHERE event_id = ?", (event.id,)
                )
            ).fetchone()
        assert row is not None
        assert "/secret-value" not in row["details_json"]
        assert "hunter2" not in row["details_json"]
        retrieved = await repository.get_events_by_approval_id(APPROVAL_ID)
        assert retrieved[0].details == stored.details

    async def test_invalid_mutated_event_is_rejected(self, database: Database) -> None:
        """Revalidation rejects an invalid event before it reaches storage."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(approval_request_id=APPROVAL_ID, event_type="created")
        event.event_type = "unknown"

        with pytest.raises(SerializationError):
            await repository.append_event(event)

        assert await repository.get_events_by_approval_id(APPROVAL_ID) == []

    async def test_non_json_details_rejected(self, database: Database) -> None:
        """Details containing non-JSON values are rejected before insertion."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(
            approval_request_id=APPROVAL_ID,
            event_type="created",
            details={"created_at": datetime(2026, 1, 1)},
        )

        with pytest.raises(SerializationError):
            await repository.append_event(event)

    async def test_foreign_key_integrity(self, database: Database) -> None:
        """Audit events require an existing approval request."""
        repository = AuditRepository(database)
        event = AuditEvent(
            approval_request_id="ffffffffffffffff",
            event_type="created",
        )

        with pytest.raises(ApprovalNotFoundError) as exc_info:
            await repository.append_event(event)

        assert exc_info.value.approval_id == "ffffffffffffffff"

    async def test_duplicate_event_id_rejected(self, database: Database) -> None:
        """Duplicate audit event IDs are rejected safely."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        first = AuditEvent(approval_request_id=APPROVAL_ID, event_type="created")
        await repository.append_event(first)
        duplicate = AuditEvent(
            id=first.id,
            approval_request_id=APPROVAL_ID,
            event_type="approved",
        )

        with pytest.raises(DuplicateRecordError) as exc_info:
            await repository.append_event(duplicate)

        assert exc_info.value.record_id == first.id

    async def test_audit_events_are_append_only_in_database(self, database: Database) -> None:
        """SQLite triggers block updating or deleting stored audit events."""
        await _seed_approval(database)
        repository = AuditRepository(database)
        event = AuditEvent(approval_request_id=APPROVAL_ID, event_type="created")
        await repository.append_event(event)

        async with database.connection() as connection:
            with pytest.raises(sqlite3.IntegrityError):
                await connection.execute(
                    "UPDATE audit_events SET event_type = 'approved' WHERE event_id = ?",
                    (event.id,),
                )
            with pytest.raises(sqlite3.IntegrityError):
                await connection.execute(
                    "DELETE FROM audit_events WHERE event_id = ?",
                    (event.id,),
                )

        assert len(await repository.get_events_by_approval_id(APPROVAL_ID)) == 1

    async def test_corrupt_stored_event_is_reported_safely(self, database: Database) -> None:
        """Malformed persisted events raise a sanitized persistence exception."""
        await _seed_approval(database)
        async with database.connection() as connection:
            await connection.execute("PRAGMA ignore_check_constraints = ON")
            await connection.execute(
                """
                INSERT INTO audit_events (
                    event_id, approval_id, event_type, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    "fedcba9876543210",
                    APPROVAL_ID,
                    "not-a-real-event",
                    serialize_timestamp(datetime(2026, 1, 1)),
                ),
            )
            await connection.execute("PRAGMA ignore_check_constraints = OFF")

        with pytest.raises(PersistenceError):
            await AuditRepository(database).get_events_by_approval_id(APPROVAL_ID)


class TestAuditRepositoryFailurePaths:
    """Sanitized database errors for append and retrieval."""

    async def test_append_and_load_table_errors_are_sanitized(self, database: Database) -> None:
        await _seed_approval(database)
        repository = AuditRepository(database)
        async with database.connection() as connection:
            await connection.execute("ALTER TABLE audit_events RENAME TO audit_events_old")
        event = AuditEvent(approval_request_id=APPROVAL_ID, event_type="created")
        with pytest.raises(PersistenceError):
            await repository.append_event(event)
        with pytest.raises(PersistenceError):
            await repository.get_events_by_approval_id(APPROVAL_ID)
