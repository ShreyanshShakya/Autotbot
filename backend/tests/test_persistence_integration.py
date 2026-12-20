"""End-to-end persistence concurrency, rollback, and restart tests."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Coroutine
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.approval.models import ApprovalRequest, ApprovalStatus, AuditEvent
from app.core.exceptions import ApprovalError, ApprovalExpiredError, ConflictError
from app.database import (
    SCHEMA_VERSION,
    Database,
    DuplicateRecordError,
    PersistenceError,
    get_schema_version,
)
from app.database.serialization import serialize_timestamp
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository
from app.repositories.execution_repository import ExecutionRepository

BASE_TIME = datetime(2026, 5, 1, 10, 0, 0)


async def _race(coroutines: list[Coroutine[Any, Any, Any]]) -> list[Any]:
    """Start coroutine tasks together and collect values or exceptions."""
    gate = asyncio.Event()

    async def run(coroutine: Coroutine[Any, Any, Any]) -> Any:
        await gate.wait()
        return await coroutine

    tasks = [asyncio.create_task(run(coroutine)) for coroutine in coroutines]
    await asyncio.sleep(0)
    gate.set()
    return list(await asyncio.gather(*tasks, return_exceptions=True))


async def _initialize(path: Path) -> Database:
    database = Database(path)
    await database.initialize()
    return database


def _request(
    approval_id: str,
    *,
    created_at: datetime = BASE_TIME,
    expires_at: datetime | None = None,
) -> ApprovalRequest:
    return ApprovalRequest(
        id=approval_id,
        tool_name="create_note",
        arguments={"title": "Race", "tags": ["one"]},
        created_at=created_at,
        updated_at=created_at,
        expires_at=expires_at,
    )


class TestConcurrency:
    """Real file-SQLite contention across independent connections."""

    async def test_concurrent_approve_and_reject_have_single_winner(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "approve-reject.db")
        try:
            approvals = ApprovalRepository(database)
            audits = AuditRepository(database)
            for index in range(5):
                approval_id = f"{index:016x}"
                await approvals.create(_request(approval_id))
                results = await _race(
                    [
                        approvals.approve(approval_id, now=BASE_TIME + timedelta(seconds=1)),
                        approvals.reject(approval_id, now=BASE_TIME + timedelta(seconds=1)),
                    ]
                )
                successes = [item for item in results if isinstance(item, ApprovalRequest)]
                errors = [item for item in results if isinstance(item, BaseException)]
                assert len(successes) == 1
                assert len(errors) == 1
                assert isinstance(errors[0], ApprovalError)
                winner_status = successes[0].status
                assert winner_status in {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED}
                loaded = await approvals.get_by_id(approval_id)
                assert loaded is not None and loaded.status == winner_status
                events = await audits.get_events_by_approval_id(approval_id)
                expected_type = (
                    "approved" if winner_status == ApprovalStatus.APPROVED else "rejected"
                )
                assert [event.event_type for event in events] == ["created", expected_type]
        finally:
            await database.close()

    async def test_concurrent_claim_has_exactly_one_winner(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "claim-race.db")
        try:
            approvals = ApprovalRepository(database)
            executions = ExecutionRepository(database)
            audits = AuditRepository(database)
            for index in range(3):
                approval_id = f"{index + 100:016x}"
                await approvals.create(_request(approval_id))
                await approvals.approve(approval_id, now=BASE_TIME)
                claim_time = BASE_TIME + timedelta(seconds=1)
                results = await _race(
                    [
                        executions.claim(
                            approval_id,
                            actor=f"worker-{worker}",
                            now=claim_time + timedelta(milliseconds=worker),
                        )
                        for worker in range(5)
                    ]
                )
                winners = [item for item in results if isinstance(item, ApprovalRequest)]
                errors = [item for item in results if isinstance(item, BaseException)]
                assert len(winners) == 1
                assert winners[0].status == ApprovalStatus.EXECUTING
                assert len(errors) == 4
                assert all(isinstance(error, ConflictError) for error in errors)

                record = await executions.get_execution(approval_id)
                assert record is not None
                assert record.status.value == "executing"
                assert record.started_at == winners[0].executed_at
                events = await audits.get_events_by_approval_id(approval_id)
                assert [event.event_type for event in events].count("execution_claimed") == 1
        finally:
            await database.close()

    async def test_concurrent_terminal_completions_have_single_winner(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "completion-race.db")
        try:
            approvals = ApprovalRepository(database)
            executions = ExecutionRepository(database)
            audits = AuditRepository(database)
            approval_id = "aaaaaaaaaaaaaaaa"
            await approvals.create(_request(approval_id))
            await approvals.approve(approval_id, now=BASE_TIME)
            await executions.claim(approval_id, now=BASE_TIME + timedelta(seconds=1))

            finish_time = BASE_TIME + timedelta(seconds=2)
            results = await _race(
                [
                    executions.complete(
                        approval_id, {"winner": 1}, now=finish_time + timedelta(milliseconds=1)
                    ),
                    executions.complete(
                        approval_id, {"winner": 2}, now=finish_time + timedelta(milliseconds=2)
                    ),
                    executions.fail(
                        approval_id,
                        "confirmed failure",
                        now=finish_time + timedelta(milliseconds=3),
                    ),
                    executions.requires_reconciliation(
                        approval_id,
                        notes="ambiguous effect",
                        now=finish_time + timedelta(milliseconds=4),
                    ),
                ]
            )
            winners = [item for item in results if isinstance(item, ApprovalRequest)]
            errors = [item for item in results if isinstance(item, BaseException)]
            assert len(winners) == 1
            assert len(errors) == 3
            assert all(isinstance(error, ApprovalError) for error in errors)
            final_status = winners[0].status
            assert final_status in {
                ApprovalStatus.COMPLETED,
                ApprovalStatus.FAILED,
                ApprovalStatus.REQUIRES_RECONCILIATION,
            }

            loaded = await approvals.get_by_id(approval_id)
            assert loaded is not None and loaded.status == final_status
            record = await executions.get_execution(approval_id)
            assert record is not None
            assert record.status.value == final_status.value
            assert record.completed_at is not None
            events = await audits.get_events_by_approval_id(approval_id)
            terminal_events = [
                event
                for event in events
                if event.event_type in {"completed", "failed", "reconciliation_required"}
            ]
            assert len(terminal_events) == 1
            assert terminal_events[0].new_status == final_status

            with pytest.raises(ApprovalError):
                await executions.complete(approval_id, {"late": True})
        finally:
            await database.close()

    async def test_concurrent_expiry_races_are_serialized(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "expiry-race.db")
        try:
            approvals = ApprovalRepository(database)
            audits = AuditRepository(database)
            approval_id = "bbbbbbbbbbbbbbbb"
            await approvals.create(
                _request(approval_id, expires_at=BASE_TIME + timedelta(minutes=1))
            )
            after_expiry = BASE_TIME + timedelta(minutes=2)
            results = await _race(
                [
                    approvals.expire(approval_id, now=after_expiry),
                    approvals.expire(approval_id, now=after_expiry),
                    approvals.approve(approval_id, now=after_expiry),
                    approvals.reject(approval_id, now=after_expiry),
                ]
            )
            winners = [item for item in results if isinstance(item, ApprovalRequest)]
            errors = [item for item in results if isinstance(item, BaseException)]
            assert len(winners) == 1
            assert winners[0].status == ApprovalStatus.EXPIRED
            assert len(errors) == 3
            assert all(isinstance(error, ApprovalError) for error in errors)

            loaded = await approvals.get_by_id(approval_id)
            assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
            events = await audits.get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == ["created", "expired"]
        finally:
            await database.close()

    async def test_concurrent_approved_expiry_and_claim_have_single_winner(
        self, tmp_path: Path
    ) -> None:
        database = await _initialize(tmp_path / "approved-expiry-race.db")
        try:
            approvals = ApprovalRepository(database)
            executions = ExecutionRepository(database)
            audits = AuditRepository(database)
            expiry = BASE_TIME + timedelta(minutes=1)

            for index in range(5):
                approval_id = f"{index + 200:016x}"
                await approvals.create(_request(approval_id, expires_at=expiry))
                await approvals.approve(approval_id, actor="reviewer", now=BASE_TIME)
                results = await _race(
                    [
                        approvals.expire(approval_id, actor="sweeper", now=expiry),
                        executions.claim(
                            approval_id,
                            actor="worker",
                            now=expiry - timedelta(milliseconds=1),
                        ),
                    ]
                )
                winners = [item for item in results if isinstance(item, ApprovalRequest)]
                errors = [item for item in results if isinstance(item, BaseException)]
                assert len(winners) == 1
                assert len(errors) == 1
                assert isinstance(errors[0], ApprovalError)

                winner = winners[0]
                assert winner.status in {ApprovalStatus.EXPIRED, ApprovalStatus.EXECUTING}
                loaded = await approvals.get_by_id(approval_id)
                assert loaded is not None and loaded.status == winner.status
                record = await executions.get_execution(approval_id)
                events = await audits.get_events_by_approval_id(approval_id)
                if winner.status == ApprovalStatus.EXPIRED:
                    assert record is None
                    assert [event.event_type for event in events] == [
                        "created",
                        "approved",
                        "expired",
                    ]
                    assert events[-1].actor == "sweeper"
                    assert events[-1].previous_status == ApprovalStatus.APPROVED
                else:
                    assert record is not None and record.status.value == "executing"
                    assert [event.event_type for event in events] == [
                        "created",
                        "approved",
                        "execution_claimed",
                    ]
                    assert events[-1].actor == "worker"
                    assert events[-1].previous_status == ApprovalStatus.APPROVED
        finally:
            await database.close()

    async def test_concurrent_duplicate_create_only_persists_once(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "create-race.db")
        try:
            approvals = ApprovalRepository(database)
            approval_id = "cccccccccccccccc"
            results = await _race(
                [
                    approvals.create(_request(approval_id)),
                    approvals.create(_request(approval_id)),
                ]
            )
            winners = [item for item in results if isinstance(item, ApprovalRequest)]
            errors = [item for item in results if isinstance(item, BaseException)]
            assert len(winners) == 1
            assert len(errors) == 1
            assert isinstance(errors[0], DuplicateRecordError)
            events = await AuditRepository(database).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == ["created"]
        finally:
            await database.close()


class TestRollbackAndRestart:
    """Real transaction rollback, cleanup, and reopen persistence."""

    async def test_audit_insert_constraint_failure_rolls_back_lifecycle_update(
        self, tmp_path: Path
    ) -> None:
        database = await _initialize(tmp_path / "rollback.db")
        try:
            approvals = ApprovalRepository(database)
            audits = AuditRepository(database)
            approval_id = "dddddddddddddddd"
            await approvals.create(_request(approval_id))
            async with database.connection() as connection:
                await connection.execute(
                    """
                    CREATE TRIGGER fail_audit_insert
                    BEFORE INSERT ON audit_events
                    BEGIN
                        SELECT RAISE(ABORT, 'simulated audit insert failure');
                    END
                    """
                )

            with pytest.raises(PersistenceError):
                await approvals.approve(approval_id, now=BASE_TIME + timedelta(seconds=1))

            loaded = await approvals.get_by_id(approval_id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.PENDING
            assert loaded.updated_at == BASE_TIME
            events = await audits.get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == ["created"]

            async with database.connection() as connection:
                await connection.execute("DROP TRIGGER fail_audit_insert")
            approved = await approvals.approve(approval_id, now=BASE_TIME + timedelta(seconds=2))
            assert approved.status == ApprovalStatus.APPROVED
            events = await audits.get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == ["created", "approved"]
        finally:
            await database.close()

    async def test_completed_lifecycle_survives_close_and_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "restart.db"
        approval_id = "eeeeeeeeeeeeeeee"
        database = await _initialize(path)
        try:
            approvals = ApprovalRepository(database)
            executions = ExecutionRepository(database)
            await approvals.create(_request(approval_id))
            await approvals.approve(approval_id, actor="reviewer", now=BASE_TIME)
            await executions.claim(approval_id, now=BASE_TIME + timedelta(seconds=1))
            await executions.complete(
                approval_id,
                {"note_id": "n-42", "meta": {"tags": ["persisted"]}},
                actor="worker",
                now=BASE_TIME + timedelta(seconds=2),
            )
        finally:
            await database.close()

        reopened = await _initialize(path)
        try:
            assert reopened is not database
            assert await get_schema_version(reopened) == SCHEMA_VERSION
            loaded = await ApprovalRepository(reopened).get_by_id(approval_id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.COMPLETED
            assert loaded.arguments["title"] == "Race"
            assert loaded.execution_result == {
                "note_id": "n-42",
                "meta": {"tags": ["persisted"]},
            }
            with pytest.raises(TypeError):
                loaded.arguments["mutated"] = True  # type: ignore[index]

            record = await ExecutionRepository(reopened).get_execution(approval_id)
            assert record is not None
            assert record.status.value == "completed"
            assert record.started_at == BASE_TIME + timedelta(seconds=1)
            assert record.completed_at == BASE_TIME + timedelta(seconds=2)
            assert record.result == {
                "note_id": "n-42",
                "meta": {"tags": ["persisted"]},
            }
            events = await AuditRepository(reopened).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
                "completed",
            ]
            assert [event.actor for event in events] == [None, "reviewer", None, "worker"]
        finally:
            await reopened.close()

    async def test_expired_approved_state_survives_close_and_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "expired-restart.db"
        approval_id = "abababababababab"
        expiry = BASE_TIME + timedelta(minutes=1)
        database = await _initialize(path)
        try:
            approvals = ApprovalRepository(database)
            await approvals.create(_request(approval_id, expires_at=expiry))
            await approvals.approve(approval_id, actor="reviewer", now=BASE_TIME)
            expired = await approvals.expire(
                approval_id,
                actor="sweeper",
                now=expiry + timedelta(seconds=1),
            )
            assert expired.status == ApprovalStatus.EXPIRED
        finally:
            await database.close()

        reopened = await _initialize(path)
        try:
            loaded = await ApprovalRepository(reopened).get_by_id(approval_id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.EXPIRED
            assert loaded.executed_at is None
            events = await AuditRepository(reopened).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "expired",
            ]
            assert [event.actor for event in events] == [None, "reviewer", "sweeper"]
            with pytest.raises(ApprovalError):
                await ExecutionRepository(reopened).claim(
                    approval_id, now=expiry + timedelta(minutes=1)
                )
            with pytest.raises(ApprovalExpiredError):
                await ApprovalRepository(reopened).expire(
                    approval_id, now=expiry + timedelta(minutes=2)
                )
            repeated_events = await AuditRepository(reopened).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in repeated_events] == [
                "created",
                "approved",
                "expired",
            ]
        finally:
            await reopened.close()

    async def test_inflight_execution_survives_restart_without_automatic_retry(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "inflight.db"
        approval_id = "ffffffffffffffff"
        first = await _initialize(path)
        try:
            approvals = ApprovalRepository(first)
            await approvals.create(_request(approval_id))
            await approvals.approve(approval_id, now=BASE_TIME)
            await ExecutionRepository(first).claim(
                approval_id, now=BASE_TIME + timedelta(seconds=1)
            )
        finally:
            await first.close()

        second = await _initialize(path)
        try:
            approvals = ApprovalRepository(second)
            loaded = await approvals.get_by_id(approval_id)
            assert loaded is not None and loaded.status == ApprovalStatus.EXECUTING
            record = await ExecutionRepository(second).get_execution(approval_id)
            assert record is not None and record.status.value == "executing"
            events = await AuditRepository(second).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
            ]

            resolved = await ExecutionRepository(second).requires_reconciliation(
                approval_id,
                error="Process restarted during external call",
                notes="Manually verify whether the note was created",
                now=BASE_TIME + timedelta(minutes=1),
            )
            assert resolved.status == ApprovalStatus.REQUIRES_RECONCILIATION
        finally:
            await second.close()

        third = await _initialize(path)
        try:
            loaded = await ApprovalRepository(third).get_by_id(approval_id)
            assert loaded is not None
            assert loaded.status == ApprovalStatus.REQUIRES_RECONCILIATION
            assert loaded.reconciliation_notes == "Manually verify whether the note was created"
            events = await AuditRepository(third).get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
                "reconciliation_required",
            ]
        finally:
            await third.close()

    async def test_audit_event_cannot_be_mutated_after_restart(self, tmp_path: Path) -> None:
        path = tmp_path / "append-only.db"
        approval_id = "1111222233334444"
        database = await _initialize(path)
        try:
            await ApprovalRepository(database).create(_request(approval_id))
        finally:
            await database.close()

        reopened = await _initialize(path)
        try:
            async with reopened.connection() as connection:
                with pytest.raises(sqlite3.IntegrityError):
                    await connection.execute(
                        "DELETE FROM audit_events WHERE approval_id = ?", (approval_id,)
                    )
            events = await AuditRepository(reopened).get_events_by_approval_id(approval_id)
            assert len(events) == 1
            assert isinstance(events[0], AuditEvent)
        finally:
            await reopened.close()

    async def test_failed_transaction_leaves_database_usable(self, tmp_path: Path) -> None:
        database = await _initialize(tmp_path / "usable.db")
        try:
            async with database.connection() as connection:
                await connection.execute("CREATE TABLE writable_probe (value TEXT NOT NULL)")
            timestamp = serialize_timestamp(BASE_TIME)
            with pytest.raises(sqlite3.IntegrityError):
                async with database.transaction(immediate=True) as connection:
                    await connection.execute(
                        "INSERT INTO writable_probe (value) VALUES (?)", ("rolled-back",)
                    )
                    await connection.execute(
                        """
                        INSERT INTO audit_events (
                            event_id, approval_id, event_type, created_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        ("9999999999999999", "aaaaaaaaaaaaaaaa", "created", timestamp),
                    )
            async with database.transaction(immediate=True) as connection:
                await connection.execute(
                    "INSERT INTO writable_probe (value) VALUES (?)", ("committed",)
                )
            async with database.connection() as connection:
                rows = list(
                    await (await connection.execute("SELECT value FROM writable_probe")).fetchall()
                )
            assert [row["value"] for row in rows] == ["committed"]
        finally:
            await database.close()
