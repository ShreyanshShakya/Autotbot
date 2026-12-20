"""Atomic execution claim and completion persistence."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.approval.models import (
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    ensure_valid_transition,
)
from app.core.exceptions import ApprovalExpiredError, ApprovalNotFoundError, ConflictError
from app.database.connection import Database
from app.database.exceptions import PersistenceError, SerializationError
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    normalize_utc,
    serialize_json,
    serialize_timestamp,
    utc_now,
)
from app.repositories.approval_repository import (
    fetch_approval_row,
    row_to_approval_request,
)
from app.repositories.audit_repository import AuditRepository
from app.repositories.base import BaseRepository

_EXECUTION_RECORD_STATUSES = frozenset(
    {
        ExecutionStatus.EXECUTING,
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.REQUIRES_RECONCILIATION,
    }
)
_ERROR_STATUSES = frozenset({ExecutionStatus.FAILED, ExecutionStatus.REQUIRES_RECONCILIATION})


class ExecutionRecord(BaseModel):
    """Validated persisted execution lifecycle row."""

    model_config = {"frozen": True}

    approval_id: str = Field(min_length=16, max_length=16)
    status: ExecutionStatus
    started_at: datetime
    completed_at: datetime | None = None
    result: Any | None = None
    error: str | None = None
    reconciliation_notes: str | None = None

    @field_validator("status")
    @classmethod
    def _validate_status(cls, value: ExecutionStatus) -> ExecutionStatus:
        if value not in _EXECUTION_RECORD_STATUSES:
            raise ValueError("execution record status is not executable lifecycle state")
        return value

    @model_validator(mode="after")
    def _validate_invariants(self) -> ExecutionRecord:
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError("completed_at must not be earlier than started_at")
        if self.status == ExecutionStatus.EXECUTING and self.completed_at is not None:
            raise ValueError("executing record must not have completed_at")
        if self.status != ExecutionStatus.EXECUTING and self.completed_at is None:
            raise ValueError("finished record requires completed_at")
        if self.result is not None and self.status != ExecutionStatus.COMPLETED:
            raise ValueError("result is only valid when status is completed")
        if self.error is not None:
            if not self.error.strip():
                raise ValueError("error must not be blank")
            if self.status not in _ERROR_STATUSES:
                raise ValueError("error is only valid for failed or reconciliation states")
        if self.status == ExecutionStatus.FAILED and self.error is None:
            raise ValueError("failed record requires error")
        if (
            self.reconciliation_notes is not None
            and self.status != ExecutionStatus.REQUIRES_RECONCILIATION
        ):
            raise ValueError("reconciliation_notes require reconciliation status")
        return self


def _normalize_now(now: datetime | None) -> datetime:
    return normalize_utc(now) if now is not None else utc_now()


def _validate_error(error: str) -> str:
    if not error.strip():
        raise ValueError("error must not be blank")
    return error


def _validate_notes(notes: str | None) -> str | None:
    if notes is not None and not notes.strip():
        raise ValueError("notes must not be blank when provided")
    return notes


class ExecutionRepository(BaseRepository):
    """Claim approved requests and record execution outcomes conditionally."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self._audit = AuditRepository(database)

    async def claim(
        self,
        approval_id: str,
        *,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Atomically claim an approved approval for execution."""
        timestamp = _normalize_now(now)
        timestamp_text = serialize_timestamp(timestamp)
        async with self._database.transaction(immediate=True) as connection:
            row = await fetch_approval_row(connection, approval_id)
            if row is None:
                raise ApprovalNotFoundError(approval_id)
            current = row_to_approval_request(row)
            if current.status == ApprovalStatus.EXECUTING:
                raise ConflictError(
                    "Approval request is already executing",
                    approval_id,
                    current.status.value,
                )
            if current.status == ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError(
                    "Approval request is already expired",
                    approval_id,
                    current.status.value,
                )
            if current.expires_at is not None and current.expires_at <= timestamp:
                raise ApprovalExpiredError(
                    "Approval request has expired",
                    approval_id,
                    current.status.value,
                )
            if current.status != ApprovalStatus.APPROVED:
                ensure_valid_transition(current.status, ApprovalStatus.EXECUTING)
            ensure_valid_transition(current.status, ApprovalStatus.EXECUTING)
            cursor = await connection.execute(
                """
                UPDATE approval_requests
                SET approval_status = ?, execution_status = ?, updated_at = ?,
                    executed_at = COALESCE(executed_at, ?)
                WHERE approval_id = ? AND approval_status = ?
                  AND (expires_at IS NULL OR expires_at > ?)
                """,
                (
                    ApprovalStatus.EXECUTING.value,
                    ExecutionStatus.EXECUTING.value,
                    serialize_timestamp(max(timestamp, current.updated_at)),
                    timestamp_text,
                    approval_id,
                    ApprovalStatus.APPROVED.value,
                    timestamp_text,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    "Approval request state changed concurrently",
                    approval_id,
                    current.status.value,
                )
            try:
                await connection.execute(
                    """
                    INSERT INTO execution_records (
                        approval_id, status, started_at
                    ) VALUES (?, ?, ?)
                    """,
                    (approval_id, ExecutionStatus.EXECUTING.value, timestamp_text),
                )
            except sqlite3.IntegrityError as exc:
                raise ConflictError(
                    "Execution record already exists for approval request",
                    approval_id,
                    current.status.value,
                ) from exc
            await self._append_audit(
                approval_id,
                event_type="execution_claimed",
                timestamp=timestamp,
                previous_status=ApprovalStatus.APPROVED,
                new_status=ApprovalStatus.EXECUTING,
                tool_name=current.tool_name,
                actor=actor,
                details=details,
            )
            updated = await fetch_approval_row(connection, approval_id)
            if updated is None:
                raise PersistenceError("Claimed approval request could not be reloaded")
            return row_to_approval_request(updated)

    async def complete(
        self,
        approval_id: str,
        result: Any,
        *,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Mark an executing request completed with a JSON-compatible result."""
        result_json = serialize_json(result)
        timestamp = _normalize_now(now)
        return await self._finish(
            approval_id,
            target=ApprovalStatus.COMPLETED,
            event_type="completed",
            result_json=result_json,
            error=None,
            notes=None,
            timestamp=timestamp,
            actor=actor,
            details=details,
        )

    async def fail(
        self,
        approval_id: str,
        error: str,
        *,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Mark an executing request failed after a confirmed failure."""
        validated_error = _validate_error(error)
        timestamp = _normalize_now(now)
        return await self._finish(
            approval_id,
            target=ApprovalStatus.FAILED,
            event_type="failed",
            result_json=None,
            error=validated_error,
            notes=None,
            timestamp=timestamp,
            actor=actor,
            details=details,
        )

    async def requires_reconciliation(
        self,
        approval_id: str,
        *,
        error: str | None = None,
        notes: str | None = None,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Record an uncertain external effect requiring manual reconciliation."""
        validated_error = _validate_error(error) if error is not None else None
        validated_notes = _validate_notes(notes)
        timestamp = _normalize_now(now)
        return await self._finish(
            approval_id,
            target=ApprovalStatus.REQUIRES_RECONCILIATION,
            event_type="reconciliation_required",
            result_json=None,
            error=validated_error,
            notes=validated_notes,
            timestamp=timestamp,
            actor=actor,
            details=details,
        )

    async def get_execution(self, approval_id: str) -> ExecutionRecord | None:
        """Return the validated execution record for an approval, if present."""
        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT
                        approval_id, status, started_at, completed_at,
                        result_json, error, reconciliation_notes
                    FROM execution_records
                    WHERE approval_id = ?
                    """,
                    (approval_id,),
                )
                row = await cursor.fetchone()
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to load execution record") from exc
        if row is None:
            return None
        return self._row_to_record(row)

    async def _finish(
        self,
        approval_id: str,
        *,
        target: ApprovalStatus,
        event_type: str,
        result_json: str | None,
        error: str | None,
        notes: str | None,
        timestamp: datetime,
        actor: str | None,
        details: Mapping[str, Any] | None,
    ) -> ApprovalRequest:
        source = ApprovalStatus.EXECUTING
        execution_status = ExecutionStatus(target.value)
        timestamp_text = serialize_timestamp(timestamp)
        async with self._database.transaction(immediate=True) as connection:
            row = await fetch_approval_row(connection, approval_id)
            if row is None:
                raise ApprovalNotFoundError(approval_id)
            current = row_to_approval_request(row)
            if current.status != source:
                if current.status == target:
                    raise ConflictError(
                        f"Approval request is already {target.value}",
                        approval_id,
                        current.status.value,
                    )
                ensure_valid_transition(current.status, target)
            ensure_valid_transition(source, target)
            updated_at = serialize_timestamp(max(timestamp, current.updated_at))
            cursor = await connection.execute(
                """
                UPDATE approval_requests
                SET approval_status = ?, execution_status = ?, updated_at = ?,
                    executed_at = COALESCE(executed_at, ?),
                    execution_result_json = ?, execution_error = ?,
                    reconciliation_notes = ?
                WHERE approval_id = ? AND approval_status = ?
                """,
                (
                    target.value,
                    execution_status.value,
                    updated_at,
                    timestamp_text,
                    result_json,
                    error,
                    notes,
                    approval_id,
                    source.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    "Approval request state changed concurrently",
                    approval_id,
                    current.status.value,
                )
            execution_cursor = await connection.execute(
                """
                UPDATE execution_records
                SET status = ?, completed_at = ?, result_json = ?,
                    error = ?, reconciliation_notes = ?
                WHERE approval_id = ? AND status = ?
                """,
                (
                    execution_status.value,
                    timestamp_text,
                    result_json,
                    error,
                    notes,
                    approval_id,
                    ExecutionStatus.EXECUTING.value,
                ),
            )
            if execution_cursor.rowcount != 1:
                raise ConflictError(
                    "Execution record is not in an executing state",
                    approval_id,
                    current.status.value,
                )
            await self._append_audit(
                approval_id,
                event_type=event_type,
                timestamp=timestamp,
                previous_status=source,
                new_status=target,
                tool_name=current.tool_name,
                actor=actor,
                details=details,
            )
            updated = await fetch_approval_row(connection, approval_id)
            if updated is None:
                raise PersistenceError("Updated approval request could not be reloaded")
            return row_to_approval_request(updated)

    async def _append_audit(
        self,
        approval_id: str,
        *,
        event_type: str,
        timestamp: datetime,
        previous_status: ApprovalStatus,
        new_status: ApprovalStatus,
        tool_name: str,
        actor: str | None,
        details: Mapping[str, Any] | None,
    ) -> None:
        audit_details: dict[str, Any] = {"tool_name": tool_name}
        if details is not None:
            audit_details.update(details)
        await self._audit.append_event(
            AuditEvent(
                approval_request_id=approval_id,
                event_type=event_type,
                details=audit_details,
                created_at=timestamp,
            ),
            actor=actor,
            previous_status=previous_status,
            new_status=new_status,
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ExecutionRecord:
        try:
            started_at = deserialize_timestamp(row["started_at"])
            if started_at is None:
                raise SerializationError("Execution start timestamp is missing")
            result = (
                deserialize_json(row["result_json"]) if row["result_json"] is not None else None
            )
            return ExecutionRecord(
                approval_id=row["approval_id"],
                status=ExecutionStatus(row["status"]),
                started_at=started_at,
                completed_at=deserialize_timestamp(row["completed_at"]),
                result=result,
                error=row["error"],
                reconciliation_notes=row["reconciliation_notes"],
            )
        except PersistenceError:
            raise
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            raise PersistenceError("Stored execution record is invalid") from exc


__all__ = ["ExecutionRecord", "ExecutionRepository"]
