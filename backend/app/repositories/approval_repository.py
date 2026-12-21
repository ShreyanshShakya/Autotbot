"""Persistent approval request repository with conditional lifecycle updates."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import aiosqlite
from pydantic import ValidationError

from app.approval.models import (
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    ensure_valid_transition,
)
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ConflictError,
)
from app.database.connection import Database
from app.database.exceptions import (
    DuplicateRecordError,
    PersistenceError,
    SerializationError,
)
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    normalize_utc,
    serialize_json,
    serialize_timestamp,
    utc_now,
)
from app.repositories.audit_repository import AuditRepository
from app.repositories.base import BaseRepository

_APPROVAL_TO_EXECUTION_STATUS: dict[ApprovalStatus, ExecutionStatus] = {
    ApprovalStatus.PENDING: ExecutionStatus.PENDING,
    ApprovalStatus.APPROVED: ExecutionStatus.PENDING,
    ApprovalStatus.EXECUTING: ExecutionStatus.EXECUTING,
    ApprovalStatus.COMPLETED: ExecutionStatus.COMPLETED,
    ApprovalStatus.FAILED: ExecutionStatus.FAILED,
    ApprovalStatus.REJECTED: ExecutionStatus.REJECTED,
    ApprovalStatus.EXPIRED: ExecutionStatus.EXPIRED,
    ApprovalStatus.REQUIRES_RECONCILIATION: ExecutionStatus.REQUIRES_RECONCILIATION,
}

_SELECT_APPROVAL_COLUMNS = """
    approval_id, tool_name, owner_id, conversation_id, batch_id,
    arguments_json, approval_status, execution_status,
    created_at, updated_at, expires_at, executed_at,
    execution_result_json, execution_error, reconciliation_notes
"""


async def fetch_approval_row(
    connection: aiosqlite.Connection, approval_id: str
) -> sqlite3.Row | None:
    """Fetch a raw approval row inside an existing connection scope."""
    cursor = await connection.execute(
        f"SELECT {_SELECT_APPROVAL_COLUMNS} FROM approval_requests WHERE approval_id = ?",
        (approval_id,),
    )
    row = await cursor.fetchone()
    return row


def row_to_approval_request(row: sqlite3.Row) -> ApprovalRequest:
    """Revalidate a persisted approval row as an untrusted record."""
    try:
        status = ApprovalStatus(row["approval_status"])
        execution_status = ExecutionStatus(row["execution_status"])
        if _APPROVAL_TO_EXECUTION_STATUS[status] is not execution_status:
            raise PersistenceError("Stored approval execution status is inconsistent")
        created_at = deserialize_timestamp(row["created_at"])
        updated_at = deserialize_timestamp(row["updated_at"])
        if created_at is None or updated_at is None:
            raise SerializationError("Stored approval timestamps are missing")
        arguments = deserialize_json(row["arguments_json"])
        if not isinstance(arguments, Mapping):
            raise SerializationError("Stored approval arguments are not an object")
        execution_result = (
            deserialize_json(row["execution_result_json"])
            if row["execution_result_json"] is not None
            else None
        )
        return ApprovalRequest.model_validate(
            {
                "id": row["approval_id"],
                "tool_name": row["tool_name"],
                "owner_id": row["owner_id"],
                "conversation_id": row["conversation_id"],
                "batch_id": row["batch_id"],
                "arguments": arguments,
                "status": status,
                "created_at": created_at,
                "updated_at": updated_at,
                "expires_at": deserialize_timestamp(row["expires_at"]),
                "execution_result": execution_result,
                "execution_error": row["execution_error"],
                "executed_at": deserialize_timestamp(row["executed_at"]),
                "reconciliation_notes": row["reconciliation_notes"],
            }
        )
    except PersistenceError:
        raise
    except (ValidationError, ValueError, TypeError, KeyError) as exc:
        raise PersistenceError("Stored approval request is invalid") from exc


def _canonicalize_request(request: ApprovalRequest) -> ApprovalRequest:
    """Revalidate an approval request before persisting it."""
    try:
        return ApprovalRequest.model_validate(request.model_dump(mode="python"))
    except ValidationError as exc:
        raise SerializationError("Approval request validation failed") from exc


def _normalize_now(now: datetime | None) -> datetime:
    """Return a naive UTC timestamp for repository operations."""
    return normalize_utc(now) if now is not None else utc_now()


def _normalized_details(
    base: Mapping[str, Any], details: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Combine default audit context with sanitized caller details."""
    combined: dict[str, Any] = dict(base)
    if details is not None:
        combined.update(details)
    return combined


class ApprovalRepository(BaseRepository):
    """Persist and transition approval requests using conditional SQL updates."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self._audit = AuditRepository(database)

    async def create(
        self,
        approval_request: ApprovalRequest,
        *,
        actor: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Insert a new approval request and its creation audit event atomically."""
        canonical = _canonicalize_request(approval_request)
        arguments_json = serialize_json(canonical.model_dump(mode="python")["arguments"])
        execution_status = _APPROVAL_TO_EXECUTION_STATUS[canonical.status]
        execution_result_json = (
            serialize_json(canonical.execution_result)
            if canonical.execution_result is not None
            else None
        )

        async with self._database.transaction(immediate=True) as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO approval_requests (
                        approval_id, tool_name, owner_id, conversation_id, batch_id,
                        arguments_json, approval_status, execution_status,
                        created_at, updated_at, expires_at, executed_at,
                        execution_result_json, execution_error,
                        reconciliation_notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        canonical.id,
                        canonical.tool_name,
                        canonical.owner_id,
                        canonical.conversation_id,
                        canonical.batch_id,
                        arguments_json,
                        canonical.status.value,
                        execution_status.value,
                        serialize_timestamp(canonical.created_at),
                        serialize_timestamp(canonical.updated_at),
                        serialize_timestamp(canonical.expires_at)
                        if canonical.expires_at is not None
                        else None,
                        serialize_timestamp(canonical.executed_at)
                        if canonical.executed_at is not None
                        else None,
                        execution_result_json,
                        canonical.execution_error,
                        canonical.reconciliation_notes,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                message = str(exc).lower()
                if "unique" in message or "primary key" in message:
                    raise DuplicateRecordError("Approval request", canonical.id) from exc
                raise PersistenceError("Approval request violates persistence constraints") from exc
            except sqlite3.Error as exc:
                raise PersistenceError("Failed to persist approval request") from exc

            await self._audit.append_event(
                AuditEvent(
                    approval_request_id=canonical.id,
                    event_type="created",
                    details=_normalized_details({"tool_name": canonical.tool_name}, details),
                    created_at=canonical.created_at,
                ),
                actor=actor,
                new_status=canonical.status,
            )

        return canonical

    async def get_by_id(
        self,
        approval_id: str,
        owner_id: str | None = None,
    ) -> ApprovalRequest | None:
        """Return a reconstructed approval request, or None when missing.

        When ``owner_id`` is provided, only rows owned by that user are
        returned, enforcing user isolation.
        """
        try:
            async with self._database.connection() as connection:
                if owner_id is not None:
                    cursor = await connection.execute(
                        f"SELECT {_SELECT_APPROVAL_COLUMNS} FROM approval_requests "
                        "WHERE approval_id = ? AND owner_id = ?",
                        (approval_id, owner_id),
                    )
                    row = await cursor.fetchone()
                else:
                    row = await fetch_approval_row(connection, approval_id)
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to load approval request") from exc
        if row is None:
            return None
        return row_to_approval_request(row)

    async def list_pending(
        self,
        *,
        now: datetime | None = None,
        include_expired: bool = False,
        limit: int = 100,
        offset: int = 0,
        owner_id: str | None = None,
    ) -> list[ApprovalRequest]:
        """List pending approvals deterministically, excluding expired entries by default.

        When ``owner_id`` is provided, only that user's pending approvals are
        returned, enforcing user isolation.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        if offset < 0:
            raise ValueError("offset must not be negative")
        timestamp = _normalize_now(now)
        query = (
            f"SELECT {_SELECT_APPROVAL_COLUMNS} FROM approval_requests WHERE approval_status = ?"
        )
        params: list[Any] = [ApprovalStatus.PENDING.value]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        if not include_expired:
            query += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(serialize_timestamp(timestamp))
        query += " ORDER BY created_at ASC, approval_id ASC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(query, params)
                rows = list(await cursor.fetchall())
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to list pending approvals") from exc
        return [row_to_approval_request(row) for row in rows]

    async def approve(
        self,
        approval_id: str,
        *,
        owner_id: str | None = None,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Transition PENDING to APPROVED when not expired."""
        return await self._transition(
            approval_id,
            owner_id=owner_id,
            source=ApprovalStatus.PENDING,
            target=ApprovalStatus.APPROVED,
            event_type="approved",
            actor=actor,
            now=now,
            details=details,
        )

    async def reject(
        self,
        approval_id: str,
        *,
        owner_id: str | None = None,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Transition PENDING to REJECTED when not expired."""
        return await self._transition(
            approval_id,
            owner_id=owner_id,
            source=ApprovalStatus.PENDING,
            target=ApprovalStatus.REJECTED,
            event_type="rejected",
            actor=actor,
            now=now,
            details=details,
        )

    async def expire(
        self,
        approval_id: str,
        *,
        owner_id: str | None = None,
        actor: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Atomically transition a due PENDING or APPROVED request to EXPIRED.

        The status update and its ``expired`` audit event commit in the same
        ``BEGIN IMMEDIATE`` transaction. Repeated calls on an already expired
        request raise ``ApprovalExpiredError`` without changing state or adding
        an audit event.
        """
        timestamp = _normalize_now(now)
        timestamp_text = serialize_timestamp(timestamp)
        async with self._database.transaction(immediate=True) as connection:
            row = await fetch_approval_row(connection, approval_id)
            if row is None:
                raise ApprovalNotFoundError(approval_id)
            current = row_to_approval_request(row)
            if owner_id is not None and current.owner_id != owner_id:
                raise ApprovalNotFoundError(approval_id)
            if current.status == ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError(
                    "Approval request is already expired",
                    approval_id,
                    current.status.value,
                )
            if current.status not in {ApprovalStatus.PENDING, ApprovalStatus.APPROVED}:
                ensure_valid_transition(current.status, ApprovalStatus.EXPIRED)
            if current.expires_at is None or current.expires_at > timestamp:
                raise ConflictError(
                    "Approval request is not yet expired",
                    approval_id,
                    current.status.value,
                )
            ensure_valid_transition(current.status, ApprovalStatus.EXPIRED)
            cursor = await connection.execute(
                """
                UPDATE approval_requests
                SET approval_status = ?, execution_status = ?, updated_at = ?
                WHERE approval_id = ? AND approval_status = ?
                  AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (
                    ApprovalStatus.EXPIRED.value,
                    ExecutionStatus.EXPIRED.value,
                    serialize_timestamp(max(timestamp, current.updated_at)),
                    approval_id,
                    current.status.value,
                    timestamp_text,
                ),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    "Approval request state changed concurrently",
                    approval_id,
                    current.status.value,
                )
            await self._audit.append_event(
                self._event(
                    approval_id,
                    "expired",
                    timestamp,
                    details=_normalized_details(
                        {"tool_name": current.tool_name},
                        details,
                    ),
                ),
                actor=actor,
                previous_status=current.status,
                new_status=ApprovalStatus.EXPIRED,
            )
            updated = await fetch_approval_row(connection, approval_id)
            if updated is None:
                raise PersistenceError("Updated approval request could not be reloaded")
            return row_to_approval_request(updated)

    async def expire_due(
        self,
        *,
        actor: str | None = None,
        now: datetime | None = None,
    ) -> list[ApprovalRequest]:
        """Expire all due pending approvals atomically, returning the updated records."""
        timestamp = _normalize_now(now)
        timestamp_text = serialize_timestamp(timestamp)
        expired: list[ApprovalRequest] = []
        async with self._database.transaction(immediate=True) as connection:
            cursor = await connection.execute(
                """
                SELECT approval_id, tool_name, updated_at
                FROM approval_requests
                WHERE approval_status = ? AND expires_at IS NOT NULL AND expires_at <= ?
                ORDER BY expires_at ASC, approval_id ASC
                """,
                (ApprovalStatus.PENDING.value, timestamp_text),
            )
            due_rows = list(await cursor.fetchall())
            for due in due_rows:
                current_updated = deserialize_timestamp(due["updated_at"])
                if current_updated is None:
                    raise SerializationError("Stored approval timestamp is missing")
                update_cursor = await connection.execute(
                    """
                    UPDATE approval_requests
                    SET approval_status = ?, execution_status = ?, updated_at = ?
                    WHERE approval_id = ? AND approval_status = ?
                      AND expires_at IS NOT NULL AND expires_at <= ?
                    """,
                    (
                        ApprovalStatus.EXPIRED.value,
                        ExecutionStatus.EXPIRED.value,
                        serialize_timestamp(max(timestamp, current_updated)),
                        due["approval_id"],
                        ApprovalStatus.PENDING.value,
                        timestamp_text,
                    ),
                )
                if update_cursor.rowcount != 1:
                    continue
                await self._audit.append_event(
                    AuditEvent(
                        approval_request_id=due["approval_id"],
                        event_type="expired",
                        details={"tool_name": due["tool_name"]},
                        created_at=timestamp,
                    ),
                    actor=actor,
                    previous_status=ApprovalStatus.PENDING,
                    new_status=ApprovalStatus.EXPIRED,
                )
                updated = await fetch_approval_row(connection, due["approval_id"])
                if updated is None:
                    raise PersistenceError("Updated approval request could not be reloaded")
                expired.append(row_to_approval_request(updated))
        return expired

    async def _transition(
        self,
        approval_id: str,
        *,
        owner_id: str | None = None,
        source: ApprovalStatus,
        target: ApprovalStatus,
        event_type: str,
        actor: str | None,
        now: datetime | None,
        details: Mapping[str, Any] | None,
    ) -> ApprovalRequest:
        timestamp = _normalize_now(now)
        timestamp_text = serialize_timestamp(timestamp)
        async with self._database.transaction(immediate=True) as connection:
            row = await fetch_approval_row(connection, approval_id)
            if row is None:
                raise ApprovalNotFoundError(approval_id)
            current = row_to_approval_request(row)
            if owner_id is not None and current.owner_id != owner_id:
                raise ApprovalNotFoundError(approval_id)
            if current.status == target:
                raise ConflictError(
                    f"Approval request is already {target.value}",
                    approval_id,
                    current.status.value,
                )
            if current.status != source:
                ensure_valid_transition(current.status, target)
            if current.expires_at is not None and current.expires_at <= timestamp:
                raise ApprovalExpiredError(
                    "Approval request has expired",
                    approval_id,
                    current.status.value,
                )
            ensure_valid_transition(current.status, target)
            execution_status = _APPROVAL_TO_EXECUTION_STATUS[target]
            updated_at = serialize_timestamp(max(timestamp, current.updated_at))
            params: list[Any] = [
                target.value,
                execution_status.value,
                updated_at,
                approval_id,
                source.value,
            ]
            where_clause = "WHERE approval_id = ? AND approval_status = ?"
            if owner_id is not None:
                where_clause += " AND owner_id = ?"
                params.append(owner_id)
            where_clause += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(timestamp_text)
            cursor = await connection.execute(
                f"""
                UPDATE approval_requests
                SET approval_status = ?, execution_status = ?, updated_at = ?
                {where_clause}
                """,
                tuple(params),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    "Approval request state changed concurrently",
                    approval_id,
                    current.status.value,
                )
            await self._audit.append_event(
                self._event(
                    approval_id,
                    event_type,
                    timestamp,
                    details=_normalized_details({"tool_name": current.tool_name}, details),
                ),
                actor=actor,
                previous_status=source,
                new_status=target,
            )
            updated = await fetch_approval_row(connection, approval_id)
            if updated is None:
                raise PersistenceError("Updated approval request could not be reloaded")
            return row_to_approval_request(updated)

    @staticmethod
    def _event(
        approval_id: str,
        event_type: str,
        timestamp: datetime,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        return AuditEvent(
            approval_request_id=approval_id,
            event_type=event_type,
            details=dict(details) if details is not None else None,
            created_at=timestamp,
        )

    async def list_by_batch(
        self,
        batch_id: str,
        owner_id: str | None = None,
    ) -> list[ApprovalRequest]:
        """List all approval requests associated with a batch, optionally scoped by owner."""
        query = f"SELECT {_SELECT_APPROVAL_COLUMNS} FROM approval_requests WHERE batch_id = ?"
        params: list[Any] = [batch_id]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        query += " ORDER BY created_at ASC, approval_id ASC"
        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(query, params)
                rows = list(await cursor.fetchall())
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to list approvals by batch") from exc
        return [row_to_approval_request(row) for row in rows]


__all__ = [
    "ApprovalRepository",
    "fetch_approval_row",
    "row_to_approval_request",
]
