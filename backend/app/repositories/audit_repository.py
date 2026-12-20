"""Append-only persistence for approval lifecycle audit events."""

from __future__ import annotations

import sqlite3

from pydantic import Field, ValidationError

from app.approval.models import ApprovalStatus, AuditEvent
from app.core.exceptions import ApprovalNotFoundError
from app.database.exceptions import (
    DuplicateRecordError,
    PersistenceError,
    SerializationError,
)
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    serialize_json,
    serialize_timestamp,
)
from app.repositories.base import BaseRepository


class AuditEventRecord(AuditEvent):
    """Persisted audit event including lifecycle context columns."""

    actor: str | None = Field(default=None, description="Actor or actor reference")
    previous_status: ApprovalStatus | None = Field(
        default=None, description="Lifecycle status before the event"
    )
    new_status: ApprovalStatus | None = Field(
        default=None, description="Lifecycle status after the event"
    )


class AuditRepository(BaseRepository):
    """Append-only repository for sanitized approval audit events."""

    async def append_event(
        self,
        event: AuditEvent,
        *,
        actor: str | None = None,
        previous_status: ApprovalStatus | None = None,
        new_status: ApprovalStatus | None = None,
    ) -> AuditEventRecord:
        """Persist an audit event after revalidating and sanitizing its details."""
        canonical_event = self._canonicalize_event(event)
        details_json = (
            serialize_json(canonical_event.details) if canonical_event.details is not None else None
        )
        created_at = serialize_timestamp(canonical_event.created_at)
        previous_value = previous_status.value if previous_status is not None else None
        new_value = new_status.value if new_status is not None else None

        async with self._database.transaction(immediate=True) as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO audit_events (
                        event_id, approval_id, event_type, created_at,
                        actor, previous_status, new_status, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        canonical_event.id,
                        canonical_event.approval_request_id,
                        canonical_event.event_type,
                        created_at,
                        actor,
                        previous_value,
                        new_value,
                        details_json,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                self._raise_integrity_error(exc, canonical_event)
            except sqlite3.Error as exc:
                raise PersistenceError("Failed to persist audit event") from exc

        return AuditEventRecord(
            id=canonical_event.id,
            approval_request_id=canonical_event.approval_request_id,
            event_type=canonical_event.event_type,
            details=canonical_event.details,
            created_at=canonical_event.created_at,
            actor=actor,
            previous_status=previous_status,
            new_status=new_status,
        )

    async def get_events_by_approval_id(self, approval_id: str) -> list[AuditEventRecord]:
        """Return audit events in chronological, deterministic insertion order."""
        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT
                        event_id, approval_id, event_type, created_at,
                        actor, previous_status, new_status, details_json
                    FROM audit_events
                    WHERE approval_id = ?
                    ORDER BY created_at ASC, sequence ASC
                    """,
                    (approval_id,),
                )
                rows = list(await cursor.fetchall())
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to load audit events") from exc

        return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _canonicalize_event(event: AuditEvent) -> AuditEvent:
        try:
            return AuditEvent.model_validate(event.model_dump())
        except ValidationError as exc:
            raise SerializationError("Audit event validation failed") from exc

    @staticmethod
    def _raise_integrity_error(exc: sqlite3.IntegrityError, event: AuditEvent) -> None:
        message = str(exc).lower()
        if "foreign key" in message:
            raise ApprovalNotFoundError(event.approval_request_id) from exc
        if "unique" in message or "primary key" in message:
            raise DuplicateRecordError("Audit event", event.id) from exc
        raise PersistenceError("Failed to persist audit event") from exc

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AuditEventRecord:
        try:
            created_at = deserialize_timestamp(row["created_at"])
            if created_at is None:
                raise SerializationError("Audit event timestamp is missing")
            previous_raw = row["previous_status"]
            new_raw = row["new_status"]
            return AuditEventRecord(
                id=row["event_id"],
                approval_request_id=row["approval_id"],
                event_type=row["event_type"],
                details=deserialize_json(row["details_json"]),
                created_at=created_at,
                actor=row["actor"],
                previous_status=(
                    ApprovalStatus(previous_raw) if previous_raw is not None else None
                ),
                new_status=ApprovalStatus(new_raw) if new_raw is not None else None,
            )
        except (PersistenceError, ValidationError, ValueError, TypeError) as exc:
            raise PersistenceError("Stored audit event is invalid") from exc
