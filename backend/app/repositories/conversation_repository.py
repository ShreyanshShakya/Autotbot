"""Persistent conversation repository with optimistic concurrency."""

from __future__ import annotations

import sqlite3
from typing import Any

from app.agent.models import PendingAction
from app.conversation.models import (
    Conversation,
    ConversationMessage,
    ConversationStatus,
)
from app.database.connection import Database
from app.database.exceptions import PersistenceError, SerializationError
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    serialize_json,
    serialize_timestamp,
    utc_now,
)
from app.repositories.base import BaseRepository

_SELECT_CONVERSATION_COLUMNS = """
    conversation_id, owner_id, messages_json, deferred_calls_json, status,
    created_at, updated_at, version
"""


def _row_to_conversation(row: sqlite3.Row) -> Conversation:
    """Reconstruct a Conversation from a persisted row."""
    try:
        messages_raw = deserialize_json(row["messages_json"])
        if not isinstance(messages_raw, list):
            raise PersistenceError("Stored conversation messages are not an array")
        parsed: list[ConversationMessage] = []
        for item in messages_raw:
            if isinstance(item, dict):
                parsed.append(ConversationMessage(**item))
        deferred_raw = deserialize_json(row["deferred_calls_json"])
        if not isinstance(deferred_raw, list):
            raise PersistenceError("Stored deferred calls are not an array")
        deferred_parsed: list[PendingAction] = []
        for item in deferred_raw:
            if isinstance(item, dict):
                deferred_parsed.append(PendingAction(**item))
        created_at = deserialize_timestamp(row["created_at"])
        updated_at = deserialize_timestamp(row["updated_at"])
        if created_at is None or updated_at is None:
            raise SerializationError("Stored conversation timestamps are missing")
        return Conversation(
            conversation_id=row["conversation_id"],
            owner_id=row["owner_id"],
            messages=parsed,
            deferred_calls=deferred_parsed,
            status=ConversationStatus(row["status"]),
            created_at=created_at,
            updated_at=updated_at,
            version=row["version"],
        )
    except PersistenceError:
        raise
    except Exception as exc:
        raise PersistenceError("Stored conversation is invalid") from exc


class ConversationRepository(BaseRepository):
    """Persist and manage conversation state with optimistic concurrency."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)

    async def create_conversation(
        self,
        owner_id: str,
        conversation_id: str | None = None,
    ) -> Conversation:
        """Create a new conversation owned by ``owner_id``."""
        now = utc_now()
        now_text = serialize_timestamp(now)
        cid = (
            conversation_id
            if conversation_id is not None
            else Conversation(owner_id=owner_id).conversation_id
        )

        async with self._database.transaction(immediate=True) as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, owner_id, messages_json, deferred_calls_json,
                        status, created_at, updated_at, version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        owner_id,
                        serialize_json([]),
                        serialize_json([]),
                        ConversationStatus.ACTIVE.value,
                        now_text,
                        now_text,
                        1,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise PersistenceError("Conversation could not be created") from exc
            except sqlite3.Error as exc:
                raise PersistenceError("Failed to persist conversation") from exc

        return Conversation(
            conversation_id=cid,
            owner_id=owner_id,
            messages=[],
            status=ConversationStatus.ACTIVE,
            created_at=now,
            updated_at=now,
            version=1,
        )

    async def get_conversation(
        self,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> Conversation | None:
        """Return a conversation by ID, optionally enforcing ownership."""
        try:
            async with self._database.connection() as connection:
                if owner_id is not None:
                    cursor = await connection.execute(
                        f"SELECT {_SELECT_CONVERSATION_COLUMNS} FROM conversations "
                        "WHERE conversation_id = ? AND owner_id = ?",
                        (conversation_id, owner_id),
                    )
                else:
                    cursor = await connection.execute(
                        f"SELECT {_SELECT_CONVERSATION_COLUMNS} FROM conversations "
                        "WHERE conversation_id = ?",
                        (conversation_id,),
                    )
                row = await cursor.fetchone()
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to load conversation") from exc
        if row is None:
            return None
        return _row_to_conversation(row)

    async def append_message(
        self,
        conversation_id: str,
        owner_id: str,
        role: str,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        expected_version: int | None = None,
    ) -> Conversation:
        """Append a message to a conversation with optimistic concurrency.

        Raises PersistenceError if the conversation version does not match
        ``expected_version`` (when provided).
        """
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection:
            # Load current state under the write lock
            cursor = await connection.execute(
                f"SELECT {_SELECT_CONVERSATION_COLUMNS} FROM conversations "
                "WHERE conversation_id = ? AND owner_id = ?",
                (conversation_id, owner_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise PersistenceError("Conversation not found")

            current = _row_to_conversation(row)
            if expected_version is not None and current.version != expected_version:
                raise PersistenceError(
                    f"Conversation version mismatch: expected {expected_version}, "
                    f"got {current.version}"
                )

            # Build new message
            message = ConversationMessage(
                role=role,
                content=content,
                tool_calls=tool_calls,
                tool_call_id=tool_call_id,
            )
            new_messages = list(current.messages) + [message]
            messages_json = serialize_json(
                [
                    {
                        "role": m.role,
                        "content": m.content,
                        "tool_calls": m.tool_calls,
                        "tool_call_id": m.tool_call_id,
                        "created_at": serialize_timestamp(m.created_at),
                    }
                    for m in new_messages
                ]
            )
            deferred_calls_json = serialize_json(
                [
                    {
                        "tool_name": dc.tool_name,
                        "arguments": dc.arguments,
                        "permission": dc.permission,
                        "approval_requirement": dc.approval_requirement,
                        "reason": dc.reason,
                        "approval_id": dc.approval_id,
                        "tool_call_id": dc.tool_call_id,
                        "batch_id": dc.batch_id,
                        "created_at": serialize_timestamp(dc.created_at)
                        if dc.created_at is not None
                        else None,
                        "execution_state": dc.execution_state,
                    }
                    for dc in current.deferred_calls
                ]
            )

            cursor = await connection.execute(
                """
                UPDATE conversations
                SET messages_json = ?, updated_at = ?, version = version + 1,
                    deferred_calls_json = ?
                WHERE conversation_id = ? AND owner_id = ? AND version = ?
                """,
                (
                    messages_json,
                    now_text,
                    deferred_calls_json,
                    conversation_id,
                    owner_id,
                    current.version,
                ),
            )
            if cursor.rowcount != 1:
                raise PersistenceError("Conversation update failed (concurrent modification)")

            new_version = current.version + 1
            return Conversation(
                conversation_id=conversation_id,
                owner_id=owner_id,
                messages=new_messages,
                status=current.status,
                created_at=current.created_at,
                updated_at=now,
                version=new_version,
            )

    async def update_status(
        self,
        conversation_id: str,
        owner_id: str,
        status: ConversationStatus,
        expected_version: int | None = None,
    ) -> Conversation:
        """Update conversation status with optimistic concurrency."""
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection:
            cursor = await connection.execute(
                f"SELECT {_SELECT_CONVERSATION_COLUMNS} FROM conversations "
                "WHERE conversation_id = ? AND owner_id = ?",
                (conversation_id, owner_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise PersistenceError("Conversation not found")

            current = _row_to_conversation(row)
            if expected_version is not None and current.version != expected_version:
                raise PersistenceError(
                    f"Conversation version mismatch: expected {expected_version}, "
                    f"got {current.version}"
                )

            cursor = await connection.execute(
                """
                UPDATE conversations
                SET status = ?, updated_at = ?, version = version + 1,
                    deferred_calls_json = ?
                WHERE conversation_id = ? AND owner_id = ? AND version = ?
                """,
                (
                    status.value,
                    now_text,
                    serialize_json(
                        [
                            {
                                "tool_name": dc.tool_name,
                                "arguments": dc.arguments,
                                "permission": dc.permission,
                                "approval_requirement": dc.approval_requirement,
                                "reason": dc.reason,
                                "approval_id": dc.approval_id,
                                "tool_call_id": dc.tool_call_id,
                                "batch_id": dc.batch_id,
                                "created_at": serialize_timestamp(dc.created_at)
                                if dc.created_at is not None
                                else None,
                                "execution_state": dc.execution_state,
                            }
                            for dc in current.deferred_calls
                        ]
                    ),
                    conversation_id,
                    owner_id,
                    current.version,
                ),
            )
            if cursor.rowcount != 1:
                raise PersistenceError("Conversation update failed (concurrent modification)")

            new_messages = list(current.messages)
            return Conversation(
                conversation_id=conversation_id,
                owner_id=owner_id,
                messages=new_messages,
                status=status,
                created_at=current.created_at,
                updated_at=now,
                version=current.version + 1,
            )

    async def update_deferred_calls(
        self,
        conversation_id: str,
        owner_id: str,
        deferred_calls: list[PendingAction],
        expected_version: int | None = None,
    ) -> Conversation:
        """Atomically replace the deferred-call state with optimistic concurrency.

        Serializes the supplied ``PendingAction`` list and persists it
        alongside a version bump. The UPDATE is conditional on the current
        version, so concurrent writers cannot silently overwrite each other.

        Raises PersistenceError if the conversation version does not match
        ``expected_version`` (when provided).
        """
        now = utc_now()
        now_text = serialize_timestamp(now)

        deferred_calls_json = serialize_json(
            [
                {
                    "tool_name": dc.tool_name,
                    "arguments": dc.arguments,
                    "permission": dc.permission,
                    "approval_requirement": dc.approval_requirement,
                    "reason": dc.reason,
                    "approval_id": dc.approval_id,
                    "tool_call_id": dc.tool_call_id,
                    "batch_id": dc.batch_id,
                    "created_at": serialize_timestamp(dc.created_at)
                    if dc.created_at is not None
                    else None,
                    "execution_state": dc.execution_state,
                }
                for dc in deferred_calls
            ]
        )

        async with self._database.transaction(immediate=True) as connection:
            cursor = await connection.execute(
                f"SELECT {_SELECT_CONVERSATION_COLUMNS} FROM conversations "
                "WHERE conversation_id = ? AND owner_id = ?",
                (conversation_id, owner_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise PersistenceError("Conversation not found")

            current = _row_to_conversation(row)
            if expected_version is not None and current.version != expected_version:
                raise PersistenceError(
                    f"Conversation version mismatch: expected {expected_version}, "
                    f"got {current.version}"
                )

            cursor = await connection.execute(
                """
                UPDATE conversations
                SET deferred_calls_json = ?, updated_at = ?, version = version + 1
                WHERE conversation_id = ? AND owner_id = ? AND version = ?
                """,
                (
                    deferred_calls_json,
                    now_text,
                    conversation_id,
                    owner_id,
                    current.version,
                ),
            )
            if cursor.rowcount != 1:
                raise PersistenceError("Conversation update failed (concurrent modification)")

            new_version = current.version + 1
            return Conversation(
                conversation_id=conversation_id,
                owner_id=owner_id,
                messages=list(current.messages),
                deferred_calls=list(deferred_calls),
                status=current.status,
                created_at=current.created_at,
                updated_at=now,
                version=new_version,
            )


__all__ = ["ConversationRepository"]
