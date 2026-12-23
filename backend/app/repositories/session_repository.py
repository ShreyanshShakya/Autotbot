"""Persistent user session repository for server-side session management.

All queries are scoped by ``jti`` so that sessions can be looked up,
revoked, and validated individually.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from app.database.connection import Database
from app.database.serialization import serialize_timestamp, utc_now
from app.repositories.base import BaseRepository


class SessionRepository(BaseRepository):
    """Persist and manage server-tracked user sessions.

    Sessions are keyed by ``jti`` (JWT ID) and scoped to a single ``user_id``.
    Revocation is atomic and idempotent.
    """

    def __init__(self, database: Database) -> None:
        super().__init__(database)

    async def create_session(
        self,
        jti: str,
        user_id: str,
        expires_at,
    ) -> None:
        """Create a new server-tracked session.

        Args:
            jti: The JWT ID (unique session identifier).
            user_id: The internal Autobot user identifier.
            expires_at: Session expiry datetime (UTC). Serialized internally.

        Raises:
            ValueError: If a session with the same ``jti`` already exists.
        """
        now_text = serialize_timestamp(utc_now())
        expires_text = serialize_timestamp(expires_at)

        async with self._database.transaction(immediate=True) as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO user_sessions (
                        jti, user_id, created_at, expires_at, revoked_at
                    ) VALUES (?, ?, ?, ?, NULL)
                    """,
                    (jti, user_id, now_text, expires_text),
                )
            except sqlite3.IntegrityError as exc:
                message = str(exc).lower()
                if "unique" in message or "primary key" in message:
                    raise ValueError("Session already exists") from exc
                raise

    async def get_session(self, jti: str) -> dict[str, Any] | None:
        """Return a session by ``jti``, or None if not found.

        Args:
            jti: The JWT ID (unique session identifier).

        Returns:
            A dict with ``jti``, ``user_id``, ``created_at``, ``expires_at``,
            and ``revoked_at`` if found, otherwise None.
        """
        async with self._database.connection() as connection:
            cursor = await connection.execute(
                """
                SELECT jti, user_id, created_at, expires_at, revoked_at
                FROM user_sessions
                WHERE jti = ?
                """,
                (jti,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return {
            "jti": str(row["jti"]),
            "user_id": str(row["user_id"]),
            "created_at": str(row["created_at"]),
            "expires_at": str(row["expires_at"]),
            "revoked_at": str(row["revoked_at"]) if row["revoked_at"] is not None else None,
        }

    async def revoke_session(self, jti: str) -> bool:
        """Revoke a session by ``jti``.

        Revocation is atomic and idempotent: revoking an already-revoked
        session succeeds without error.

        Args:
            jti: The JWT ID (unique session identifier).

        Returns:
            True if the session existed (and is now revoked), False if the
            session does not exist.
        """
        now_text = serialize_timestamp(utc_now())

        async with self._database.transaction(immediate=True) as connection:
            cursor = await connection.execute(
                """
                UPDATE user_sessions
                SET revoked_at = ?
                WHERE jti = ? AND revoked_at IS NULL
                """,
                (now_text, jti),
            )
            if cursor.rowcount > 0:
                return True

            # Session not revoked by this call; check if it exists at all
            # (already revoked) or does not exist.
            cursor = await connection.execute(
                "SELECT 1 FROM user_sessions WHERE jti = ?",
                (jti,),
            )
            return await cursor.fetchone() is not None


__all__ = ["SessionRepository"]
