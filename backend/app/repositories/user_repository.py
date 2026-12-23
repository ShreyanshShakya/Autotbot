"""Persistent user repository for Google OIDC identity provisioning.

All queries are scoped by ``user_id`` or ``google_sub`` so that an Autobot
user can only access their own identity record.
"""

from __future__ import annotations

import sqlite3
from typing import Any
from uuid import uuid4

from app.database.connection import Database
from app.database.serialization import serialize_timestamp, utc_now
from app.repositories.base import BaseRepository


class UserRepository(BaseRepository):
    """Persist and manage Autobot users provisioned via Google OIDC.

    ``google_sub`` is the stable Google identity key and is unique across
    all users. ``user_id`` is the internal Autobot identifier issued at
    provisioning time.
    """

    def __init__(self, database: Database) -> None:
        super().__init__(database)

    async def get_by_google_sub(self, google_sub: str) -> str | None:
        """Return the internal ``user_id`` for a Google subject, or None.

        Args:
            google_sub: The stable Google subject identifier from the ID token.

        Returns:
            The internal Autobot ``user_id`` if provisioned, otherwise None.
        """
        async with self._database.connection() as connection:
            cursor = await connection.execute(
                """
                SELECT user_id FROM users
                WHERE google_sub = ?
                """,
                (google_sub,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return str(row["user_id"])

    async def get_by_user_id(self, user_id: str) -> dict[str, Any] | None:
        """Return a user record by internal ``user_id``, or None.

        Args:
            user_id: The internal Autobot user identifier.

        Returns:
            A dict with ``user_id``, ``google_sub``, ``email``, ``active``,
            ``role``, and ``created_at`` if found, otherwise None.
        """
        async with self._database.connection() as connection:
            cursor = await connection.execute(
                """
                SELECT user_id, google_sub, email, active, role, created_at
                FROM users
                WHERE user_id = ?
                """,
                (user_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return {
            "user_id": str(row["user_id"]),
            "google_sub": str(row["google_sub"]),
            "email": str(row["email"]),
            "active": bool(row["active"]),
            "role": str(row["role"]),
            "created_at": str(row["created_at"]),
        }

    async def create_user(
        self,
        google_sub: str,
        email: str,
        *,
        user_id: str | None = None,
    ) -> str:
        """Provision a new Autobot user for a Google subject.

        Args:
            google_sub: The stable Google subject identifier from the ID token.
            email: The verified Google account email.

        Returns:
            The newly issued internal Autobot ``user_id``.

        Raises:
            ValueError: If a user already exists for this Google subject.
        """
        resolved_user_id = user_id if user_id is not None else uuid4().hex[:16]
        if not resolved_user_id.strip():
            raise ValueError("User ID must not be empty")
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection:
            try:
                await connection.execute(
                    """
                    INSERT INTO users (
                        user_id, google_sub, email, active, role, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolved_user_id,
                        google_sub,
                        email,
                        1,
                        "user",
                        now_text,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                message = str(exc).lower()
                if "unique" in message:
                    # A user already exists for this google_sub; return the
                    # existing user_id instead of failing.
                    existing = await self.get_by_google_sub(google_sub)
                    if existing is not None:
                        return existing
                raise ValueError(
                    f"User already exists for Google subject '{google_sub}'"
                ) from exc

        return resolved_user_id


__all__ = ["UserRepository"]
