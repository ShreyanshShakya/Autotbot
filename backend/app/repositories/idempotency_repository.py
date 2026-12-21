"""Idempotency key store for safe request retries."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import timedelta
from typing import Any

from app.database.exceptions import PersistenceError
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    serialize_json,
    serialize_timestamp,
    utc_now,
)
from app.repositories.base import BaseRepository

_DEFAULT_TTL_SECONDS = 86400  # 24 hours


class IdempotencyRepository(BaseRepository):
    """Store idempotency key -> response mappings with TTL."""

    async def lookup(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        """Return cached response if key exists, matches owner and request hash, and not expired.

        Returns None if no matching entry exists or the entry has expired.
        Expired entries are deleted.
        """
        now = utc_now()

        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT response_json, expires_at FROM idempotency_keys
                    WHERE key = ? AND owner_id = ? AND request_hash = ?
                    """,
                    (key, owner_id, request_hash),
                )
                row = await cursor.fetchone()
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to lookup idempotency key") from exc

        if row is None:
            return None

        expires_at = deserialize_timestamp(row["expires_at"])
        if expires_at is not None and expires_at <= now:
            # Expired: delete and return None
            try:
                async with self._database.transaction(immediate=True) as connection:
                    await connection.execute(
                        "DELETE FROM idempotency_keys WHERE key = ?",
                        (key,),
                    )
            except sqlite3.Error:
                pass
            return None

        try:
            parsed = deserialize_json(row["response_json"])
            if not isinstance(parsed, dict):
                return None
            return parsed
        except Exception:
            return None

    async def store(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        response: dict[str, Any],
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        """Store a response for an idempotency key."""
        now = utc_now()
        expires_at = now + timedelta(seconds=ttl_seconds)
        now_text = serialize_timestamp(now)
        expires_text = serialize_timestamp(expires_at)
        response_json = serialize_json(response)

        try:
            async with self._database.transaction(immediate=True) as connection:
                await connection.execute(
                    """
                    INSERT INTO idempotency_keys (
                        key, owner_id, request_hash, response_json,
                        created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        owner_id,
                        request_hash,
                        response_json,
                        now_text,
                        expires_text,
                    ),
                )
        except sqlite3.IntegrityError:
            # Key already exists; that's fine - the first writer wins
            pass
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to store idempotency key") from exc


def compute_request_hash(
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> str:
    """Compute a stable hash of a request for idempotency comparison."""
    h = hashlib.sha256()
    h.update(method.encode("utf-8"))
    h.update(b"|")
    h.update(path.encode("utf-8"))
    h.update(b"|")
    if body is not None:
        import json

        h.update(json.dumps(body, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


__all__ = ["IdempotencyRepository", "compute_request_hash"]
