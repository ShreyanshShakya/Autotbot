"""Idempotency key store for safe request retries.

Uses an IN_PROGRESS state to prevent concurrent duplicate requests from
causing duplicate external side effects. The claim/store/complete pattern
ensures that only one caller executes an operation for a given key.
"""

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

_IDEMPOTENCY_STATUS_PENDING = "in_progress"
_IDEMPOTENCY_STATUS_COMPLETED = "completed"
_IDEMPOTENCY_STATUS_FAILED = "failed"


class IdempotencyRepository(BaseRepository):
    """Store idempotency key -> response mappings with TTL and in-progress state.

    Provides atomic claim/complete semantics to prevent concurrent duplicate
    requests from executing the same operation multiple times.
    """

    async def claim(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> bool:
        """Atomically claim an idempotency key as IN_PROGRESS.

        Returns True if this caller won the claim (should execute the
        operation), False if another caller already claimed it.
        """
        now = utc_now()
        now_text = serialize_timestamp(now)
        expires_at = now + timedelta(seconds=ttl_seconds)
        expires_text = serialize_timestamp(expires_at)

        try:
            async with self._database.transaction(immediate=True) as connection:
                cursor = await connection.execute(
                    """
                    INSERT INTO idempotency_keys (
                        key, owner_id, request_hash, response_json, status,
                        created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        owner_id,
                        request_hash,
                        serialize_json({}),
                        _IDEMPOTENCY_STATUS_PENDING,
                        now_text,
                        expires_text,
                    ),
                )
                return cursor.rowcount == 1
        except sqlite3.IntegrityError:
            # Key already exists; another caller won the claim
            return False
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to claim idempotency key") from exc

    async def lookup(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        """Return cached response if key exists, matches owner and hash,
        status is COMPLETED, and not expired.

        Returns None if no matching entry exists, the entry is IN_PROGRESS
        (another caller is processing it), or the entry has expired.
        Expired entries are deleted.
        """
        now = utc_now()

        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT response_json, expires_at, status FROM idempotency_keys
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
        status = row["status"]
        if expires_at is not None and expires_at <= now:
            # Expired: only completed records are safe to remove from the cache.
            # In-progress and failed records must remain blocked so that a TTL
            # expiry alone never makes an uncertain or ambiguous execution
            # retryable. Deletion is scoped to this owner's record only.
            if status == _IDEMPOTENCY_STATUS_COMPLETED:
                try:
                    async with self._database.transaction(immediate=True) as connection:
                        await connection.execute(
                            """
                            DELETE FROM idempotency_keys
                            WHERE key = ? AND owner_id = ? AND request_hash = ?
                              AND status = ? AND expires_at = ?
                            """,
                            (
                                key,
                                owner_id,
                                request_hash,
                                _IDEMPOTENCY_STATUS_COMPLETED,
                                row["expires_at"],
                            ),
                        )
                except sqlite3.Error:
                    pass
            return None

        if status != _IDEMPOTENCY_STATUS_COMPLETED:
            # Still in progress or failed; caller should retry
            return None

        try:
            parsed = deserialize_json(row["response_json"])
            if not isinstance(parsed, dict):
                return None
            return parsed
        except Exception:
            return None

    async def get_by_key_and_owner(
        self,
        key: str,
        owner_id: str,
    ) -> dict[str, Any] | None:
        """Return existing idempotency record by key and owner, regardless of request_hash.

        Used to detect key reuse with a different payload or an in-progress
        execution before claiming the key.
        """
        try:
            async with self._database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT request_hash, response_json, status, expires_at,
                           error_message
                    FROM idempotency_keys
                    WHERE key = ? AND owner_id = ?
                    """,
                    (key, owner_id),
                )
                row = await cursor.fetchone()
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to lookup idempotency key by key") from exc

        if row is None:
            return None

        expires_at = deserialize_timestamp(row["expires_at"])
        status = row["status"]
        if expires_at is not None and expires_at <= utc_now():
            # Expired COMPLETED records are safe to remove from the cache.
            # IN_PROGRESS and FAILED records must remain blocked so that a
            # TTL expiry alone never makes an uncertain or ambiguous
            # execution retryable. Deletion is scoped to this owner's record.
            if status == _IDEMPOTENCY_STATUS_COMPLETED:
                try:
                    async with self._database.transaction(immediate=True) as connection:
                        await connection.execute(
                            """
                            DELETE FROM idempotency_keys
                            WHERE key = ? AND owner_id = ? AND request_hash = ?
                              AND status = ? AND expires_at = ?
                            """,
                            (
                                key,
                                owner_id,
                                row["request_hash"],
                                _IDEMPOTENCY_STATUS_COMPLETED,
                                row["expires_at"],
                            ),
                        )
                except sqlite3.Error:
                    pass
            return None

        return {
            "request_hash": row["request_hash"],
            "response_json": (
                deserialize_json(row["response_json"]) if row["response_json"] else None
            ),
            "status": row["status"],
            "error_message": row["error_message"],
        }

    async def complete(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        response: dict[str, Any],
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        """Mark an idempotency key as COMPLETED with the response.

        Only updates if the key is currently IN_PROGRESS and matches the
        owner and request hash. Safe to call after claim() returned True.
        """
        now = utc_now()
        expires_at = now + timedelta(seconds=ttl_seconds)
        expires_text = serialize_timestamp(expires_at)
        response_json = serialize_json(response)

        try:
            async with self._database.transaction(immediate=True) as connection:
                cursor = await connection.execute(
                    """
                    UPDATE idempotency_keys
                    SET status = ?, response_json = ?, expires_at = ?
                    WHERE key = ? AND owner_id = ? AND request_hash = ?
                      AND status = ?
                    """,
                    (
                        _IDEMPOTENCY_STATUS_COMPLETED,
                        response_json,
                        expires_text,
                        key,
                        owner_id,
                        request_hash,
                        _IDEMPOTENCY_STATUS_PENDING,
                    ),
                )
                if cursor.rowcount != 1:
                    # No matching in-progress record to complete: the key was
                    # already completed, failed, or reclaimed by another caller.
                    raise PersistenceError(
                        "Failed to complete idempotency key: no matching in-progress record"
                    )
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to complete idempotency key") from exc

    async def fail(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        error_message: str | None = None,
    ) -> None:
        """Mark an idempotency key as FAILED.

        Allows a future request to retry the operation only when the stored
        ``error_message`` confirms that no side effects occurred
        (``confirmed_no_side_effect``). All other failure reasons leave the
        record blocked, requiring manual reconciliation.

        Args:
            key: The idempotency key.
            owner_id: The owner of the key.
            request_hash: The hash of the original request payload.
            error_message: Optional classification of why the request failed.
                Use ``confirmed_no_side_effect`` when execution is known to
                have produced no side effects and retry is safe.
        """
        try:
            async with self._database.transaction(immediate=True) as connection:
                cursor = await connection.execute(
                    """
                    UPDATE idempotency_keys
                    SET status = ?, error_message = ?
                    WHERE key = ? AND owner_id = ? AND request_hash = ?
                      AND status = ?
                    """,
                    (
                        _IDEMPOTENCY_STATUS_FAILED,
                        error_message,
                        key,
                        owner_id,
                        request_hash,
                        _IDEMPOTENCY_STATUS_PENDING,
                    ),
                )
                if cursor.rowcount != 1:
                    # No matching in-progress record to fail: the key was
                    # already completed, failed, or reclaimed by another caller.
                    raise PersistenceError(
                        "Failed to fail idempotency key: no matching in-progress record"
                    )
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to fail idempotency key") from exc

    async def reclaim_failed(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> bool:
        """Reclaim a failed idempotency key for safe retry.

        Only transitions from ``failed`` to ``in_progress`` when the stored
        ``error_message`` is ``confirmed_no_side_effect``, meaning the previous
        attempt is known to have produced no side effects. Uses an atomic
        compare-and-swap UPDATE so that two concurrent workers cannot both
        reclaim the same record.

        Args:
            key: The idempotency key.
            owner_id: The owner of the key.
            request_hash: The hash of the request payload to retry.
            ttl_seconds: New TTL for the reclaimed record.

        Returns:
            True if the key was reclaimed (this caller should execute),
            False if the key could not be reclaimed (not failed, wrong hash,
            wrong owner, or failure reason is not confirmed no-side-effect).
        """
        now = utc_now()
        expires_text = serialize_timestamp(now + timedelta(seconds=ttl_seconds))
        now_text = serialize_timestamp(now)
        try:
            async with self._database.transaction(immediate=True) as connection:
                cursor = await connection.execute(
                    """
                    UPDATE idempotency_keys
                    SET status = ?, error_message = NULL, expires_at = ?
                    WHERE key = ? AND owner_id = ? AND request_hash = ?
                      AND status = ?
                      AND error_message = ?
                      AND expires_at > ?
                    """,
                    (
                        _IDEMPOTENCY_STATUS_PENDING,
                        expires_text,
                        key,
                        owner_id,
                        request_hash,
                        _IDEMPOTENCY_STATUS_FAILED,
                        "confirmed_no_side_effect",
                        now_text,
                    ),
                )
                return cursor.rowcount == 1
        except sqlite3.Error as exc:
            raise PersistenceError("Failed to reclaim idempotency key") from exc

    async def store(
        self,
        key: str,
        owner_id: str,
        request_hash: str,
        response: dict[str, Any],
        ttl_seconds: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        """Store a response for an idempotency key (legacy compatibility).

        Claims the key, then completes it. If another caller already
        claimed or completed the key, this is a no-op.
        """
        claimed = await self.claim(key, owner_id, request_hash, ttl_seconds)
        if claimed:
            await self.complete(key, owner_id, request_hash, response, ttl_seconds)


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
