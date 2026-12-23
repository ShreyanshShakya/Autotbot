"""Single-use, short-lived handoff codes for browser-based authentication."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time


class AuthHandoffStore:
    """In-process store for one-time OIDC-to-frontend exchange codes.

    The code is never a bearer credential: it is single-use, expires quickly,
    and is exchanged server-to-server for a normal persistent Autobot session.
    Like the OIDC state store, this implementation requires a single backend
    process; multi-worker deployments must replace it with shared storage.
    """

    def __init__(self, *, ttl_seconds: int = 90) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be positive")
        self._ttl_seconds = ttl_seconds
        self._codes: dict[str, tuple[str, float]] = {}
        self._lock = asyncio.Lock()

    async def issue(self, user_id: str) -> str:
        """Create a cryptographically random, hashed, short-lived code."""
        if not user_id or not user_id.strip():
            raise ValueError("user_id must not be blank")
        raw_code = secrets.token_urlsafe(32)
        digest = hashlib.sha256(raw_code.encode("utf-8")).hexdigest()
        now = time.monotonic()
        async with self._lock:
            self._purge_expired(now)
            self._codes[digest] = (user_id, now + self._ttl_seconds)
        return raw_code

    async def consume(self, raw_code: str) -> str | None:
        """Atomically consume a code once; return its user or None."""
        if not raw_code or not isinstance(raw_code, str):
            return None
        digest = hashlib.sha256(raw_code.encode("utf-8")).hexdigest()
        async with self._lock:
            now = time.monotonic()
            self._purge_expired(now)
            record = self._codes.pop(digest, None)
            if record is None or record[1] <= now:
                return None
            return record[0]

    def _purge_expired(self, now: float) -> None:
        self._codes = {
            digest: record for digest, record in self._codes.items() if record[1] > now
        }


__all__ = ["AuthHandoffStore"]
