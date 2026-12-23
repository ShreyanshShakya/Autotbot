"""Server-side session service for JWT session management.

Coordinates session issuance, validation, and revocation through the
:class:`SessionRepository`. All session state is authoritative in the
database; no session validation results are cached.
"""

from __future__ import annotations

import secrets
from datetime import datetime

from app.auth.errors import AuthenticationError
from app.database.exceptions import SerializationError
from app.database.serialization import (
    deserialize_timestamp,
    normalize_utc,
    utc_now,
)
from app.repositories.session_repository import SessionRepository


class SessionService:
    """Manage Autobot user sessions backed by persistent storage."""

    def __init__(self, session_repository: SessionRepository) -> None:
        self._repository = session_repository

    async def issue_session(self, user_id: str, expires_at: datetime) -> str:
        """Issue a new server-tracked session.

        Generates a cryptographically secure ``jti`` internally, persists
        the session through the repository, and returns the ``jti`` only
        after successful persistence.

        Args:
            user_id: The internal Autobot user identifier.
            expires_at: Session expiry datetime (UTC).

        Returns:
            The generated ``jti``.
        """
        jti = secrets.token_hex(16)
        normalized_expires_at = normalize_utc(expires_at)
        await self._repository.create_session(jti, user_id, normalized_expires_at)
        return jti

    async def revoke_session(self, jti: str) -> bool:
        """Revoke a server-tracked session.

        Delegates to the repository; preserves idempotent behavior.

        Args:
            jti: The JWT ID (unique session identifier).

        Returns:
            True if the session existed (and is now revoked), False if the
            session does not exist.
        """
        return await self._repository.revoke_session(jti)

    async def validate_session(
        self,
        jti: str,
        expected_user_id: str,
        *,
        allow_revoked: bool = False,
    ) -> None:
        """Validate a session against the expected user identity.

        Checks existence, revocation, expiry, and ownership. Raises
        :class:`AuthenticationError` on any failure without exposing
        internal session details.

        Args:
            jti: The JWT ID (unique session identifier).
            expected_user_id: The expected internal Autobot user identifier.

        Raises:
            AuthenticationError: If the session is missing, revoked,
                expired, malformed, or belongs to a different user.
        """
        session = await self._repository.get_session(jti)
        if session is None:
            raise AuthenticationError("Authentication failed")

        if session["revoked_at"] is not None and not allow_revoked:
            raise AuthenticationError("Authentication failed")

        expires_at_str = session["expires_at"]
        try:
            expires_at = deserialize_timestamp(expires_at_str)
        except SerializationError:
            raise AuthenticationError("Authentication failed") from None

        if expires_at is None:
            raise AuthenticationError("Authentication failed")

        normalized_expires_at = normalize_utc(expires_at)
        if normalized_expires_at <= utc_now():
            raise AuthenticationError("Authentication failed")

        if session["user_id"] != expected_user_id:
            raise AuthenticationError("Authentication failed")


__all__ = ["SessionService"]
