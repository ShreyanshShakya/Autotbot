"""Persistent, single-use Google Workspace OAuth state storage."""

from __future__ import annotations

import base64
import hashlib
import secrets
from datetime import timedelta

from app.database.connection import Database
from app.database.serialization import serialize_timestamp, utc_now
from app.integrations.google.credentials import GoogleCredentialManager

_STATE_TTL_SECONDS = 600


class GoogleOAuthStateRepository:
    """Persist OAuth state and PKCE verifiers for multi-worker deployments.

    Only a SHA-256 digest of the browser-visible state is stored. The PKCE
    verifier is short-lived and is deleted atomically when the state is used.
    """

    def __init__(self, database: Database, credential_manager: GoogleCredentialManager) -> None:
        self._database = database
        self._credential_manager = credential_manager

    async def issue(self, user_id: str) -> tuple[str, str, str]:
        """Create and persist a state token, verifier, and S256 challenge."""
        if not user_id or not user_id.strip():
            raise ValueError("user_id must not be empty")

        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")
        encrypted_verifier = self._credential_manager.encrypt({"code_verifier": verifier})
        state_hash = hashlib.sha256(state.encode("ascii")).hexdigest()
        now = utc_now()
        expires_at = now + timedelta(seconds=_STATE_TTL_SECONDS)

        async with self._database.transaction(immediate=True) as connection:
            # Opportunistic cleanup; expired records are never accepted.
            await connection.execute(
                "DELETE FROM google_oauth_states WHERE expires_at <= ?",
                (serialize_timestamp(now),),
            )
            await connection.execute(
                """
                INSERT INTO google_oauth_states
                    (state_hash, user_id, code_verifier, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    state_hash,
                    user_id,
                    encrypted_verifier,
                    serialize_timestamp(now),
                    serialize_timestamp(expires_at),
                ),
            )
        return state, verifier, challenge

    async def consume(self, state: str) -> tuple[str, str] | None:
        """Atomically consume a valid state and return its user and verifier."""
        if not isinstance(state, str) or not state:
            return None
        state_hash = hashlib.sha256(state.encode("ascii", errors="ignore")).hexdigest()
        now_text = serialize_timestamp(utc_now())

        async with self._database.transaction(immediate=True) as connection:
            cursor = await connection.execute(
                """
                SELECT user_id, code_verifier
                FROM google_oauth_states
                WHERE state_hash = ? AND expires_at > ?
                """,
                (state_hash, now_text),
            )
            row = await cursor.fetchone()
            await connection.execute(
                "DELETE FROM google_oauth_states WHERE state_hash = ?",
                (state_hash,),
            )
        if row is None:
            return None
        payload = self._credential_manager.decrypt(str(row["code_verifier"]))
        verifier = payload.get("code_verifier")
        if not isinstance(verifier, str) or not verifier:
            return None
        return str(row["user_id"]), verifier
