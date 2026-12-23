"""Tests for the session service (Phase 1C Milestone 3).

These tests verify session issuance, validation, revocation, and
security properties of the :class:`SessionService`.
"""

from __future__ import annotations  # noqa: I001

from collections.abc import AsyncGenerator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

# Import app.main first to break the pre-existing circular import in
# app.repositories.__init__.
from app.main import create_app  # noqa: E402, F401, I001

from app.auth.errors import AuthenticationError
from app.auth.session import SessionService
from app.database.serialization import serialize_timestamp, utc_now


class TestSessionService:
    """SessionService: issue, validate, revoke, and security properties."""

    @pytest.fixture
    async def service(self, tmp_path: Any) -> AsyncGenerator[Any, None]:
        from app.database import Database
        from app.repositories.session_repository import SessionRepository
        from app.repositories.user_repository import UserRepository

        db = Database(str(tmp_path / "sessions.db"))
        await db.initialize()
        session_repo = SessionRepository(db)
        user_repo = UserRepository(db)
        user_id = await user_repo.create_user("google-sub-test-001", "user@example.com")
        yield SessionService(session_repo), user_id, db
        await db.close()

    @pytest.mark.asyncio
    async def test_issue_session_returns_jti(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        assert jti is not None
        assert isinstance(jti, str)
        assert len(jti) == 32  # secrets.token_hex(16) -> 32 hex chars
        assert all(c in "0123456789abcdef" for c in jti)

    @pytest.mark.asyncio
    async def test_issue_session_generates_unique_jti(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti_1 = await svc.issue_session(user_id, expires_at)
        jti_2 = await svc.issue_session(user_id, expires_at)

        assert jti_1 != jti_2

    @pytest.mark.asyncio
    async def test_issue_session_persists(self, service: Any) -> None:
        svc, user_id, db = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        # Verify persistence through the repository
        from app.repositories.session_repository import SessionRepository

        repo = SessionRepository(db)
        session = await repo.get_session(jti)
        assert session is not None
        assert session["user_id"] == user_id
        assert session["revoked_at"] is None

    @pytest.mark.asyncio
    async def test_validate_session_success(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        # Should not raise
        await svc.validate_session(jti, user_id)

    @pytest.mark.asyncio
    async def test_validate_session_success_with_naive_utc_expiry(
        self, service: Any
    ) -> None:
        """Valid future naive UTC expiry is accepted."""
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)
        # utc_now() returns naive datetime; ensure it has no tzinfo
        assert expires_at.tzinfo is None

        jti = await svc.issue_session(user_id, expires_at)
        await svc.validate_session(jti, user_id)

    @pytest.mark.asyncio
    async def test_validate_session_success_with_timezone_aware_expiry(
        self, service: Any
    ) -> None:
        """Valid future timezone-aware UTC expiry is accepted after normalization."""
        svc, user_id, _ = service
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=30)  # noqa: UP017
        assert expires_at.tzinfo is not None

        jti = await svc.issue_session(user_id, expires_at)
        await svc.validate_session(jti, user_id)

    @pytest.mark.asyncio
    async def test_validate_session_success_with_non_utc_aware_expiry(
        self, service: Any
    ) -> None:
        """A non-UTC aware expiry representing a valid future UTC instant is accepted."""
        svc, user_id, _ = service
        # US Eastern time (UTC-5), representing a time 30 minutes in the future in UTC
        eastern = timezone(timedelta(hours=-5))
        future_utc = datetime.now(timezone.utc) + timedelta(minutes=30)  # noqa: UP017
        non_utc_aware = future_utc.astimezone(eastern)
        assert non_utc_aware.tzinfo is not None

        jti = await svc.issue_session(user_id, non_utc_aware)
        await svc.validate_session(jti, user_id)

    @pytest.mark.asyncio
    async def test_validate_session_expiry_exactly_at_current_time_rejects(
        self, service: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expiry exactly at the current time is rejected (<= boundary)."""
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        # Monkeypatch utc_now to return exactly the stored expiry,
        # proving that equality (<= boundary) is rejected.
        monkeypatch.setattr("app.auth.session.utc_now", lambda: expires_at)

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_validate_session_expired_rejects(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() - timedelta(minutes=5)  # already expired

        jti = await svc.issue_session(user_id, expires_at)

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_validate_session_missing_rejects(self, service: Any) -> None:
        svc, user_id, _ = service

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session("nonexistent-jti", user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_validate_session_revoked_rejects(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)
        await svc.revoke_session(jti)

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_validate_session_user_mismatch_rejects(self, service: Any) -> None:
        svc, user_id, db = service
        from app.repositories.user_repository import UserRepository

        user_repo = UserRepository(db)
        other_user_id = await user_repo.create_user("google-sub-test-002", "other@example.com")
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, other_user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_validate_session_malformed_expiry_rejects(self, service: Any) -> None:
        """Malformed persisted expiry is rejected without exposing internal details."""
        svc, user_id, db = service
        jti = "jti-test-malformed"
        # Directly insert a malformed expiry string to bypass repository validation
        async with db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO user_sessions (jti, user_id, created_at, expires_at, revoked_at)
                VALUES (?, ?, ?, ?, NULL)
                """,
                (jti, user_id, serialize_timestamp(utc_now()), "not-a-timestamp"),
            )

        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, user_id)

        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_revoke_session(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        result = await svc.revoke_session(jti)
        assert result is True

        # Session should now be rejected on validation
        with pytest.raises(AuthenticationError) as exc:
            await svc.validate_session(jti, user_id)
        assert "Authentication failed" in str(exc.value)

    @pytest.mark.asyncio
    async def test_revoke_session_idempotent(self, service: Any) -> None:
        svc, user_id, _ = service
        expires_at = utc_now() + timedelta(minutes=30)

        jti = await svc.issue_session(user_id, expires_at)

        result1 = await svc.revoke_session(jti)
        assert result1 is True

        result2 = await svc.revoke_session(jti)
        assert result2 is True

    @pytest.mark.asyncio
    async def test_revoke_nonexistent_session_returns_false(self, service: Any) -> None:
        svc, _, _ = service

        result = await svc.revoke_session("nonexistent-jti")
        assert result is False

    @pytest.mark.asyncio
    async def test_authentication_error_has_401_and_www_authenticate(
        self,
    ) -> None:
        """AuthenticationError carries HTTP 401 and WWW-Authenticate header."""
        from fastapi import status

        err = AuthenticationError("test detail")
        assert err.status_code == status.HTTP_401_UNAUTHORIZED
        assert err.detail == "test detail"
        assert err.headers == {"WWW-Authenticate": 'Bearer realm="autobot"'}
