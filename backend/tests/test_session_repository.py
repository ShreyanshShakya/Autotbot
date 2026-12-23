"""Tests for the user session repository (Phase 1C Milestone 2).

These tests verify session creation, retrieval, revocation, idempotent
revocation, and foreign-key enforcement for the ``user_sessions`` table.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import timedelta
from sqlite3 import IntegrityError
from typing import Any

import pytest

from app.database.serialization import serialize_timestamp, utc_now

# Import app.main first to break the pre-existing circular import in
# app.repositories.__init__.
from app.main import create_app  # noqa: E402, F401


class TestSessionRepository:
    """UserSession repository: create, retrieve, revoke, and FK enforcement."""

    @pytest.fixture
    async def repo(self, tmp_path: Any) -> AsyncGenerator[Any, None]:
        from app.database import Database
        from app.repositories.session_repository import SessionRepository

        db = Database(str(tmp_path / "sessions.db"))
        await db.initialize()
        yield SessionRepository(db)
        await db.close()

    @pytest.fixture
    async def user_id(self, repo: Any) -> str:
        """Create a test user and return its user_id."""
        from app.repositories.user_repository import UserRepository

        user_repo = UserRepository(repo.database)
        return await user_repo.create_user("google-sub-test-001", "user@example.com")

    @pytest.fixture
    def future_expires_at(self) -> Any:
        """Return a future expiry datetime."""
        return utc_now() + timedelta(minutes=30)

    @pytest.mark.asyncio
    async def test_create_and_retrieve_session(
        self, repo: Any, user_id: str, future_expires_at: Any
    ) -> None:
        jti = "jti-test-001"

        await repo.create_session(jti, user_id, future_expires_at)

        session = await repo.get_session(jti)
        assert session is not None
        assert session["jti"] == jti
        assert session["user_id"] == user_id
        assert session["expires_at"] == serialize_timestamp(future_expires_at)
        assert session["revoked_at"] is None
        assert session["created_at"] is not None

    @pytest.mark.asyncio
    async def test_get_session_unknown_returns_none(self, repo: Any) -> None:
        session = await repo.get_session("nonexistent-jti")
        assert session is None

    @pytest.mark.asyncio
    async def test_create_duplicate_jti_raises(
        self, repo: Any, user_id: str, future_expires_at: Any
    ) -> None:
        jti = "jti-test-duplicate"

        await repo.create_session(jti, user_id, future_expires_at)

        with pytest.raises(ValueError, match="already exists"):
            await repo.create_session(jti, user_id, future_expires_at)

    @pytest.mark.asyncio
    async def test_revoke_session_marks_revoked(
        self, repo: Any, user_id: str, future_expires_at: Any
    ) -> None:
        jti = "jti-test-revoke"

        await repo.create_session(jti, user_id, future_expires_at)

        result = await repo.revoke_session(jti)
        assert result is True

        session = await repo.get_session(jti)
        assert session is not None
        assert session["revoked_at"] is not None

    @pytest.mark.asyncio
    async def test_revoke_session_idempotent(
        self, repo: Any, user_id: str, future_expires_at: Any
    ) -> None:
        jti = "jti-test-idempotent"

        await repo.create_session(jti, user_id, future_expires_at)

        result1 = await repo.revoke_session(jti)
        assert result1 is True

        revoked_at_first = (await repo.get_session(jti))["revoked_at"]

        result2 = await repo.revoke_session(jti)
        assert result2 is True

        session = await repo.get_session(jti)
        assert session is not None
        assert session["revoked_at"] is not None
        # Repeated revocation preserves the original revoked_at timestamp
        assert session["revoked_at"] == revoked_at_first

    @pytest.mark.asyncio
    async def test_revoke_nonexistent_session_returns_false(self, repo: Any) -> None:
        result = await repo.revoke_session("nonexistent-jti")
        assert result is False

    @pytest.mark.asyncio
    async def test_foreign_key_rejects_unknown_user(
        self, repo: Any, future_expires_at: Any
    ) -> None:
        jti = "jti-test-fk"

        with pytest.raises(IntegrityError):
            await repo.create_session(jti, "nonexistent-user", future_expires_at)

    @pytest.mark.asyncio
    async def test_multiple_sessions_per_user(
        self, repo: Any, user_id: str, future_expires_at: Any
    ) -> None:
        await repo.create_session("jti-user-1", user_id, future_expires_at)
        await repo.create_session("jti-user-2", user_id, future_expires_at)

        session1 = await repo.get_session("jti-user-1")
        session2 = await repo.get_session("jti-user-2")
        assert session1 is not None
        assert session2 is not None
        assert session1["user_id"] == user_id
        assert session2["user_id"] == user_id
        assert session1["jti"] != session2["jti"]
