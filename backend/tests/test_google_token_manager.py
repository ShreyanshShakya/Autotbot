"""Tests for Google OAuth token manager."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import Settings
from app.database import Database
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.exceptions import (
    GoogleConnectionNotFoundError,
    GoogleConnectionRevokedError,
)
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.token_manager import TokenManager, _scope_is_granted, TokenManagerError


def _make_settings(
    tmp_path: Any,
    *,
    encryption_key: str | None = None,
) -> Settings:
    from cryptography.fernet import Fernet

    encryption_key = encryption_key or Fernet.generate_key().decode()
    return Settings(
        database_path=str(tmp_path / "token.db"),
        app_env="development",
        google_oauth_client_id="test-client-id",
        google_oauth_client_secret="test-client-secret",
        google_oauth_redirect_uri="http://localhost:8000/callback",
        google_credential_encryption_key=encryption_key,
    )


async def _store_connection(
    repo: GoogleConnectionRepository,
    cm: GoogleCredentialManager,
    user_id: str,
    google_account_id: str,
    credentials: dict[str, Any],
    token_expiry: datetime | None = None,
    status: GoogleConnectionStatus = GoogleConnectionStatus.CONNECTED,
) -> GoogleConnection:
    """Encrypt credentials and store a connection."""
    encrypted = cm.encrypt(credentials)
    connection = GoogleConnection(
        user_id=user_id,
        google_account_id=google_account_id,
        google_email="user@example.com",
        encrypted_credentials=encrypted,
        granted_scopes="https://www.googleapis.com/auth/spreadsheets.readonly",
        status=status,
        token_expiry=token_expiry,
    )
    return await repo.create(connection)


@pytest.fixture
async def repo(tmp_path: Any) -> GoogleConnectionRepository:
    database = Database(str(tmp_path / "token-repo.db"))
    await database.initialize()
    return GoogleConnectionRepository(database)


@pytest.fixture
async def tm(tmp_path: Any, repo: GoogleConnectionRepository) -> AsyncGenerator[TokenManager, None]:
    settings = _make_settings(tmp_path)
    credential_manager = GoogleCredentialManager(settings)
    token_manager = TokenManager(settings, credential_manager, repo)
    yield token_manager
    await token_manager.close()


class TestTokenManager:
    """Tests for Google OAuth token manager."""

    @pytest.mark.asyncio
    async def test_get_valid_credentials_not_expired(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager

        future = datetime.now(UTC) + timedelta(hours=1)
        credentials = {
            "access_token": "valid-access-token",
            "refresh_token": "valid-refresh-token",
            "expires_in": 3600,
        }
        connection = await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            future,
        )

        result = await tm.get_valid_credentials(connection.user_id)
        assert result["access_token"] == "valid-access-token"
        assert result["refresh_token"] == "valid-refresh-token"

    @pytest.mark.asyncio
    async def test_get_valid_credentials_expired_refreshes(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager

        past = datetime.now(UTC) - timedelta(minutes=10)
        credentials = {
            "access_token": "old-access-token",
            "refresh_token": "valid-refresh-token",
            "expires_in": 3600,
        }
        connection = await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            past,
        )

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "new-access-token",
                "expires_in": 3600,
                "scope": "https://www.googleapis.com/auth/spreadsheets.readonly",
            },
        )

        with patch.object(tm._http_client, "post", new=AsyncMock(return_value=mock_response)):
            result = await tm.get_valid_credentials(connection.user_id)

        assert result["access_token"] == "new-access-token"

    @pytest.mark.asyncio
    async def test_refresh_revoked_token_marks_connection(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager

        past = datetime.now(UTC) - timedelta(minutes=10)
        credentials = {
            "access_token": "old-token",
            "refresh_token": "revoked-refresh-token",
            "expires_in": 3600,
        }
        connection = await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            past,
        )

        mock_response = httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "Token revoked"},
        )

        with (
            patch.object(tm._http_client, "post", new=AsyncMock(return_value=mock_response)),
            pytest.raises(GoogleConnectionRevokedError),
        ):
            await tm.get_valid_credentials(connection.user_id)

        fetched = await repo.get_by_id(connection.id, user_id=connection.user_id)
        assert fetched is not None
        assert fetched.status == GoogleConnectionStatus.REVOKED

    @pytest.mark.asyncio
    async def test_connection_not_found(self, tm: TokenManager) -> None:
        with pytest.raises(GoogleConnectionNotFoundError):
            await tm.get_valid_credentials("nonexistent-user")

    @pytest.mark.asyncio
    async def test_user_isolation(self, tm: TokenManager, repo: GoogleConnectionRepository) -> None:
        cm = tm._credential_manager

        future = datetime.now(UTC) + timedelta(hours=1)
        credentials = {
            "access_token": "user1-token",
            "refresh_token": "user1-refresh",
            "expires_in": 3600,
        }
        await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            future,
        )

        with pytest.raises(GoogleConnectionNotFoundError):
            await tm.get_valid_credentials("user-0000000000000002")

    @pytest.mark.asyncio
    async def test_concurrent_refresh_safety(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager

        past = datetime.now(UTC) - timedelta(minutes=10)
        credentials = {
            "access_token": "old-token",
            "refresh_token": "valid-refresh-token",
            "expires_in": 3600,
        }
        connection = await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            past,
        )

        call_count = 0

        async def mock_post(*args: Any, **kwargs: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            import asyncio

            await asyncio.sleep(0.1)
            return httpx.Response(
                200,
                json={
                    "access_token": f"new-token-{call_count}",
                    "expires_in": 3600,
                },
            )

        with patch.object(tm._http_client, "post", new=mock_post):
            import asyncio

            results = await asyncio.gather(
                tm.get_valid_credentials(connection.user_id),
                tm.get_valid_credentials(connection.user_id),
            )

        assert results[0]["access_token"] is not None
        assert results[1]["access_token"] is not None

    @pytest.mark.asyncio
    async def test_no_refresh_token_raises(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager

        past = datetime.now(UTC) - timedelta(minutes=10)
        credentials = {
            "access_token": "old-token",
            "expires_in": 3600,
        }
        connection = await _store_connection(
            repo,
            cm,
            "user-0000000000000001",
            "google-account-0000000000000001",
            credentials,
            past,
        )

        with pytest.raises(TokenManagerError, match="No refresh token"):
            await tm.get_valid_credentials(connection.user_id)

    @pytest.mark.asyncio
    async def test_connected_account_selected_when_revoked_account_also_exists(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager
        future = datetime.now(UTC) + timedelta(hours=1)

        user_id = "user-0000000000000001"

        connected = await _store_connection(
            repo,
            cm,
            user_id,
            "google-account-connected",
            {
                "access_token": "valid-access-token",
                "refresh_token": "valid-refresh-token",
                "expires_in": 3600,
            },
            future,
        )

        revoked = await _store_connection(
            repo,
            cm,
            user_id,
            "google-account-revoked",
            {
                "access_token": "revoked-access-token",
                "refresh_token": "revoked-refresh-token",
                "expires_in": 3600,
            },
            future,
        )
        await repo.mark_revoked(revoked.id, user_id)

        result = await tm.get_valid_credentials(user_id)

        assert result["access_token"] == "valid-access-token"
        assert result["refresh_token"] == "valid-refresh-token"

        # The historical revoked record remains persisted.
        stored_revoked = await repo.get_by_id(revoked.id, user_id=user_id)
        assert stored_revoked is not None
        assert stored_revoked.status == GoogleConnectionStatus.REVOKED

        # Default selection sees only the connected account.
        connections = await repo.list_by_user(user_id)
        assert [item.id for item in connections] == [connected.id]

    @pytest.mark.asyncio
    async def test_multiple_non_revoked_accounts_still_require_selection(
        self, tm: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        cm = tm._credential_manager
        future = datetime.now(UTC) + timedelta(hours=1)
        user_id = "user-0000000000000001"

        for account_id in (
            "google-account-0000000000000001",
            "google-account-0000000000000002",
        ):
            await _store_connection(
                repo,
                cm,
                user_id,
                account_id,
                {
                    "access_token": "valid-access-token",
                    "refresh_token": "valid-refresh-token",
                    "expires_in": 3600,
                },
                future,
            )

        with pytest.raises(GoogleConnectionNotFoundError, match="multiple"):
            await tm.get_valid_credentials(user_id)

    @pytest.mark.asyncio
    async def test_close(self, tm: TokenManager) -> None:
        await tm.close()


__all__ = []


def test_full_sheets_scope_satisfies_readonly_but_not_vice_versa() -> None:
    full_scope = "https://www.googleapis.com/auth/spreadsheets"
    readonly_scope = "https://www.googleapis.com/auth/spreadsheets.readonly"
    assert _scope_is_granted(readonly_scope, {full_scope})
    assert _scope_is_granted(full_scope, {full_scope})
    assert not _scope_is_granted(full_scope, {readonly_scope})
