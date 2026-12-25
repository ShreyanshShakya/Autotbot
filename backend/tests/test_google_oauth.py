"""Tests for Google OAuth authorization and callback flow."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import Settings
from app.integrations.google.exceptions import (
    GoogleOAuthError,
    GoogleOAuthStateError,
    GoogleOAuthTokenError,
    GoogleScopeError,
)
from app.integrations.google.models import GoogleConnectionStatus
from app.integrations.google.oauth import GoogleOAuthService, OAuthStateStore
from app.integrations.google.repository import GoogleConnectionRepository


def _make_settings(
    tmp_path: Any,
    *,
    client_id: str = "test-client-id-1234567890abcdef",
    client_secret: str = "test-client-secret-1234567890abcdef",
    redirect_uri: str = "http://localhost:8000/api/v1/integrations/google/callback",
    encryption_key: str | None = None,
) -> Settings:
    from cryptography.fernet import Fernet

    encryption_key = encryption_key or Fernet.generate_key().decode()
    return Settings(
        database_path=str(tmp_path / "oauth.db"),
        app_env="development",
        google_oauth_client_id=client_id,
        google_oauth_client_secret=client_secret,
        google_oauth_redirect_uri=redirect_uri,
        google_credential_encryption_key=encryption_key,
    )


class TestOAuthStateStore:
    """Tests for OAuth state token store with TTL."""

    def test_generate_and_validate_state(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-0000000000000001")
        assert isinstance(state, str)
        assert len(state) > 0

        user_id = store.validate_and_consume(state)
        assert user_id == "user-0000000000000001"

    def test_state_is_single_use(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-0000000000000001")

        # First consumption succeeds
        assert store.validate_and_consume(state) == "user-0000000000000001"

        # Second consumption fails
        with pytest.raises(GoogleOAuthStateError, match="already been used"):
            store.validate_and_consume(state)

    def test_missing_state_rejected(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume("")

        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume(None)  # type: ignore[arg-type]

    def test_invalid_state_rejected(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="invalid"):
            store.validate_and_consume("invalid-state-12345")

    def test_expired_state_rejected(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-0000000000000001")

        # Manually expire the state by setting created_at in the past
        record = store._states[state]
        record["created_at"] = (datetime.now(UTC) - timedelta(seconds=700)).timestamp()

        with pytest.raises(GoogleOAuthStateError, match="expired"):
            store.validate_and_consume(state)


class TestGoogleOAuthService:
    """Tests for Google OAuth service."""

    def test_is_configured_false_when_missing_credentials(self, tmp_path: Any) -> None:
        from cryptography.fernet import Fernet

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)
        assert service.is_configured is False

    def test_build_authorization_url_raises_when_not_configured(self, tmp_path: Any) -> None:
        from cryptography.fernet import Fernet

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)
        with pytest.raises(GoogleOAuthError, match="not configured"):
            service.build_authorization_url("user-0000000000000001")

    def test_build_authorization_url(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        url = service.build_authorization_url("user-0000000000000001")
        assert "accounts.google.com/o/oauth2/v2/auth" in url
        assert "client_id=test-client-id-1234567890abcdef" in url
        assert "response_type=code" in url
        assert "access_type=offline" in url
        assert "prompt=consent" in url
        assert "state=" in url

        # State should be bound to the user
        state_param = url.split("state=")[1].split("&")[0]
        assert service._state_store.validate_and_consume(state_param) == "user-0000000000000001"

    def test_scopes_property(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        scopes = service.scopes
        assert "openid" in scopes
        assert "email" in scopes
        assert "https://www.googleapis.com/auth/spreadsheets" in scopes
        assert "https://www.googleapis.com/auth/drive.metadata.readonly" in scopes
        assert "https://www.googleapis.com/auth/gmail.readonly" in scopes
        assert "https://www.googleapis.com/auth/gmail.compose" in scopes
        assert "https://www.googleapis.com/auth/calendar.readonly" in scopes
        assert "https://www.googleapis.com/auth/calendar.events.owned" in scopes

    @pytest.mark.asyncio
    async def test_exchange_code_success(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "refresh_token": "1//04e...",
                "scope": "openid https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/spreadsheets https://www.googleapis.com/auth/gmail.readonly",
                "expires_in": 3600,
                "token_type": "Bearer",
            },
        )

        with patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)):
            token_data = await service._exchange_code("auth-code-12345")

        assert token_data["access_token"] == "ya29.a0AfH6SM..."
        assert token_data["refresh_token"] == "1//04e..."
        assert token_data["expires_in"] == 3600

    @pytest.mark.asyncio
    async def test_exchange_code_failure(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        mock_response = httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "Invalid authorization code",
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            pytest.raises(GoogleOAuthTokenError, match="Token exchange failed"),
        ):
            await service._exchange_code("invalid-code")

    @pytest.mark.asyncio
    async def test_exchange_code_missing_access_token(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        mock_response = httpx.Response(200, json={"error": "invalid_grant"})

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            pytest.raises(GoogleOAuthTokenError, match="missing access_token"),
        ):
            await service._exchange_code("code")

    @pytest.mark.asyncio
    async def test_handle_callback_invalid_state(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        with pytest.raises(GoogleOAuthStateError, match="invalid"):
            await service.handle_callback("code-123", "invalid-state")

    @pytest.mark.asyncio
    async def test_handle_callback_scope_mismatch(self, tmp_path: Any) -> None:
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-repo.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)

        # Generate valid state
        state = service._state_store.generate_state("user-0000000000000001")

        # Mock token exchange to return insufficient scopes
        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "scope": "https://www.googleapis.com/auth/spreadsheets",
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
            pytest.raises(GoogleScopeError, match="not granted"),
        ):
            await service.handle_callback("auth-code-123", state)

    @pytest.mark.asyncio
    async def test_handle_callback_scope_all_granted(self, tmp_path: Any) -> None:
        """All required scopes granted with space-delimited format succeeds."""
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-repo.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)

        # Generate valid state
        state = service._state_store.generate_state("user-0000000000000001")

        # Mock token exchange to return all required scopes, space-delimited
        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "refresh_token": "1//04e...",
                "scope": (
                    "openid email https://www.googleapis.com/auth/spreadsheets "
                    "https://www.googleapis.com/auth/drive.metadata.readonly "
                    "https://www.googleapis.com/auth/gmail.readonly "
                    "https://www.googleapis.com/auth/gmail.compose "
                    "https://www.googleapis.com/auth/calendar.readonly "
                    "https://www.googleapis.com/auth/calendar.events.owned"
                ),
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
        ):
            connection = await service.handle_callback("auth-code-123", state)
            assert connection is not None
            assert connection.status == GoogleConnectionStatus.CONNECTED

    @pytest.mark.asyncio
    async def test_handle_callback_accepts_omitted_scope_as_requested_scopes(
        self, tmp_path: Any
    ) -> None:
        """Google may omit scope when the granted set matches the request."""
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth-scope-omitted.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-scope-omitted.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)
        state = service._state_store.generate_state("user-0000000000000001")
        token_response = httpx.Response(
            200,
            json={
                "access_token": "access-token",
                "refresh_token": "refresh-token",
                "expires_in": 3600,
                "token_type": "Bearer",
            },
        )
        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=token_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "sub": "google-account-omitted-scope",
                            "email": "user@example.com",
                            "email_verified": True,
                        },
                    )
                ),
            ),
        ):
            connection = await service.handle_callback("auth-code", state)
        assert connection.status == GoogleConnectionStatus.CONNECTED
        assert set(connection.granted_scopes.split(",")) == set(service.scopes)
        await service.close()
        await database.close()

    @pytest.mark.asyncio
    async def test_handle_callback_scope_empty(self, tmp_path: Any) -> None:
        """Empty scope response fails closed."""
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-repo.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)

        state = service._state_store.generate_state("user-0000000000000001")

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "scope": "",
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
            pytest.raises(GoogleScopeError, match="not granted"),
        ):
            await service.handle_callback("auth-code-123", state)

    @pytest.mark.asyncio
    async def test_handle_callback_scope_additional_granted(self, tmp_path: Any) -> None:
        """Additional scopes granted beyond required succeeds."""
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-repo.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)

        state = service._state_store.generate_state("user-0000000000000001")

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "refresh_token": "1//04e...",
                "scope": (
                    "openid email https://www.googleapis.com/auth/spreadsheets "
                    "https://www.googleapis.com/auth/gmail.readonly "
                    "https://www.googleapis.com/auth/gmail.compose "
                    "https://www.googleapis.com/auth/calendar.readonly "
                    "https://www.googleapis.com/auth/calendar.events.owned "
                    "https://www.googleapis.com/auth/drive.metadata.readonly"
                ),
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
        ):
            connection = await service.handle_callback("auth-code-123", state)
            assert connection is not None
            assert connection.status == GoogleConnectionStatus.CONNECTED

    @pytest.mark.asyncio
    async def test_handle_callback_scope_partial_grant_space_delimited(self, tmp_path: Any) -> None:
        """Partial grant with space-delimited scopes fails closed."""
        from cryptography.fernet import Fernet

        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager

        settings = Settings(
            database_path=str(tmp_path / "oauth.db"),
            app_env="development",
            google_oauth_client_id="test-client-id-1234567890abcdef",
            google_oauth_client_secret="test-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="http://localhost:8000/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
        )
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-repo.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        service = GoogleOAuthService(settings, manager, repository)

        state = service._state_store.generate_state("user-0000000000000001")

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.a0AfH6SM...",
                "scope": "https://www.googleapis.com/auth/spreadsheets",
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
            pytest.raises(GoogleScopeError, match="not granted"),
        ):
            await service.handle_callback("auth-code-123", state)

    @pytest.mark.asyncio
    async def test_close_http_client(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        from app.integrations.google.credentials import GoogleCredentialManager

        manager = GoogleCredentialManager(settings)
        service = GoogleOAuthService(settings, manager)

        # Should not raise
        await service.close()

    @pytest.mark.asyncio
    async def test_handle_callback_reconnects_account_from_other_user(
        self, tmp_path: Any
    ) -> None:
        """Fresh consent reconnects an account stored under another user."""
        from app.database import Database
        from app.integrations.google.credentials import GoogleCredentialManager
        from app.integrations.google.models import GoogleConnection

        settings = _make_settings(tmp_path).model_copy(update={"google_connection_transfer_from_user_ids": "user-0000000000000001"})
        manager = GoogleCredentialManager(settings)
        database = Database(str(tmp_path / "oauth-cross-user.db"))
        await database.initialize()
        repository = GoogleConnectionRepository(database)
        await repository.create(
            GoogleConnection(
                user_id="user-0000000000000001",
                google_account_id="google-account-123",
                google_email="user@example.com",
                encrypted_credentials="stale-encrypted-payload",
                granted_scopes="openid",
            )
        )
        service = GoogleOAuthService(settings, manager, repository)
        state = service._state_store.generate_state("user-0000000000000002")
        token_response = httpx.Response(
            200,
            json={
                "access_token": "access-token",
                "refresh_token": "refresh-token",
                "expires_in": 3600,
                "token_type": "Bearer",
            },
        )
        with (
            patch.object(
                service._http_client, "post", new=AsyncMock(return_value=token_response)
            ),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "sub": "google-account-123",
                            "email": "user@example.com",
                            "email_verified": True,
                        },
                    )
                ),
            ),
        ):
            connection = await service.handle_callback("auth-code", state)

        assert connection.user_id == "user-0000000000000002"
        assert connection.status == GoogleConnectionStatus.CONNECTED
        assert await repository.list_by_user("user-0000000000000001") == []
        assert len(await repository.list_by_user("user-0000000000000002")) == 1
        await service.close()
        await database.close()


__all__ = []
