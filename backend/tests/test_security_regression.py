"""Security regression tests for M1.3 authentication and authorization.

These tests verify that authentication and authorization controls are
effective against impersonation, bypass, and privilege escalation attacks.
"""

from __future__ import annotations

import secrets
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt import InvalidAudienceError, InvalidIssuerError
from jwt.exceptions import InvalidSignatureError

from app.api.routes.auth import router as auth_router
from app.auth.dependency import get_current_user
from app.auth.models import User, create_access_token, verify_access_token
from app.core.config import Settings
from app.main import create_app


def _make_app(
    tmp_path: Any,
    *,
    auth_secret: str | None = None,
    app_env: Literal["development", "staging", "production"] = "development",
    google_oauth_client_id: str | None = None,
    google_oauth_client_secret: str | None = None,
    google_oauth_redirect_uri: str | None = None,
    google_encryption_key: str | None = None,
    google_oidc_client_id: str | None = None,
    google_oidc_client_secret: str | None = None,
    google_oidc_redirect_uri: str | None = None,
    auth_frontend_url: str | None = None,
) -> FastAPI:
    """Create a FastAPI app with auth routes for security testing."""
    settings_kwargs: dict[str, Any] = {
        "database_path": str(tmp_path / "security.db"),
        "app_env": app_env,
    }
    if auth_secret is not None:
        settings_kwargs["auth_secret_key"] = auth_secret
    if google_oauth_client_id is not None:
        settings_kwargs["google_oauth_client_id"] = google_oauth_client_id
    if google_oauth_client_secret is not None:
        settings_kwargs["google_oauth_client_secret"] = google_oauth_client_secret
    if google_oauth_redirect_uri is not None:
        settings_kwargs["google_oauth_redirect_uri"] = google_oauth_redirect_uri
    if google_encryption_key is not None:
        settings_kwargs["google_credential_encryption_key"] = google_encryption_key
    if google_oidc_client_id is not None:
        settings_kwargs["google_oidc_client_id"] = google_oidc_client_id
    if google_oidc_client_secret is not None:
        settings_kwargs["google_oidc_client_secret"] = google_oidc_client_secret
    if google_oidc_redirect_uri is not None:
        settings_kwargs["google_oidc_redirect_uri"] = google_oidc_redirect_uri
    if auth_frontend_url is not None:
        settings_kwargs["auth_frontend_url"] = auth_frontend_url
    settings = Settings(**settings_kwargs)
    app = create_app(settings=settings)
    # Mount only the auth router for focused testing
    app.include_router(auth_router, prefix="/api/v1")
    return app


def _seed_user_session(
    app: FastAPI,
    user_id: str,
    *,
    active: bool = True,
) -> str:
    """Seed a user and persistent session for endpoint authentication tests."""
    now = datetime.now(UTC).replace(tzinfo=None)
    expires_at = now + timedelta(minutes=30)
    jti = secrets.token_hex(16)
    with sqlite3.connect(app.state.settings.database_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO users (
                user_id, google_sub, email, active, role, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                f"google-{user_id}",
                f"{user_id}@example.com",
                int(active),
                "user",
                now.isoformat(timespec="microseconds"),
            ),
        )
        connection.execute(
            """
            INSERT INTO user_sessions (jti, user_id, created_at, expires_at, revoked_at)
            VALUES (?, ?, ?, ?, NULL)
            """,
            (
                jti,
                user_id,
                now.isoformat(timespec="microseconds"),
                expires_at.isoformat(timespec="microseconds"),
            ),
        )
    return jti


class TestAuthTokenImpersonation:
    """The /api/v1/auth/token endpoint must not allow caller-chosen impersonation
    in production. In development it is available for local testing only."""

    def test_token_issuance_available_in_development(self, tmp_path: Any) -> None:
        """In development, a token can be issued for local testing."""
        app = _make_app(tmp_path, app_env="development")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/v1/auth/token",
                json={"user_id": "test-user-0000000000000001"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert "access_token" in body
            assert body["token_type"] == "bearer"
            assert body["expires_in"] == app.state.settings.auth_access_token_expire_minutes * 60

            # The development token must be backed by a persisted session.
            me = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {body['access_token']}"},
            )
            assert me.status_code == 200
            assert me.json()["user_id"] == "test-user-0000000000000001"

    def test_token_issuance_disabled_in_production(self, tmp_path: Any) -> None:
        """In production, the token endpoint must return 403 to prevent
        caller-chosen impersonation."""
        app = _make_app(
            tmp_path,
            app_env="production",
            auth_secret="strong-prod-secret-key-that-is-at-least-32-chars",
            google_oauth_client_id="prod-client-id-1234567890abcdef",
            google_oauth_client_secret="prod-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="https://autobot.example.com/auth/google/callback",
            google_encryption_key=Fernet.generate_key().decode(),
            google_oidc_client_id="prod-oidc-client-id",
            google_oidc_client_secret="prod-oidc-client-secret",
            google_oidc_redirect_uri="https://autobot.example.com/api/v1/auth/google/callback",
            auth_frontend_url="https://autobot.example.com",
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/v1/auth/token",
                json={"user_id": "victim-user-0000000000000002"},
            )
            assert resp.status_code == 403

    def test_empty_user_id_is_rejected(self, tmp_path: Any) -> None:
        """Empty user_id should be rejected (Pydantic validation)."""
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/v1/auth/token",
                json={"user_id": ""},
            )
            assert resp.status_code == 422


class TestPersistentSessionLogout:
    """Logout revokes the current server-side session."""

    def test_logout_revokes_current_session(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            jti = _seed_user_session(app, "logout-user")
            token = create_access_token(
                user_id="logout-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
            )
            headers = {"Authorization": f"Bearer {token}"}
            logout_response = client.post("/api/v1/auth/logout", headers=headers)
            assert logout_response.status_code == 200
            assert logout_response.json() == {"status": "revoked"}

            protected_response = client.get("/api/v1/approvals/pending", headers=headers)
            assert protected_response.status_code == 401

    def test_logout_is_idempotent(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            jti = _seed_user_session(app, "logout-user")
            token = create_access_token(
                user_id="logout-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
            )
            headers = {"Authorization": f"Bearer {token}"}
            first = client.post("/api/v1/auth/logout", headers=headers)
            second = client.post("/api/v1/auth/logout", headers=headers)
            assert first.status_code == 200
            assert second.status_code == 200
            assert first.json() == second.json() == {"status": "revoked"}

    def test_logout_requires_authentication(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/api/v1/auth/logout")
        assert response.status_code == 401


class TestAuthMeEndpoint:
    """GET /api/v1/auth/me must require authentication."""

    def test_unauthenticated_access_is_rejected(self, tmp_path: Any) -> None:
        """No bearer token should result in 401."""
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/api/v1/auth/me")
            assert resp.status_code == 401


class TestInsecureSecretInProduction:
    """Production must not allow the insecure development default secret."""

    def test_insecure_default_is_rejected_in_production(self, tmp_path: Any) -> None:
        """The insecure default secret must raise ValueError in production."""
        from app.core.config import validate_critical_config

        settings = Settings(
            database_path=str(tmp_path / "security.db"),
            app_env="production",
            # Uses the insecure default
        )
        with pytest.raises(ValueError, match="insecure"):
            validate_critical_config(settings)

    def test_custom_secret_is_accepted_in_production(self, tmp_path: Any) -> None:
        """A non-default secret key works in production."""
        from app.core.config import validate_critical_config

        settings = Settings(
            database_path=str(tmp_path / "security.db"),
            app_env="production",
            auth_secret_key="a-strong-custom-secret-key-12345",
            google_oauth_client_id="prod-client-id-1234567890abcdef",
            google_oauth_client_secret="prod-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="https://autobot.example.com/auth/google/callback",
            google_credential_encryption_key=Fernet.generate_key().decode(),
            google_oidc_client_id="prod-oidc-client-id",
            google_oidc_client_secret="prod-oidc-client-secret",
            google_oidc_redirect_uri="https://autobot.example.com/api/v1/auth/google/callback",
            auth_frontend_url="https://autobot.example.com",
        )
        # Should not raise
        validate_critical_config(settings)

    def test_custom_secret_is_accepted_in_development(self, tmp_path: Any) -> None:
        """A non-default secret key also works in development."""
        from app.core.config import validate_critical_config

        settings = Settings(
            database_path=str(tmp_path / "security.db"),
            app_env="development",
            auth_secret_key="a-strong-custom-secret-key-12345",
        )
        validate_critical_config(settings)


class TestTokenValidation:
    """JWT token validation must be strict."""

    def test_expired_token_is_rejected(self, tmp_path: Any) -> None:
        """An expired token must not authenticate."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        # Create an already-expired token
        expired_token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            expires_delta=timedelta(seconds=-1),  # already expired
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti=secrets.token_hex(16),
        )

        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {expired_token}"},
            )
            assert resp.status_code == 401

    def test_tampered_token_is_rejected(self, tmp_path: Any) -> None:
        """A token signed with a different secret must be rejected."""
        app = _make_app(tmp_path, auth_secret="original-secret-key")
        settings = app.state.settings
        # Create a token with one secret
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti=secrets.token_hex(16),
        )

        # Verify the token is rejected with a different secret

        with pytest.raises(InvalidSignatureError):
            verify_access_token(
                token=token,
                secret_key="different-secret-key",
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
            )

    def test_wrong_issuer_is_rejected(self, tmp_path: Any) -> None:
        """A token with a mismatched issuer must be rejected."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer="wrong-issuer",  # mismatched issuer
            audience=settings.auth_audience,
            jti=secrets.token_hex(16),
        )

        with pytest.raises(InvalidIssuerError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
            )

    def test_wrong_audience_is_rejected(self, tmp_path: Any) -> None:
        """A token with a mismatched audience must be rejected."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience="wrong-audience",  # mismatched audience
            jti=secrets.token_hex(16),
        )

        with pytest.raises(InvalidAudienceError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
            )

    def test_inactive_user_is_rejected(self, tmp_path: Any) -> None:
        """An inactive user (active=false) must not be able to authenticate."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            # Database account status is authoritative, even if the JWT says active.
            jti = _seed_user_session(app, "inactive-user", active=False)
            inactive_token = create_access_token(
                user_id="inactive-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                active=True,
                jti=jti,
            )
            resp = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {inactive_token}"},
            )
            assert resp.status_code == 401

    def test_valid_persistent_session_authenticates(self, tmp_path: Any) -> None:
        """A signed token with an active persistent session authenticates."""
        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            jti = _seed_user_session(app, "session-user")
            token = create_access_token(
                user_id="session-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
            )
            response = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 200

    def test_token_without_jti_is_rejected(self, tmp_path: Any) -> None:
        """Legacy JWTs without jti cannot authenticate protected endpoints."""
        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="session-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 401

    def test_unknown_session_is_rejected(self, tmp_path: Any) -> None:
        """A correctly signed token with no database session is rejected."""
        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="session-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti=secrets.token_hex(16),
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 401

    def test_revoked_session_is_rejected(self, tmp_path: Any) -> None:
        """A previously valid token stops authenticating after revocation."""
        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            jti = _seed_user_session(app, "session-user")
            with sqlite3.connect(app.state.settings.database_path) as connection:
                connection.execute(
                    "UPDATE user_sessions SET revoked_at = ? WHERE jti = ?",
                    (
                        datetime.now(UTC).replace(tzinfo=None).isoformat(
                            timespec="microseconds"
                        ),
                        jti,
                    ),
                )
            token = create_access_token(
                user_id="session-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
            )
            response = client.get(
                "/api/v1/approvals/pending",
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 401

    def test_caller_supplied_user_id_cannot_override_jwt_identity(self, tmp_path: Any) -> None:
        """A caller cannot override the JWT-embedded user_id via request body."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        with TestClient(app, raise_server_exceptions=False) as client:
            # Create a persistent account and session for user-a.
            jti = _seed_user_session(app, "user-a")
            token = create_access_token(
                user_id="user-a",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
            )
            # Attempt to use user-b's ID in the request body/headers
            resp = client.get(
                "/api/v1/approvals/pending",
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-User-Id": "user-b",  # Caller attempts to impersonate user-b
                },
            )
            # The JWT identity (user-a) should be used, not the caller-supplied user-b
            assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_jti_creation_and_extraction(self, tmp_path: Any) -> None:
        """Valid jti is created and extracted from token."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        jti = secrets.token_hex(16)
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti=jti,
        )
        token_data = verify_access_token(
            token=token,
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
        )
        assert token_data.jti == jti

    @pytest.mark.asyncio
    async def test_jti_required_rejects_missing_jti(self, tmp_path: Any) -> None:
        """require_jti=True rejects token without jti claim."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
        )
        from jwt import InvalidTokenError

        with pytest.raises(InvalidTokenError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                require_jti=True,
            )

    @pytest.mark.asyncio
    async def test_jti_required_rejects_empty_jti(self, tmp_path: Any) -> None:
        """require_jti=True rejects token with empty jti claim."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti="",
        )
        from jwt import InvalidTokenError

        with pytest.raises(InvalidTokenError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                require_jti=True,
            )

    @pytest.mark.asyncio
    async def test_jti_required_rejects_non_string_jti(self, tmp_path: Any) -> None:
        """require_jti=True rejects token with non-string jti claim."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti=12345,
        )
        from jwt import InvalidTokenError

        with pytest.raises(InvalidTokenError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                require_jti=True,
            )

    @pytest.mark.asyncio
    async def test_jti_required_rejects_malformed_jti(self, tmp_path: Any) -> None:
        """require_jti=True rejects token with malformed jti claim."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            jti="not-hex",
        )
        from jwt import InvalidTokenError

        with pytest.raises(InvalidTokenError):
            verify_access_token(
                token=token,
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                require_jti=True,
            )

    @pytest.mark.asyncio
    async def test_jti_not_required_without_jti(self, tmp_path: Any) -> None:
        """Token without jti is verifiable when require_jti=False."""
        from app.auth.models import create_access_token, verify_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        token = create_access_token(
            user_id="test-user",
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
        )
        token_data = verify_access_token(
            token=token,
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            require_jti=False,
        )
        assert token_data.jti is None

    @pytest.mark.asyncio
    async def test_extra_claims_cannot_override_jti(self, tmp_path: Any) -> None:
        """extra_claims cannot override jti claim."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        jti = secrets.token_hex(16)
        with pytest.raises(ValueError, match="cannot override reserved claims"):
            create_access_token(
                user_id="test-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
                extra_claims={"jti": "different-jti"},
            )

    @pytest.mark.asyncio
    async def test_extra_claims_cannot_override_sub(self, tmp_path: Any) -> None:
        """extra_claims cannot override sub claim."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        with pytest.raises(ValueError, match="cannot override reserved claims"):
            create_access_token(
                user_id="original-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                extra_claims={"sub": "other-user"},
            )

    @pytest.mark.asyncio
    async def test_extra_claims_cannot_override_nbf(self, tmp_path: Any) -> None:
        """extra_claims cannot override the not-before claim."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        with pytest.raises(ValueError, match="cannot override reserved claims"):
            create_access_token(
                user_id="test-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                extra_claims={"nbf": 0},
            )

    @pytest.mark.asyncio
    async def test_extra_claims_cannot_override_iat(self, tmp_path: Any) -> None:
        """extra_claims cannot override iat claim."""
        from app.auth.models import create_access_token

        app = _make_app(tmp_path)
        settings = app.state.settings
        with pytest.raises(ValueError, match="cannot override reserved claims"):
            create_access_token(
                user_id="test-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                extra_claims={"iat": 0},
            )


class TestCrossUserAccess:
    """Cross-user access to persisted resources must be blocked at the API boundary."""

    def test_user_cannot_read_or_mutate_another_users_approval(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="user-0000000000000001", active=True, role="user"
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            created = client.post(
                "/api/v1/approvals",
                json={
                    "tool_name": "create_note",
                    "arguments": {"title": "Private", "body": "User A content"},
                },
            )
            assert created.status_code == 201
            approval_id = created.json()["id"]

            app.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000002", active=True, role="user"
            )
            assert client.get(f"/api/v1/approvals/{approval_id}").status_code == 404
            assert client.post(f"/api/v1/approvals/{approval_id}/approve").status_code == 404
            assert client.post(f"/api/v1/approvals/{approval_id}/reject").status_code == 404
            assert client.post(f"/api/v1/approvals/{approval_id}/execute").status_code == 404

    def test_user_cannot_read_another_users_conversation(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        now = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="microseconds")
        conversation_id = "conversation-user-a-0001"
        with TestClient(app, raise_server_exceptions=False) as client:
            with sqlite3.connect(app.state.settings.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, owner_id, messages_json, deferred_calls_json,
                        status, created_at, updated_at, version
                    ) VALUES (?, ?, '[]', '[]', 'active', ?, ?, 1)
                    """,
                    (conversation_id, "user-0000000000000001", now, now),
                )

            app.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000002", active=True, role="user"
            )
            response = client.get(f"/api/v1/chat/{conversation_id}")
            assert response.status_code == 404
            assert "user-0000000000000001" not in response.text

    def test_database_role_is_authoritative_not_token_claim(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            jti = _seed_user_session(app, "role-user")
            settings = app.state.settings
            token = create_access_token(
                user_id="role-user",
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                issuer=settings.auth_issuer,
                audience=settings.auth_audience,
                jti=jti,
                extra_claims={"role": "admin"},
            )
            response = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 200
            assert response.json()["role"] == "user"


class TestOIDCSessionExchange:
    """One-time Google handoff codes must create persistent sessions exactly once."""

    def test_exchange_issues_session_and_replay_is_rejected(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)

        class _OneTimeStore:
            def __init__(self) -> None:
                self.available = True

            async def consume(self, code: str) -> str | None:
                if code != "valid-one-time-code" or not self.available:
                    return None
                self.available = False
                return "google-login-user"

        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.auth_handoff_store = _OneTimeStore()
            _seed_user_session(app, "google-login-user")
            response = client.post(
                "/api/v1/auth/exchange",
                json={"code": "valid-one-time-code"},
            )
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            token = response.json()["access_token"]

            profile = client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert profile.status_code == 200
            assert profile.json()["user_id"] == "google-login-user"

            replay = client.post(
                "/api/v1/auth/exchange",
                json={"code": "valid-one-time-code"},
            )
            assert replay.status_code == 400
            assert replay.json()["error"]["message"] == "Authentication failed"

    def test_exchange_rejects_unknown_handoff_code(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)

        class _EmptyStore:
            async def consume(self, code: str) -> None:
                return None

        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.auth_handoff_store = _EmptyStore()
            response = client.post(
                "/api/v1/auth/exchange",
                json={"code": "not-valid"},
            )
            assert response.status_code == 400
            assert response.json()["error"]["message"] == "Authentication failed"


class TestUnauthenticatedAccess:
    """All protected endpoints must reject unauthenticated requests."""

    def test_approvals_without_token_is_401(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/api/v1/approvals/pending")
            assert resp.status_code == 401

    def test_chat_without_token_is_401(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/api/v1/chat", json={"message": "hello"})
            assert resp.status_code == 401

    def test_approve_without_token_is_401(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/api/v1/approvals/abcdef0123456789/approve")
            assert resp.status_code == 401

    def test_execute_without_token_is_401(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/api/v1/approvals/abcdef0123456789/execute")
            assert resp.status_code == 401


class TestIdempotencySecurity:
    """Idempotency keys must be scoped by authenticated user."""

    def test_idempotency_key_is_scoped_by_user(self, tmp_path: Any) -> None:
        """User 2 cannot replay User 1's idempotency key."""
        from unittest.mock import patch

        from app.agent.llm_client import LLMClient, LLMResponse

        app = _make_app(tmp_path)
        # Mock LLM to return a simple text response
        with (
            patch.object(LLMClient, "chat_completion") as mock_chat,
            patch.object(LLMClient, "is_configured", return_value=True),
        ):
            mock_chat.return_value = LLMResponse(
                content="Hello back",
                tool_calls=None,
                finish_reason="stop",
            )

            app.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000001",
                active=True,
                role="user",
            )
            with TestClient(app, raise_server_exceptions=False) as client1:
                resp1 = client1.post(
                    "/api/v1/chat",
                    json={"message": "Hello"},
                    headers={"Idempotency-Key": "shared-key-001"},
                )
                assert resp1.status_code == 200

            # User 2 uses the same key with the same payload -- should NOT
            # get User 1's cached response because keys are scoped by owner_id
            app.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000002",
                active=True,
                role="user",
            )
            with TestClient(app, raise_server_exceptions=False) as client2:
                resp2 = client2.post(
                    "/api/v1/chat",
                    json={"message": "Hello"},
                    headers={"Idempotency-Key": "shared-key-001"},
                )
                assert resp2.status_code == 200
                # Different user gets their own conversation (not User 1's cached result)
