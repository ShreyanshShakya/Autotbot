"""Authenticated Google Workspace API route tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient

from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings
from app.integrations.google.models import GoogleConnection


@pytest.mark.asyncio
async def test_google_connections_are_owner_scoped_and_disconnect_is_local_first(
    tmp_path: Path,
) -> None:
    from app.main import create_app

    settings = Settings(
        database_path=str(tmp_path / "google-routes.db"),
        app_env="development",
        google_oauth_client_id="test-client-id",
        google_oauth_client_secret="test-client-secret",
        google_oauth_redirect_uri="http://localhost:8000/api/v1/integrations/google/callback",
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    app = create_app(settings=settings)
    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="owner-a",
        active=True,
        role="user",
    )

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            manager = app.state.credential_manager
            repository = app.state.connection_repository
            await app.state.user_repository.create_user(
                "google-sub-owner-a",
                "owner-a@example.com",
                user_id="owner-a",
            )
            authorize_response = await client.post(
                "/api/v1/integrations/google/authorize"
            )
            assert authorize_response.status_code == 200
            assert authorize_response.headers["cache-control"] == "no-store"
            assert "code_challenge_method=S256" in authorize_response.json()["authorization_url"]
            own = GoogleConnection(
                user_id="owner-a",
                google_account_id="google-a",
                google_email="a@example.com",
                encrypted_credentials=manager.encrypt({}),
                granted_scopes="https://www.googleapis.com/auth/gmail.readonly",
            )
            other = GoogleConnection(
                user_id="owner-b",
                google_account_id="google-b",
                google_email="b@example.com",
                encrypted_credentials=manager.encrypt(
                    {"access_token": "access-b", "refresh_token": "refresh-b"}
                ),
                granted_scopes="https://www.googleapis.com/auth/gmail.readonly",
            )
            await repository.create(own)
            await repository.create(other)

            response = await client.get("/api/v1/integrations/google/connections")
            assert response.status_code == 200
            payload = response.json()["connections"]
            assert [item["google_email"] for item in payload] == ["a@example.com"]

            forbidden = await client.delete(
                f"/api/v1/integrations/google/connections/{other.id}"
            )
            assert forbidden.status_code == 404

            disconnected = await client.delete(
                f"/api/v1/integrations/google/connections/{own.id}"
            )
            assert disconnected.status_code == 200
            assert disconnected.json() == {"status": "disconnected"}

            stored = await repository.get_by_id(own.id, user_id="owner-a")
            assert stored is not None
            assert stored.status.value == "revoked"
            assert stored.encrypted_credentials == ""



@pytest.mark.asyncio
async def test_google_oauth_callback_logs_traceback_without_exception_message(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from unittest.mock import AsyncMock

    from app.main import create_app

    settings = Settings(
        database_path=str(tmp_path / "google-callback-routes.db"),
        app_env="development",
        google_oauth_client_id="test-client-id",
        google_oauth_client_secret="test-client-secret",
        google_oauth_redirect_uri="http://localhost:8000/api/v1/integrations/google/callback",
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    app = create_app(settings=settings)

    async with app.router.lifespan_context(app):
        app.state.oauth_service.handle_callback = AsyncMock(
            side_effect=RuntimeError("sensitive provider response detail")
        )
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with caplog.at_level("ERROR", logger="app.api.routes.google"):
                response = await client.get(
                    "/api/v1/integrations/google/callback",
                    params={"code": "test-authorization-code", "state": "test-state"},
                )

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Google Workspace authorization could not be completed"
    assert "Google OAuth callback failed (exception_type=RuntimeError)" in caplog.text
    assert "Traceback" in caplog.text
    assert "sensitive provider response detail" not in caplog.text
    assert "test-authorization-code" not in caplog.text
    assert "test-state" not in caplog.text
