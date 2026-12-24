"""Tests for persistent, single-use Google OAuth state and PKCE storage."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from cryptography.fernet import Fernet

from app.core.config import Settings
from app.database import Database
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.exceptions import GoogleOAuthStateError
from app.integrations.google.oauth import GoogleOAuthService
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.state_repository import GoogleOAuthStateRepository
from app.repositories.user_repository import UserRepository


async def _create_user(database: Database, user_id: str) -> None:
    await UserRepository(database).create_user(
        google_sub=f"google-sub-{user_id}",
        email=f"{user_id}@example.com",
        user_id=user_id,
    )


@pytest.mark.asyncio
async def test_oauth_state_is_hashed_and_pkce_verifier_is_encrypted(tmp_path: Path) -> None:
    database = Database(str(tmp_path / "oauth-state.db"))
    await database.initialize()
    settings = Settings(
        database_path=str(tmp_path / "oauth-state.db"),
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    manager = GoogleCredentialManager(settings)
    repository = GoogleOAuthStateRepository(database, manager)
    await _create_user(database, "user-123")

    state, verifier, challenge = await repository.issue("user-123")

    async with database.connection() as connection:
        cursor = await connection.execute(
            "SELECT state_hash, code_verifier FROM google_oauth_states"
        )
        row = await cursor.fetchone()

    assert row["state_hash"] == hashlib.sha256(state.encode("ascii")).hexdigest()
    assert state not in row["state_hash"]
    assert verifier not in row["code_verifier"]
    assert challenge

    consumed = await repository.consume(state)
    assert consumed == ("user-123", verifier)
    assert await repository.consume(state) is None
    await database.close()


@pytest.mark.asyncio
async def test_oauth_state_is_bound_to_user_and_single_use(tmp_path: Path) -> None:
    database = Database(str(tmp_path / "oauth-state-binding.db"))
    await database.initialize()
    settings = Settings(
        database_path=str(tmp_path / "oauth-state-binding.db"),
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    repository = GoogleOAuthStateRepository(database, GoogleCredentialManager(settings))
    await _create_user(database, "owner-a")
    await _create_user(database, "owner-b")

    state_a, verifier_a, _ = await repository.issue("owner-a")
    state_b, verifier_b, _ = await repository.issue("owner-b")

    assert await repository.consume(state_a) == ("owner-a", verifier_a)
    assert await repository.consume(state_b) == ("owner-b", verifier_b)
    assert await repository.consume("unknown-state") is None
    await database.close()


@pytest.mark.asyncio
async def test_concurrent_oauth_state_consumption_succeeds_exactly_once(
    tmp_path: Path,
) -> None:
    database = Database(str(tmp_path / "oauth-state-concurrent.db"))
    await database.initialize()
    settings = Settings(
        database_path=str(tmp_path / "oauth-state-concurrent.db"),
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    repository = GoogleOAuthStateRepository(database, GoogleCredentialManager(settings))
    await _create_user(database, "owner-a")
    state, verifier, _ = await repository.issue("owner-a")

    results = await asyncio.gather(
        repository.consume(state),
        repository.consume(state),
    )

    assert results.count(("owner-a", verifier)) == 1
    assert results.count(None) == 1
    await database.close()


@pytest.mark.asyncio
async def test_expired_oauth_state_is_rejected_and_deleted(tmp_path: Path) -> None:
    database = Database(str(tmp_path / "oauth-state-expiry.db"))
    await database.initialize()
    settings = Settings(
        database_path=str(tmp_path / "oauth-state-expiry.db"),
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    repository = GoogleOAuthStateRepository(database, GoogleCredentialManager(settings))
    await _create_user(database, "owner-a")
    state, _, _ = await repository.issue("owner-a")

    async with database.transaction(immediate=True) as connection:
        await connection.execute(
            "UPDATE google_oauth_states SET created_at = ?, expires_at = ?",
            ("2000-01-01T00:00:00+00:00", "2000-01-01T00:10:00+00:00"),
        )

    assert await repository.consume(state) is None
    async with database.connection() as connection:
        cursor = await connection.execute("SELECT COUNT(*) FROM google_oauth_states")
        row = await cursor.fetchone()
    assert row[0] == 0
    await database.close()


@pytest.mark.asyncio
async def test_oauth_service_uses_persistent_state_and_pkce(tmp_path: Path) -> None:
    database = Database(str(tmp_path / "oauth-pkce.db"))
    await database.initialize()
    settings = Settings(
        database_path=str(tmp_path / "oauth-pkce.db"),
        google_oauth_client_id="client-id",
        google_oauth_client_secret="client-secret",
        google_oauth_redirect_uri="http://localhost:8000/api/v1/integrations/google/callback",
        google_credential_encryption_key=Fernet.generate_key().decode(),
    )
    manager = GoogleCredentialManager(settings)
    state_repository = GoogleOAuthStateRepository(database, manager)
    connection_repository = GoogleConnectionRepository(database)
    await _create_user(database, "user-123")
    service = GoogleOAuthService(
        settings,
        manager,
        connection_repository,
        state_repository=state_repository,
    )

    url = await service.build_authorization_url_persistent("user-123")
    query = parse_qs(urlparse(url).query)
    assert query["code_challenge_method"] == ["S256"]
    assert "openid" in query["scope"][0].split()
    assert "email" in query["scope"][0].split()
    assert "https://www.googleapis.com/auth/spreadsheets.readonly" in query["scope"][0]
    state = query["state"][0]

    token_response = httpx.Response(
        200,
        json={
            "access_token": "access-token",
            "refresh_token": "refresh-token",
            "scope": " ".join(service.scopes),
            "expires_in": 3600,
            "token_type": "Bearer",
        },
    )
    user_response = httpx.Response(
        200,
        json={"sub": "google-sub-123", "email": "person@example.com", "email_verified": True},
    )
    with (
        patch.object(
            service._http_client,
            "post",
            new=AsyncMock(return_value=token_response),
        ) as post,
        patch.object(service._http_client, "get", new=AsyncMock(return_value=user_response)),
    ):
        connection = await service.handle_callback("authorization-code", state)

    assert connection.user_id == "user-123"
    assert post.await_args.kwargs["data"]["code_verifier"]
    with pytest.raises(GoogleOAuthStateError, match="invalid|expired|already used"):
        await service.handle_callback("authorization-code", state)
    await service.close()
    await database.close()
