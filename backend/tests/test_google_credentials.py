"""Tests for Google credential encryption and connection persistence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from cryptography.fernet import Fernet

from app.core.config import Settings
from app.integrations.google.credentials import (
    CredentialEncryptionKeyError,
    GoogleCredentialManager,
)
from app.integrations.google.exceptions import (
    GoogleConnectionNotFoundError,
    GoogleCredentialsError,
)
from app.integrations.google.models import (
    GoogleConnection,
    GoogleConnectionStatus,
)
from app.integrations.google.repository import GoogleConnectionRepository


def _make_settings(
    tmp_path: Any,
    *,
    encryption_key: str | None = None,
) -> Settings:
    return Settings(
        database_path=str(tmp_path / "google.db"),
        app_env="development",
        google_credential_encryption_key=encryption_key or Fernet.generate_key().decode(),
    )


def _make_connection(
    user_id: str = "user-0000000000000001",
    google_account_id: str = "google-account-0000000000000001",
) -> GoogleConnection:
    return GoogleConnection(
        user_id=user_id,
        google_account_id=google_account_id,
        google_email="user@example.com",
        encrypted_credentials="encrypted-payload",
        granted_scopes="https://www.googleapis.com/auth/spreadsheets.readonly",
    )


class TestGoogleCredentialManager:
    """Tests for Fernet-based credential encryption."""

    def test_encrypt_decrypt_roundtrip(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        manager = GoogleCredentialManager(settings)

        credentials = {
            "access_token": "ya29.a0AfH6SM...",
            "refresh_token": "1//04e...",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "client-id.apps.googleusercontent.com",
            "client_secret": "client-secret",
            "scopes": ["https://www.googleapis.com/auth/spreadsheets.readonly"],
        }

        token = manager.encrypt(credentials)
        assert isinstance(token, str)
        assert len(token) > 0

        decrypted = manager.decrypt(token)
        assert decrypted == credentials

    def test_invalid_token_rejected(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        manager = GoogleCredentialManager(settings)

        with pytest.raises(GoogleCredentialsError, match="invalid or has been tampered"):
            manager.decrypt("invalid-token-string")

    def test_tampered_token_rejected(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        manager = GoogleCredentialManager(settings)

        token = manager.encrypt({"access_token": "token"})
        # Tamper with the token (change a character in the base64)
        tampered = token[:-5] + "XXXXX"
        with pytest.raises(GoogleCredentialsError, match="invalid or has been tampered"):
            manager.decrypt(tampered)

    def test_decrypt_non_dict_payload_rejected(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        manager = GoogleCredentialManager(settings)

        # Encrypt a list instead of a dict
        import json

        from cryptography.fernet import Fernet

        fernet = Fernet(settings.google_credential_encryption_key.encode())
        token = fernet.encrypt(json.dumps(["not", "a", "dict"]).encode()).decode()

        with pytest.raises(GoogleCredentialsError, match="not a JSON object"):
            manager.decrypt(token)

    def test_missing_encryption_key_rejected(self, tmp_path: Any) -> None:
        settings = Settings(
            database_path=str(tmp_path / "google.db"),
            app_env="development",
            google_credential_encryption_key="",
        )
        with pytest.raises(CredentialEncryptionKeyError, match="must be set"):
            GoogleCredentialManager(settings)

    def test_insecure_encryption_key_rejected(self, tmp_path: Any) -> None:
        settings = Settings(
            database_path=str(tmp_path / "google.db"),
            app_env="development",
            google_credential_encryption_key="dev-insecure-encryption-key-change-me",
        )
        with pytest.raises(CredentialEncryptionKeyError, match="insecure"):
            GoogleCredentialManager(settings)

    def test_invalid_key_format_rejected(self, tmp_path: Any) -> None:
        settings = Settings(
            database_path=str(tmp_path / "google.db"),
            app_env="development",
            google_credential_encryption_key="not-a-valid-key",
        )
        with pytest.raises(CredentialEncryptionKeyError, match="base64-encoded 32-byte"):
            GoogleCredentialManager(settings)

    def test_is_configured(self, tmp_path: Any) -> None:
        settings = _make_settings(tmp_path)
        manager = GoogleCredentialManager(settings)
        assert manager.is_configured()


class TestGoogleConnectionRepository:
    """Tests for Google connection persistence and user isolation."""

    @pytest.fixture
    async def repo(self, tmp_path: Any) -> GoogleConnectionRepository:
        from app.database import Database

        database = Database(str(tmp_path / "google-repo.db"))
        await database.initialize()
        return GoogleConnectionRepository(database)

    async def test_create_and_get_by_id(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        created = await repo.create(connection)

        fetched = await repo.get_by_id(created.id, user_id=connection.user_id)
        assert fetched is not None
        assert fetched.id == connection.id
        assert fetched.user_id == connection.user_id
        assert fetched.google_account_id == connection.google_account_id
        assert fetched.google_email == connection.google_email
        assert fetched.status == GoogleConnectionStatus.CONNECTED

    async def test_get_by_id_without_user(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        await repo.create(connection)

        # Without user_id, should still find the connection
        fetched = await repo.get_by_id(connection.id)
        assert fetched is not None
        assert fetched.id == connection.id

    async def test_user_isolation_cannot_access_other_users_connection(
        self,
        repo: GoogleConnectionRepository,
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        # User 2 cannot access User 1's connection
        fetched = await repo.get_by_id(connection.id, user_id="user-0000000000000002")
        assert fetched is None

    async def test_get_by_google_account(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        await repo.create(connection)

        fetched = await repo.get_by_google_account(connection.google_account_id)
        assert fetched is not None
        assert fetched.id == connection.id

    async def test_get_by_google_account_user_isolation(
        self,
        repo: GoogleConnectionRepository,
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        # User 2 cannot find User 1's connection by Google account
        fetched = await repo.get_by_google_account(
            connection.google_account_id, user_id="user-0000000000000002"
        )
        assert fetched is None

    async def test_list_by_user(self, repo: GoogleConnectionRepository) -> None:
        conn1 = _make_connection(user_id="user-0000000000000001")
        conn2 = _make_connection(
            user_id="user-0000000000000001",
            google_account_id="google-account-0000000000000002",
        )
        conn3 = _make_connection(
            user_id="user-0000000000000002",
            google_account_id="google-account-0000000000000003",
        )

        await repo.create(conn1)
        await repo.create(conn2)
        await repo.create(conn3)

        user1_connections = await repo.list_by_user("user-0000000000000001")
        assert len(user1_connections) == 2
        assert {c.google_account_id for c in user1_connections} == {
            "google-account-0000000000000001",
            "google-account-0000000000000002",
        }

        user2_connections = await repo.list_by_user("user-0000000000000002")
        assert len(user2_connections) == 1
        assert user2_connections[0].google_account_id == "google-account-0000000000000003"

    async def test_update_credentials(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        await repo.create(connection)

        updated = await repo.update_credentials(
            connection_id=connection.id,
            user_id=connection.user_id,
            encrypted_credentials="new-encrypted-payload",
            granted_scopes="https://www.googleapis.com/auth/gmail.readonly",
            token_expiry=datetime.now(UTC) + timedelta(hours=1),
        )

        assert updated.encrypted_credentials == "new-encrypted-payload"
        assert updated.granted_scopes == "https://www.googleapis.com/auth/gmail.readonly"
        assert updated.token_expiry is not None
        assert updated.status == GoogleConnectionStatus.CONNECTED

    async def test_update_credentials_user_isolation(
        self,
        repo: GoogleConnectionRepository,
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        # User 2 cannot update User 1's credentials
        with pytest.raises(GoogleConnectionNotFoundError):
            await repo.update_credentials(
                connection_id=connection.id,
                user_id="user-0000000000000002",
                encrypted_credentials="tampered",
                granted_scopes="",
            )

    async def test_mark_revoked(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        await repo.create(connection)

        revoked = await repo.mark_revoked(connection.id, connection.user_id)
        assert revoked.status == GoogleConnectionStatus.REVOKED
        assert revoked.encrypted_credentials == ""
        assert revoked.granted_scopes == ""

    async def test_delete(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection()
        await repo.create(connection)

        await repo.delete(connection.id, connection.user_id)

        fetched = await repo.get_by_id(connection.id, user_id=connection.user_id)
        assert fetched is None

    async def test_delete_user_isolation(self, repo: GoogleConnectionRepository) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        # User 2 cannot delete User 1's connection
        with pytest.raises(GoogleConnectionNotFoundError):
            await repo.delete(connection.id, user_id="user-0000000000000002")

    async def test_delete_nonexistent(self, repo: GoogleConnectionRepository) -> None:
        with pytest.raises(GoogleConnectionNotFoundError):
            await repo.delete("nonexistent-connection-id", "user-0000000000000001")

    async def test_upsert_after_oauth_consent_transfers_cross_user_connection(
        self, repo: GoogleConnectionRepository
    ) -> None:
        original = _make_connection(user_id="user-0000000000000001")
        await repo.create(original)

        reconnect = _make_connection(user_id="user-0000000000000002").model_copy(
            update={"encrypted_credentials": "new-encrypted-payload"}
        )
        upserted = await repo.upsert_after_oauth_consent(
            reconnect, transfer_from_user_ids=frozenset({"user-0000000000000001"})
        )

        assert upserted.id == original.id
        assert upserted.user_id == "user-0000000000000002"
        assert upserted.encrypted_credentials == "new-encrypted-payload"
        assert await repo.list_by_user("user-0000000000000001") == []
        assert len(await repo.list_by_user("user-0000000000000002")) == 1

    async def test_upsert_rejects_unauthorized_cross_user_transfer(
        self, repo: GoogleConnectionRepository
    ) -> None:
        original = _make_connection(user_id="user-0000000000000001")
        await repo.create(original)
        with pytest.raises(ValueError, match="not authorized"):
            await repo.upsert_after_oauth_consent(
                _make_connection(user_id="user-0000000000000002")
            )
        kept = await repo.list_by_user("user-0000000000000001")
        assert [item.id for item in kept] == [original.id]
        assert await repo.list_by_user("user-0000000000000002") == []

    async def test_upsert_after_oauth_consent_inserts_when_only_revoked_exists(
        self, repo: GoogleConnectionRepository
    ) -> None:
        original = _make_connection()
        await repo.create(original)
        await repo.mark_revoked(original.id, original.user_id)

        upserted = await repo.upsert_after_oauth_consent(_make_connection())

        assert upserted.id != original.id
        assert upserted.status == GoogleConnectionStatus.CONNECTED

        # The revoked record remains persisted but is excluded from default listing.
        revoked = await repo.get_by_id(original.id, user_id=original.user_id)
        assert revoked is not None
        assert revoked.status == GoogleConnectionStatus.REVOKED

        connections = await repo.list_by_user(original.user_id)
        assert len(connections) == 1
        assert connections[0].id == upserted.id
        assert connections[0].status == GoogleConnectionStatus.CONNECTED

    async def test_upsert_after_oauth_consent_concurrent_callbacks(
        self, repo: GoogleConnectionRepository
    ) -> None:
        import asyncio

        results = await asyncio.gather(
            repo.upsert_after_oauth_consent(
                _make_connection(user_id="user-0000000000000001")
            ),
            repo.upsert_after_oauth_consent(
                _make_connection(user_id="user-0000000000000001")
            ),
        )

        assert results[0].id == results[1].id
        assert results[0].last_refreshed_at is None
        total = len(await repo.list_by_user("user-0000000000000001"))
        assert total == 1


__all__ = []
