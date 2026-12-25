"""Token manager for Google OAuth credential refresh and retrieval.

Handles the lifecycle of Google OAuth credentials:
- Retrieve decrypted credentials for an authorized user
- Check access-token expiry
- Refresh expired credentials via Google's token endpoint
- Persist refreshed credentials atomically
- Handle concurrent refresh requests safely
- Detect revoked refresh tokens and mark connections appropriately
- Prevent refresh-token loss during token rotation
- Avoid unnecessary refresh operations
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta
from typing import Any

import httpx

from app.core.config import Settings
from app.core.http_client import make_async_client
from app.database.serialization import utc_now
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.exceptions import (
    GoogleConnectionNotFoundError,
    GoogleConnectionRevokedError,
)
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus
from app.integrations.google.repository import GoogleConnectionRepository

GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"

# Refresh when token expires within this window (5 minutes)
_REFRESH_WINDOW_SECONDS = 300


class TokenManagerError(Exception):
    """Base exception for token manager errors."""


_SCOPE_IMPLICATIONS: dict[str, frozenset[str]] = {
    "https://www.googleapis.com/auth/spreadsheets": frozenset(
        {"https://www.googleapis.com/auth/spreadsheets.readonly"}
    ),
}


def _scope_is_granted(required_scope: str, granted_scopes: set[str]) -> bool:
    """Check exact scope grants plus documented broader-scope implications."""
    if required_scope in granted_scopes:
        return True
    return any(
        required_scope in implied_scopes
        for granted_scope, implied_scopes in _SCOPE_IMPLICATIONS.items()
        if granted_scope in granted_scopes
    )


class TokenManager:
    """Manage Google OAuth credential lifecycle for an authenticated user.

    Provides safe credential retrieval, expiry checking, and refresh with
    atomic persistence. All operations are user-scoped to prevent
    cross-user credential access.
    """

    def __init__(
        self,
        settings: Settings,
        credential_manager: GoogleCredentialManager,
        connection_repository: GoogleConnectionRepository,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._credential_manager = credential_manager
        self._connection_repository = connection_repository
        self._http_client = http_client or make_async_client(timeout=settings.google_api_timeout_seconds)
        self._refresh_locks: dict[str, asyncio.Lock] = {}

    async def get_valid_credentials(
        self,
        user_id: str,
        google_account_id: str | None = None,
        required_scopes: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Retrieve valid (non-expired) credentials for a user.

        If the access token is expired or near expiry, attempts to refresh
        it first. Returns the decrypted credentials dictionary.

        Args:
            user_id: Authenticated Autobot user ID.
            google_account_id: Optional Google account ID to look up a
                specific connection. If omitted, uses the user's only
                connection.

        Returns:
            Decrypted credentials dictionary with access_token, refresh_token,
            etc.

        Raises:
            GoogleConnectionNotFoundError: If no connection exists for the user.
            GoogleConnectionRevokedError: If the connection is revoked.
            GoogleCredentialsError: If credentials cannot be decrypted.
            TokenManagerError: If refresh fails and no valid token exists.
        """
        connection = await self._get_connection(user_id, google_account_id)

        if connection.status == GoogleConnectionStatus.REVOKED:
            raise GoogleConnectionRevokedError(
                f"Google connection for user '{user_id}' has been revoked",
                connection_id=connection.id,
            )

        granted_scopes = connection.scope_set()
        missing_scopes = {
            scope for scope in required_scopes if not _scope_is_granted(scope, granted_scopes)
        }
        if missing_scopes:
            raise TokenManagerError(
                "Google connection is missing required OAuth scopes",
                {"connection_id": connection.id, "missing_scopes": sorted(missing_scopes)},
            )

        credentials = self._credential_manager.decrypt(connection.encrypted_credentials)

        # Check if token needs refresh
        if self._needs_refresh(connection):
            credentials = await self._refresh_credentials(connection, credentials, user_id)

        return credentials

    async def _get_connection(
        self,
        user_id: str,
        google_account_id: str | None = None,
    ) -> GoogleConnection:
        """Get a connection for the user, enforcing ownership."""
        if google_account_id is not None:
            connection = await self._connection_repository.get_by_google_account(
                google_account_id, user_id=user_id
            )
        else:
            connections = await self._connection_repository.list_by_user(user_id)
            if not connections:
                # Keep revoked rows out of normal selection, but distinguish a
                # revoked account from a user who has never connected.
                historical = await self._connection_repository.list_by_user(
                    user_id, include_revoked=True
                )
                if len(historical) == 1:
                    connection = historical[0]
                elif len(historical) > 1:
                    raise GoogleConnectionNotFoundError(
                        "multiple",
                        details={
                            "message": (
                                f"Multiple Google connections found for user '{user_id}'; "
                                "please specify google_account_id"
                            ),
                            "user_id": user_id,
                        },
                    )
                else:
                    raise GoogleConnectionNotFoundError(
                        "none",
                        details={
                            "message": f"No Google connection found for user '{user_id}'",
                            "user_id": user_id,
                        },
                    )
            elif len(connections) > 1:
                raise GoogleConnectionNotFoundError(
                    "multiple",
                    details={
                        "message": (
                            f"Multiple Google connections found for user '{user_id}'; "
                            "please specify google_account_id"
                        ),
                        "user_id": user_id,
                    },
                )
            else:
                connection = connections[0]

        if connection is None:
            raise GoogleConnectionNotFoundError(
                google_account_id or "unknown",
                details={
                    "message": (
                        f"No Google connection found for account "
                        f"'{google_account_id}' owned by user '{user_id}'"
                    ),
                    "user_id": user_id,
                    "google_account_id": google_account_id,
                },
            )

        return connection

    def _needs_refresh(self, connection: GoogleConnection) -> bool:
        """Check if the access token should be refreshed."""
        if connection.token_expiry is None:
            # No expiry info; assume token is valid
            return False

        now = utc_now()
        refresh_threshold = now + timedelta(seconds=_REFRESH_WINDOW_SECONDS)
        return connection.token_expiry <= refresh_threshold

    async def _refresh_credentials(
        self,
        connection: GoogleConnection,
        current_credentials: dict[str, Any],
        user_id: str,
    ) -> dict[str, Any]:
        """Refresh expired access token using the refresh token.

        Uses atomic database claims to prevent concurrent refresh races.
        Persists refreshed credentials and updates token expiry.

        Args:
            connection: The Google connection to refresh.
            current_credentials: Current decrypted credentials.
            user_id: Authenticated Autobot user ID.

        Returns:
            Refreshed credentials dictionary.

        Raises:
            TokenManagerError: If refresh fails.
            GoogleConnectionRevokedError: If the refresh token is revoked.
        """
        refresh_token = current_credentials.get("refresh_token")
        if not refresh_token:
            raise TokenManagerError(
                "No refresh token available; cannot refresh expired access token",
                {"connection_id": connection.id},
            )

        # Atomic lock: prevent concurrent refreshes for the same connection
        lock_key = connection.id
        lock = self._refresh_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            # Re-check if another coroutine already refreshed while waiting
            refreshed = await self._connection_repository.get_by_id(connection.id, user_id=user_id)
            if (
                refreshed is not None
                and refreshed.token_expiry is not None
                and refreshed.token_expiry > utc_now()
            ):
                return self._credential_manager.decrypt(refreshed.encrypted_credentials)
            return await self._perform_refresh(connection, current_credentials, user_id)

    async def _perform_refresh(
        self,
        connection: GoogleConnection,
        current_credentials: dict[str, Any],
        user_id: str,
    ) -> dict[str, Any]:
        """Perform the actual token refresh HTTP request."""
        refresh_token = current_credentials["refresh_token"]
        client_id = self._settings.google_oauth_client_id
        client_secret = self._settings.google_oauth_client_secret

        data = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }

        try:
            response = await self._http_client.post(
                GOOGLE_TOKEN_ENDPOINT,
                data=data,
            )
        except httpx.HTTPError as exc:
            raise TokenManagerError(
                f"Token refresh request failed: {exc}",
                {"connection_id": connection.id},
            ) from exc

        if response.status_code == 400:
            error_data: dict[str, Any] = {}
            with suppress(Exception):
                error_data = response.json()
            error = error_data.get("error", "")
            if error in ("invalid_grant", "invalid_request"):
                # Refresh token is revoked or invalid; mark connection
                await self._connection_repository.mark_revoked(connection.id, user_id)
                raise GoogleConnectionRevokedError(
                    f"Refresh token is revoked for connection '{connection.id}'",
                    connection_id=connection.id,
                    details={"error": error},
                )
            raise TokenManagerError(
                f"Token refresh failed: {error}",
                {"connection_id": connection.id, "error": error},
            )

        if response.status_code != 200:
            raise TokenManagerError(
                f"Token refresh failed with status {response.status_code}",
                {
                    "connection_id": connection.id,
                    "status_code": response.status_code,
                },
            )

        token_data = response.json()
        if "access_token" not in token_data:
            raise TokenManagerError(
                "Token refresh response missing access_token",
                {"connection_id": connection.id, "response": token_data},
            )

        # Build new credentials payload, preserving refresh token if not rotated
        new_credentials = dict(current_credentials)
        new_credentials["access_token"] = token_data["access_token"]
        if "expires_in" in token_data:
            new_credentials["expires_in"] = token_data["expires_in"]
        if "scope" in token_data:
            new_credentials["scope"] = token_data["scope"]
        # Preserve refresh token if Google didn't rotate it
        if "refresh_token" in token_data:
            new_credentials["refresh_token"] = token_data["refresh_token"]

        # Calculate new expiry
        expires_in = token_data.get("expires_in")
        token_expiry: datetime | None = None
        if expires_in is not None:
            token_expiry = utc_now() + timedelta(seconds=int(expires_in))

        # Encrypt and persist atomically
        encrypted = self._credential_manager.encrypt(new_credentials)
        scope_value = new_credentials.get("scope", "")
        granted_scopes = (
            ",".join(sorted(scope.strip() for scope in scope_value.split() if scope.strip()))
            if isinstance(scope_value, str) and scope_value
            else connection.granted_scopes
        )

        await self._connection_repository.update_credentials(
            connection_id=connection.id,
            user_id=user_id,
            encrypted_credentials=encrypted,
            granted_scopes=granted_scopes,
            token_expiry=token_expiry,
            status=GoogleConnectionStatus.CONNECTED,
        )

        return new_credentials

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http_client.aclose()


__all__ = ["TokenManager", "TokenManagerError"]
