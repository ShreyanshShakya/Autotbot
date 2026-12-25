"""OAuth 2.0 authorization-code flow for Google Workspace integration.

Implements Google's OAuth 2.0 authorization-code flow using httpx for
HTTP requests. Does not depend on the google-auth library.

Flow:
1. Generate cryptographically secure state, bind to authenticated user
2. Redirect user to Google's authorization endpoint
3. Google redirects back with authorization code and state
4. Validate state (CSRF protection)
5. Exchange authorization code for access/refresh tokens
6. Retrieve Google account identity from ID token or userinfo endpoint
7. Persist encrypted credentials and associate with Autobot user
"""

from __future__ import annotations

import base64
import secrets
import time
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import urlencode

import httpx

from app.core.config import Settings
from app.core.http_client import make_async_client
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.exceptions import (
    GoogleOAuthError,
    GoogleOAuthStateError,
    GoogleOAuthTokenError,
    GoogleScopeError,
)
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.state_repository import GoogleOAuthStateRepository

GOOGLE_AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"

# State token TTL: 10 minutes
_STATE_TTL_SECONDS = 600
_SCOPE_ALIASES = {
    "email": "https://www.googleapis.com/auth/userinfo.email",
}


def _normalize_scope(scope: str) -> str:
    """Normalize equivalent Google OAuth scope spellings for comparison."""
    return _SCOPE_ALIASES.get(scope, scope)


class OAuthStateStore:
    """In-memory store for OAuth state tokens with TTL.

    State tokens are single-use and expire after ``_STATE_TTL_SECONDS``.
    This provides CSRF protection for the OAuth callback.
    """

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}

    def generate_state(self, user_id: str) -> str:
        """Generate a cryptographically secure state token bound to a user."""
        state = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
        self._states[state] = {
            "user_id": user_id,
            "created_at": time.time(),
        }
        return state

    def validate_and_consume(self, state: str) -> str:
        """Validate a state token and return the bound user ID.

        State tokens are single-use: once consumed, they are deleted.
        Raises ``GoogleOAuthStateError`` if the state is missing, expired,
        or invalid.
        """
        if not state:
            raise GoogleOAuthStateError("OAuth state parameter is missing")

        record = self._states.pop(state, None)
        if record is None:
            raise GoogleOAuthStateError("OAuth state is invalid or has already been used")

        created_at = record["created_at"]
        if time.time() - created_at > _STATE_TTL_SECONDS:
            raise GoogleOAuthStateError("OAuth state has expired")

        user_id = record["user_id"]
        if not user_id or not user_id.strip():
            raise GoogleOAuthStateError("OAuth state is missing user identity")
        return str(user_id)


class GoogleOAuthService:
    """Orchestrates the Google OAuth 2.0 authorization-code flow.

    Responsibilities:
    - Build authorization URLs with secure state
    - Exchange authorization codes for tokens
    - Validate granted scopes
    - Persist credentials via ``GoogleCredentialManager`` and repository
    """

    def __init__(
        self,
        settings: Settings,
        credential_manager: GoogleCredentialManager,
        connection_repository: GoogleConnectionRepository | None = None,
        state_store: OAuthStateStore | None = None,
        state_repository: GoogleOAuthStateRepository | None = None,
    ) -> None:
        self._settings = settings
        self._credential_manager = credential_manager
        self._connection_repository = connection_repository
        self._state_store = state_store or OAuthStateStore()
        self._state_repository = state_repository
        self._http_client = make_async_client(timeout=settings.google_api_timeout_seconds)

    @property
    def is_configured(self) -> bool:
        """Return whether OAuth client credentials are configured."""
        return self._settings.google_oauth_configured

    @property
    def scopes(self) -> list[str]:
        """Return the configured OAuth scopes."""
        return [s.strip() for s in self._settings.google_oauth_scopes.split(",") if s.strip()]

    def build_authorization_url(
        self,
        user_id: str,
        *,
        redirect_uri: str | None = None,
        additional_scopes: list[str] | None = None,
    ) -> str:
        """Build the Google OAuth authorization URL.

        Args:
            user_id: Authenticated Autobot user ID.
            redirect_uri: Optional override for the redirect URI.
            additional_scopes: Additional scopes to request.

        Returns:
            Authorization URL to redirect the user to.

        Raises:
            GoogleOAuthError: If OAuth is not configured.
        """
        if not self.is_configured:
            raise GoogleOAuthError(
                "Google OAuth is not configured. Set GOOGLE_OAUTH_CLIENT_ID and "
                "GOOGLE_OAUTH_CLIENT_SECRET."
            )

        state = self._state_store.generate_state(user_id)

        params: dict[str, str] = {
            "client_id": self._settings.google_oauth_client_id,
            "redirect_uri": redirect_uri or self._settings.google_oauth_redirect_uri,
            "scope": " ".join(self.scopes + (additional_scopes or [])),
            "response_type": "code",
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }

        return f"{GOOGLE_AUTHORIZATION_ENDPOINT}?{urlencode(params)}"

    async def build_authorization_url_persistent(self, user_id: str) -> str:
        """Build an authorization URL backed by persistent state and PKCE."""
        if not self.is_configured:
            raise GoogleOAuthError("Google OAuth is not configured")
        if self._state_repository is None:
            raise GoogleOAuthError("Persistent OAuth state storage is not initialized")
        state, _verifier, challenge = await self._state_repository.issue(user_id)
        params = {
            "client_id": self._settings.google_oauth_client_id,
            "redirect_uri": self._settings.google_oauth_redirect_uri,
            "scope": " ".join(self.scopes),
            "response_type": "code",
            "access_type": "offline",
            "prompt": "consent",
            "include_granted_scopes": "true",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{GOOGLE_AUTHORIZATION_ENDPOINT}?{urlencode(params)}"

    async def handle_callback(
        self,
        code: str,
        state: str,
        *,
        redirect_uri: str | None = None,
    ) -> GoogleConnection:
        """Handle the OAuth callback from Google.

        Validates the state, exchanges the authorization code for tokens,
        retrieves the Google account identity, and persists the connection.

        Args:
            code: Authorization code from Google.
            state: State parameter from Google callback.
            redirect_uri: Optional redirect URI used in the authorization request.

        Returns:
            The created or updated GoogleConnection.

        Raises:
            GoogleOAuthStateError: If state validation fails.
            GoogleOAuthTokenError: If token exchange fails.
            GoogleScopeError: If required scopes are not granted.
        """
        # Validate state (CSRF protection) - fail closed
        if self._state_repository is not None:
            consumed = await self._state_repository.consume(state)
            if consumed is None:
                raise GoogleOAuthStateError("OAuth state is invalid, expired, or already used")
            user_id, code_verifier = consumed
        else:
            user_id = self._state_store.validate_and_consume(state)
            code_verifier = None

        if self._connection_repository is None:
            raise GoogleOAuthError("Connection repository is not initialized")

        # Exchange authorization code for tokens
        token_data = await self._exchange_code(code, redirect_uri, code_verifier)

        # Get Google account identity
        access_token = token_data["access_token"]
        id_token = token_data.get("id_token")

        google_account_id, google_email = await self._get_user_info(access_token, id_token)

        # Validate granted scopes
        granted_scope_value = token_data.get("scope")
        if granted_scope_value is None:
            # Google may omit scope when it is identical to the requested scope.
            granted_scope_value = " ".join(self.scopes)
        granted_scope_set = {
            scope.strip() for scope in granted_scope_value.split() if scope.strip()
        }
        granted_scopes = ",".join(sorted(granted_scope_set))
        required_scopes = set(self.scopes)
        normalized_granted_scopes = {
            _normalize_scope(scope) for scope in granted_scope_set
        }
        normalized_required_scopes = {
            _normalize_scope(scope) for scope in required_scopes
        }
        if not normalized_required_scopes.issubset(normalized_granted_scopes):
            missing = normalized_required_scopes - normalized_granted_scopes
            raise GoogleScopeError(
                f"Required OAuth scopes not granted: {', '.join(sorted(missing))}",
                {
                    "missing_scopes": sorted(missing),
                    "granted_scopes": sorted(granted_scope_set),
                    "required_scopes": sorted(required_scopes),
                },
            )

        # Encrypt and persist credentials
        credentials_payload = {
            "access_token": token_data.get("access_token"),
            "refresh_token": token_data.get("refresh_token"),
            "token_type": token_data.get("token_type"),
            "expires_in": token_data.get("expires_in"),
            "scope": " ".join(sorted(granted_scope_set)),
        }

        # Calculate token expiry
        expires_in = token_data.get("expires_in")
        token_expiry = None
        if expires_in is not None:
            token_expiry = datetime.now(UTC) + timedelta(seconds=int(expires_in))

        # Check if connection already exists for this Google account
        existing = await self._connection_repository.get_by_google_account(
            google_account_id, user_id=user_id
        )
        refresh_token = token_data.get("refresh_token")
        if existing is not None and not refresh_token and existing.encrypted_credentials:
            previous_credentials = self._credential_manager.decrypt(
                existing.encrypted_credentials
            )
            refresh_token = previous_credentials.get("refresh_token")
        if not isinstance(refresh_token, str) or not refresh_token:
            raise GoogleOAuthTokenError(
                "Google did not provide a refresh token; reconnect with offline "
                "consent enabled"
            )
        credentials_payload["refresh_token"] = refresh_token
        encrypted = self._credential_manager.encrypt(credentials_payload)

        if existing is None:
            user_connections = await self._connection_repository.list_by_user(user_id)
            if any(
                item.status != GoogleConnectionStatus.REVOKED
                and item.google_account_id != google_account_id
                for item in user_connections
            ):
                raise GoogleOAuthError(
                    "Only one active Google Workspace account is supported per Autobot user. "
                    "Disconnect the existing account before connecting another."
                )

        # Transactional upsert; cross-user transfer only from explicitly
        # configured stale dev/test owners, never silently.
        connection = GoogleConnection(
            user_id=user_id,
            google_account_id=google_account_id,
            google_email=google_email,
            encrypted_credentials=encrypted,
            granted_scopes=granted_scopes,
            status=GoogleConnectionStatus.CONNECTED,
            token_expiry=token_expiry,
        )
        try:
            connection = await self._connection_repository.upsert_after_oauth_consent(
                connection,
                transfer_from_user_ids=(
                    self._settings.google_connection_transfer_from
                ),
            )
        except ValueError as exc:
            raise GoogleOAuthError(
                "This Google account is already connected to another "
                "Autobot user. Disconnect it there first."
            ) from exc

        return connection

    async def _exchange_code(
        self,
        code: str,
        redirect_uri: str | None = None,
        code_verifier: str | None = None,
    ) -> dict[str, Any]:
        """Exchange an authorization code for access and refresh tokens."""
        data = {
            "code": code,
            "client_id": self._settings.google_oauth_client_id,
            "client_secret": self._settings.google_oauth_client_secret,
            "redirect_uri": redirect_uri or self._settings.google_oauth_redirect_uri,
            "grant_type": "authorization_code",
        }
        if code_verifier is not None:
            data["code_verifier"] = code_verifier

        try:
            response = await self._http_client.post(
                GOOGLE_TOKEN_ENDPOINT,
                data=data,
            )
        except httpx.HTTPError as exc:
            raise GoogleOAuthTokenError(f"Failed to exchange authorization code: {exc}") from exc

        if response.status_code != 200:
            error_detail = ""
            try:
                error_data = response.json()
                error_detail = error_data.get("error_description", error_data.get("error", ""))
            except Exception:
                error_detail = response.text[:200]
            raise GoogleOAuthTokenError(
                f"Token exchange failed: {error_detail}",
                {"status_code": response.status_code, "error": error_detail},
            )

        token_data = response.json()
        if "access_token" not in token_data:
            raise GoogleOAuthTokenError(
                "Token exchange response missing access_token",
            )

        return cast(dict[str, Any], token_data)

    async def _get_user_info(
        self,
        access_token: str,
        id_token: str | None = None,
    ) -> tuple[str, str]:
        """Retrieve the Google account identity.

        Returns (google_account_id, google_email).
        """
        # Try to get user info from the userinfo endpoint
        try:
            response = await self._http_client.get(
                GOOGLE_USERINFO_ENDPOINT,
                headers={"Authorization": f"Bearer {access_token}"},
            )
        except httpx.HTTPError as exc:
            raise GoogleOAuthTokenError(f"Failed to retrieve user info: {exc}") from exc

        if response.status_code != 200:
            raise GoogleOAuthTokenError(
                f"User info request failed: {response.status_code}",
                {"status_code": response.status_code},
            )

        user_info = response.json()
        google_account_id = user_info.get("sub") or user_info.get("id")
        google_email = user_info.get("email")

        if (
            not google_account_id
            or not google_email
            or user_info.get("email_verified") is not True
        ):
            raise GoogleOAuthTokenError(
                "Google user info is missing a stable subject or verified email",
                {"missing_identity": not bool(google_account_id), "verified_email": False},
            )

        return google_account_id, google_email

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http_client.aclose()


__all__ = [
    "GoogleOAuthService",
    "OAuthStateStore",
]
