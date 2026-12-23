"""Authentication service for the Autobot Streamlit frontend.

Handles development-mode login via the FastAPI backend token endpoint,
current-user verification via /auth/me, and session lifecycle coordination.

All authentication is delegated to the backend; the frontend never decodes
or validates JWTs itself. The backend remains authoritative for token
validity and user identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone  # noqa: UP017
from typing import Any

from services.api_client import (
    APIAuthenticationError,
    APIAuthorizationError,
    APIClient,
    APIClientError,
)

LOGIN_PATH = "/api/v1/auth/token"
EXCHANGE_PATH = "/api/v1/auth/exchange"
LOGOUT_PATH = "/api/v1/auth/logout"
CURRENT_USER_PATH = "/api/v1/auth/me"


class AuthenticationServiceError(Exception):
    """Base exception for authentication service errors."""


class LoginError(AuthenticationServiceError):
    """Raised when login fails."""


class TokenVerificationError(AuthenticationServiceError):
    """Raised when /auth/me verification fails."""


@dataclass(frozen=True)
class AuthResult:
    """Result of a successful login.

    Attributes:
        access_token: The JWT access token issued by the backend.
        user_id: The authenticated user identifier.
        active: Whether the user account is active.
        role: The user's role.
        expires_in: Seconds until the token expires (from token issuance).
        expires_at: Absolute UTC datetime when the token is expected to expire.
    """

    access_token: str
    user_id: str
    active: bool
    role: str
    expires_in: int
    expires_at: datetime


class AuthService:
    """Authentication service coordinating login, verification, and session state.

    This service is intentionally free of Streamlit dependencies so it can be
    tested independently. Session-state updates are performed by the caller
    (the Streamlit UI layer).
    """

    def __init__(
        self,
        client: APIClient,
    ) -> None:
        """Initialize the authentication service.

        Args:
            client: An APIClient configured with the backend base URL.
        """
        self._client = client

    def login(
        self,
        user_id: str,
    ) -> AuthResult:
        """Authenticate a user in development mode.

        Calls POST /api/v1/auth/token to obtain a JWT, then calls
        GET /api/v1/auth/me to verify the token and confirm the user
        identity is active. Only stores state after both calls succeed.

        Args:
            user_id: The user identifier to authenticate as.

        Returns:
            An :class:`AuthResult` containing the token and user identity.

        Raises:
            LoginError: If token issuance or verification fails.
            APIConnectionError: If the backend cannot be reached.
            APITimeoutError: If a request times out.
        """
        if not user_id or not user_id.strip():
            raise LoginError("user_id must not be empty")

        # Step 1: Obtain a JWT from the development-only token endpoint.
        try:
            token_response = self._client.post(
                LOGIN_PATH,
                json={"user_id": user_id},
            )
        except APIAuthenticationError as exc:
            raise LoginError("Authentication failed: invalid credentials") from exc
        except APIAuthorizationError as exc:
            raise LoginError("Login is disabled in production mode") from exc
        except APIClientError as exc:
            raise LoginError(f"Login request failed: {exc}") from exc

        try:
            token_payload = token_response.json()
        except ValueError as exc:
            raise LoginError("Invalid token response from backend") from exc

        access_token = token_payload.get("access_token")
        if not access_token or not isinstance(access_token, str):
            raise LoginError("Token response missing access_token")

        expires_in = token_payload.get("expires_in")
        if not isinstance(expires_in, int | float) or expires_in <= 0:
            expires_in = 1800  # Fallback to backend default

        # Step 2: Verify the token via /auth/me using the acquired token.
        try:
            user_response = self._client.get(
                CURRENT_USER_PATH,
                bearer_token=access_token,
            )
        except APIAuthenticationError as exc:
            raise TokenVerificationError(
                "Token verification failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            raise TokenVerificationError(f"Token verification request failed: {exc}") from exc

        try:
            user_payload = user_response.json()
        except ValueError as exc:
            raise TokenVerificationError("Invalid user response from backend") from exc

        backend_user_id = user_payload.get("user_id")
        if not backend_user_id or not isinstance(backend_user_id, str):
            raise TokenVerificationError("User response missing user_id")

        # Confirm the authenticated identity matches the login identity.
        if backend_user_id != user_id:
            raise LoginError(
                f"User identity mismatch: expected {user_id}, " f"got {backend_user_id}"
            )

        active = bool(user_payload.get("active", False))
        role = user_payload.get("role", "user")

        if not active:
            raise LoginError("User account is inactive")

        expires_at = datetime.now(timezone.utc) + timedelta(seconds=int(expires_in))  # noqa: UP017

        return AuthResult(
            access_token=access_token,
            user_id=user_id,
            active=active,
            role=role,
            expires_in=int(expires_in),
            expires_at=expires_at,
        )

    def exchange_google_code(self, code: str) -> AuthResult:
        """Exchange a one-time Google OIDC handoff code for an Autobot session."""
        if not code or not isinstance(code, str):
            raise LoginError("Authentication code is missing")
        try:
            token_response = self._client.post(EXCHANGE_PATH, json={"code": code})
            token_payload = token_response.json()
        except APIClientError as exc:
            raise LoginError("Google sign-in could not be completed") from exc
        except ValueError as exc:
            raise LoginError("Invalid session response from backend") from exc

        if not isinstance(token_payload, dict):
            raise LoginError("Session response is not a JSON object")
        access_token = token_payload.get("access_token")
        expires_in = token_payload.get("expires_in")
        if not isinstance(access_token, str) or not access_token:
            raise LoginError("Session response missing access token")
        if not isinstance(expires_in, int | float) or expires_in <= 0:
            raise LoginError("Session response has invalid expiry")

        try:
            user_payload = self.verify_current_user(access_token)
        except TokenVerificationError:
            raise
        user_id = user_payload.get("user_id")
        if not isinstance(user_id, str) or not user_id:
            raise TokenVerificationError("User response missing user_id")
        if not user_payload.get("active", False):
            raise LoginError("User account is inactive")

        return AuthResult(
            access_token=access_token,
            user_id=user_id,
            active=True,
            role=str(user_payload.get("role", "user")),
            expires_in=int(expires_in),
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=int(expires_in)),
        )

    def verify_current_user(
        self,
        access_token: str,
    ) -> dict[str, Any]:
        """Verify the current user via /auth/me using the stored token.

        The backend response is authoritative. The frontend never decodes
        or trusts the JWT itself.

        Args:
            access_token: The JWT access token to verify.

        Returns:
            The user identity payload from /auth/me.

        Raises:
            TokenVerificationError: If verification fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.get(
                CURRENT_USER_PATH,
                bearer_token=access_token,
            )
        except APIAuthenticationError as exc:
            raise TokenVerificationError("Session expired or invalid token") from exc
        except APIClientError as exc:
            raise TokenVerificationError(f"User verification request failed: {exc}") from exc

        try:
            user_payload = response.json()
        except ValueError as exc:
            raise TokenVerificationError("Invalid user response from backend") from exc

        if not isinstance(user_payload, dict):
            raise TokenVerificationError("User response is not a JSON object")
        if not user_payload.get("user_id"):
            raise TokenVerificationError("User response missing user_id")

        return user_payload

    def logout(self, access_token: str | None = None) -> None:
        """Revoke the current server-side session when a token is available."""
        if not access_token:
            return
        try:
            self._client.post(LOGOUT_PATH, bearer_token=access_token)
        except APIAuthenticationError:
            # An expired/revoked token is already unusable; local cleanup follows.
            return


__all__ = [
    "AuthResult",
    "AuthService",
    "AuthenticationServiceError",
    "LoginError",
    "TokenVerificationError",
    "LOGIN_PATH",
    "EXCHANGE_PATH",
    "LOGOUT_PATH",
    "CURRENT_USER_PATH",
]
