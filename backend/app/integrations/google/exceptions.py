"""Exceptions for Google Workspace integrations."""

from typing import Any

from app.core.exceptions import AutobotError


class GoogleIntegrationError(AutobotError):
    """Base exception for Google Workspace integration errors."""


class GoogleOAuthError(GoogleIntegrationError):
    """Raised when Google OAuth flow fails."""


class GoogleOAuthStateError(GoogleOAuthError):
    """Raised when OAuth state validation fails (missing, expired, or mismatched)."""


class GoogleOAuthTokenError(GoogleOAuthError):
    """Raised when token exchange or refresh fails."""


class GoogleCredentialsError(GoogleIntegrationError):
    """Raised when stored credentials are invalid or inaccessible."""


class GoogleConnectionNotFoundError(GoogleIntegrationError):
    """Raised when a Google connection is not found for a user."""

    def __init__(
        self,
        connection_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged_details = dict(details) if details else {}
        merged_details["connection_id"] = connection_id
        super().__init__(
            f"Google connection '{connection_id}' not found",
            merged_details,
        )
        self.connection_id = connection_id


class GoogleConnectionNotOwnedError(GoogleIntegrationError):
    """Raised when a user attempts to access another user's Google connection."""

    def __init__(
        self,
        connection_id: str,
        user_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged_details = dict(details) if details else {}
        merged_details["connection_id"] = connection_id
        merged_details["user_id"] = user_id
        super().__init__(
            f"Connection '{connection_id}' is not owned by user '{user_id}'",
            merged_details,
        )
        self.connection_id = connection_id
        self.user_id = user_id


class GoogleScopeError(GoogleIntegrationError):
    """Raised when required OAuth scopes are not granted."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)


class GoogleConnectionRevokedError(GoogleIntegrationError):
    """Raised when Google credentials have been revoked and cannot be refreshed."""

    def __init__(
        self,
        message: str,
        connection_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged_details = dict(details) if details else {}
        if connection_id is not None:
            merged_details["connection_id"] = connection_id
        super().__init__(message, merged_details)
        self.connection_id = connection_id


__all__ = [
    "GoogleConnectionNotFoundError",
    "GoogleConnectionNotOwnedError",
    "GoogleConnectionRevokedError",
    "GoogleCredentialsError",
    "GoogleIntegrationError",
    "GoogleOAuthError",
    "GoogleOAuthStateError",
    "GoogleOAuthTokenError",
    "GoogleScopeError",
]
