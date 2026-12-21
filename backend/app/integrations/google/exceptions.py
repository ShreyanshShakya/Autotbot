"""Exceptions for Google Workspace integrations."""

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


class GoogleConnectionNotOwnedError(GoogleIntegrationError):
    """Raised when a user attempts to access another user's Google connection."""


class GoogleScopeError(GoogleIntegrationError):
    """Raised when required OAuth scopes are not granted."""


class GoogleConnectionRevokedError(GoogleIntegrationError):
    """Raised when Google credentials have been revoked and cannot be refreshed."""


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
