"""Domain models for Google Workspace integration connections."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class GoogleConnectionStatus(StrEnum):
    """Lifecycle states for a Google account connection."""

    CONNECTED = "connected"
    EXPIRED = "expired"
    REVOKED = "revoked"
    ERROR = "error"


class GoogleConnection(BaseModel):
    """Persistent Google account connection for an Autobot user.

    Credentials are encrypted at rest using Fernet authenticated encryption
    before persistence. The connection is scoped to a single Autobot user
    and a single Google account.
    """

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        pattern=r"^[0-9a-f]{16}$",
        description="Unique connection identifier",
    )
    user_id: str = Field(
        min_length=1,
        description="Authenticated Autobot user who owns this connection",
    )
    google_account_id: str = Field(
        min_length=1,
        description="Google account identifier (sub claim from ID token)",
    )
    google_email: str = Field(
        min_length=1,
        description="Display email of the connected Google account",
    )
    encrypted_credentials: str = Field(
        description="Fernet-encrypted OAuth credential payload",
    )
    granted_scopes: str = Field(
        description="Comma-separated OAuth scopes granted during connection",
    )
    status: GoogleConnectionStatus = Field(
        default=GoogleConnectionStatus.CONNECTED,
        description="Connection lifecycle state",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Connection creation timestamp",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Last update timestamp",
    )
    token_expiry: datetime | None = Field(
        default=None,
        description="Access token expiry timestamp (UTC)",
    )
    last_refreshed_at: datetime | None = Field(
        default=None,
        description="Last successful token refresh timestamp (UTC)",
    )

    @field_validator("granted_scopes")
    @classmethod
    def _validate_scopes(cls, v: str) -> str:
        """Normalize scopes to a comma-separated list."""
        scopes = [scope for scope in v.replace(",", " ").split() if scope]
        return ",".join(scopes)

    @model_validator(mode="after")
    def _validate_revoked_connection(self) -> GoogleConnection:
        """Validate credentials and scopes based on connection status."""
        if self.status == GoogleConnectionStatus.REVOKED:
            return self
        if not self.encrypted_credentials.strip():
            raise ValueError("encrypted_credentials must not be empty for active connections")
        scopes = [s.strip() for s in self.granted_scopes.split(",") if s.strip()]
        if not scopes:
            raise ValueError("At least one OAuth scope must be granted for active connections")
        return self

    @field_validator("google_email")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        """Ensure email contains an @ sign."""
        if "@" not in v:
            raise ValueError("google_email must be a valid email address")
        return v

    def scope_set(self) -> frozenset[str]:
        """Return the granted scopes as an immutable set."""
        return frozenset(
            scope for scope in self.granted_scopes.replace(",", " ").split() if scope
        )

    def has_scope(self, scope: str) -> bool:
        """Check whether a specific scope is granted."""
        return scope in self.scope_set()

    def has_all_scopes(self, scopes: list[str]) -> bool:
        """Check whether all required scopes are granted."""
        granted = self.scope_set()
        return all(scope in granted for scope in scopes)

    def is_expired(self, now: datetime | None = None) -> bool:
        """Check whether the access token has expired."""
        if self.token_expiry is None:
            return False
        timestamp = now if now is not None else datetime.now(UTC)
        return self.token_expiry <= timestamp


__all__ = [
    "GoogleConnection",
    "GoogleConnectionStatus",
]
