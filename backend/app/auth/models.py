"""User identity and authentication data models."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from pydantic import BaseModel, Field


class User(BaseModel):
    """Authenticated user identity.

    ``user_id`` is the stable, server-issued identifier. It is never trusted
    from request bodies and is always derived from verified credentials.
    """

    user_id: str = Field(min_length=1, description="Stable authenticated user identifier")
    active: bool = Field(default=True, description="Whether the user account is active")
    role: str = Field(default="user", description="User role for authorization")

    def is_active(self) -> bool:
        """Return whether the user account is active."""
        return bool(self.active)


class TokenData(BaseModel):
    """Decoded JWT token payload claims."""

    user_id: str = Field(min_length=1, description="Subject user identifier")
    active: bool = Field(default=True, description="Whether the user account is active")
    issuer: str | None = Field(default=None, description="JWT issuer claim")
    audience: str | None = Field(default=None, description="JWT audience claim")
    expires_at: datetime | None = Field(default=None, description="Token expiry timestamp")
    jti: str | None = Field(default=None, description="JWT ID claim")


def create_access_token(
    *,
    user_id: str,
    secret_key: str,
    algorithm: str = "HS256",
    expires_delta: timedelta | None = None,
    expires_at: datetime | None = None,
    issuer: str | None = None,
    audience: str | None = None,
    active: bool | None = None,
    extra_claims: dict[str, Any] | None = None,
    jti: str | None = None,
) -> str:
    """Create a signed JWT access token for an authenticated user.

    Args:
        user_id: Stable user identifier to encode as the subject.
        secret_key: Signing secret (must not be the insecure default in production).
        algorithm: JWT signing algorithm.
        expires_delta: Optional custom token lifetime.
        expires_at: Optional absolute expiry shared with the persisted session.
        issuer: Optional issuer claim override.
        audience: Optional audience claim override.
        active: Optional active status claim.
        extra_claims: Additional claims to include in the token.
        jti: Optional JWT ID claim. Must not be overridden by extra_claims.

    Returns:
        Encoded JWT access token string.
    """
    now = datetime.now(timezone.utc)  # noqa: UP017
    if expires_delta is None:
        expires_delta = timedelta(minutes=30)
    expire = expires_at if expires_at is not None else now + expires_delta

    payload: dict[str, Any] = {
        "sub": user_id,
        "iat": now,
        "exp": expire,
    }
    if active is not None:
        payload["active"] = active
    if issuer is not None:
        payload["iss"] = issuer
    if audience is not None:
        payload["aud"] = audience

    # Reject reserved claims in extra_claims to prevent overriding security-critical fields.
    _RESERVED_CLAIMS = {"sub", "iat", "exp", "nbf", "iss", "aud", "active", "jti"}
    if extra_claims:
        conflicting = set(extra_claims.keys()) & _RESERVED_CLAIMS
        if conflicting:
            raise ValueError(
                f"extra_claims cannot override reserved claims: {sorted(conflicting)}"
            )
        payload.update(extra_claims)

    # jti is applied last so it can never be overridden by extra_claims.
    if jti is not None:
        payload["jti"] = jti

    return jwt.encode(payload, secret_key, algorithm=algorithm)


def verify_access_token(
    *,
    token: str,
    secret_key: str,
    algorithm: str = "HS256",
    issuer: str | None = None,
    audience: str | None = None,
    require_jti: bool = False,
) -> TokenData:
    """Verify and decode a JWT access token.

    Args:
        token: Encoded JWT string.
        secret_key: Signing secret used to verify the signature.
        algorithm: Expected JWT signing algorithm.
        issuer: Expected issuer claim (enforced when provided).
        audience: Expected audience claim (enforced when provided).
        require_jti: When True, reject tokens without a valid jti claim.

    Returns:
        Decoded :class:`TokenData`.

    Raises:
        jwt.ExpiredSignatureError: When the token has expired.
        jwt.InvalidTokenError: When the token is malformed or invalid,
            or when require_jti=True and the token lacks a valid jti.
        jwt.InvalidIssuerError: When the issuer claim does not match.
        jwt.InvalidAudienceError: When the audience claim does not match.
    """
    options: dict[str, Any] = {"verify_signature": True, "verify_exp": True}
    if issuer is not None:
        options["require"] = ["iss"]
    if audience is not None:
        options.setdefault("require", [])
        if "aud" not in options["require"]:
            options["require"].append("aud")

    decoded = jwt.decode(
        token,
        secret_key,
        algorithms=[algorithm],
        issuer=issuer,
        audience=audience,
        options=options,
    )

    user_id = decoded.get("sub")
    if not user_id or not isinstance(user_id, str):
        raise jwt.InvalidTokenError("Token missing subject claim")

    if require_jti:
        jti = decoded.get("jti")
        if not jti or not isinstance(jti, str):
            raise jwt.InvalidTokenError("Token missing jti claim")
        if len(jti) != 32 or not all(c in "0123456789abcdef" for c in jti):
            raise jwt.InvalidTokenError("Token has invalid jti claim")

    expires_at: datetime | None = None
    exp = decoded.get("exp")
    if exp is not None:
        expires_at = datetime.fromtimestamp(exp, tz=timezone.utc)  # noqa: UP017

    return TokenData(
        user_id=user_id,
        active=decoded.get("active", True),
        issuer=decoded.get("iss"),
        audience=decoded.get("aud"),
        expires_at=expires_at,
        jti=decoded.get("jti"),
    )
