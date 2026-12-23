"""FastAPI authentication dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Any

import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.errors import AuthenticationError
from app.auth.models import TokenData, User, create_access_token, verify_access_token
from app.core.config import Settings

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedSession:
    """Verified user identity and its server-side session identifier."""

    user: User
    jti: str


async def _get_authenticated_session(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None,
    *,
    allow_revoked: bool = False,
) -> AuthenticatedSession:
    """Verify a bearer JWT and its persisted session."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Authentication failed")

    settings = request.app.state.settings
    try:
        token_data: TokenData = verify_access_token(
            token=credentials.credentials,
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            require_jti=True,
        )
    except jwt.InvalidTokenError:
        raise AuthenticationError("Authentication failed") from None

    if not token_data.user_id or not token_data.jti:
        raise AuthenticationError("Authentication failed")

    session_service = getattr(request.app.state, "session_service", None)
    user_repository = getattr(request.app.state, "user_repository", None)
    if session_service is None or user_repository is None:
        raise RuntimeError("Authentication services are not initialized")

    await session_service.validate_session(
        token_data.jti,
        token_data.user_id,
        allow_revoked=allow_revoked,
    )
    user_record = await user_repository.get_by_user_id(token_data.user_id)
    if user_record is None or not user_record["active"] or not token_data.active:
        raise AuthenticationError("Authentication failed")

    user = User(
        user_id=user_record["user_id"],
        active=user_record["active"],
        role=user_record["role"],
    )
    return AuthenticatedSession(user=user, jti=token_data.jti)


async def get_current_session(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> AuthenticatedSession:
    """Return a verified, non-revoked current session."""
    return await _get_authenticated_session(request, credentials)


async def get_current_session_for_logout(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> AuthenticatedSession:
    """Return a verified session for idempotent logout, even if already revoked."""
    return await _get_authenticated_session(request, credentials, allow_revoked=True)


async def get_current_user(
    session: Annotated[AuthenticatedSession, Depends(get_current_session)],
) -> User:
    """Return the current active user after JWT and database session validation."""
    return session.user


def create_user_access_token(
    *,
    user_id: str,
    settings: Settings,
    extra_claims: dict[str, Any] | None = None,
    jti: str | None = None,
    expires_at: datetime | None = None,
) -> str:
    """Create an access token for a user using application settings."""
    return create_access_token(
        user_id=user_id,
        secret_key=settings.auth_secret_key,
        algorithm=settings.auth_algorithm,
        expires_delta=timedelta(minutes=settings.auth_access_token_expire_minutes),
        expires_at=expires_at,
        issuer=settings.auth_issuer,
        audience=settings.auth_audience,
        extra_claims=extra_claims,
        jti=jti,
    )


__all__ = [
    "AuthenticatedSession",
    "AuthenticationError",
    "User",
    "create_access_token",
    "create_user_access_token",
    "get_current_session",
    "get_current_session_for_logout",
    "get_current_user",
    "verify_access_token",
]
