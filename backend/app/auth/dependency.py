"""FastAPI authentication dependencies."""

from __future__ import annotations

from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.models import User, create_access_token, verify_access_token
from app.core.config import Settings, get_settings

bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticationError(HTTPException):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, detail: str, headers: dict[str, Any] | None = None) -> None:
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers=headers or {"WWW-Authenticate": 'Bearer realm="autobot"'},
        )


def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    """Extract and verify the authenticated user from a bearer token.

    Args:
        request: The incoming HTTP request.
        credentials: Parsed ``Authorization: Bearer <token>`` credentials.
        settings: Application settings (injected via dependency).

    Returns:
        The authenticated :class:`User`.

    Raises:
        AuthenticationError: When credentials are missing, invalid, expired,
            or the user is inactive.
    """
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Missing authentication credentials")

    try:
        token_data = verify_access_token(
            token=credentials.credentials,
            secret_key=settings.auth_secret_key,
            algorithm=settings.auth_algorithm,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication credentials") from exc

    if not token_data.user_id:
        raise AuthenticationError("Token missing user identity")

    user = User(user_id=token_data.user_id, active=True)
    if not user.is_active():
        raise AuthenticationError("User account is inactive")

    return user


def create_user_access_token(
    *,
    user_id: str,
    settings: Settings,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Create an access token for a user using application settings."""
    return create_access_token(
        user_id=user_id,
        secret_key=settings.auth_secret_key,
        algorithm=settings.auth_algorithm,
        expires_delta=None,
        issuer=settings.auth_issuer,
        audience=settings.auth_audience,
        extra_claims=extra_claims,
    )


__all__ = [
    "AuthenticationError",
    "User",
    "create_access_token",
    "create_user_access_token",
    "get_current_user",
    "verify_access_token",
]
