"""Authentication HTTP routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status

from app.api.schemas import ErrorResponse
from app.auth.dependency import create_user_access_token, get_current_user
from app.auth.models import User
from app.core.config import Settings, get_settings

router = APIRouter(prefix="/auth", tags=["auth"])

_TOKEN_RESPONSE: dict[str, Any] = {
    "description": "Access token issued",
}


@router.post(
    "/token",
    status_code=status.HTTP_200_OK,
    summary="Issue an access token",
    description=(
        "Issue a signed JWT access token for the given user ID. "
        "This endpoint is only available in development mode. "
        "In production, credentials must be validated against a "
        "trusted identity store before issuing a token."
    ),
    responses={
        200: _TOKEN_RESPONSE,
        403: {
            "model": ErrorResponse,
            "description": "Token issuance is disabled in production",
        },
    },
)
async def issue_token(
    request: Request,
    user_id: Annotated[
        str,
        Body(
            embed=True,
            min_length=1,
            description="Authenticated user identifier",
        ),
    ],
) -> dict[str, Any]:
    """Issue a JWT access token for a user.

    Only available when ``settings.app_env`` is ``"development"``.
    In production, this endpoint returns 403 to prevent impersonation
    through caller-supplied user IDs.
    """
    settings = request.app.state.settings
    if settings.app_env != "development":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token issuance is disabled in production",
        )
    token = create_user_access_token(
        user_id=user_id,
        settings=settings,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.auth_access_token_expire_minutes * 60,
    }


@router.get(
    "/me",
    status_code=status.HTTP_200_OK,
    summary="Get current user",
    description="Return the currently authenticated user's identity.",
    responses={
        200: {
            "model": dict[str, Any],
            "description": "Authenticated user identity",
        },
        401: {
            "model": ErrorResponse,
            "description": "Authentication required",
        },
    },
)
async def get_current_user_info(
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Return the currently authenticated user's identity."""
    return {
        "user_id": current_user.user_id,
        "active": current_user.active,
        "role": current_user.role,
        "issuer": settings.auth_issuer,
        "audience": settings.auth_audience,
    }


__all__ = ["router"]
