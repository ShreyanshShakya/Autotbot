"""Authentication HTTP routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, status

from app.auth.dependency import create_user_access_token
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
        "Issue a signed JWT access token for the given user ID. This is a "
        "simplified development authentication endpoint; in production, "
        "credentials must be validated against a trusted identity store before "
        "issuing a token."
    ),
    responses={
        200: _TOKEN_RESPONSE,
    },
)
async def issue_token(
    user_id: Annotated[
        str,
        Body(
            embed=True,
            min_length=1,
            description="Authenticated user identifier",
        ),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Issue a JWT access token for a user.

    The returned token must be sent as ``Authorization: Bearer <token>`` on
    subsequent requests to protected endpoints.
    """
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
        401: {
            "model": dict[str, Any],
            "description": "Authentication required",
        },
    },
)
async def get_current_user_info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Placeholder user info endpoint.

    This endpoint is registered to document the auth surface. Actual user
    resolution is performed by the :func:`app.auth.dependency.get_current_user`
    dependency used on protected routes.
    """
    return {
        "auth_required": True,
        "issuer": settings.auth_issuer,
        "audience": settings.auth_audience,
    }


__all__ = ["router"]
