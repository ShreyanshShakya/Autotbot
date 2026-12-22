"""Google OAuth HTTP routes.

Provides OAuth authorization initiation and callback handling for Google
Workspace integration. All routes require user authentication except the
callback, which is invoked by Google after the user authorizes access.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse

from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings, get_settings

router = APIRouter(prefix="/integrations/google", tags=["google"])


@router.get(
    "/auth",
    status_code=status.HTTP_302_FOUND,
    summary="Initiate Google OAuth authorization",
    description=(
        "Redirect the user to Google's OAuth authorization endpoint. "
        "The state parameter is bound to the authenticated user for CSRF protection."
    ),
    responses={
        302: {"description": "Redirect to Google authorization endpoint"},
        401: {
            "model": dict[str, str],
            "description": "Authentication required",
        },
        500: {
            "model": dict[str, str],
            "description": "Google OAuth not configured",
        },
    },
)
async def authorize_google(
    request: Request,
    current_user: User = Depends(get_current_user),  # noqa: B008
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> RedirectResponse:
    """Initiate the Google OAuth 2.0 authorization-code flow.

    Redirects the user to Google's authorization endpoint. The state token
    is bound to the authenticated user's identity for CSRF protection.
    """
    oauth_service = getattr(request.app.state, "oauth_service", None)
    if oauth_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Google OAuth service is not initialized",
        )

    auth_url = oauth_service.build_authorization_url(current_user.user_id)
    return RedirectResponse(url=auth_url)


@router.get(
    "/callback",
    status_code=status.HTTP_200_OK,
    summary="Handle Google OAuth callback",
    description=(
        "Handle the OAuth callback from Google after the user authorizes "
        "access. Validates the state token, exchanges the authorization code "
        "for tokens, and persists the encrypted credentials."
    ),
    responses={
        200: {"description": "Google connection established"},
        400: {
            "model": dict[str, str],
            "description": "Invalid state, token exchange failure, or scope error",
        },
        500: {
            "model": dict[str, str],
            "description": "Google OAuth service not initialized",
        },
    },
)
async def oauth_callback(
    request: Request,
    code: str,
    state: str,
) -> dict[str, str]:
    """Handle the Google OAuth callback.

    Validates the state token (CSRF protection), exchanges the authorization
    code for access/refresh tokens, retrieves the Google account identity,
    and persists the encrypted credentials.
    """
    oauth_service = getattr(request.app.state, "oauth_service", None)
    if oauth_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Google OAuth service is not initialized",
        )

    try:
        connection = await oauth_service.handle_callback(code, state)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {
        "status": "connected",
        "user_id": connection.user_id,
        "google_account_id": connection.google_account_id,
        "google_email": connection.google_email,
    }


__all__ = ["router"]
