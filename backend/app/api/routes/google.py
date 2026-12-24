"""Google OAuth HTTP routes.

Provides OAuth authorization initiation and callback handling for Google
Workspace integration. All routes require user authentication except the
callback, which is invoked by Google after the user authorizes access.
"""

from __future__ import annotations

import logging
import traceback

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse

from app.auth.dependency import get_current_user
from app.core.http_client import make_async_client
from app.auth.models import User
from app.integrations.google.exceptions import GoogleScopeError

logger = logging.getLogger(__name__)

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

    try:
        auth_url = await oauth_service.build_authorization_url_persistent(current_user.user_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Workspace authorization is unavailable",
        ) from exc
    response = RedirectResponse(url=auth_url)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@router.post(
    "/authorize",
    summary="Create a Google Workspace authorization URL",
)
async def create_google_authorization_url(
    request: Request,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> JSONResponse:
    """Return a short-lived Google authorization URL for the authenticated user."""
    oauth_service = getattr(request.app.state, "oauth_service", None)
    if oauth_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Workspace authorization is unavailable",
        )
    try:
        url = await oauth_service.build_authorization_url_persistent(current_user.user_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Workspace authorization is unavailable",
        ) from exc
    return JSONResponse(
        {"authorization_url": url},
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "Referrer-Policy": "no-referrer",
        },
    )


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
) -> JSONResponse:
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
        # Log only exception type and traceback frames. Do not log callback
        # query parameters, authorization codes, state values, tokens, or
        # exception messages that may contain provider response details.
        if isinstance(exc, GoogleScopeError):
            details = exc.details
            logger.error(
                "Google OAuth scope validation failed "
                "(missing_scopes=%s granted_scopes=%s required_scopes=%s)",
                details.get("missing_scopes", []),
                details.get("granted_scopes", []),
                details.get("required_scopes", []),
            )
        logger.error(
            "Google OAuth callback failed (exception_type=%s)\n"
            "Traceback (most recent call last):\n%s",
            type(exc).__name__,
            "".join(traceback.format_tb(exc.__traceback__)),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google Workspace authorization could not be completed",
        ) from exc

    return JSONResponse(
        {
            "status": "connected",
            "google_email": connection.google_email,
        },
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "Referrer-Policy": "no-referrer",
        },
    )


@router.get(
    "/connections",
    summary="List connected Google accounts",
)
async def list_google_connections(
    request: Request,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict[str, list[dict[str, str | None]]]:
    """Return non-sensitive connection metadata for the authenticated user."""
    repository = getattr(request.app.state, "connection_repository", None)
    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Workspace integration is unavailable",
        )
    connections = await repository.list_by_user(current_user.user_id)
    return {
        "connections": [
            {
                "connection_id": item.id,
                "google_email": item.google_email,
                "status": item.status.value,
                "granted_scopes": item.granted_scopes,
                "token_expiry": item.token_expiry.isoformat() if item.token_expiry else None,
            }
            for item in connections
        ]
    }


@router.delete(
    "/connections/{connection_id}",
    status_code=status.HTTP_200_OK,
    summary="Disconnect a Google account",
)
async def disconnect_google(
    connection_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict[str, str]:
    """Revoke local access first, then best-effort revoke the Google token."""
    repository = getattr(request.app.state, "connection_repository", None)
    manager = getattr(request.app.state, "credential_manager", None)
    if repository is None or manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Workspace integration is unavailable",
        )
    connection = await repository.get_by_id(connection_id, user_id=current_user.user_id)
    if connection is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found")

    access_token = None
    if connection.status.value != "revoked" and connection.encrypted_credentials:
        try:
            credentials = manager.decrypt(connection.encrypted_credentials)
            access_token = credentials.get("refresh_token") or credentials.get("access_token")
        except Exception:
            access_token = None

    await repository.mark_revoked(connection_id, current_user.user_id)

    if access_token:
        import httpx

        try:
            async with make_async_client(timeout=10.0) as client:
                await client.post(
                    "https://oauth2.googleapis.com/revoke",
                    data={"token": access_token},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
        except httpx.HTTPError:
            pass

    return {"status": "disconnected"}


__all__ = ["router"]
