"""Authentication HTTP routes.

Provides development-only JWT issuance, current-user lookup, and Google
OpenID Connect Authorization Code Flow for Autobot login.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any
from urllib.parse import urlencode, urlsplit

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.schemas import ErrorResponse
from app.auth.dependency import (
    AuthenticatedSession,
    create_user_access_token,
    get_current_session_for_logout,
    get_current_user,
)
from app.auth.models import User
from app.auth.oidc import _STATE_TTL_SECONDS, get_binding_cookie_name
from app.core.config import Settings, get_settings
from app.integrations.google.exceptions import (
    GoogleOAuthStateError,
    GoogleOAuthTokenError,
)

logger = logging.getLogger(__name__)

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
    user_repository = getattr(request.app.state, "user_repository", None)
    session_service = getattr(request.app.state, "session_service", None)
    if user_repository is None or session_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication services are not initialized",
        )

    user_record = await user_repository.get_by_user_id(user_id)
    if user_record is None:
        # Development-only identities are explicitly namespaced and never
        # used by the Google OIDC provisioning path.
        await user_repository.create_user(
            f"development:{user_id}",
            f"{user_id}@development.invalid",
            user_id=user_id,
        )
        user_record = await user_repository.get_by_user_id(user_id)

    if user_record is None or not user_record["active"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed",
            headers={"WWW-Authenticate": 'Bearer realm="autobot"'},
        )

    expires_delta = timedelta(minutes=settings.auth_access_token_expire_minutes)
    expires_at = datetime.now(UTC) + expires_delta
    jti = await session_service.issue_session(user_id, expires_at)
    token = create_user_access_token(
        user_id=user_id,
        settings=settings,
        jti=jti,
        expires_at=expires_at,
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


@router.post(
    "/logout",
    status_code=status.HTTP_200_OK,
    summary="Revoke the current session",
    description="Revoke the authenticated server-side session. Repeated logout is idempotent.",
    responses={
        200: {"description": "Session revoked"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
    },
)
async def logout(
    request: Request,
    current_session: Annotated[AuthenticatedSession, Depends(get_current_session_for_logout)],
) -> dict[str, str]:
    """Revoke the current bearer token's persistent session."""
    session_service = getattr(request.app.state, "session_service", None)
    if session_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication services are not initialized",
        )
    await session_service.revoke_session(current_session.jti)
    return {"status": "revoked"}


@router.get(
    "/google/authorize",
    status_code=status.HTTP_302_FOUND,
    summary="Initiate Google OIDC authorization",
    description=(
        "Redirect the user to Google's OpenID Connect authorization endpoint. "
        "A per-flow browser-binding identifier is set in a Secure, HttpOnly, "
        "SameSite=Lax cookie named deterministically from the authorization "
        "state, so concurrent login flows in the same browser never collide."
    ),
    responses={
        302: {"description": "Redirect to Google authorization endpoint"},
        500: {
            "model": dict[str, str],
            "description": "Google OIDC not configured",
        },
    },
)
async def authorize_google_oidc(
    request: Request,
) -> RedirectResponse:
    """Initiate the Google OpenID Connect Authorization Code Flow.

    Redirects the user to Google's authorization endpoint with
    ``response_type=code``, ``scope=openid email``, a cryptographically
    secure state, and a cryptographically secure nonce. A per-flow
    browser-binding identifier is set in a cookie whose name is derived
    from the state, binding the callback to the initiating browser flow.
    """
    oidc_service = getattr(request.app.state, "oidc_service", None)
    if oidc_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Google OIDC service is not initialized",
        )
    settings = request.app.state.settings

    # The state binds the authorization request to the login flow. Since no
    # Autobot user is authenticated yet, correlation between authorize and
    # callback is via the per-flow browser-binding cookie, not a user
    # identity.
    bind_user_id = "oidc-unauthenticated"
    auth_url, browser_binding_id, cookie_name = oidc_service.build_authorization_url(
        bind_user_id,
        redirect_uri=settings.google_oidc_redirect_uri,
    )

    # Configure Secure flag: True for production/staging (HTTPS), False for
    # local development over HTTP.
    secure = settings.app_env != "development"

    response = RedirectResponse(url=auth_url, status_code=status.HTTP_302_FOUND)
    response.set_cookie(
        cookie_name,
        browser_binding_id,
        secure=secure,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=_STATE_TTL_SECONDS,
    )
    return response


@router.get(
    "/google/callback",
    status_code=status.HTTP_200_OK,
    summary="Handle Google OIDC callback",
    description=(
        "Handle the OIDC callback from Google after the user authorizes "
        "access. Validates the per-flow browser-binding cookie, state, "
        "and nonce, exchanges the authorization code for tokens, verifies "
        "the ID token, and provisions or returns the internal Autobot user "
        "identity. The per-flow cookie is deleted after processing."
    ),
    responses={
        200: {"description": "Google identity verified"},
        400: {
            "model": dict[str, str],
            "description": "Authentication failed",
        },
        500: {
            "model": dict[str, str],
            "description": "Internal server error",
        },
    },
)
async def oidc_callback(
    request: Request,
    code: str = Query(..., description="Authorization code from Google"),
    state: str = Query(..., description="State parameter from Google callback"),
) -> Any:
    """Handle the Google OIDC callback.

    Validates the per-flow browser-binding cookie (derived from state),
    state token (CSRF protection), exchanges the authorization code for
    tokens, verifies the ID token signature and claims using Google's
    published JWKS, and provisions or returns the internal Autobot user.
    The per-flow browser-binding cookie is deleted after processing,
    whether the callback succeeds or fails.
    """
    oidc_service = getattr(request.app.state, "oidc_service", None)
    user_repository = getattr(request.app.state, "user_repository", None)
    if oidc_service is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Google OIDC service is not initialized",
        )
    if user_repository is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User repository is not initialized",
        )

    # Derive the per-flow cookie name from the state and look up the
    # browser-binding cookie. Reject if missing.
    cookie_name = get_binding_cookie_name(state)
    browser_binding_id = request.cookies.get(cookie_name)
    if not browser_binding_id:
        response = JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": "Authentication failed"},
        )
        response.delete_cookie(cookie_name, path="/")
        return response

    try:
        identity = await oidc_service.handle_callback(
            code,
            state,
            browser_binding_id=browser_binding_id,
        )
    except (GoogleOAuthStateError, GoogleOAuthTokenError) as exc:
        # Expected authentication failures (invalid state, nonce mismatch,
        # bad token, etc.) return a safe generic 400. Log sanitized
        # details server-side; never echo codes or tokens.
        logger.warning(
            "OIDC callback authentication failed; exception_type=%s",
            type(exc).__name__,
        )
        response = JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": "Authentication failed"},
        )
        response.delete_cookie(cookie_name, path="/")
        return response
    except Exception:
        # Unexpected internal errors (database, programming, infrastructure)
        # are not authentication failures — return 500 so they can be
        # diagnosed separately from client-caused 400s.
        logger.exception("Unexpected error during OIDC callback")
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )
        response.delete_cookie(cookie_name, path="/")
        return response

    # L1: Check existing user's active status. Reject inactive accounts
    # with the same generic 400 as any other authentication failure, so
    # the client cannot distinguish an inactive account from an invalid
    # state or token.
    existing_user_id = await user_repository.get_by_google_sub(identity["google_sub"])
    if existing_user_id is not None:
        user_record = await user_repository.get_by_user_id(existing_user_id)
        if user_record is not None and not user_record.get("active", True):
            response = JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "Authentication failed"},
            )
            response.delete_cookie(cookie_name, path="/")
            return response
        user_id = existing_user_id
    else:
        user_id = await user_repository.create_user(
            identity["google_sub"],
            identity["google_email"],
        )

    handoff_store = getattr(request.app.state, "auth_handoff_store", None)
    if handoff_store is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication handoff is not initialized",
        )

    handoff_code = await handoff_store.issue(user_id)
    frontend_url = request.app.state.settings.auth_frontend_url
    parsed_frontend_url = urlsplit(frontend_url)
    if parsed_frontend_url.scheme not in {"http", "https"} or not parsed_frontend_url.netloc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Frontend redirect URL is invalid",
        )
    separator = "&" if parsed_frontend_url.query else "?"
    redirect_url = f"{frontend_url}{separator}{urlencode({'auth_code': handoff_code})}"
    response = RedirectResponse(url=redirect_url, status_code=status.HTTP_303_SEE_OTHER)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.delete_cookie(cookie_name, path="/")
    return response


@router.post(
    "/exchange",
    status_code=status.HTTP_200_OK,
    summary="Exchange a one-time Google login code",
    description=(
        "Exchange a short-lived, single-use OIDC handoff code for a persistent "
        "Autobot bearer session. Codes are consumed atomically and cannot be replayed."
    ),
    responses={
        200: {"description": "Persistent Autobot session issued"},
        400: {"model": ErrorResponse, "description": "Invalid or expired handoff code"},
    },
)
async def exchange_auth_code(
    request: Request,
    code: Annotated[str, Body(embed=True, min_length=1, max_length=256)],
) -> JSONResponse:
    """Consume a one-time OIDC handoff and issue a persistent session token."""
    handoff_store = getattr(request.app.state, "auth_handoff_store", None)
    session_service = getattr(request.app.state, "session_service", None)
    user_repository = getattr(request.app.state, "user_repository", None)
    settings = request.app.state.settings
    if handoff_store is None or session_service is None or user_repository is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication services are not initialized",
        )

    user_id = await handoff_store.consume(code)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Authentication failed",
        )

    user_record = await user_repository.get_by_user_id(user_id)
    if user_record is None or not user_record["active"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Authentication failed",
        )

    expires_delta = timedelta(minutes=settings.auth_access_token_expire_minutes)
    expires_at = datetime.now(UTC) + expires_delta
    jti = await session_service.issue_session(user_id, expires_at)
    access_token = create_user_access_token(
        user_id=user_id,
        settings=settings,
        jti=jti,
        expires_at=expires_at,
    )
    response = JSONResponse(
        content={
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": settings.auth_access_token_expire_minutes * 60,
        }
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


__all__ = ["router"]
