"""Tests for the Autobot frontend authentication service and session management.

All HTTP calls are mocked using :class:`httpx.MockTransport` so no real
backend is required.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from services.api_client import (
    APIAuthenticationError,
    APIAuthorizationError,
    APIClient,
    APIClientError,
)
from services.auth_service import (
    AuthResult,
    AuthService,
    LoginError,
    TokenVerificationError,
)
from state import (
    clear_session,
    get_access_token,
    get_conversation_id,
    get_current_user,
    get_messages,
    initialize_session_state,
    is_authenticated,
    is_token_expired,
    set_access_token,
    set_conversation_id,
    set_current_user,
    set_token_expires_at,
)

# ---------------------------------------------------------------------------
# Helper for building mocked transports
# ---------------------------------------------------------------------------


def _make_client_with_handler(handler: Any) -> APIClient:
    """Create an APIClient backed by a mock transport."""
    transport = httpx.MockTransport(handler)
    return APIClient(base_url="http://mock-backend", transport=transport)


def _token_response(user_id: str = "test-user") -> dict[str, Any]:
    """Build a mock /api/v1/auth/token response."""
    return {
        "access_token": "fake-access-token",
        "token_type": "bearer",
        "expires_in": 1800,
    }


def _user_response(user_id: str = "test-user", active: bool = True) -> dict[str, Any]:
    """Build a mock /api/v1/auth/me response."""
    return {
        "user_id": user_id,
        "active": active,
        "role": "user",
        "issuer": "autobot",
        "audience": "autobot-api",
    }


# ---------------------------------------------------------------------------
# AuthService login tests
# ---------------------------------------------------------------------------


def test_login_success() -> None:
    """Successful login returns an AuthResult with token and user identity."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/token":
            return httpx.Response(
                200,
                text='{"access_token":"tok","token_type":"bearer","expires_in":1800}',
                request=request,
            )
        if request.url.path == "/api/v1/auth/me":
            return httpx.Response(
                200,
                text='{"user_id":"alice","active":true,"role":"user"}',
                request=request,
            )
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    result = service.login("alice")

    assert isinstance(result, AuthResult)
    assert result.access_token == "tok"
    assert result.user_id == "alice"
    assert result.active is True
    assert result.role == "user"
    assert result.expires_in == 1800
    assert result.expires_at is not None


def test_login_empty_user_id_rejected() -> None:
    """Empty user_id raises LoginError without calling the backend."""

    client = _make_client_with_handler(lambda req: httpx.Response(200, request=req))
    service = AuthService(client)

    with pytest.raises(LoginError, match="user_id must not be empty"):
        service.login("")
    with pytest.raises(LoginError, match="user_id must not be empty"):
        service.login("   ")


def test_login_backend_403() -> None:
    """Production-mode 403 from /auth/token raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text=(
                '{"error":{"code":"authorization_error",'
                '"message":"Token issuance is disabled in production"}}'
            ),
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="disabled in production"):
        service.login("alice")


def test_login_backend_401() -> None:
    """401 from /auth/token raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid credentials"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="invalid credentials"):
        service.login("alice")


def test_login_connection_failure() -> None:
    """Backend connection failure raises LoginError."""

    client = APIClient(base_url="http://localhost:19999")
    service = AuthService(client)

    with pytest.raises(LoginError, match="Login request failed"):
        service.login("alice")


def test_login_missing_access_token() -> None:
    """Token response without access_token raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"token_type":"bearer","expires_in":1800}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="missing access_token"):
        service.login("alice")


def test_login_invalid_json() -> None:
    """Non-JSON token response raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="not json",
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="Invalid token response"):
        service.login("alice")


def test_login_user_identity_mismatch() -> None:
    """Token issued for one user but /auth/me returns another raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/token":
            return httpx.Response(
                200,
                text='{"access_token":"tok","token_type":"bearer","expires_in":1800}',
                request=request,
            )
        return httpx.Response(
            200,
            text='{"user_id":"bob","active":true,"role":"user"}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="User identity mismatch"):
        service.login("alice")


def test_login_inactive_user() -> None:
    """Inactive user from /auth/me raises LoginError."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/token":
            return httpx.Response(
                200,
                text='{"access_token":"tok","token_type":"bearer","expires_in":1800}',
                request=request,
            )
        return httpx.Response(
            200,
            text='{"user_id":"alice","active":false,"role":"user"}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(LoginError, match="inactive"):
        service.login("alice")


def test_login_verification_401() -> None:
    """401 from /auth/me raises TokenVerificationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/token":
            return httpx.Response(
                200,
                text='{"access_token":"tok","token_type":"bearer","expires_in":1800}',
                request=request,
            )
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(TokenVerificationError, match="invalid or expired token"):
        service.login("alice")


# ---------------------------------------------------------------------------
# AuthService verify_current_user tests
# ---------------------------------------------------------------------------


def test_verify_current_user_success() -> None:
    """Successful /auth/me returns the user payload."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"user_id":"alice","active":true,"role":"user"}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    result = service.verify_current_user("fake-token")

    assert result["user_id"] == "alice"
    assert result["active"] is True


def test_verify_current_user_401() -> None:
    """401 from /auth/me raises TokenVerificationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = AuthService(client)

    with pytest.raises(TokenVerificationError, match="Session expired or invalid token"):
        service.verify_current_user("bad-token")


# ---------------------------------------------------------------------------
# Session management tests
# ---------------------------------------------------------------------------


def test_session_state_initialization() -> None:
    """Keys are initialized to safe defaults."""
    clear_session()
    initialize_session_state()

    assert get_access_token() is None
    assert get_current_user() is None
    assert not is_authenticated()
    assert get_messages() == []


def test_session_state_not_overwritten_on_rerun() -> None:
    """Existing session values are not overwritten by re-initialization."""
    clear_session()
    initialize_session_state()
    set_access_token("persistent-token")
    set_current_user({"user_id": "user-1", "active": True})

    initialize_session_state()

    assert get_access_token() == "persistent-token"
    assert get_current_user() == {"user_id": "user-1", "active": True}


def test_clear_session_removes_all_auth_state() -> None:
    """clear_session removes token, user, and conversation state."""
    clear_session()
    initialize_session_state()
    set_access_token("sensitive-token")
    set_current_user({"user_id": "user-1", "active": True})
    set_conversation_id("conv-123")
    get_messages().append({"role": "user", "content": "hello"})

    clear_session()

    assert get_access_token() is None
    assert get_current_user() is None
    assert get_conversation_id() is None
    assert not is_authenticated()
    assert get_messages() == []


def test_token_expiry_tracking() -> None:
    """Token expiration is tracked via set_token_expires_at / is_token_expired."""
    clear_session()
    initialize_session_state()

    assert is_token_expired() is True  # No token set

    future = datetime.now(timezone.utc) + timedelta(hours=1)  # noqa: UP017
    set_token_expires_at(future)
    assert is_token_expired() is False

    past = datetime.now(timezone.utc) - timedelta(hours=1)  # noqa: UP017
    set_token_expires_at(past)
    assert is_token_expired() is True


def test_no_module_level_mutable_state() -> None:
    """APIClient instances do not share bearer tokens."""
    client_a = APIClient(base_url="http://localhost:8000", bearer_token="token-a")
    client_b = APIClient(base_url="http://localhost:8000", bearer_token="token-b")

    assert client_a._bearer_token == "token-a"
    assert client_b._bearer_token == "token-b"
    assert client_a._bearer_token != client_b._bearer_token


# ---------------------------------------------------------------------------
# Automatic 401 handling tests
# ---------------------------------------------------------------------------


def test_401_does_not_clear_session_in_isolation() -> None:
    """HTTP 401 from the API client raises APIAuthenticationError but does
    not itself clear session state; the UI layer is responsible for clearing.

    This test verifies the client-layer contract: 401 -> APIAuthenticationError,
    session untouched.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)

    # Set up a session as if authenticated.
    clear_session()
    initialize_session_state()
    set_access_token("old-token")
    set_current_user({"user_id": "user-1", "active": True})

    with pytest.raises(APIAuthenticationError):
        client.get("/api/v1/auth/me")

    # The session state is unchanged - the client does not touch Streamlit state.
    assert get_access_token() == "old-token"
    assert is_authenticated() is True


def test_403_does_not_clear_session() -> None:
    """HTTP 403 (authorization failure) does not invalidate authentication."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text='{"error":{"code":"authorization_error","message":"Forbidden"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)

    clear_session()
    initialize_session_state()
    set_access_token("valid-token")
    set_current_user({"user_id": "user-1", "active": True})

    with pytest.raises(APIAuthorizationError):
        client.get("/api/v1/approvals/1")

    # Session remains intact - 403 is not an authentication failure.
    assert get_access_token() == "valid-token"
    assert is_authenticated() is True


def test_other_errors_do_not_clear_session() -> None:
    """HTTP 404, 409, 422, 500 do not clear authentication state."""

    clear_session()
    initialize_session_state()
    set_access_token("valid-token")
    set_current_user({"user_id": "user-1", "active": True})

    for status in (404, 409, 422, 500):

        def handler(request: httpx.Request, status_code: int = status) -> httpx.Response:
            return httpx.Response(
                status_code,
                text='{"error":{"code":"test","message":"test error"}}',
                request=request,
            )

        client = _make_client_with_handler(handler)
        with pytest.raises(APIClientError):
            client.get("/api/v1/some-path")

    # Session remains intact.
    assert get_access_token() == "valid-token"
    assert is_authenticated() is True


# ---------------------------------------------------------------------------
# AuthService logout test
# ---------------------------------------------------------------------------


def test_logout_revokes_server_session() -> None:
    """AuthService.logout() calls the backend revocation endpoint."""
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer session-token"
        return httpx.Response(200, json={"status": "revoked"}, request=request)

    client = _make_client_with_handler(handler)
    service = AuthService(client)
    service.logout("session-token")
    assert requests == ["/api/v1/auth/logout"]


def test_google_handoff_exchange_verifies_identity() -> None:
    """A one-time Google code is exchanged and the returned token is verified."""
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/api/v1/auth/exchange":
            assert request.method == "POST"
            assert request.read() == b'{"code":"one-time-code"}'
            return httpx.Response(
                200,
                json={
                    "access_token": "session-token",
                    "token_type": "bearer",
                    "expires_in": 1800,
                },
                request=request,
            )
        if request.url.path == "/api/v1/auth/me":
            assert request.headers["authorization"] == "Bearer session-token"
            return httpx.Response(
                200,
                json={
                    "user_id": "google-user",
                    "active": True,
                    "role": "user",
                },
                request=request,
            )
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    result = AuthService(client).exchange_google_code("one-time-code")
    assert result.access_token == "session-token"
    assert result.user_id == "google-user"
    assert result.expires_in == 1800
    assert requests == ["/api/v1/auth/exchange", "/api/v1/auth/me"]


__all__ = []
