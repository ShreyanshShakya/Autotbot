"""Tests for the Autobot frontend API client and session-state management.

All HTTP calls are mocked using :class:`httpx.MockTransport` so no real
backend is required. This avoids compatibility issues with third-party
HTTP mocking libraries.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from services.api_client import (
    APIAuthenticationError,
    APIAuthorizationError,
    APIBadRequestError,
    APIClient,
    APIConflictError,
    APIConnectionError,
    APINotFoundError,
    APIRateLimitError,
    APIServerError,
    APITimeoutError,
    APIValidationError,
)
from utils.config import AppConfig

# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------


def test_config_default_backend_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default backend URL is localhost:8000."""
    monkeypatch.delenv("AUTOBOT_API_BASE_URL", raising=False)
    config = AppConfig.from_env()
    assert config.api_base_url == "http://localhost:8000"


def test_config_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUTOBOT_API_BASE_URL is honored when set."""
    monkeypatch.setenv("AUTOBOT_API_BASE_URL", "http://custom:9000")
    config = AppConfig.from_env()
    assert config.api_base_url == "http://custom:9000"


def test_config_trailing_slash_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trailing slashes are stripped from the base URL."""
    monkeypatch.setenv("AUTOBOT_API_BASE_URL", "http://localhost:8000/")
    config = AppConfig.from_env()
    assert config.api_base_url == "http://localhost:8000"


def test_config_empty_url_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty AUTOBOT_API_BASE_URL raises ValueError."""
    monkeypatch.setenv("AUTOBOT_API_BASE_URL", "")
    with pytest.raises(ValueError, match="must not be empty"):
        AppConfig.from_env()


def test_config_invalid_timeout_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-numeric timeout raises ValueError."""
    monkeypatch.setenv("AUTOBOT_REQUEST_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(ValueError, match="must be a number"):
        AppConfig.from_env()


# ---------------------------------------------------------------------------
# Helper for building mocked transports
# ---------------------------------------------------------------------------


def _mock_handler(
    status_code: int,
    json_body: dict[str, Any] | None = None,
    text_body: str | None = None,
) -> httpx.Response:
    """Build a mock HTTP response."""
    content = text_body if text_body is not None else __import__("json").dumps(json_body or {})
    return httpx.Response(
        status_code=status_code,
        text=content,
        request=httpx.Request("GET", "http://localhost:8000/"),
        headers={"content-type": "application/json"},
    )


def _make_client_with_handler(handler: Any, bearer_token: str | None = None) -> APIClient:
    """Create an APIClient backed by a mock transport."""
    transport = httpx.MockTransport(handler)
    return APIClient(
        base_url="http://mock-backend",
        transport=transport,
        bearer_token=bearer_token,
    )


# ---------------------------------------------------------------------------
# API client transport tests
# ---------------------------------------------------------------------------


def test_successful_get() -> None:
    """A successful GET returns the parsed response."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/health"
        return _mock_handler(200, {"status": "ok", "service": "autobot"})

    client = _make_client_with_handler(handler)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_successful_post() -> None:
    """A successful POST returns the parsed response."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat"
        assert request.method == "POST"
        return _mock_handler(200, {"type": "completed", "message": "Done."})

    client = _make_client_with_handler(handler)
    response = client.post("/api/v1/chat", json={"message": "hello"})
    assert response.status_code == 200
    assert response.json()["type"] == "completed"


def test_empty_response_204() -> None:
    """HTTP 204 with empty body does not raise."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=204,
            text="",
            request=request,
            headers={},
        )

    client = _make_client_with_handler(handler)
    response = client.post("/api/v1/chat")
    assert response.status_code == 204


def test_connection_failure() -> None:
    """A connection failure raises APIConnectionError."""
    client = APIClient(base_url="http://localhost:19999")
    with pytest.raises(APIConnectionError):
        client.get("/api/v1/health")


def test_timeout_raises_apitimeouterror() -> None:
    """A request timeout raises APITimeoutError through the public client."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("Request timed out")

    transport = httpx.MockTransport(handler)
    client = APIClient(
        base_url="http://mock-backend",
        transport=transport,
        timeout_seconds=5.0,
    )
    with pytest.raises(APITimeoutError) as exc:
        client.get("/api/v1/health")
    assert "timed out" in str(exc.value).lower()


def test_timeout_stored_on_client() -> None:
    """The timeout value is stored on the client instance."""
    client = APIClient(base_url="http://localhost:8000", timeout_seconds=0.000001)
    assert client._timeout.connect == 0.000001


def test_http_401() -> None:
    """HTTP 401 raises APIAuthenticationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            401,
            {"error": {"code": "authentication_error", "message": "Unauthorized"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIAuthenticationError) as exc:
        client.get("/api/v1/chat/test")
    assert "Unauthorized" in str(exc.value)


def test_http_400() -> None:
    """HTTP 400 raises APIBadRequestError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            400,
            {"error": {"code": "bad_request", "message": "Malformed request"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIBadRequestError) as exc:
        client.get("/api/v1/chat/bad")
    assert "Malformed request" in str(exc.value)


def test_http_400_and_409_are_distinct() -> None:
    """HTTP 400 and 409 raise distinct exception types."""

    def handler_400(request: httpx.Request) -> httpx.Response:
        return _mock_handler(400, {"error": {"code": "bad_request", "message": "bad"}})

    def handler_409(request: httpx.Request) -> httpx.Response:
        return _mock_handler(409, {"error": {"code": "conflict", "message": "conflict"}})

    client_400 = _make_client_with_handler(handler_400)
    client_409 = _make_client_with_handler(handler_409)

    with pytest.raises(APIBadRequestError):
        client_400.get("/api/v1/chat")

    with pytest.raises(APIConflictError):
        client_409.get("/api/v1/chat")


def test_http_403() -> None:
    """HTTP 403 raises APIAuthorizationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            403,
            {"error": {"code": "authorization_error", "message": "Forbidden"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIAuthorizationError):
        client.get("/api/v1/approvals/1")


def test_http_404() -> None:
    """HTTP 404 raises APINotFoundError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(404)

    client = _make_client_with_handler(handler)
    with pytest.raises(APINotFoundError):
        client.get("/api/v1/approvals/missing")


def test_http_409() -> None:
    """HTTP 409 raises APIConflictError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            409,
            {"error": {"code": "conflict", "message": "Idempotency conflict"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIConflictError):
        client.post("/api/v1/chat")


def test_http_422() -> None:
    """HTTP 422 raises APIValidationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            422,
            {"error": {"code": "validation_error", "message": "Invalid input"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIValidationError):
        client.post("/api/v1/chat")


def test_http_429() -> None:
    """HTTP 429 raises APIRateLimitError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            429,
            {"error": {"code": "rate_limit", "message": "Too many requests"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIRateLimitError):
        client.get("/api/v1/health")


def test_http_500() -> None:
    """HTTP 500 raises APIServerError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            500,
            {"error": {"code": "internal_error", "message": "Server error"}},
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APIServerError):
        client.get("/api/v1/health")


def test_error_envelope_parsing() -> None:
    """Backend error envelope code and message are preserved."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _mock_handler(
            404,
            {
                "error": {
                    "code": "approval_not_found",
                    "message": "Approval request not found",
                    "details": {"approval_id": "abc"},
                }
            },
        )

    client = _make_client_with_handler(handler)
    with pytest.raises(APINotFoundError) as exc:
        client.get("/api/v1/approvals/abc")
    assert "Approval request not found" in str(exc.value)


def test_bearer_token_attachment() -> None:
    """Bearer token is attached to the Authorization header."""
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return _mock_handler(200, {"status": "ok"})

    client = _make_client_with_handler(handler, bearer_token="test-token-123")
    client.get("/api/v1/auth/me")
    auth_header = next(
        (v for k, v in captured_headers.items() if k.lower() == "authorization"),
        None,
    )
    assert auth_header == "Bearer test-token-123"


def test_per_request_bearer_token_override() -> None:
    """Per-request bearer token overrides the client-level token."""
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return _mock_handler(200, {"status": "ok"})

    client = _make_client_with_handler(handler, bearer_token="client-token")
    client.get("/api/v1/auth/me", bearer_token="request-token")
    auth_header = next(
        (v for k, v in captured_headers.items() if k.lower() == "authorization"),
        None,
    )
    assert auth_header == "Bearer request-token"


def test_idempotency_key_header_sent() -> None:
    """Idempotency-Key header is included when provided."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return _mock_handler(200, {"type": "completed", "message": "Done."})

    captured_headers: dict[str, str] = {}
    transport = httpx.MockTransport(handler)
    client = APIClient(base_url="http://mock-backend", transport=transport)
    client.post(
        "/api/v1/chat",
        json={"message": "test"},
        extra_headers={"Idempotency-Key": "idempotency-key-123"},
    )
    idempotency_header = next(
        (v for k, v in captured_headers.items() if k.lower() == "idempotency-key"),
        None,
    )
    assert idempotency_header == "idempotency-key-123"


def test_no_idempotency_key_header_when_absent() -> None:
    """Requests without an Idempotency-Key continue to work."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return _mock_handler(200, {"type": "completed", "message": "Done."})

    captured_headers: dict[str, str] = {}
    transport = httpx.MockTransport(handler)
    client = APIClient(base_url="http://mock-backend", transport=transport)
    client.post("/api/v1/chat", json={"message": "test"})
    idempotency_header = next(
        (v for k, v in captured_headers.items() if k.lower() == "idempotency-key"),
        None,
    )
    assert idempotency_header is None


# ---------------------------------------------------------------------------
# Session-state tests
# ---------------------------------------------------------------------------


def test_session_state_initialization() -> None:
    """Keys are initialized to safe defaults."""

    from state import (
        clear_session,
        get_access_token,
        get_current_user,
        get_messages,
        initialize_session_state,
        is_authenticated,
    )

    # Ensure clean state.
    clear_session()
    initialize_session_state()

    assert get_access_token() is None
    assert get_current_user() is None
    assert not is_authenticated()
    assert get_messages() == []


def test_session_state_not_overwritten_on_rerun() -> None:
    """Existing session values are not overwritten by re-initialization."""
    import streamlit as st
    from state import (
        clear_session,
        initialize_session_state,
        set_access_token,
        set_current_user,
    )

    clear_session()
    initialize_session_state()
    set_access_token("persistent-token")
    set_current_user({"user_id": "user-1", "active": True})

    # Re-initializing must not clobber existing values.
    initialize_session_state()

    assert st.session_state["access_token"] == "persistent-token"
    assert st.session_state["current_user"] == {"user_id": "user-1", "active": True}


def test_clear_session_removes_token() -> None:
    """clear_session removes the access token (no global leakage)."""

    from state import (
        clear_session,
        get_access_token,
        initialize_session_state,
        set_access_token,
    )

    initialize_session_state()
    set_access_token("sensitive-token")
    assert get_access_token() == "sensitive-token"

    clear_session()
    assert get_access_token() is None


def test_no_module_level_mutable_state() -> None:
    """APIClient instances do not share bearer tokens."""
    client_a = APIClient(base_url="http://localhost:8000", bearer_token="token-a")
    client_b = APIClient(base_url="http://localhost:8000", bearer_token="token-b")

    assert client_a._bearer_token == "token-a"
    assert client_b._bearer_token == "token-b"
    assert client_a._bearer_token != client_b._bearer_token


__all__ = []


def test_approval_action_results_persist_and_are_bounded() -> None:
    """Approval action outcomes survive reruns and remain bounded per session."""
    from state import (
        get_approval_action_results,
        initialize_session_state,
        set_approval_action_result,
    )

    import streamlit as st

    st.session_state.clear()
    initialize_session_state()
    set_approval_action_result("appr-1", {"action": "execute", "status": "completed"})
    assert get_approval_action_results()["appr-1"]["status"] == "completed"

    for index in range(25):
        set_approval_action_result(
            f"appr-{index + 2}", {"action": "approve", "status": "approved"}
        )

    results = get_approval_action_results()
    assert len(results) == 20
    assert "appr-1" not in results


def test_api_client_constructs_with_bracketed_ipv6_no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,[::1]")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    client = APIClient(base_url="http://localhost:8000")
    client.close()


def test_config_chat_timeout_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOBOT_CHAT_TIMEOUT_SECONDS", raising=False)
    assert AppConfig.from_env().chat_timeout_seconds == 120.0
    monkeypatch.setenv("AUTOBOT_CHAT_TIMEOUT_SECONDS", "45")
    assert AppConfig.from_env().chat_timeout_seconds == 45.0


def test_config_chat_timeout_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOBOT_CHAT_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="must be positive"):
        AppConfig.from_env()
