"""Tests for the Autobot frontend chat service.

All HTTP calls are mocked using :class:`httpx.MockTransport` so no real
backend is required.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from services.api_client import APIAuthenticationError, APIClient
from services.chat_service import CHAT_PATH, ChatError, ChatResult, ChatService

# ---------------------------------------------------------------------------
# Helper for building mocked transports
# ---------------------------------------------------------------------------


def _make_client_with_handler(handler: Any) -> APIClient:
    """Create an APIClient backed by a mock transport."""
    transport = httpx.MockTransport(handler)
    return APIClient(base_url="http://mock-backend", transport=transport)


def _mock_response(
    status_code: int,
    json_body: dict[str, Any] | None = None,
    text_body: str | None = None,
) -> httpx.Response:
    """Build a mock HTTP response."""
    if text_body is not None:
        content = text_body
    elif json_body is not None:
        import json

        content = json.dumps(json_body)
    else:
        content = "{}"
    return httpx.Response(
        status_code=status_code,
        text=content,
        request=httpx.Request("GET", "http://localhost:8000/"),
        headers={"content-type": "application/json"},
    )


# ---------------------------------------------------------------------------
# Chat service tests
# ---------------------------------------------------------------------------


def test_chat_submission_success() -> None:
    """A successful POST /api/v1/chat returns a parsed ChatResult."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == CHAT_PATH
        assert request.method == "POST"
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-123","conversation_version":1,'
            '"message":"Hello!","status":"completed","iterations":1,"pending_approvals":[{"approval_id":"0123456789abcdef","tool_name":"create_email_draft"}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    result = service.submit_message("Hello!", conversation_id="conv-123")

    assert isinstance(result, ChatResult)
    assert result.conversation_id == "conv-123"
    assert result.conversation_version == 1
    assert result.message == "Hello!"
    assert result.status == "completed"
    assert result.iterations == 1
    assert result.pending_actions == [
        {"approval_id": "0123456789abcdef", "tool_name": "create_email_draft"}
    ]


def test_chat_submission_new_conversation() -> None:
    """Submitting without a conversation_id creates a new conversation."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == CHAT_PATH
        assert request.method == "POST"
        import json

        payload = json.loads(request.content.decode("utf-8"))
        assert payload["message"] == "Hello!"
        assert payload["conversation_id"] is None
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-new","conversation_version":1,'
            '"message":"Hello!","status":"completed","iterations":1}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    result = service.submit_message("Hello!")

    assert result.conversation_id == "conv-new"
    assert result.message == "Hello!"


def test_chat_idempotency_key_header_sent() -> None:
    """Idempotency-Key header is included when sending a message."""

    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(request.headers)
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-123","conversation_version":1,'
            '"message":"Hi!","status":"completed","iterations":1}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)
    service.submit_message("Hi!", conversation_id="conv-123")

    idempotency_header = next(
        (v for k, v in captured_headers.items() if k.lower() == "idempotency-key"),
        None,
    )
    assert idempotency_header is not None
    assert len(idempotency_header) == 36  # UUID4 length


def test_chat_service_uses_caller_supplied_idempotency_key() -> None:
    """The UI can reuse one key when retrying an ambiguous submission."""
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.headers.get("Idempotency-Key", ""))
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-123","message":"OK","status":"completed"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    service = ChatService(_make_client_with_handler(handler))
    service.submit_message("Retry me", idempotency_key="stable-logical-key")
    service.submit_message("Retry me", idempotency_key="stable-logical-key")

    assert captured == ["stable-logical-key", "stable-logical-key"]


def test_chat_idempotency_key_different_for_different_messages() -> None:
    """Different messages generate different idempotency keys."""

    captured_keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_keys.append(request.headers.get("Idempotency-Key", ""))
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-123","conversation_version":1,'
            '"message":"OK","status":"completed","iterations":1}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)
    service.submit_message("First message!", conversation_id="conv-123")
    service.submit_message("Second message!", conversation_id="conv-123")

    assert len(captured_keys) == 2
    assert captured_keys[0] != captured_keys[1]


def test_chat_empty_message_rejected() -> None:
    """Empty message raises ChatError without calling backend."""

    client = _make_client_with_handler(lambda req: httpx.Response(200, request=req))
    service = ChatService(client)

    with pytest.raises(ChatError, match="message must not be empty"):
        service.submit_message("")
    with pytest.raises(ChatError, match="message must not be empty"):
        service.submit_message("   ")


def test_chat_http_401() -> None:
    """HTTP 401 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError) as exc_info:
        service.submit_message("Hello!", conversation_id="conv-123")
    assert isinstance(exc_info.value, APIAuthenticationError)


def test_chat_http_403() -> None:
    """HTTP 403 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text='{"error":{"code":"authorization_error","message":"Forbidden"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-123")


def test_chat_http_404() -> None:
    """HTTP 404 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-missing")


def test_chat_http_409() -> None:
    """HTTP 409 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            text='{"error":{"code":"conflict","message":"Idempotency conflict"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-123")


def test_chat_http_422() -> None:
    """HTTP 422 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            text='{"error":{"code":"validation_error","message":"Invalid input"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("", conversation_id="conv-123")


def test_chat_http_429() -> None:
    """HTTP 429 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            text='{"error":{"code":"rate_limit","message":"Too many requests"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-123")


def test_chat_http_500() -> None:
    """HTTP 500 raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            text='{"error":{"code":"internal_error","message":"Server error"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-123")


def test_chat_connection_failure() -> None:
    """Backend connection failure raises ChatError."""

    client = APIClient(base_url="http://localhost:19999")
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.submit_message("Hello!", conversation_id="conv-123")


def test_chat_get_conversation_success() -> None:
    """GET /api/v1/chat/{id} returns conversation history."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/conv-123"
        assert request.method == "GET"
        return httpx.Response(
            200,
            text='{"conversation_id":"conv-123","owner_id":"user-1",'
            '"status":"active","version":2,"messages":['
            '{"role":"user","content":"Hi","tool_calls":null,'
            '"tool_call_id":null,"created_at":"2024-01-01T00:00:00"},'
            '{"role":"assistant","content":"Hello!","tool_calls":null,'
            '"tool_call_id":null,"created_at":"2024-01-01T00:00:01"}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    messages = service.get_conversation("conv-123")

    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].content == "Hi"
    assert messages[1].role == "assistant"
    assert messages[1].content == "Hello!"


def test_chat_get_conversation_401() -> None:
    """HTTP 401 on get_conversation raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError) as exc_info:
        service.get_conversation("conv-123")
    assert isinstance(exc_info.value, APIAuthenticationError)


def test_chat_get_conversation_403() -> None:
    """HTTP 403 on get_conversation raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text='{"error":{"code":"authorization_error","message":"Forbidden"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.get_conversation("conv-123")


def test_chat_get_conversation_404() -> None:
    """HTTP 404 on get_conversation raises ChatError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    service = ChatService(client)

    with pytest.raises(ChatError):
        service.get_conversation("conv-missing")


__all__ = []


def test_chat_uses_120_second_per_request_timeout() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(request.extensions.get("timeout", {}))
        return httpx.Response(
            200,
            text='{"conversation_id":"c","message":"OK","status":"completed"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    ChatService(_make_client_with_handler(handler)).submit_message("Hello")
    assert captured.get("read") == 120.0


def test_definitive_rejection_has_known_outcome() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, text="bad", request=request)

    with pytest.raises(ChatError) as excinfo:
        ChatService(_make_client_with_handler(handler)).submit_message("Hello")
    assert excinfo.value.outcome_known is True


def test_timeout_has_unknown_outcome() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ChatError) as excinfo:
        ChatService(_make_client_with_handler(handler)).submit_message("Hello")
    assert excinfo.value.outcome_known is False


def test_server_error_has_unknown_outcome() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom", request=request)

    with pytest.raises(ChatError) as excinfo:
        ChatService(_make_client_with_handler(handler)).submit_message("Hello")
    assert excinfo.value.outcome_known is False
