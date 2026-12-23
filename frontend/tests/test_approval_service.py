"""Tests for the Autobot frontend ApprovalService.

All HTTP calls are mocked using :class:`httpx.MockTransport` so no real
backend is required.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from services.api_client import APIAuthenticationError, APIClient
from services.approval_service import (
    ApprovalError,
    ApprovalRequest,
    ApprovalResult,
    ApprovalService,
)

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
# ApprovalService list_pending tests
# ---------------------------------------------------------------------------


def test_list_pending_success() -> None:
    """A successful GET /api/v1/approvals/pending returns parsed requests."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/approvals/pending"
        return httpx.Response(
            200,
            text='{"items":[{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{"to":"a@b.com"},"status":"pending","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00"}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    results = service.list_pending()

    assert len(results) == 1
    assert isinstance(results[0], ApprovalRequest)
    assert results[0].approval_id == "0123456789abcdef"
    assert results[0].tool_name == "create_email_draft"
    assert results[0].arguments == {"to": "a@b.com"}
    assert results[0].status == "pending"


def test_list_pending_empty() -> None:
    """An empty pending list returns an empty list."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items":[]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    results = service.list_pending()
    assert results == []


def test_list_pending_non_list_response() -> None:
    """list_pending with non-list body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="not-a-list",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.list_pending()


def test_list_pending_items_not_a_list() -> None:
    """list_pending with items that is not a list raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items": "not-a-list"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.list_pending()


def test_list_pending_non_dict_item() -> None:
    """list_pending with non-dictionary item raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items": ["not-an-object"]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.list_pending()


def test_list_pending_missing_required_field() -> None:
    """list_pending with item missing required field raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items":[{"id":"0123456789abcdef","tool_name":"create_email_draft"}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.list_pending()


def test_list_pending_invalid_field_type() -> None:
    """list_pending with item having wrong field type raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items":[{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"pending","created_at":"2024-01-01T00:00:00","updated_at":12345}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.list_pending()


def test_list_pending_valid_nullable_fields() -> None:
    """list_pending with valid optional nullable fields succeeds."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"items":[{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"pending","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00","expires_at":null,"batch_id":null,"execution_result":null,"execution_error":null,"executed_at":null,"reconciliation_notes":null}]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    results = service.list_pending()
    assert len(results) == 1
    assert results[0].approval_id == "0123456789abcdef"


# ---------------------------------------------------------------------------
# ApprovalService get_by_id tests
# ---------------------------------------------------------------------------


def test_get_by_id_success() -> None:
    """GET /api/v1/approvals/{id} returns an ApprovalRequest."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/approvals/0123456789abcdef"
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{"to":"a@b.com"},"status":"pending","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    result = service.get_by_id("0123456789abcdef")

    assert isinstance(result, ApprovalRequest)
    assert result.approval_id == "0123456789abcdef"
    assert result.tool_name == "create_email_draft"
    assert result.status == "pending"


def test_get_by_id_not_found() -> None:
    """HTTP 404 on get_by_id returns None."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    result = service.get_by_id("nonexistent")
    assert result is None


# ---------------------------------------------------------------------------
# ApprovalService approve tests
# ---------------------------------------------------------------------------


def test_approve_success() -> None:
    """POST /api/v1/approvals/{id}/approve returns an ApprovalResult."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/approvals/0123456789abcdef/approve"
        assert request.method == "POST"
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{"to":"a@b.com"},"status":"approved","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    result = service.approve("0123456789abcdef")

    assert isinstance(result, ApprovalResult)
    assert result.approval_id == "0123456789abcdef"
    assert result.tool_name == "create_email_draft"
    assert result.status == "approved"


def test_approve_401() -> None:
    """HTTP 401 on approve raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError) as exc_info:
        service.approve("0123456789abcdef")
    assert isinstance(exc_info.value, APIAuthenticationError)


# ---------------------------------------------------------------------------
# ApprovalService reject tests
# ---------------------------------------------------------------------------


def test_reject_success() -> None:
    """POST /api/v1/approvals/{id}/reject returns an ApprovalResult."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/approvals/0123456789abcdef/reject"
        assert request.method == "POST"
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"rejected","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    result = service.reject("0123456789abcdef")

    assert isinstance(result, ApprovalResult)
    assert result.approval_id == "0123456789abcdef"
    assert result.status == "rejected"


def test_reject_403() -> None:
    """HTTP 403 on reject raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text='{"error":{"code":"authorization_error","message":"Forbidden"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


# ---------------------------------------------------------------------------
# ApprovalService execute tests
# ---------------------------------------------------------------------------


def test_execute_success() -> None:
    """POST /api/v1/approvals/{id}/execute returns an ApprovalResult."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/approvals/0123456789abcdef/execute"
        assert request.method == "POST"
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"completed","created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00","execution_result":{"draft_id":"draft-123"}}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    result = service.execute("0123456789abcdef")

    assert isinstance(result, ApprovalResult)
    assert result.approval_id == "0123456789abcdef"
    assert result.status == "completed"
    assert result.execution_result == {"draft_id": "draft-123"}


def test_execute_reconciles_persisted_outcome_after_conflict() -> None:
    """A failed execute response is reconciled against persisted backend state."""
    approval_id = "0123456789abcdef"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert request.url.path == f"/api/v1/approvals/{approval_id}/execute"
            return httpx.Response(
                409,
                text='{"error":{"code":"reconciliation_required","message":"Provider outcome uncertain"}}',
                request=request,
                headers={"content-type": "application/json"},
            )
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"requires_reconciliation",'
                '"created_at":"2024-01-01T00:00:00",'
                '"updated_at":"2024-01-01T00:00:01",'
                '"execution_error":"Provider outcome uncertain",'
                '"executed_at":"2024-01-01T00:00:01",'
                '"reconciliation_notes":"Check provider state"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    service = ApprovalService(_make_client_with_handler(handler))
    result = service.execute(approval_id)

    assert result.approval_id == approval_id
    assert result.status == "requires_reconciliation"
    assert result.reconciliation_notes == "Check provider state"


def test_execute_401_preserves_authentication_error() -> None:
    """Execution authentication failures must reach the UI auth handler."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    service = ApprovalService(_make_client_with_handler(handler))

    with pytest.raises(ApprovalError) as exc_info:
        service.execute("0123456789abcdef")
    assert isinstance(exc_info.value, APIAuthenticationError)


def test_execute_404() -> None:
    """HTTP 404 on execute raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.execute("conv-missing")


# ---------------------------------------------------------------------------
# Error propagation tests
# ---------------------------------------------------------------------------


def test_approve_connection_failure() -> None:
    """Connection failure on approve raises ApprovalError."""

    client = APIClient(base_url="http://localhost:19999")
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_reject_connection_failure() -> None:
    """Connection failure on reject raises ApprovalError."""

    client = APIClient(base_url="http://localhost:19999")
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_execute_connection_failure() -> None:
    """Connection failure on execute raises ApprovalError."""

    client = APIClient(base_url="http://localhost:19999")
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.execute("0123456789abcdef")


# ---------------------------------------------------------------------------
# ApprovalService malformed response tests (F-02 remediation)
# ---------------------------------------------------------------------------


def test_approve_rejects_invalid_json() -> None:
    """Approve with invalid JSON body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="not-json",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_approve_rejects_array_response() -> None:
    """Approve with array body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="[]",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_approve_rejects_null_response() -> None:
    """Approve with null body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="null",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_approve_rejects_empty_object() -> None:
    """Approve with empty object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="{}",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_approve_rejects_partial_object() -> None:
    """Approve with partial object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


def test_approve_rejects_invalid_field_type() -> None:
    """Approve with wrong field type raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"approved","created_at":"2024-01-01T00:00:00","updated_at":12345}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.approve("0123456789abcdef")


# ---------------------------------------------------------------------------
# Reject malformed response tests
# ---------------------------------------------------------------------------


def test_reject_rejects_invalid_json() -> None:
    """Reject with invalid JSON body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="not-json",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_reject_rejects_array_response() -> None:
    """Reject with array body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="[]",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_reject_rejects_null_response() -> None:
    """Reject with null body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="null",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_reject_rejects_empty_object() -> None:
    """Reject with empty object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="{}",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_reject_rejects_partial_object() -> None:
    """Reject with partial object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


def test_reject_rejects_invalid_field_type() -> None:
    """Reject with wrong field type raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"rejected","created_at":"2024-01-01T00:00:00","updated_at":true}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.reject("0123456789abcdef")


# ---------------------------------------------------------------------------
# Get by ID malformed response tests
# ---------------------------------------------------------------------------


def test_get_by_id_rejects_array_response() -> None:
    """Get by ID with array body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="[]",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.get_by_id("0123456789abcdef")


def test_get_by_id_rejects_null_response() -> None:
    """Get by ID with null body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="null",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.get_by_id("0123456789abcdef")


def test_get_by_id_rejects_empty_object() -> None:
    """Get by ID with empty object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="{}",
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.get_by_id("0123456789abcdef")


def test_get_by_id_rejects_partial_object() -> None:
    """Get by ID with partial object body raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef"}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.get_by_id("0123456789abcdef")


def test_get_by_id_rejects_invalid_field_type() -> None:
    """Get by ID with wrong field type raises ApprovalError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"id":"0123456789abcdef","tool_name":"create_email_draft","arguments":{},"status":"pending","created_at":"2024-01-01T00:00:00","updated_at":[]}',
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.get_by_id("0123456789abcdef")


# ---------------------------------------------------------------------------
# Execute malformed response tests (F-14 reconciliation preservation)
# ---------------------------------------------------------------------------


def test_execute_triggers_reconciliation_on_array_response() -> None:
    """Execute with array body triggers reconciliation instead of trusting it."""
    approval_id = "0123456789abcdef"
    reconciliation_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                text="[]",
                request=request,
                headers={"content-type": "application/json"},
            )
        reconciliation_calls.append(request.url.path)
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"completed",'
                '"created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00",'
                '"execution_result":{"draft_id":"draft-456"}}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)
    result = service.execute(approval_id)

    assert len(reconciliation_calls) == 1
    assert result.approval_id == approval_id
    assert result.status == "completed"
    assert result.execution_result == {"draft_id": "draft-456"}


def test_execute_triggers_reconciliation_on_null_response() -> None:
    """Execute with null body triggers reconciliation."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                text="null",
                request=request,
                headers={"content-type": "application/json"},
            )
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"failed","created_at":"2024-01-01T00:00:00",'
                '"updated_at":"2024-01-01T00:00:01","execution_error":"Tool failed"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    approval_id = "0123456789abcdef"
    client = _make_client_with_handler(handler)
    service = ApprovalService(client)
    result = service.execute(approval_id)

    assert result.status == "failed"
    assert result.execution_error == "Tool failed"


def test_execute_triggers_reconciliation_on_empty_object() -> None:
    """Execute with empty object body triggers reconciliation."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                text="{}",
                request=request,
                headers={"content-type": "application/json"},
            )
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"requires_reconciliation",'
                '"created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:01",'
                '"reconciliation_notes":"Verify provider state"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    approval_id = "0123456789abcdef"
    client = _make_client_with_handler(handler)
    service = ApprovalService(client)
    result = service.execute(approval_id)

    assert result.status == "requires_reconciliation"
    assert result.reconciliation_notes == "Verify provider state"


def test_execute_triggers_reconciliation_on_partial_object() -> None:
    """Execute with partial object body triggers reconciliation."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                text='{"id":"0123456789abcdef"}',
                request=request,
                headers={"content-type": "application/json"},
            )
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"completed",'
                '"created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:00"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    approval_id = "0123456789abcdef"
    client = _make_client_with_handler(handler)
    service = ApprovalService(client)
    result = service.execute(approval_id)

    assert result.approval_id == approval_id
    assert result.status == "completed"


def test_execute_reconciliation_auth_failure_propagates() -> None:
    """Execute with malformed body + reconciliation 401 propagates auth error."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200,
                text="[]",
                request=request,
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError) as exc_info:
        service.execute("0123456789abcdef")
    assert isinstance(exc_info.value, APIAuthenticationError)


def test_execute_reconciliation_failure_does_not_retry() -> None:
    """Execute with malformed body + reconciliation failure returns error, no retry."""
    approval_id = "0123456789abcdef"
    post_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            post_calls.append(request.url.path)
            return httpx.Response(
                200,
                text="[]",
                request=request,
                headers={"content-type": "application/json"},
            )
        # Reconciliation GET returns a status not in known_statuses
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{approval_id}"
        return httpx.Response(
            200,
            text=(
                '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
                '"arguments":{},"status":"unknown_status",'
                '"created_at":"2024-01-01T00:00:00","updated_at":"2024-01-01T00:00:01"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    client = _make_client_with_handler(handler)
    service = ApprovalService(client)

    with pytest.raises(ApprovalError):
        service.execute(approval_id)

    # Exactly one POST (no retry)
    assert post_calls == [f"/api/v1/approvals/{approval_id}/execute"]


__all__ = []
