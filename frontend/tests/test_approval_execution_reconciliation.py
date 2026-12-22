"""Regression tests for ambiguous approval execution responses."""

from __future__ import annotations

import httpx
import pytest

from services.api_client import APIAuthenticationError, APIClient
from services.approval_service import ApprovalError, ApprovalService


APPROVAL_ID = "0123456789abcdef"


def _service(handler: object) -> ApprovalService:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    client = APIClient(base_url="http://mock-backend", transport=transport)
    return ApprovalService(client)


def _persisted_approval(status: str, extra: str = "") -> str:
    return (
        '{"id":"0123456789abcdef","tool_name":"create_email_draft",'
        '"arguments":{},"status":"' + status + '",'
        '"created_at":"2024-01-01T00:00:00",'
        '"updated_at":"2024-01-01T00:00:01"' + extra + "}"
    )


def test_malformed_2xx_execute_response_reconciles_completed() -> None:
    """A malformed successful response returns the persisted completed result."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, text="not-json", request=request)
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/approvals/{APPROVAL_ID}"
        return httpx.Response(
            200,
            text=_persisted_approval(
                "completed", ',"execution_result":{"draft_id":"draft-456"}'
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    result = _service(handler).execute(APPROVAL_ID)

    assert result.approval_id == APPROVAL_ID
    assert result.status == "completed"
    assert result.execution_result == {"draft_id": "draft-456"}


def test_malformed_2xx_execute_response_reconciles_manual_review() -> None:
    """A malformed successful response preserves the reconciliation state."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, text="not-json", request=request)
        return httpx.Response(
            200,
            text=_persisted_approval(
                "requires_reconciliation",
                ',"execution_error":"Provider outcome uncertain",'
                '"reconciliation_notes":"Verify provider state"',
            ),
            request=request,
            headers={"content-type": "application/json"},
        )

    result = _service(handler).execute(APPROVAL_ID)

    assert result.status == "requires_reconciliation"
    assert result.execution_error == "Provider outcome uncertain"
    assert result.reconciliation_notes == "Verify provider state"


def test_malformed_2xx_execute_response_propagates_reconciliation_401() -> None:
    """A 401 on the follow-up read remains an authentication error."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, text="not-json", request=request)
        return httpx.Response(
            401,
            text='{"error":{"code":"authentication_error","message":"Invalid token"}}',
            request=request,
        )

    with pytest.raises(ApprovalError) as exc_info:
        _service(handler).execute(APPROVAL_ID)

    assert isinstance(exc_info.value, APIAuthenticationError)
