"""HTTP tests for approval creation, retrieval, listing, and decisions."""

from __future__ import annotations

import asyncio
import re
from datetime import timedelta
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import AsyncClient

from app.api.schemas import ApprovalResponse
from app.approval.models import ApprovalRequest
from app.database.serialization import utc_now

ApprovalIdPattern = re.compile(r"^[0-9a-f]{16}$")

_RESPONSE_FIELDS = {
    "id",
    "tool_name",
    "arguments",
    "status",
    "created_at",
    "updated_at",
    "expires_at",
    "batch_id",
    "execution_result",
    "execution_error",
    "executed_at",
    "reconciliation_notes",
}


def _create_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tool_name": "create_note",
        "arguments": {"title": "Title", "body": "Body"},
    }
    payload.update(overrides)
    return payload


def _assert_error(response: Any, status_code: int, code: str) -> dict[str, Any]:
    assert response.status_code == status_code
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "details"}
    assert error["code"] == code
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["details"], dict)
    return cast(dict[str, Any], error)


def _assert_approval_response(body: dict[str, Any], *, status: str) -> None:
    assert set(body) == _RESPONSE_FIELDS
    assert ApprovalIdPattern.fullmatch(body["id"])
    assert body["tool_name"] == "create_note"
    assert body["status"] == status
    assert isinstance(body["arguments"], dict)


class TestApprovalCreateEndpoint:
    """Creation behavior, validation, trusted metadata, and persistence."""

    def test_create_returns_201_and_persists_pending_request(
        self,
        approval_client: TestClient,
    ) -> None:
        response = approval_client.post(
            "/api/v1/approvals",
            json=_create_payload(
                actor="requester",
                expires_at="2099-01-01T00:00:00Z",
                details={"source": "api"},
            ),
        )

        assert response.status_code == 201
        body = response.json()
        _assert_approval_response(body, status="pending")
        assert body["arguments"] == {"title": "Title", "body": "Body"}
        assert body["created_at"] == body["updated_at"]
        assert body["expires_at"].startswith("2099-01-01T00:00:00")
        assert body["execution_result"] is None
        assert body["execution_error"] is None
        assert body["executed_at"] is None
        assert body["reconciliation_notes"] is None

        approval_id = body["id"]
        fetched = approval_client.get(f"/api/v1/approvals/{approval_id}")
        assert fetched.status_code == 200
        assert fetched.json() == body

        pending = approval_client.get("/api/v1/approvals/pending")
        assert pending.status_code == 200
        pending_body = pending.json()
        assert pending_body["limit"] == 100
        assert pending_body["offset"] == 0
        assert pending_body["items"] == [body]

    def test_create_rejects_trusted_metadata_and_lifecycle_fields(
        self,
        approval_client: TestClient,
    ) -> None:
        forbidden_fields = {
            "permission": "read",
            "approval_requirement": "none",
            "status": "approved",
            "id": "0000000000000000",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "executed_at": "2026-01-01T00:00:00",
            "execution_result": {"spoofed": True},
        }
        for field, value in forbidden_fields.items():
            response = approval_client.post(
                "/api/v1/approvals",
                json=_create_payload(**{field: value}),
            )
            error = _assert_error(response, 422, "request_validation_error")
            assert error["details"]["errors"][0]["type"] == "extra_forbidden"
            assert field in error["details"]["errors"][0]["loc"]

        pending = approval_client.get("/api/v1/approvals/pending").json()
        assert pending["items"] == []

    def test_create_rejects_invalid_request_schemas(
        self,
        approval_client: TestClient,
    ) -> None:
        invalid_payloads: list[dict[str, Any]] = [
            {"arguments": {"title": "T", "body": "B"}},
            {"tool_name": "", "arguments": {}},
            {"tool_name": "   ", "arguments": {}},
            {"tool_name": "create_note", "arguments": ["not", "an", "object"]},
            {"tool_name": "create_note", "arguments": None},
            {"tool_name": "create_note", "actor": "   "},
            {"tool_name": "create_note", "expires_at": 1234567890},
            {"tool_name": "create_note", "expires_at": "not-a-datetime"},
            {"tool_name": "create_note", "details": ["not", "an", "object"]},
        ]
        for payload in invalid_payloads:
            response = approval_client.post("/api/v1/approvals", json=payload)
            _assert_error(response, 422, "request_validation_error")

        non_finite_payloads = [
            '{"tool_name": "create_note", "details": {"value": NaN}}',
            ('{"tool_name": "create_note", ' '"arguments": {"title": "T", "body": "B", "n": NaN}}'),
        ]
        for raw_body in non_finite_payloads:
            response = approval_client.post(
                "/api/v1/approvals",
                content=raw_body,
                headers={"content-type": "application/json"},
            )
            _assert_error(response, 422, "request_validation_error")

    def test_create_validates_tool_arguments_and_expiry(
        self,
        approval_client: TestClient,
    ) -> None:
        cases = [
            _create_payload(arguments={"title": "Only title"}),
            _create_payload(arguments={"title": "T", "body": "B", "extra": "nope"}),
            _create_payload(arguments={"title": 1, "body": "B"}),
            _create_payload(expires_at="2000-01-01T00:00:00"),
        ]
        for payload in cases:
            response = approval_client.post("/api/v1/approvals", json=payload)
            error = _assert_error(response, 422, "validation_error")
            assert error["details"]["tool_name"] == "create_note"

        assert approval_client.get("/api/v1/approvals/pending").json()["items"] == []

    def test_create_maps_unknown_tool_and_policy_violations(
        self,
        approval_client: TestClient,
    ) -> None:
        missing = approval_client.post(
            "/api/v1/approvals",
            json=_create_payload(tool_name="missing_tool"),
        )
        error = _assert_error(missing, 404, "tool_not_found")
        assert error["details"] == {"tool_name": "missing_tool"}

        auto_tool = approval_client.post(
            "/api/v1/approvals",
            json={
                "tool_name": "calculate",
                "arguments": {"expression": "1 + 1"},
            },
        )
        policy_error = _assert_error(auto_tool, 409, "tool_policy_error")
        assert policy_error["details"]["tool_name"] == "calculate"
        assert policy_error["details"]["reason"] == "approval_not_required"

        auto_none = approval_client.post(
            "/api/v1/approvals",
            json={"tool_name": "get_system_info", "arguments": {}},
        )
        assert auto_none.status_code == 409
        assert auto_none.json()["error"]["code"] == "tool_policy_error"

        assert approval_client.get("/api/v1/approvals/pending").json()["items"] == []

    def test_response_arguments_are_independent_from_domain_freeze(
        self,
        approval_client: TestClient,
    ) -> None:
        created = approval_client.post(
            "/api/v1/approvals",
            json=_create_payload(),
        )
        assert created.status_code == 201
        body = created.json()
        body["arguments"]["title"] = "mutated locally"
        assert created.json()["arguments"]["title"] == "Title"

        fetched = approval_client.get(f"/api/v1/approvals/{body['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["arguments"] == {"title": "Title", "body": "Body"}

    async def test_created_audit_event_keeps_trusted_permission_metadata(
        self,
        approval_app: FastAPI,
        approval_async_client: AsyncClient,
    ) -> None:
        response = await approval_async_client.post(
            "/api/v1/approvals",
            json=_create_payload(
                actor="requester",
                details={
                    "permission": "read",
                    "approval_requirement": "none",
                    "tool_name": "spoofed_tool",
                    "api_key": "super-secret-key",
                    "source": "api",
                },
            ),
        )
        assert response.status_code == 201
        approval_id = response.json()["id"]

        events = await approval_app.state.audit_repository.get_events_by_approval_id(approval_id)
        assert [event.event_type for event in events] == ["created"]
        details = events[0].details
        assert details["permission"] == "write"
        assert details["approval_requirement"] == "human"
        assert details["tool_name"] == "create_note"
        assert details["api_key"] == "[REDACTED]"
        assert details["source"] == "api"
        assert events[0].actor == "test-user-0000000000000001"
        assert events[0].previous_status is None
        assert events[0].new_status is not None
        assert events[0].new_status.value == "pending"


class TestApprovalRetrievalEndpoints:
    """Retrieval and pending listing behavior including pagination and expiry."""

    def test_get_missing_approval_returns_structured_404(
        self,
        approval_client: TestClient,
    ) -> None:
        response = approval_client.get("/api/v1/approvals/0000000000000000")
        error = _assert_error(response, 404, "approval_not_found")
        assert error["details"] == {"approval_id": "0000000000000000"}

        malformed = approval_client.get("/api/v1/approvals/not-an-id")
        error = _assert_error(malformed, 404, "approval_not_found")
        assert error["details"] == {"approval_id": "not-an-id"}

    def test_list_pending_orders_filters_and_paginates(
        self,
        approval_client: TestClient,
    ) -> None:
        created_ids: list[str] = []
        for index in range(4):
            response = approval_client.post(
                "/api/v1/approvals",
                json=_create_payload(
                    arguments={"title": f"Title {index}", "body": "Body"},
                ),
            )
            assert response.status_code == 201
            created_ids.append(response.json()["id"])

        approved_id = created_ids[1]
        rejected_id = created_ids[2]
        assert approval_client.post(f"/api/v1/approvals/{approved_id}/approve").status_code == 200
        assert approval_client.post(f"/api/v1/approvals/{rejected_id}/reject").status_code == 200

        all_pending = approval_client.get("/api/v1/approvals/pending")
        assert all_pending.status_code == 200
        items = all_pending.json()["items"]
        assert [item["id"] for item in items] == [created_ids[0], created_ids[3]]
        assert all(item["status"] == "pending" for item in items)
        assert items == sorted(items, key=lambda item: (item["created_at"], item["id"]))

        first = approval_client.get("/api/v1/approvals/pending?limit=1&offset=0")
        assert first.status_code == 200
        assert first.json()["limit"] == 1
        assert first.json()["offset"] == 0
        assert [item["id"] for item in first.json()["items"]] == [created_ids[0]]

        second = approval_client.get("/api/v1/approvals/pending?limit=1&offset=1")
        assert second.status_code == 200
        assert [item["id"] for item in second.json()["items"]] == [created_ids[3]]

        beyond = approval_client.get("/api/v1/approvals/pending?limit=10&offset=50")
        assert beyond.status_code == 200
        assert beyond.json()["items"] == []
        assert beyond.json()["limit"] == 10
        assert beyond.json()["offset"] == 50

    @pytest.mark.parametrize(
        "query",
        [
            "limit=0",
            "limit=-1",
            "limit=101",
            "limit=abc",
            "limit=1.5",
            "offset=-1",
            "offset=abc",
        ],
    )
    def test_list_pending_rejects_invalid_pagination(
        self,
        approval_client: TestClient,
        query: str,
    ) -> None:
        response = approval_client.get(f"/api/v1/approvals/pending?{query}")
        _assert_error(response, 422, "request_validation_error")

    async def test_list_pending_expires_due_requests_before_listing(
        self,
        approval_app: FastAPI,
        approval_async_client: AsyncClient,
    ) -> None:
        past = utc_now() - timedelta(minutes=10)
        due = await approval_app.state.approval_service.create(
            "create_note",
            {"title": "Due", "body": "Expired"},
            now=past,
            expires_at=past + timedelta(seconds=1),
            owner_id="test-user-0000000000000001",
        )
        current = await approval_app.state.approval_service.create(
            "create_note",
            {"title": "Current", "body": "Pending"},
            owner_id="test-user-0000000000000001",
        )

        response = await approval_async_client.get("/api/v1/approvals/pending")
        assert response.status_code == 200
        assert [item["id"] for item in response.json()["items"]] == [current.id]

        due_response = await approval_async_client.get(f"/api/v1/approvals/{due.id}")
        assert due_response.status_code == 200
        assert due_response.json()["status"] == "expired"

        events = await approval_app.state.audit_repository.get_events_by_approval_id(due.id)
        assert [event.event_type for event in events] == ["created", "expired"]


class TestApprovalDecisionEndpoints:
    """Approve and reject transitions, conflicts, expiry, and concurrency."""

    def test_approve_transitions_pending_request_and_records_audit_context(
        self,
        approval_client: TestClient,
    ) -> None:
        created = approval_client.post("/api/v1/approvals", json=_create_payload()).json()
        approval_id = created["id"]

        response = approval_client.post(
            f"/api/v1/approvals/{approval_id}/approve",
            json={"actor": "reviewer", "details": {"comment": "Looks good"}},
        )
        assert response.status_code == 200
        body = response.json()
        _assert_approval_response(body, status="approved")
        assert body["id"] == approval_id
        assert body["arguments"] == created["arguments"]
        assert body["updated_at"] >= created["updated_at"]
        assert body["executed_at"] is None

        repeated = approval_client.post(f"/api/v1/approvals/{approval_id}/approve")
        error = _assert_error(repeated, 409, "conflict")
        assert error["details"]["approval_id"] == approval_id
        assert error["details"]["current_status"] == "approved"

        approved = approval_client.post(f"/api/v1/approvals/{approval_id}/reject")
        error = _assert_error(approved, 409, "invalid_state_transition")
        assert error["details"] == {"from_status": "approved", "to_status": "rejected"}

        fetched = approval_client.get(f"/api/v1/approvals/{approval_id}")
        assert fetched.json()["status"] == "approved"

    def test_reject_transitions_pending_request_and_blocks_later_actions(
        self,
        approval_client: TestClient,
    ) -> None:
        created = approval_client.post("/api/v1/approvals", json=_create_payload()).json()
        approval_id = created["id"]

        response = approval_client.post(f"/api/v1/approvals/{approval_id}/reject")
        assert response.status_code == 200
        body = response.json()
        _assert_approval_response(body, status="rejected")
        assert body["execution_result"] is None
        assert body["executed_at"] is None

        repeated = approval_client.post(f"/api/v1/approvals/{approval_id}/reject")
        _assert_error(repeated, 409, "conflict")

        approve_after = approval_client.post(f"/api/v1/approvals/{approval_id}/approve")
        error = _assert_error(approve_after, 409, "invalid_state_transition")
        assert error["details"] == {"from_status": "rejected", "to_status": "approved"}

        execute_after = approval_client.post(f"/api/v1/approvals/{approval_id}/execute")
        error = _assert_error(execute_after, 409, "invalid_state_transition")
        assert error["details"] == {"from_status": "rejected", "to_status": "executing"}

        fetched = approval_client.get(f"/api/v1/approvals/{approval_id}")
        assert fetched.json()["status"] == "rejected"

    def test_approve_and_reject_missing_requests_return_404(
        self,
        approval_client: TestClient,
    ) -> None:
        approval_id = "abcdef0123456789"
        approve = approval_client.post(f"/api/v1/approvals/{approval_id}/approve")
        error = _assert_error(approve, 404, "approval_not_found")
        assert error["details"] == {"approval_id": approval_id}

        reject = approval_client.post(
            f"/api/v1/approvals/{approval_id}/reject",
            json={"actor": "reviewer"},
        )
        error = _assert_error(reject, 404, "approval_not_found")
        assert error["details"] == {"approval_id": approval_id}

    def test_decision_rejects_trusted_permission_fields(
        self,
        approval_client: TestClient,
    ) -> None:
        approval_id = approval_client.post(
            "/api/v1/approvals",
            json=_create_payload(),
        ).json()["id"]

        for endpoint in ("approve", "reject", "execute"):
            response = approval_client.post(
                f"/api/v1/approvals/{approval_id}/{endpoint}",
                json={"actor": "reviewer", "permission": "admin"},
            )
            error = _assert_error(response, 422, "request_validation_error")
            assert error["details"]["errors"][0]["type"] == "extra_forbidden"

        fetched = approval_client.get(f"/api/v1/approvals/{approval_id}")
        assert fetched.json()["status"] == "pending"

    async def test_approve_due_request_persists_expiry_and_returns_409(
        self,
        approval_app: FastAPI,
        approval_async_client: AsyncClient,
    ) -> None:
        past = utc_now() - timedelta(minutes=5)
        approval = await approval_app.state.approval_service.create(
            "create_note",
            {"title": "Expiring", "body": "Task"},
            now=past,
            expires_at=past + timedelta(seconds=1),
            owner_id="test-user-0000000000000001",
        )

        response = await approval_async_client.post(
            f"/api/v1/approvals/{approval.id}/approve",
            json={"actor": "reviewer"},
        )
        error = _assert_error(response, 409, "approval_expired")
        assert error["details"] == {
            "approval_id": approval.id,
            "current_status": "expired",
        }

        fetched = await approval_async_client.get(f"/api/v1/approvals/{approval.id}")
        assert fetched.json()["status"] == "expired"
        events = await approval_app.state.audit_repository.get_events_by_approval_id(approval.id)
        assert [event.event_type for event in events] == ["created", "expired"]

        again = await approval_async_client.post(
            f"/api/v1/approvals/{approval.id}/approve",
        )
        error = _assert_error(again, 409, "approval_expired")
        assert error["details"]["current_status"] == "expired"
        events_after = await approval_app.state.audit_repository.get_events_by_approval_id(
            approval.id
        )
        assert [event.event_type for event in events_after] == ["created", "expired"]

    async def test_reject_due_request_persists_expiry_and_returns_409(
        self,
        approval_app: FastAPI,
        approval_async_client: AsyncClient,
    ) -> None:
        past = utc_now() - timedelta(minutes=5)
        approval = await approval_app.state.approval_service.create(
            "create_note",
            {"title": "Expiring", "body": "Task"},
            now=past,
            expires_at=past + timedelta(seconds=1),
            owner_id="test-user-0000000000000001",
        )

        response = await approval_async_client.post(f"/api/v1/approvals/{approval.id}/reject")
        error = _assert_error(response, 409, "approval_expired")
        assert error["details"]["approval_id"] == approval.id

        fetched = await approval_async_client.get(f"/api/v1/approvals/{approval.id}")
        assert fetched.json()["status"] == "expired"

    async def test_concurrent_approve_calls_yield_one_success_and_one_conflict(
        self,
        approval_app: FastAPI,
        approval_async_client: AsyncClient,
    ) -> None:
        created = await approval_async_client.post(
            "/api/v1/approvals",
            json=_create_payload(),
        )
        approval_id = created.json()["id"]

        first, second = await asyncio.gather(
            approval_async_client.post(f"/api/v1/approvals/{approval_id}/approve"),
            approval_async_client.post(f"/api/v1/approvals/{approval_id}/approve"),
        )
        statuses = sorted([first.status_code, second.status_code])
        assert statuses == [200, 409]
        conflict = first if first.status_code == 409 else second
        assert conflict.json()["error"]["code"] == "conflict"

        fetched = await approval_async_client.get(f"/api/v1/approvals/{approval_id}")
        assert fetched.json()["status"] == "approved"
        events = await approval_app.state.audit_repository.get_events_by_approval_id(approval_id)
        assert [event.event_type for event in events] == ["created", "approved"]
        assert events[1].previous_status is not None
        assert events[1].previous_status.value == "pending"
        assert events[1].new_status is not None
        assert events[1].new_status.value == "approved"


class TestApprovalSchemaTransport:
    """Transport schemas stay separate from immutable domain arguments."""

    def test_response_copy_thaws_arguments_without_mutating_domain_state(self) -> None:
        approval = ApprovalRequest(
            tool_name="nested_tool",
            arguments={"nested": {"values": [1, 2]}},
        )

        response = ApprovalResponse.from_domain(approval)
        assert response.arguments == {"nested": {"values": [1, 2]}}

        nested = response.arguments["nested"]
        assert isinstance(nested, dict)
        values = nested["values"]
        assert isinstance(values, list)
        values.append(3)

        persisted_nested = approval.arguments["nested"]
        assert list(persisted_nested["values"]) == [1, 2]
        with pytest.raises(TypeError):
            approval.arguments["other"] = "mutated"  # type: ignore[index]
        assert response.model_dump(mode="json")["arguments"] == {"nested": {"values": [1, 2, 3]}}
