"""HTTP execution tests covering claims, failures, reconciliation, and expiry."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.exceptions import ConfirmedNoSideEffectError
from app.database.exceptions import PersistenceError
from app.database.serialization import utc_now
from app.main import create_app
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)
from app.tools.registry import ToolRegistry


class ScriptedTool(BaseTool):
    """Test tool that records invocations and returns or raises scripted outcomes."""

    def __init__(
        self,
        name: str = "write_record",
        *,
        permission: ToolPermission = ToolPermission.WRITE,
        approval: ToolApproval = ToolApproval.HUMAN,
        result: ToolResult | None = None,
        exception: BaseException | None = None,
    ) -> None:
        self._name = name
        self._permission = permission
        self._approval = approval
        self._result = (
            result
            if result is not None
            else ToolResult(success=True, data={"stored": True, "id": "record-1"})
        )
        self._exception = exception
        self.invocations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Scripted test tool '{self._name}'"

    @property
    def permission(self) -> ToolPermission:
        return self._permission

    @property
    def approval(self) -> ToolApproval:
        return self._approval

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "value": ToolArgumentSchema(
                    type="string",
                    description="Required value to record",
                    required=True,
                ),
                "tags": ToolArgumentSchema(
                    type="array",
                    description="Optional list of tags",
                    items=ToolArgumentSchema(type="string", description="Tag value"),
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(arguments)
        if self._exception is not None:
            raise self._exception
        return self._result


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tool_name": "write_record",
        "arguments": {"value": "hello", "tags": ["one", "two"]},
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
    return cast(dict[str, Any], error)


def _create_and_approve(
    client: TestClient,
    *,
    expected_tool: str = "write_record",
) -> str:
    created = client.post("/api/v1/approvals", json=_payload())
    assert created.status_code == 201
    approval_id = created.json()["id"]
    approved = client.post(
        f"/api/v1/approvals/{approval_id}/approve",
        json={"actor": "reviewer"},
    )
    assert approved.status_code == 200
    assert approved.json()["tool_name"] == expected_tool
    assert approved.json()["status"] == "approved"
    return str(approval_id)


@contextmanager
def _sync_api(tmp_path: Path, *tools: BaseTool) -> Iterator[tuple[FastAPI, TestClient]]:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    settings = Settings(database_path=str(tmp_path / "execution-api.db"))
    app = create_app(settings=settings, registry=registry)
    from app.auth.dependency import get_current_user
    from app.auth.models import User

    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="test-user-0000000000000001",
        active=True,
        role="user",
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client


@asynccontextmanager
async def _async_api(
    tmp_path: Path,
    *tools: BaseTool,
) -> AsyncIterator[tuple[FastAPI, AsyncClient]]:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    settings = Settings(database_path=str(tmp_path / "execution-api.db"))
    app = create_app(settings=settings, registry=registry)
    from app.auth.dependency import get_current_user
    from app.auth.models import User

    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="test-user-0000000000000001",
        active=True,
        role="user",
    )
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield app, client


class TestExecutionEndpoint:
    """Approved execution, claim semantics, and error mapping."""

    def test_execute_approved_request_completes_once(self, tmp_path: Path) -> None:
        tool = ScriptedTool()
        with _sync_api(tmp_path, tool) as (app, client):
            approval_id = _create_and_approve(client)
            assert tool.invocations == []

            response = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner", "details": {"channel": "api"}},
            )
            assert response.status_code == 200
            body = response.json()
            assert set(body) == {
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
            assert body["id"] == approval_id
            assert body["status"] == "completed"
            assert body["arguments"] == {"value": "hello", "tags": ["one", "two"]}
            assert body["execution_result"] == {"stored": True, "id": "record-1"}
            assert body["execution_error"] is None
            assert body["reconciliation_notes"] is None
            assert body["executed_at"] is not None
            assert body["updated_at"] >= body["executed_at"]

            test_tool = app.state.tool_registry.get("write_record")
            assert test_tool is tool
            assert tool.invocations == [{"value": "hello", "tags": ["one", "two"]}]

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            assert fetched.status_code == 200
            assert fetched.json() == body

            repeated = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(repeated, 409, "invalid_state_transition")
            assert error["details"] == {
                "from_status": "completed",
                "to_status": "executing",
            }
            assert tool.invocations == [{"value": "hello", "tags": ["one", "two"]}]

    def test_execute_pending_request_returns_409_without_claim(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool()
        with _sync_api(tmp_path, tool) as (_app, client):
            created = client.post("/api/v1/approvals", json=_payload())
            assert created.status_code == 201
            approval_id = created.json()["id"]

            response = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(response, 409, "invalid_state_transition")
            assert error["details"] == {
                "from_status": "pending",
                "to_status": "executing",
            }
            assert tool.invocations == []

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            assert fetched.status_code == 200
            body = fetched.json()
            assert body["status"] == "pending"
            assert body["executed_at"] is None
            assert body["execution_result"] is None

    def test_execute_missing_request_returns_404(self, tmp_path: Path) -> None:
        tool = ScriptedTool()
        with _sync_api(tmp_path, tool) as (_app, client):
            response = client.post("/api/v1/approvals/0000000000000000/execute")
            error = _assert_error(response, 404, "approval_not_found")
            assert error["details"] == {"approval_id": "0000000000000000"}
            assert tool.invocations == []

    def test_execute_confirmed_failure_persists_failed_and_sanitizes_error(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool(
            exception=ConfirmedNoSideEffectError(
                "password=topsecret-value",
                "write_record",
            )
        )
        with _sync_api(tmp_path, tool) as (_app, client):
            approval_id = _create_and_approve(client)

            response = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(response, 409, "execution_failed")
            assert "topsecret-value" not in response.text
            assert error["details"] == {
                "approval_id": approval_id,
                "tool_name": "write_record",
            }

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            assert fetched.status_code == 200
            body = fetched.json()
            assert body["status"] == "failed"
            assert body["execution_result"] is None
            assert body["execution_error"] is not None
            assert "topsecret-value" not in body["execution_error"]
            assert "[REDACTED]" in body["execution_error"]
            assert body["executed_at"] is not None
            assert body["reconciliation_notes"] is None
            assert len(tool.invocations) == 1

            repeated = client.post(f"/api/v1/approvals/{approval_id}/execute")
            _assert_error(repeated, 409, "invalid_state_transition")
            assert len(tool.invocations) == 1

    def test_execute_ambiguous_result_requires_recorded_reconciliation(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool(
            result=ToolResult(
                success=False,
                error="token=topsecret-token",
                confirmed_no_side_effect=False,
            )
        )
        with _sync_api(tmp_path, tool) as (_app, client):
            approval_id = _create_and_approve(client)

            response = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(response, 409, "reconciliation_required")
            assert error["details"] == {
                "approval_id": approval_id,
                "recorded": True,
                "tool_name": "write_record",
            }
            assert "topsecret-token" not in response.text

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            assert fetched.status_code == 200
            body = fetched.json()
            assert body["status"] == "requires_reconciliation"
            assert body["execution_result"] is None
            assert body["execution_error"] is not None
            assert "topsecret-token" not in body["execution_error"]
            assert "[REDACTED]" in body["execution_error"]
            assert body["reconciliation_notes"] is not None
            assert body["executed_at"] is not None
            assert len(tool.invocations) == 1

            repeated = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(repeated, 409, "invalid_state_transition")
            assert error["details"]["from_status"] == "requires_reconciliation"
            assert len(tool.invocations) == 1

    def test_execute_unexpected_tool_exception_hides_exception_text(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool(
            exception=RuntimeError("internal-secret password=hidden-value traceback")
        )
        with _sync_api(tmp_path, tool) as (_app, client):
            approval_id = _create_and_approve(client)

            response = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(response, 409, "reconciliation_required")
            assert error["details"]["recorded"] is True
            assert "internal-secret" not in response.text
            assert "hidden-value" not in response.text
            assert "Traceback" not in response.text

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            body = fetched.json()
            assert body["status"] == "requires_reconciliation"
            assert body["execution_error"] is not None
            assert "RuntimeError" in body["execution_error"]
            assert "internal-secret" not in body["execution_error"]
            assert "hidden-value" not in body["execution_error"]
            assert len(tool.invocations) == 1

    def test_execute_unrecorded_reconciliation_returns_500_without_details(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool = ScriptedTool(
            result=ToolResult(
                success=False,
                error="password=topsecret-password",
                confirmed_no_side_effect=False,
            )
        )
        with _sync_api(tmp_path, tool) as (app, client):
            approval_id = _create_and_approve(client)

            async def _fail_reconciliation(
                approval_id: str,
                *,
                error: str | None = None,
                notes: str | None = None,
                actor: str | None = None,
                now: datetime | None = None,
                details: Mapping[str, Any] | None = None,
            ) -> Any:
                raise PersistenceError("sqlite3 secret-db-path: topsecret-password")

            monkeypatch.setattr(
                app.state.execution_repository,
                "requires_reconciliation",
                _fail_reconciliation,
            )

            response = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(response, 500, "reconciliation_required")
            assert error["message"] == (
                "Tool execution outcome is uncertain and reconciliation could not be persisted"
            )
            assert error["details"] == {
                "approval_id": approval_id,
                "recorded": False,
                "tool_name": "write_record",
            }
            assert "sqlite3" not in response.text
            assert "secret-db-path" not in response.text
            assert "topsecret-password" not in response.text
            assert "PersistenceError" not in response.text
            assert "Traceback" not in response.text
            assert len(tool.invocations) == 1

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            body = fetched.json()
            assert body["status"] == "executing"
            assert body["execution_error"] is None
            assert body["executed_at"] is not None

            repeated = client.post(f"/api/v1/approvals/{approval_id}/execute")
            conflict = _assert_error(repeated, 409, "conflict")
            assert conflict["details"]["current_status"] == "executing"
            assert len(tool.invocations) == 1

    def test_execute_rechecks_registry_after_approval(self, tmp_path: Path) -> None:
        removed_tool = ScriptedTool()
        with _sync_api(tmp_path, removed_tool) as (app, client):
            approval_id = _create_and_approve(client)

            app.state.tool_registry.unregister("write_record")
            missing = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(missing, 404, "tool_not_found")
            assert error["details"] == {"tool_name": "write_record"}
            assert removed_tool.invocations == []

            replacement = ScriptedTool(
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
            )
            app.state.tool_registry.register(replacement)
            policy = client.post(f"/api/v1/approvals/{approval_id}/execute")
            error = _assert_error(policy, 409, "tool_policy_error")
            assert error["details"]["reason"] == "policy_changed"
            assert replacement.invocations == []

            fetched = client.get(f"/api/v1/approvals/{approval_id}")
            assert fetched.json()["status"] == "approved"
            assert fetched.json()["executed_at"] is None


class TestExecutionExpiryAndAudit:
    """Async expiry behavior and audit actor propagation through routes."""

    async def test_execute_expired_pending_and_approved_requests(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool()
        async with _async_api(tmp_path, tool) as (app, client):
            past = utc_now() - timedelta(minutes=5)
            pending_due = await app.state.approval_service.create(
                "write_record",
                {"value": "pending"},
                now=past,
                expires_at=past + timedelta(seconds=1),
                owner_id="test-user-0000000000000001",
            )
            approved_due = await app.state.approval_service.create(
                "write_record",
                {"value": "approved"},
                now=past,
                expires_at=past + timedelta(seconds=3),
                owner_id="test-user-0000000000000001",
            )
            await app.state.approval_service.approve(
                approved_due.id,
                actor="reviewer",
                owner_id="test-user-0000000000000001",
                now=past + timedelta(seconds=1),
            )

            pending_response = await client.post(f"/api/v1/approvals/{pending_due.id}/execute")
            error = _assert_error(pending_response, 409, "approval_expired")
            assert error["details"] == {
                "approval_id": pending_due.id,
                "current_status": "expired",
            }

            approved_response = await client.post(f"/api/v1/approvals/{approved_due.id}/execute")
            error = _assert_error(approved_response, 409, "approval_expired")
            assert error["details"] == {
                "approval_id": approved_due.id,
                "current_status": "expired",
            }

            assert tool.invocations == []
            for approval_id in (pending_due.id, approved_due.id):
                fetched = await client.get(f"/api/v1/approvals/{approval_id}")
                assert fetched.status_code == 200
                assert fetched.json()["status"] == "expired"
                assert fetched.json()["executed_at"] is None

            pending_events = await app.state.audit_repository.get_events_by_approval_id(
                pending_due.id
            )
            assert [event.event_type for event in pending_events] == ["created", "expired"]
            approved_events = await app.state.audit_repository.get_events_by_approval_id(
                approved_due.id
            )
            assert [event.event_type for event in approved_events] == [
                "created",
                "approved",
                "expired",
            ]

    async def test_successful_execution_propagates_actor_and_details_to_audit(
        self,
        tmp_path: Path,
    ) -> None:
        tool = ScriptedTool()
        async with _async_api(tmp_path, tool) as (app, client):
            created = await client.post(
                "/api/v1/approvals",
                json=_payload(
                    actor="requester",
                    details={"source": "inbox"},
                ),
            )
            assert created.status_code == 201
            approval_id = created.json()["id"]

            approved = await client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={
                    "actor": "reviewer",
                    "details": {"comment": "Approved", "token": "review-secret"},
                },
            )
            assert approved.status_code == 200

            executed = await client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={
                    "actor": "runner",
                    "details": {"channel": "api", "api_key": "execute-secret"},
                },
            )
            assert executed.status_code == 200
            assert executed.json()["status"] == "completed"

            events = await app.state.audit_repository.get_events_by_approval_id(approval_id)
            assert [event.event_type for event in events] == [
                "created",
                "approved",
                "execution_claimed",
                "completed",
            ]
            assert [event.actor for event in events] == [
                "test-user-0000000000000001",
                "test-user-0000000000000001",
                "test-user-0000000000000001",
                "test-user-0000000000000001",
            ]
            assert events[0].details["source"] == "inbox"
            assert events[1].details["comment"] == "Approved"
            assert events[1].details["token"] == "[REDACTED]"
            assert events[2].details["channel"] == "api"
            assert events[2].details["api_key"] == "[REDACTED]"
            assert events[2].previous_status is not None
            assert events[2].previous_status.value == "approved"
            assert events[2].new_status is not None
            assert events[2].new_status.value == "executing"
            assert events[3].details["channel"] == "api"
            assert events[3].new_status is not None
            assert events[3].new_status.value == "completed"
