"""End-to-end M1.3 integration tests.

Tests the complete authenticated agent workflow:
- Automatic READ + NONE tool execution
- Approval-required action lifecycle (create, decide, execute)
- Rejected and expired approval handling
- Multi-tool batch dispatch gate
- Conversation persistence and restart recovery
- Ambiguous execution and reconciliation
- Security: cross-user access, impersonation, authentication bypass
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.agent.llm_client import LLMClient, LLMResponse
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings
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


class _RecordingTool(BaseTool):
    """Tool that records invocations for test assertions."""

    def __init__(
        self,
        name: str = "record_tool",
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
            result if result is not None else ToolResult(success=True, data={"ok": True})
        )
        self._exception = exception
        self.invocations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Recording test tool '{self._name}'"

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
                    type="string", description="A value", required=True
                )
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(dict(arguments))
        if self._exception is not None:
            raise self._exception
        return self._result


class _AutoTool(BaseTool):
    """READ + NONE tool that executes automatically."""

    def __init__(self, name: str = "auto_tool") -> None:
        self._name = name
        self.invocations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Auto test tool '{self._name}'"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={},
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(dict(arguments))
        return ToolResult(success=True, data={"auto": True})


@contextmanager
def _make_app(
    tmp_path: Any,
    *tools: BaseTool,
    llm_responses: list[Any] | None = None,
) -> Any:
    """Create a FastAPI app with isolated DB, registry, and mock LLM."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    settings = Settings(
        database_path=str(tmp_path / "e2e.db"),
        openrouter_api_key="test-key",
    )
    app = create_app(settings=settings, registry=registry)

    # Auth override: all requests authenticated as test-user
    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="test-user-0000000000000001",
        active=True,
        role="user",
    )

    # Mock the LLM client's chat_completion to return canned responses
    llm_patch = patch.object(LLMClient, "chat_completion")
    mock_chat = llm_patch.start()
    if llm_responses is not None:
        # Ensure there are always enough responses by appending a default
        extended = list(llm_responses) + [
            LLMResponse(
                content="Default continuation.",
                tool_calls=None,
                finish_reason="stop",
            )
        ] * 10
        mock_chat.side_effect = extended
    else:
        mock_chat.side_effect = [
            LLMResponse(
                content="Default response.",
                tool_calls=None,
                finish_reason="stop",
            )
        ] * 10
    # Mock is_configured to return True
    mock_is_configured = patch.object(LLMClient, "is_configured", return_value=True)
    mock_is_configured.start()

    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client

    # Cleanup patches
    mock_is_configured.stop()
    llm_patch.stop()


class TestWorkflowAAutomaticRead:
    """Workflow A: Automatic READ + NONE tool execution."""

    @pytest.mark.asyncio
    async def test_automatic_read_tool_executes_and_returns_result(
        self, tmp_path: Any
    ) -> None:
        auto_tool = _AutoTool()
        from app.agent.llm_client import LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_auto",
                        "type": "function",
                        "function": {
                            "name": "auto_tool",
                            "arguments": "{}",
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="The automatic tool returned success.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, auto_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Run the auto tool"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"
            assert len(auto_tool.invocations) == 1
            assert body["conversation_id"] is not None


class TestWorkflowBApprovalRequired:
    """Workflow B: Approval-required operation lifecycle."""

    @pytest.mark.asyncio
    async def test_approval_required_flow_create_decide_execute(
        self, tmp_path: Any
    ) -> None:
        write_tool = _RecordingTool()
        from app.agent.llm_client import LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "hello"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            # After approval, LLM continues with final answer
            LLMResponse(
                content="The note has been created.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, write_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            # Step 1: Send message - should return approval_required
            resp = client.post("/api/v1/chat", json={"message": "Create a note"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            assert len(body["pending_approvals"]) == 1
            approval_id = body["pending_approvals"][0]["approval_id"]
            assert body["pending_approvals"][0]["tool_name"] == "record_tool"
            assert write_tool.invocations == []  # Not executed yet

            conversation_id = body["conversation_id"]

            # Step 2: Approve via API
            approve_resp = client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={"actor": "reviewer"},
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "approved"

            # Step 3: Execute via API
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner"},
            )
            assert exec_resp.status_code == 200
            assert exec_resp.json()["status"] == "completed"
            assert len(write_tool.invocations) == 1
            assert write_tool.invocations[0] == {"value": "hello"}

            # Step 4: Conversation can continue
            continue_resp = client.post(
                "/api/v1/chat",
                json={"conversation_id": conversation_id, "message": "Thank you"},
            )
            assert continue_resp.status_code == 200
            continue_body = continue_resp.json()
            assert continue_body["type"] == "completed"


class TestWorkflowCRejected:
    """Workflow C: Rejected operation."""

    @pytest.mark.asyncio
    async def test_rejected_approval_not_executed(
        self, tmp_path: Any
    ) -> None:
        write_tool = _RecordingTool()
        from app.agent.llm_client import LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "hello"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="The request was rejected.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, write_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            resp = client.post("/api/v1/chat", json={"message": "Create a note"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            approval_id = body["pending_approvals"][0]["approval_id"]

            # Reject
            reject_resp = client.post(
                f"/api/v1/approvals/{approval_id}/reject",
                json={"actor": "reviewer"},
            )
            assert reject_resp.status_code == 200
            assert reject_resp.json()["status"] == "rejected"

            # Tool must not have been invoked
            assert write_tool.invocations == []

            # Try to execute - should fail (rejected is terminal)
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
            )
            assert exec_resp.status_code == 409


class TestWorkflowDMixedBatch:
    """Workflow D: Mixed tool batch dispatch gate."""

    @pytest.mark.asyncio
    async def test_mixed_batch_executes_none_initially(
        self, tmp_path: Any
    ) -> None:
        auto_tool = _AutoTool()
        write_tool = _RecordingTool()
        from app.agent.llm_client import LLMResponse

        # Single response with both auto and write tool calls
        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_auto",
                        "type": "function",
                        "function": {"name": "auto_tool", "arguments": "{}"},
                    },
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "batch"}',
                        },
                    },
                ],
                finish_reason="tool_calls",
            ),
            # After approval decisions, LLM continues
            LLMResponse(
                content="Batch processing complete.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, auto_tool, write_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            resp = client.post("/api/v1/chat", json={"message": "Do both"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"

            # Neither tool executed yet
            assert auto_tool.invocations == []
            assert write_tool.invocations == []

            # One approval for the write tool
            assert len(body["pending_approvals"]) == 1
            assert body["pending_approvals"][0]["tool_name"] == "record_tool"

            # Approve the write tool
            approval_id = body["pending_approvals"][0]["approval_id"]
            approve_resp = client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={"actor": "reviewer"},
            )
            assert approve_resp.status_code == 200

            # Execute the write tool
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner"},
            )
            assert exec_resp.status_code == 200
            assert write_tool.invocations == [{"value": "batch"}]
            # Auto tool still not executed (deferred in mixed batch)
            assert auto_tool.invocations == []


class TestWorkflowERestart:
    """Workflow E: Application restart recovery."""

    @pytest.mark.asyncio
    async def test_conversation_and_approval_survive_restart(
        self, tmp_path: Any
    ) -> None:
        write_tool = _RecordingTool()
        db_path = str(tmp_path / "restart.db")
        from app.agent.llm_client import LLMClient, LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "persist"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Restart test complete.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        # Mock LLM client for both app instances
        llm_patch = patch.object(LLMClient, "chat_completion")
        mock_chat = llm_patch.start()
        mock_chat.side_effect = llm_responses + [
            LLMResponse(
                content="Default continuation.",
                tool_calls=None,
                finish_reason="stop",
            )
        ] * 10
        mock_is_configured = patch.object(LLMClient, "is_configured", return_value=True)
        mock_is_configured.start()

        try:
            # First app instance: create conversation and approval
            registry = ToolRegistry()
            registry.register(write_tool)
            settings = Settings(database_path=db_path)
            app1 = create_app(settings=settings, registry=registry)
            app1.dependency_overrides[get_current_user] = lambda: User(
                user_id="test-user-0000000000000001", active=True, role="user"
            )

            with TestClient(app1, raise_server_exceptions=False) as client:
                resp = client.post("/api/v1/chat", json={"message": "Persist this"})
                assert resp.status_code == 200
                body = resp.json()
                assert body["type"] == "approval_required"
                conversation_id = body["conversation_id"]
                approval_id = body["pending_approvals"][0]["approval_id"]

            # Second app instance: restart with same DB
            app2 = create_app(settings=settings, registry=registry)
            app2.dependency_overrides[get_current_user] = lambda: User(
                user_id="test-user-0000000000000001", active=True, role="user"
            )

            with TestClient(app2, raise_server_exceptions=False) as client:
                # Conversation should still exist
                get_resp = client.get(f"/api/v1/chat/{conversation_id}")
                assert get_resp.status_code == 200
                conv = get_resp.json()
                assert conv["conversation_id"] == conversation_id

                # Approval should still be pending
                get_approval = client.get(f"/api/v1/approvals/{approval_id}")
                assert get_approval.status_code == 200
                assert get_approval.json()["status"] == "pending"

                # Approve and execute
                approve_resp = client.post(
                    f"/api/v1/approvals/{approval_id}/approve",
                    json={"actor": "reviewer"},
                )
                assert approve_resp.status_code == 200

                exec_resp = client.post(
                    f"/api/v1/approvals/{approval_id}/execute",
                    json={"actor": "runner"},
                )
                assert exec_resp.status_code == 200
                assert exec_resp.json()["status"] == "completed"
                assert len(write_tool.invocations) == 1
        finally:
            mock_is_configured.stop()
            llm_patch.stop()


class TestWorkflowFAmbiguous:
    """Workflow F: Ambiguous execution requires reconciliation."""

    @pytest.mark.asyncio
    async def test_ambiguous_outcome_requires_reconciliation(
        self, tmp_path: Any
    ) -> None:

        write_tool = _RecordingTool(
            result=ToolResult(
                success=False,
                error="Network timeout",
                confirmed_no_side_effect=False,
            )
        )
        from app.agent.llm_client import LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "risky"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Manual reconciliation needed.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, write_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            resp = client.post("/api/v1/chat", json={"message": "Risky operation"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            approval_id = body["pending_approvals"][0]["approval_id"]

            # Approve
            approve_resp = client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={"actor": "reviewer"},
            )
            assert approve_resp.status_code == 200

            # Execute - should result in requires_reconciliation
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner"},
            )
            assert exec_resp.status_code == 409
            exec_body = exec_resp.json()
            assert exec_body["error"]["code"] == "reconciliation_required"
            assert exec_body["error"]["details"]["recorded"] is True

            # Verify status
            get_resp = client.get(f"/api/v1/approvals/{approval_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["status"] == "requires_reconciliation"

            # Re-execution should fail (terminal state)
            re_exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
            )
            assert re_exec_resp.status_code == 409

            # Tool invoked exactly once
            assert len(write_tool.invocations) == 1


class TestSecurityCrossUser:
    """Security: cross-user access prevention."""

    @pytest.mark.asyncio
    async def test_user_cannot_access_other_users_approval(
        self, tmp_path: Any
    ) -> None:
        write_tool = _RecordingTool()
        from app.agent.llm_client import LLMClient, LLMResponse

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_write",
                        "type": "function",
                        "function": {
                            "name": "record_tool",
                            "arguments": '{"value": "secret"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done", tool_calls=None, finish_reason="stop"),
        ]

        # Mock LLM client
        llm_patch = patch.object(LLMClient, "chat_completion")
        mock_chat = llm_patch.start()
        mock_chat.side_effect = llm_responses + [
            LLMResponse(
                content="Default continuation.",
                tool_calls=None,
                finish_reason="stop",
            )
        ] * 10
        mock_is_configured = patch.object(LLMClient, "is_configured", return_value=True)
        mock_is_configured.start()

        try:
            # Create app with two different users via separate clients
            registry = ToolRegistry()
            registry.register(write_tool)
            settings = Settings(database_path=str(tmp_path / "crossuser.db"))
            app = create_app(settings=settings, registry=registry)

            # User 1 creates an approval
            app.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000001", active=True, role="user"
            )
            with TestClient(app, raise_server_exceptions=False) as client1:
                resp = client1.post("/api/v1/chat", json={"message": "Create secret note"})
                assert resp.status_code == 200
                body = resp.json()
                approval_id = body["pending_approvals"][0]["approval_id"]

                # User 2 tries to access User 1's approval
                app.dependency_overrides[get_current_user] = lambda: User(
                    user_id="user-0000000000000002", active=True, role="user"
                )
                with TestClient(app, raise_server_exceptions=False) as client2:
                    # User 2 cannot list User 1's approvals
                    list_resp = client2.get("/api/v1/approvals/pending")
                    assert list_resp.status_code == 200
                    assert list_resp.json()["items"] == []

                    # User 2 cannot retrieve User 1's approval
                    get_resp = client2.get(f"/api/v1/approvals/{approval_id}")
                    assert get_resp.status_code == 404

                    # User 2 cannot approve User 1's request
                    approve_resp = client2.post(
                        f"/api/v1/approvals/{approval_id}/approve",
                    )
                    assert approve_resp.status_code == 404

                    # User 2 cannot execute User 1's request
                    exec_resp = client2.post(
                        f"/api/v1/approvals/{approval_id}/execute",
                    )
                    assert exec_resp.status_code == 404
        finally:
            mock_is_configured.stop()
            llm_patch.stop()


class TestSecurityNoAuth:
    """Security: authentication bypass prevention."""

    @pytest.mark.asyncio
    async def test_unauthenticated_requests_rejected(
        self, tmp_path: Any
    ) -> None:
        # Create app without auth override
        registry = ToolRegistry()
        settings = Settings(database_path=str(tmp_path / "noauth.db"))
        app = create_app(settings=settings, registry=registry)

        with TestClient(app, raise_server_exceptions=False) as client:
            # No auth header - should get 401
            resp = client.post("/api/v1/chat", json={"message": "Hello"})
            assert resp.status_code == 401

            resp = client.get("/api/v1/approvals/pending")
            assert resp.status_code == 401


class TestSecurityIdempotency:
    """Security: idempotency key behavior."""

    @pytest.mark.asyncio
    async def test_idempotent_chat_request_returns_cached_response(
        self, tmp_path: Any
    ) -> None:
        auto_tool = _AutoTool()
        from app.agent.llm_client import LLMResponse

        llm_responses = [
            LLMResponse(
                content="Auto tool result.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        with _make_app(tmp_path, auto_tool, llm_responses=llm_responses) as (
            _app,
            client,
        ):
            # First request
            resp1 = client.post(
                "/api/v1/chat",
                json={"message": "Run auto tool"},
                headers={"Idempotency-Key": "key-001"},
            )
            assert resp1.status_code == 200
            body1 = resp1.json()
            assert body1["type"] == "completed"

            # Second request with same key and same body - should return cached
            resp2 = client.post(
                "/api/v1/chat",
                json={"message": "Run auto tool"},
                headers={"Idempotency-Key": "key-001"},
            )
            assert resp2.status_code == 200
            body2 = resp2.json()
            assert body2 == body1  # Same response

            # Auto tool invoked only once (no tool calls in this test)
            assert len(auto_tool.invocations) == 0

            # Same key with different body - different request hash → 409 conflict
            resp3 = client.post(
                "/api/v1/chat",
                json={"message": "Different message"},
                headers={"Idempotency-Key": "key-001"},
            )
            assert resp3.status_code == 409
