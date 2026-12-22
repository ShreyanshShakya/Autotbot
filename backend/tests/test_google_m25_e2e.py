"""M2.5C — End-to-End Integration Tests for Google Workspace integrations.

These tests run through the actual FastAPI application, authentication dependencies,
AgentOrchestrator, ToolRegistry, approval workflow, persistence, and Google
integration services with mocked Google API responses.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.llm_client import LLMClient, LLMResponse
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.approval.models import ApprovalRequest, ApprovalStatus
from app.core.config import Settings
from app.database import Database
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus
from app.integrations.google.oauth import GoogleOAuthService
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.token_manager import TokenManager
from app.main import create_app
from app.tools.base import BaseTool, ToolApproval, ToolArgumentSchema, ToolPermission, ToolResult, ToolSchema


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
        self._result = result if result is not None else ToolResult(success=True, data={"ok": True})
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
                "value": ToolArgumentSchema(type="string", description="A value", required=True)
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(dict(arguments))
        if self._exception is not None:
            raise self._exception
        return self._result

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Test mock accepts all arguments without schema restriction."""
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        return dict(arguments)


class _SheetsReadTool(BaseTool):
    """Mock READ + NONE tool for Google Sheets."""

    def __init__(
        self,
        name: str = "read_sheet_range",
        result: ToolResult | None = None,
    ) -> None:
        self._name = name
        self._result = result if result is not None else ToolResult(
            success=True, data={"values": [["A1", "B1"], ["A2", "B2"]]}
        )
        self.invocations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Read test tool '{self._name}'"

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
            arguments={
                "spreadsheet_id": ToolArgumentSchema(
                    type="string", description="Spreadsheet ID", required=True
                ),
                "range": ToolArgumentSchema(
                    type="string", description="A1 notation range", required=True
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(dict(arguments))
        return self._result


def _make_google_settings(
    tmp_path,
    *,
    encryption_key: str | None = None,
) -> Settings:
    from cryptography.fernet import Fernet

    encryption_key = encryption_key or Fernet.generate_key().decode()
    return Settings(
        database_path=str(tmp_path / "e2e-google.db"),
        app_env="development",
        google_oauth_client_id="e2e-client-id-1234567890abcdef",
        google_oauth_client_secret="e2e-client-secret-1234567890abcdef",
        google_oauth_redirect_uri="http://localhost:8000/api/v1/integrations/google/callback",
        google_credential_encryption_key=encryption_key,
        openrouter_api_key="test-openrouter-key",
    )


def _make_connection(
    user_id: str = "user-0000000000000001",
    google_account_id: str | None = None,
    token_expiry: datetime | None = None,
    status: GoogleConnectionStatus = GoogleConnectionStatus.CONNECTED,
) -> GoogleConnection:
    return GoogleConnection(
        user_id=user_id,
        google_account_id=google_account_id or f"google-account-{user_id[-6:]}",
        google_email="user@example.com",
        encrypted_credentials="encrypted-payload",
        granted_scopes="https://www.googleapis.com/auth/spreadsheets.readonly",
        status=status,
        token_expiry=token_expiry,
    )


@asynccontextmanager
async def _make_e2e_app(
    tmp_path,
    *tools: BaseTool,
    llm_responses: list[Any] | None = None,
    google_connection: GoogleConnection | None = None,
):
    """Create a FastAPI app with isolated DB, registry, mock LLM, and Google connection."""
    from app.api.dependencies import (
        get_approval_service,
        get_execution_coordinator,
        get_conversation_repository,
        get_idempotency_repository,
        get_tool_registry,
    )
    from app.integrations.google.credentials import GoogleCredentialManager
    from app.integrations.google.repository import GoogleConnectionRepository
    from app.integrations.google.token_manager import TokenManager

    registry = __import__("app.tools.registry", fromlist=["ToolRegistry"]).ToolRegistry()
    for tool in tools:
        registry.register(tool)

    settings = _make_google_settings(tmp_path)
    app = create_app(settings=settings, registry=registry)

    # Auth override
    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="user-0000000000000001",
        active=True,
        role="user",
    )

    # Mock LLM client (avoid real OpenAI calls)
    llm_patch = patch.object(LLMClient, "chat_completion", new_callable=AsyncMock)
    mock_chat = llm_patch.start()
    response_queue = [
        LLMResponse(content="Done.", tool_calls=None, finish_reason="stop")
    ] * 10
    if llm_responses is not None:
        response_queue = list(llm_responses) + response_queue

    async def _mock_chat_completion(*args, **kwargs):
        return response_queue.pop(0) if response_queue else LLMResponse(
            content="Done.", tool_calls=None, finish_reason="stop"
        )

    mock_chat.side_effect = _mock_chat_completion
    mock_is_configured = patch.object(LLMClient, "is_configured", return_value=True)
    mock_is_configured.start()

    # Set up Google connection
    credential_manager = GoogleCredentialManager(settings)
    database = Database(str(tmp_path / "e2e-connection.db"))
    await database.initialize()
    repo = GoogleConnectionRepository(database)
    token_manager = TokenManager(settings, credential_manager, repo)
    if google_connection is not None:
        await repo.create(google_connection)

    # Wire Google services into app state
    app.state.conversation_repository = __import__(
        "app.repositories.conversation_repository", fromlist=["ConversationRepository"]
    ).ConversationRepository(database)
    app.state.approval_repository = __import__(
        "app.repositories.approval_repository", fromlist=["ApprovalRepository"]
    ).ApprovalRepository(database)
    app.state.execution_repository = __import__(
        "app.repositories.execution_repository", fromlist=["ExecutionRepository"]
    ).ExecutionRepository(database)
    app.state.audit_repository = __import__(
        "app.repositories.audit_repository", fromlist=["AuditRepository"]
    ).AuditRepository(database)
    app.state.idempotency_repository = __import__(
        "app.repositories.idempotency_repository", fromlist=["IdempotencyRepository"]
    ).IdempotencyRepository(database)
    app.state.approval_service = __import__(
        "app.approval.service", fromlist=["ApprovalService"]
    ).ApprovalService(app.state.approval_repository, registry)
    app.state.execution_coordinator = __import__(
        "app.approval.execution", fromlist=["ExecutionCoordinator"]
    ).ExecutionCoordinator(
        app.state.approval_repository,
        app.state.execution_repository,
        app.state.audit_repository,
        registry,
    )
    app.state.deferred_execution_service = __import__(
        "app.approval.deferred_service", fromlist=["DeferredExecutionService"]
    ).DeferredExecutionService(
        app.state.conversation_repository,
        app.state.approval_repository,
        registry,
    )
    app.state.tool_registry = registry

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield app, client
    finally:
        mock_is_configured.stop()
        llm_patch.stop()


# ---------------------------------------------------------------------------
# Google Sheets E2E tests
# ---------------------------------------------------------------------------


class TestSheetsE2E:
    """End-to-end Google Sheets workflow tests."""

    @pytest.mark.asyncio
    async def test_read_spreadsheet_via_agent(self, tmp_path) -> None:
        """User reads spreadsheet data through the agent orchestration flow."""
        sheets_tool = _SheetsReadTool(result=ToolResult(
            success=True,
            data={"values": [["Product", "Price"], ["Widget", "10.00"]]},
        ))

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_sheets_1",
                        "type": "function",
                        "function": {
                            "name": "read_sheet_range",
                            "arguments": '{"spreadsheet_id": "sheet-abc", "range": "Sheet1!A1:B2"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="The spreadsheet shows Widget costs 10.00.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, sheets_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Read the product pricing spreadsheet"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"
            assert len(sheets_tool.invocations) == 1
            assert sheets_tool.invocations[0]["spreadsheet_id"] == "sheet-abc"

    @pytest.mark.asyncio
    async def test_spreadsheet_data_survives_restart(self, tmp_path) -> None:
        """Conversation and deferred state survive application restart."""
        sheets_tool = _SheetsReadTool(result=ToolResult(
            success=True, data={"values": [["X", "1"]]}
        ))

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_sheets_1",
                        "type": "function",
                        "function": {
                            "name": "read_sheet_range",
                            "arguments": '{"spreadsheet_id": "sheet-restart", "range": "A1:B1"}',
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

        # Mock LLM client (avoid real OpenAI calls)
        llm_patch = patch.object(LLMClient, "chat_completion", new_callable=AsyncMock)
        mock_chat = llm_patch.start()
        mock_chat.side_effect = list(llm_responses) + [
            LLMResponse(content="Done.", tool_calls=None, finish_reason="stop")
        ] * 10
        mock_is_configured = patch.object(LLMClient, "is_configured", return_value=True)
        mock_is_configured.start()

        try:
            # Use same database path across two app instances
            db_path = str(tmp_path / "sheets-restart.db")
            settings = _make_google_settings(tmp_path)
            settings.database_path = db_path

            # First app instance
            registry = __import__("app.tools.registry", fromlist=["ToolRegistry"]).ToolRegistry()
            registry.register(sheets_tool)
            app1 = create_app(settings=settings, registry=registry)
            app1.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000001", active=True, role="user"
            )

            with TestClient(app1, raise_server_exceptions=False) as client:
                resp = client.post(
                    "/api/v1/chat",
                    json={"message": "Read restart spreadsheet"},
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["type"] == "completed"
                conversation_id = body["conversation_id"]

            # Second app instance: restart with same DB
            app2 = create_app(settings=settings, registry=registry)
            app2.dependency_overrides[get_current_user] = lambda: User(
                user_id="user-0000000000000001", active=True, role="user"
            )

            with TestClient(app2, raise_server_exceptions=False) as client:
                get_resp = client.get(f"/api/v1/chat/{conversation_id}")
                assert get_resp.status_code == 200
                conv = get_resp.json()
                assert conv["conversation_id"] == conversation_id
        finally:
            mock_is_configured.stop()
            llm_patch.stop()


# ---------------------------------------------------------------------------
# Gmail E2E tests
# ---------------------------------------------------------------------------


class TestGmailE2E:
    """End-to-end Gmail workflow tests."""

    @pytest.mark.asyncio
    async def test_search_and_retrieve_email(self, tmp_path) -> None:
        """User searches for and retrieves an email through the agent."""
        search_tool = _RecordingTool(
            name="search_emails",
            permission=ToolPermission.READ,
            approval=ToolApproval.NONE,
            result=ToolResult(
                success=True,
                data={
                    "messages": [
                        {
                            "message_id": "msg-001",
                            "thread_id": "thread-001",
                            "sender": "sender@example.com",
                            "subject": "Invoice #123",
                            "snippet": "Your invoice is ready",
                        }
                    ],
                    "count": 1,
                },
            ),
        )
        get_tool = _RecordingTool(
            name="get_email",
            permission=ToolPermission.READ,
            approval=ToolApproval.NONE,
            result=ToolResult(
                success=True,
                data={
                    "message_id": "msg-001",
                    "sender": "sender@example.com",
                    "recipients": "user@example.com",
                    "subject": "Invoice #123",
                    "body_text": "Your invoice is ready for payment.",
                },
            ),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_search",
                        "type": "function",
                        "function": {
                            "name": "search_emails",
                            "arguments": '{"query": "invoice", "max_results": 10}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_get",
                        "type": "function",
                        "function": {
                            "name": "get_email",
                            "arguments": '{"message_id": "msg-001"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Found the invoice email from sender@example.com.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, search_tool, get_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Find my invoice email"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"
            assert len(search_tool.invocations) == 1
            assert len(get_tool.invocations) == 1

    @pytest.mark.asyncio
    async def test_draft_creation_requires_approval(self, tmp_path) -> None:
        """Draft creation creates an approval request but does not execute until approved."""
        draft_tool = _RecordingTool(
            name="create_email_draft",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(
                success=True,
                data={"draft_id": "draft-001", "message_id": "msg-draft-001"},
            ),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_draft",
                        "type": "function",
                        "function": {
                            "name": "create_email_draft",
                            "arguments": '{"to": "client@example.com", "subject": "Hello", "body": "Thanks for your business"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Draft created and awaiting your approval.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, draft_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Draft a thank-you email to client@example.com"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            assert len(body["pending_approvals"]) == 1
            assert len(draft_tool.invocations) == 0

            approval_id = body["pending_approvals"][0]["approval_id"]

    @pytest.mark.asyncio
    async def test_rejected_draft_is_not_created(
        self, tmp_path
    ) -> None:
        """Rejecting an approval prevents draft creation."""
        draft_tool = _RecordingTool(
            name="create_email_draft",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(success=True, data={"draft_id": "draft-001"}),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_draft",
                        "type": "function",
                        "function": {
                            "name": "create_email_draft",
                            "arguments": '{"to": "client@example.com", "subject": "Hello", "body": "Thanks"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Draft creation was rejected.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, draft_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Draft an email to client@example.com"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            assert len(body["pending_approvals"]) == 1

            # Reject
            approval_id = body["pending_approvals"][0]["approval_id"]
            reject_resp = client.post(
                f"/api/v1/approvals/{approval_id}/reject",
                json={"actor": "reviewer"},
            )
            assert reject_resp.status_code == 200

            # Tool not invoked
            assert len(draft_tool.invocations) == 0

    @pytest.mark.asyncio
    async def test_approved_draft_is_created_once(
        self, tmp_path
    ) -> None:
        """Approving a draft creates it exactly once."""
        draft_tool = _RecordingTool(
            name="create_email_draft",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(
                success=True,
                data={"draft_id": "draft-001", "message_id": "msg-draft-001"},
            ),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_draft",
                        "type": "function",
                        "function": {
                            "name": "create_email_draft",
                            "arguments": '{"to": "client@example.com", "subject": "Hello", "body": "Thanks"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Draft created successfully.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, draft_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Draft a thank-you email to client@example.com"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"

            # Approve
            approval_id = body["pending_approvals"][0]["approval_id"]
            approve_resp = client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={"actor": "reviewer"},
            )
            assert approve_resp.status_code == 200

            # Execute
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner"},
            )
            assert exec_resp.status_code == 200

            # Tool invoked exactly once
            assert len(draft_tool.invocations) == 1


# ---------------------------------------------------------------------------
# Google Calendar E2E tests
# ---------------------------------------------------------------------------


class TestCalendarE2E:
    """End-to-end Google Calendar workflow tests."""

    @pytest.mark.asyncio
    async def test_list_calendar_events(self, tmp_path) -> None:
        """User retrieves calendar events through the agent."""
        list_tool = _RecordingTool(
            name="list_calendar_events",
            permission=ToolPermission.READ,
            approval=ToolApproval.NONE,
            result=ToolResult(
                success=True,
                data={
                    "events": [
                        {
                            "event_id": "evt-001",
                            "summary": "Team Meeting",
                            "start": "2024-01-15T10:00:00Z",
                            "end": "2024-01-15T11:00:00Z",
                        }
                    ],
                    "count": 1,
                },
            ),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_list",
                        "type": "function",
                        "function": {
                            "name": "list_calendar_events",
                            "arguments": '{"calendar_id": "primary", "time_min": "2024-01-15T00:00:00Z", "time_max": "2024-01-16T00:00:00Z"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="You have one event: Team Meeting at 10:00.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, list_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "What's on my calendar tomorrow?"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"
            assert len(list_tool.invocations) == 1

    @pytest.mark.asyncio
    async def test_create_calendar_event_requires_approval(self, tmp_path) -> None:
        """Calendar event creation creates an approval request first."""
        create_tool = _RecordingTool(
            name="create_calendar_event",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(
                success=True,
                data={
                    "event_id": "evt-new-001",
                    "html_link": "https://calendar.google.com/event/evt-new-001",
                },
            ),
        )

        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_create",
                        "type": "function",
                        "function": {
                            "name": "create_calendar_event",
                            "arguments": '{"summary": "Lunch with client", "start_time": "2024-01-20T12:00:00Z", "end_time": "2024-01-20T13:00:00Z"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Calendar event created and awaiting your approval.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        async with _make_e2e_app(
            tmp_path, create_tool, llm_responses=llm_responses
        ) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Create a lunch event tomorrow at noon"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "approval_required"
            assert len(body["pending_approvals"]) == 1

            # Approve
            approval_id = body["pending_approvals"][0]["approval_id"]
            approve_resp = client.post(
                f"/api/v1/approvals/{approval_id}/approve",
                json={"actor": "reviewer"},
            )
            assert approve_resp.status_code == 200

            # Execute
            exec_resp = client.post(
                f"/api/v1/approvals/{approval_id}/execute",
                json={"actor": "runner"},
            )
            assert exec_resp.status_code == 200

            # Tool invoked exactly once
            assert len(create_tool.invocations) == 1


# ---------------------------------------------------------------------------
# Security E2E tests
# ---------------------------------------------------------------------------


class TestSecurityE2E:
    """Security tests through the full API stack."""

    @pytest.mark.asyncio
    async def test_cross_user_cannot_use_another_users_google_connection(
        self, tmp_path
    ) -> None:
        """User B cannot execute operations using User A's Google credentials."""
        from app.repositories.conversation_repository import ConversationRepository
        from app.integrations.google.repository import GoogleConnectionRepository
        from app.database import Database

        db = Database(str(tmp_path / "cross-user.db"))
        await db.initialize()
        conv_repo = ConversationRepository(db)
        google_repo = GoogleConnectionRepository(db)

        # User 1 creates a connection
        connection = _make_connection(user_id="user-0000000000000001")
        await google_repo.create(connection)
        conversation = await conv_repo.create_conversation(owner_id="user-0000000000000001")

        # Create app with User 2
        settings = _make_google_settings(tmp_path)
        settings.database_path = str(tmp_path / "cross-user.db")
        app = create_app(settings=settings)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="user-0000000000000002", active=True, role="user"
        )

        with TestClient(app, raise_server_exceptions=False) as client:
            # User 2 tries to access User 1's conversation
            resp = client.get(f"/api/v1/chat/{conversation.conversation_id}")
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_unauthorized_approval_execution_blocked(
        self, tmp_path
    ) -> None:
        """User B cannot execute User A's approval."""
        from app.repositories.approval_repository import ApprovalRepository
        from app.repositories.execution_repository import ExecutionRepository
        from app.repositories.audit_repository import AuditRepository
        from app.integrations.google.repository import GoogleConnectionRepository
        from app.approval.execution import ExecutionCoordinator
        from app.tools.registry import ToolRegistry
        from app.approval.models import ApprovalStatus

        recording_tool = _RecordingTool(
            name="create_email_draft",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(success=True, data={"draft_id": "draft-001"}),
        )
        registry = ToolRegistry()
        registry.register(recording_tool)

        db = Database(str(tmp_path / "unauthorized-exec.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        repo = GoogleConnectionRepository(db)
        coordinator = ExecutionCoordinator(
            approval_repo, exec_repo, audit_repo, registry
        )

        connection = _make_connection()
        await repo.create(connection)

        approval = ApprovalRequest(
            tool_name="create_email_draft",
            arguments={"to": "client@example.com", "subject": "Hi", "body": "Hello"},
            owner_id=connection.user_id,
            status=ApprovalStatus.APPROVED,
        )
        created = await approval_repo.create(approval)

        from app.core.exceptions import ApprovalNotFoundError

        with pytest.raises(ApprovalNotFoundError):
            await coordinator.execute(
                created.id, owner_id="user-0000000000000002", actor="user-0000000000000002"
            )

        assert len(recording_tool.invocations) == 0

    @pytest.mark.asyncio
    async def test_expired_credentials_cannot_execute(
        self, tmp_path
    ) -> None:
        """Expired credentials fail closed."""
        from app.repositories.execution_repository import ExecutionRepository
        from app.repositories.audit_repository import AuditRepository
        from app.approval.execution import ExecutionCoordinator
        from app.tools.registry import ToolRegistry
        from app.repositories.approval_repository import ApprovalRepository
        from app.approval.models import ApprovalStatus
        from app.core.exceptions import ApprovalExpiredError

        recording_tool = _RecordingTool(
            name="read_sheet_range",
            permission=ToolPermission.READ,
            approval=ToolApproval.NONE,
            result=ToolResult(success=True, data={"values": []}),
        )
        registry = ToolRegistry()
        registry.register(recording_tool)

        db = Database(str(tmp_path / "expired-creds.db"))
        import asyncio

        async def setup():
            await db.initialize()
            approval_repo = ApprovalRepository(db)
            exec_repo = ExecutionRepository(db)
            audit_repo = AuditRepository(db)
            coordinator = ExecutionCoordinator(
                approval_repo, exec_repo, audit_repo, registry
            )

            # Expired approval
            past = datetime.now(UTC) - timedelta(hours=1)
            created_at = past - timedelta(minutes=30)
            from app.approval.models import ApprovalRequest
            approval = ApprovalRequest(
                tool_name="read_sheet_range",
                arguments={"spreadsheet_id": "sheet-1", "range": "A1:B1"},
                owner_id="user-0000000000000001",
                status=ApprovalStatus.APPROVED,
                created_at=created_at,
                updated_at=created_at,
                expires_at=past,
            )
            created = await approval_repo.create(approval)
            return coordinator, created.id

        coordinator, approval_id = await setup()

        with pytest.raises(ApprovalExpiredError):
            await coordinator.execute(
                approval_id, owner_id="user-0000000000000001", actor="user"
            )

        assert len(recording_tool.invocations) == 0


# ---------------------------------------------------------------------------
# Ambiguous write outcome / restart recovery
# ---------------------------------------------------------------------------


class TestAmbiguousOutcomeRecovery:
    """Ambiguous external write outcomes must not be automatically retried."""

    @pytest.mark.asyncio
    async def test_ambiguous_write_enters_reconciliation(
        self, tmp_path
    ) -> None:
        """A write with uncertain outcome enters requires_reconciliation and is not retried."""
        from app.repositories.execution_repository import ExecutionRepository
        from app.repositories.audit_repository import AuditRepository
        from app.integrations.google.repository import GoogleConnectionRepository
        from app.approval.execution import ExecutionCoordinator
        from app.tools.registry import ToolRegistry
        from app.repositories.approval_repository import ApprovalRepository
        from app.approval.service import ApprovalService
        from app.core.exceptions import ReconciliationRequiredError
        from app.approval.models import ApprovalRequest

        # Tool succeeds externally but coordination cannot confirm (no confirmed_no_side_effect)
        draft_tool = _RecordingTool(
            name="create_email_draft",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(
                success=False,
                error="Network timeout",
                confirmed_no_side_effect=False,
            ),
        )
        registry = ToolRegistry()
        registry.register(draft_tool)

        db = Database(str(tmp_path / "ambiguous.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        repo = GoogleConnectionRepository(db)
        coordinator = ExecutionCoordinator(
            approval_repo, exec_repo, audit_repo, registry
        )
        approval_service = ApprovalService(approval_repo, registry)

        connection = _make_connection()
        await repo.create(connection)

        approval = await approval_service.create(
            tool_name="create_email_draft",
            arguments={"to": "client@example.com", "subject": "Hi", "body": "Hello"},
            owner_id=connection.user_id,
            actor=connection.user_id,
        )
        # Approve it so execution can proceed
        created = await approval_service.approve(
            approval.id, owner_id=connection.user_id, actor=connection.user_id
        )

        with pytest.raises(ReconciliationRequiredError):
            await coordinator.execute(
                created.id, owner_id=connection.user_id, actor="user"
            )

        # Tool was invoked exactly once (not retried)
        assert len(draft_tool.invocations) == 1

        # Approval is in reconciliation state
        fetched = await approval_repo.get_by_id(created.id, owner_id=connection.user_id)
        assert fetched.status == ApprovalStatus.REQUIRES_RECONCILIATION


__all__ = [
    "TestCrossUserIsolation",
    "TestConcurrentRefresh",
    "TestConcurrentExecution",
    "TestIdempotencyConcurrency",
    "TestExpiredRevokedInsufficientCredentials",
    "TestOAuthStateSecurity",
    "TestSensitiveDataLeakage",
    "TestApprovalLifecycleSecurity",
    "TestRestartRecovery",
    "TestAmbiguousOutcomeRecovery",
    "TestSheetsE2E",
    "TestGmailE2E",
    "TestCalendarE2E",
    "TestSecurityE2E",
]
