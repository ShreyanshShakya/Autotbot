"""FastAPI dependencies for shared approval engine application services."""

from collections.abc import AsyncGenerator

from fastapi import Depends, Request

from app.agent.orchestrator import AgentOrchestrator
from app.approval.deferred_service import DeferredExecutionService
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.integrations.google.calendar.tools import (
    CreateCalendarEventTool,
    UpdateCalendarEventTool,
    DeleteCalendarEventTool,
    GetCalendarEventTool,
    ListCalendarEventsTool,
)
from app.integrations.google.gmail.tools import (
    CreateEmailDraftTool,
    GetEmailTool,
    GetEmailThreadTool,
    SearchEmailsTool,
)
from app.integrations.google.sheets.tools import (
    GetSpreadsheetMetadataTool,
    ListSpreadsheetsTool,
    ReadSheetRangeTool,
    WriteSheetRangeTool,
    SearchSheetDataTool,
)
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.execution_repository import ExecutionRepository
from app.repositories.idempotency_repository import IdempotencyRepository
from app.tools.registry import ToolRegistry


def get_tool_registry(
    request: Request,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> ToolRegistry:
    """Create per-request tool registry with shared tools + user-specific Google tools."""
    shared_registry = getattr(request.app.state, "tool_registry", None)
    if shared_registry is None:
        raise RuntimeError("Tool registry is not initialized")
    settings = getattr(request.app.state, "settings", None)
    token_manager = getattr(request.app.state, "token_manager", None)

    request_registry = ToolRegistry()
    for tool_name in shared_registry.list_tools():
        tool = shared_registry.get(tool_name)
        request_registry.register(tool)

    if token_manager is not None and settings is not None:
        google_tools = [
            ListSpreadsheetsTool(settings, token_manager, current_user.user_id),
            GetSpreadsheetMetadataTool(settings, token_manager, current_user.user_id),
            ReadSheetRangeTool(settings, token_manager, current_user.user_id),
            WriteSheetRangeTool(settings, token_manager, current_user.user_id),
            SearchSheetDataTool(settings, token_manager, current_user.user_id),
            SearchEmailsTool(settings, token_manager, current_user.user_id),
            GetEmailTool(settings, token_manager, current_user.user_id),
            GetEmailThreadTool(settings, token_manager, current_user.user_id),
            CreateEmailDraftTool(settings, token_manager, current_user.user_id),
            ListCalendarEventsTool(settings, token_manager, current_user.user_id),
            GetCalendarEventTool(settings, token_manager, current_user.user_id),
            CreateCalendarEventTool(settings, token_manager, current_user.user_id),
            UpdateCalendarEventTool(settings, token_manager, current_user.user_id),
            DeleteCalendarEventTool(settings, token_manager, current_user.user_id),
        ]
        # Shared (explicitly registered) tools take precedence over
        # auto-added Google Workspace tools. Skip any Google tool whose
        # name already exists in the request registry to avoid
        # ToolRegistrationError on name collisions (e.g. tests that
        # mock a Google tool by the same name).
        for tool in google_tools:
            if not request_registry.has_tool(tool.name):
                request_registry.register(tool)

    return request_registry


def get_approval_service(
    request: Request,
    registry: ToolRegistry = Depends(get_tool_registry),  # noqa: B008
) -> ApprovalService:
    """Return per-request approval service wired to request-scoped registry."""
    approval_repository = getattr(request.app.state, "approval_repository", None)
    if not isinstance(approval_repository, ApprovalRepository):
        raise RuntimeError("Approval repository is not initialized")
    return ApprovalService(approval_repository, registry)


def get_execution_coordinator(
    request: Request,
    registry: ToolRegistry = Depends(get_tool_registry),  # noqa: B008
) -> ExecutionCoordinator:
    """Return per-request execution coordinator."""
    approval_repository = getattr(request.app.state, "approval_repository", None)
    execution_repository = getattr(request.app.state, "execution_repository", None)
    audit_repository = getattr(request.app.state, "audit_repository", None)
    if not isinstance(approval_repository, ApprovalRepository):
        raise RuntimeError("Approval repository is not initialized")
    if not isinstance(execution_repository, ExecutionRepository):
        raise RuntimeError("Execution repository is not initialized")
    if not isinstance(audit_repository, AuditRepository):
        raise RuntimeError("Audit repository is not initialized")
    return ExecutionCoordinator(
        approval_repository, execution_repository, audit_repository, registry
    )


def get_deferred_execution_service(
    request: Request,
    registry: ToolRegistry = Depends(get_tool_registry),  # noqa: B008
) -> DeferredExecutionService:
    """Return per-request deferred execution service."""
    conversation_repository = getattr(request.app.state, "conversation_repository", None)
    approval_repository = getattr(request.app.state, "approval_repository", None)
    if not isinstance(conversation_repository, ConversationRepository):
        raise RuntimeError("Conversation repository is not initialized")
    if not isinstance(approval_repository, ApprovalRepository):
        raise RuntimeError("Approval repository is not initialized")
    return DeferredExecutionService(conversation_repository, approval_repository, registry)


def get_conversation_repository(request: Request) -> ConversationRepository:
    """Return the application-scoped conversation repository.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    repo = getattr(request.app.state, "conversation_repository", None)
    if not isinstance(repo, ConversationRepository):
        raise RuntimeError("Conversation repository is not initialized")
    return repo


def get_idempotency_repository(request: Request) -> IdempotencyRepository:
    """Return the application-scoped idempotency repository.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    repo = getattr(request.app.state, "idempotency_repository", None)
    if not isinstance(repo, IdempotencyRepository):
        raise RuntimeError("Idempotency repository is not initialized")
    return repo


async def get_agent_orchestrator(
    request: Request,
    registry: ToolRegistry = Depends(get_tool_registry),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> AsyncGenerator[AgentOrchestrator, None]:
    """Yield an agent orchestrator wired to the request-scoped registry.

    Uses the per-request registry (built by ``get_tool_registry``) so the
    orchestrator shares the same user-scoped Google tools as the approval
    service, rather than the shared mock-only registry from app state.
    """
    settings = getattr(request.app.state, "settings", None)
    orchestrator = AgentOrchestrator(
        registry=registry,
        settings=settings,
        approval_service=approval_service,
    )
    try:
        yield orchestrator
    finally:
        await orchestrator.close()


__all__ = [
    "get_approval_service",
    "get_deferred_execution_service",
    "get_execution_coordinator",
    "get_conversation_repository",
    "get_idempotency_repository",
    "get_agent_orchestrator",
    "get_tool_registry",
]
