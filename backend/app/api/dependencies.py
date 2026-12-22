"""FastAPI dependencies for shared approval engine application services."""

from fastapi import Depends, Request

from app.agent.orchestrator import AgentOrchestrator
from app.approval.deferred_service import DeferredExecutionService
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.idempotency_repository import IdempotencyRepository
from app.tools.registry import ToolRegistry


def get_approval_service(request: Request) -> ApprovalService:
    """Return the application-scoped approval service.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    service = getattr(request.app.state, "approval_service", None)
    if not isinstance(service, ApprovalService):
        raise RuntimeError("Approval service is not initialized")
    return service


def get_execution_coordinator(request: Request) -> ExecutionCoordinator:
    """Return the application-scoped execution coordinator.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    coordinator = getattr(request.app.state, "execution_coordinator", None)
    if not isinstance(coordinator, ExecutionCoordinator):
        raise RuntimeError("Execution coordinator is not initialized")
    return coordinator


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


def get_agent_orchestrator(
    request: Request,
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> AgentOrchestrator:
    """Return an agent orchestrator wired to the shared approval service.

    Creates a per-request orchestrator instance. The orchestrator is stateless
    except for its injected dependencies, so per-request instances are safe.
    """
    registry = getattr(request.app.state, "tool_registry", None)
    settings = getattr(request.app.state, "settings", None)
    return AgentOrchestrator(
        registry=registry,
        settings=settings,
        approval_service=approval_service,
    )


def get_tool_registry(request: Request) -> ToolRegistry:
    """Return the application-scoped tool registry.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    registry = getattr(request.app.state, "tool_registry", None)
    if not isinstance(registry, ToolRegistry):
        raise RuntimeError("Tool registry is not initialized")
    return registry


def get_deferred_execution_service(request: Request) -> DeferredExecutionService:
    """Return the application-scoped deferred execution service.

    Raises:
        RuntimeError: If the application lifespan has not initialized services.
    """
    service = getattr(request.app.state, "deferred_execution_service", None)
    if not isinstance(service, DeferredExecutionService):
        raise RuntimeError("Deferred execution service is not initialized")
    return service


__all__ = [
    "get_approval_service",
    "get_deferred_execution_service",
    "get_execution_coordinator",
    "get_conversation_repository",
    "get_idempotency_repository",
    "get_agent_orchestrator",
    "get_tool_registry",
]
