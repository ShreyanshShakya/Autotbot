"""FastAPI dependencies for shared approval engine application services."""

from fastapi import Request

from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService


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


__all__ = ["get_approval_service", "get_execution_coordinator"]
