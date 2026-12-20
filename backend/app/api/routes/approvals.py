"""HTTP routes exposing the approval application service and coordinator."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Path, Query, status

from app.api.dependencies import get_approval_service, get_execution_coordinator
from app.api.schemas import (
    ApprovalActionRequest,
    ApprovalCreateRequest,
    ApprovalListResponse,
    ApprovalResponse,
    ErrorResponse,
)
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.core.exceptions import ApprovalNotFoundError

router = APIRouter(prefix="/approvals", tags=["approvals"])

_APPROVAL_ID_DESCRIPTION = (
    "Approval request identifier (normally a 16-character lowercase hex string)"
)

_VALIDATION_RESPONSE: dict[str, Any] = {
    "model": ErrorResponse,
    "description": "Request schema or parameter validation failed",
}
_INTERNAL_RESPONSE: dict[str, Any] = {
    "model": ErrorResponse,
    "description": "Unexpected internal error with no internal details exposed",
}


@router.post(
    "",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an approval request",
    description=(
        "Validate a registered tool and its arguments, then persist a PENDING "
        "approval request. Trusted permission metadata comes from the tool "
        "registry and cannot be supplied by the client."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Registered tool not found"},
        409: {
            "model": ErrorResponse,
            "description": "Tool policy violation (approval not required or invalid metadata)",
        },
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def create_approval(
    payload: ApprovalCreateRequest,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
) -> ApprovalResponse:
    """Create an approval request through the application service."""
    approval = await service.create(
        payload.tool_name,
        payload.arguments,
        actor=payload.actor,
        expires_at=payload.expires_at,
        details=payload.details,
    )
    return ApprovalResponse.from_domain(approval)


@router.get(
    "/pending",
    response_model=ApprovalListResponse,
    status_code=status.HTTP_200_OK,
    summary="List pending approval requests",
    description=(
        "Expire due pending requests and return unexpired PENDING requests "
        "ordered deterministically by creation time and identifier."
    ),
    responses={
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def list_pending_approvals(
    service: Annotated[ApprovalService, Depends(get_approval_service)],
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum number of requests to return (1-100)"),
    ] = 100,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of pending requests to skip"),
    ] = 0,
) -> ApprovalListResponse:
    """List pending approvals without reimplementing service logic."""
    approvals = await service.list_pending(limit=limit, offset=offset)
    return ApprovalListResponse(
        items=[ApprovalResponse.from_domain(approval) for approval in approvals],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{approval_id}",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve an approval request",
    description=(
        "Retrieve the current persisted state of an approval request. Missing "
        "identifiers return a structured 404 response."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Approval request not found"},
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def get_approval(
    approval_id: Annotated[
        str,
        Path(min_length=1, max_length=64, description=_APPROVAL_ID_DESCRIPTION),
    ],
    service: Annotated[ApprovalService, Depends(get_approval_service)],
) -> ApprovalResponse:
    """Return an approval request or raise the mapped not-found error."""
    approval = await service.get_by_id(approval_id)
    if approval is None:
        raise ApprovalNotFoundError(approval_id)
    return ApprovalResponse.from_domain(approval)


@router.post(
    "/{approval_id}/approve",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a pending request",
    description=(
        "Transition a PENDING, unexpired approval request to APPROVED. Due "
        "requests are expired and rejected requests return a 409 conflict."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Approval request not found"},
        409: {
            "model": ErrorResponse,
            "description": ("Expired request, invalid state transition, or state conflict"),
        },
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def approve_approval(
    approval_id: Annotated[
        str,
        Path(min_length=1, max_length=64, description=_APPROVAL_ID_DESCRIPTION),
    ],
    service: Annotated[ApprovalService, Depends(get_approval_service)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Approve a pending approval request through the application service."""
    approval = await service.approve(
        approval_id,
        actor=payload.actor if payload is not None else None,
        details=payload.details if payload is not None else None,
    )
    return ApprovalResponse.from_domain(approval)


@router.post(
    "/{approval_id}/reject",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending request",
    description=(
        "Transition a PENDING, unexpired approval request to REJECTED. Due "
        "requests are expired and non-pending requests return a 409 conflict."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Approval request not found"},
        409: {
            "model": ErrorResponse,
            "description": ("Expired request, invalid state transition, or state conflict"),
        },
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def reject_approval(
    approval_id: Annotated[
        str,
        Path(min_length=1, max_length=64, description=_APPROVAL_ID_DESCRIPTION),
    ],
    service: Annotated[ApprovalService, Depends(get_approval_service)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Reject a pending approval request through the application service."""
    approval = await service.reject(
        approval_id,
        actor=payload.actor if payload is not None else None,
        details=payload.details if payload is not None else None,
    )
    return ApprovalResponse.from_domain(approval)


@router.post(
    "/{approval_id}/execute",
    response_model=ApprovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute an approved request",
    description=(
        "Execute an APPROVED request through the ExecutionCoordinator, which "
        "revalidates the tool and arguments, enforces expiry, claims atomically, "
        "and persists exactly one outcome. No retries are performed."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Approval request or tool not found"},
        409: {
            "model": ErrorResponse,
            "description": (
                "Expired request, invalid state transition, policy violation, "
                "confirmed execution failure, or recorded reconciliation requirement"
            ),
        },
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def execute_approval(
    approval_id: Annotated[
        str,
        Path(min_length=1, max_length=64, description=_APPROVAL_ID_DESCRIPTION),
    ],
    coordinator: Annotated[ExecutionCoordinator, Depends(get_execution_coordinator)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Execute an approved request through the coordination boundary."""
    approval = await coordinator.execute(
        approval_id,
        actor=payload.actor if payload is not None else None,
        details=payload.details if payload is not None else None,
    )
    return ApprovalResponse.from_domain(approval)


__all__ = ["router"]
