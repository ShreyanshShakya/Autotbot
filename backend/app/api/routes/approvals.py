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
from app.auth.dependency import get_current_user
from app.auth.models import User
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
_AUTHENTICATION_RESPONSE: dict[str, Any] = {
    "model": ErrorResponse,
    "description": "Authentication required",
}
_AUTHORIZATION_RESPONSE: dict[str, Any] = {
    "model": ErrorResponse,
    "description": "Not authorized to access this approval",
}

CurrentUser = Annotated[User, Depends(get_current_user)]


@router.post(
    "",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an approval request",
    description=(
        "Validate a registered tool and its arguments, then persist a PENDING "
        "approval request. Trusted permission metadata comes from the tool "
        "registry and cannot be supplied by the client. The authenticated user "
        "becomes the owner of the approval request."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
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
    current_user: CurrentUser,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
) -> ApprovalResponse:
    """Create an approval request through the application service.

    The authenticated user is recorded as the owner and audit actor. The
    caller-supplied ``actor`` field is ignored; only the authenticated
    identity is trusted.
    """
    approval = await service.create(
        payload.tool_name,
        payload.arguments,
        owner_id=current_user.user_id,
        actor=current_user.user_id,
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
        "ordered deterministically by creation time and identifier. Results are "
        "scoped to the authenticated user's ownership."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
        422: _VALIDATION_RESPONSE,
        500: _INTERNAL_RESPONSE,
    },
)
async def list_pending_approvals(
    current_user: CurrentUser,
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
    approvals = await service.list_pending(
        limit=limit, offset=offset, owner_id=current_user.user_id
    )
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
        "Retrieve the current persisted state of an approval request. Only the "
        "owner may retrieve an approval. Missing or inaccessible identifiers "
        "return a structured 404 response."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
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
    current_user: CurrentUser,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
) -> ApprovalResponse:
    """Return an approval request or raise the mapped not-found error."""
    approval = await service.get_by_id(
        approval_id, owner_id=current_user.user_id
    )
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
        "requests are expired and rejected requests return a 409 conflict. Only "
        "the owner may approve an approval request."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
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
    current_user: CurrentUser,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Approve a pending approval request through the application service."""
    approval = await service.approve(
        approval_id,
        owner_id=current_user.user_id,
        actor=current_user.user_id,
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
        "requests are expired and non-pending requests return a 409 conflict. Only "
        "the owner may reject an approval request."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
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
    current_user: CurrentUser,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Reject a pending approval request through the application service."""
    approval = await service.reject(
        approval_id,
        owner_id=current_user.user_id,
        actor=current_user.user_id,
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
        "and persists exactly one outcome. Only the owner may execute an "
        "approved request. No retries are performed."
    ),
    responses={
        401: _AUTHENTICATION_RESPONSE,
        403: _AUTHORIZATION_RESPONSE,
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
    current_user: CurrentUser,
    coordinator: Annotated[ExecutionCoordinator, Depends(get_execution_coordinator)],
    payload: Annotated[ApprovalActionRequest | None, Body()] = None,
) -> ApprovalResponse:
    """Execute an approved request through the coordination boundary."""
    approval = await coordinator.execute(
        approval_id,
        owner_id=current_user.user_id,
        actor=current_user.user_id,
        details=payload.details if payload is not None else None,
    )
    return ApprovalResponse.from_domain(approval)


__all__ = ["router"]
