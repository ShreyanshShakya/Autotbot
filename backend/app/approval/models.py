"""Approval domain models and state machine."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ApprovalStatus(StrEnum):
    """Lifecycle states for an approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    REQUIRES_RECONCILIATION = "requires_reconciliation"


class ExecutionStatus(StrEnum):
    """Execution status returned by the approval service."""

    PENDING = "pending"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    REQUIRES_RECONCILIATION = "requires_reconciliation"


# Valid state transitions
VALID_TRANSITIONS: dict[ApprovalStatus, set[ApprovalStatus]] = {
    ApprovalStatus.PENDING: {
        ApprovalStatus.APPROVED,
        ApprovalStatus.REJECTED,
        ApprovalStatus.EXPIRED,
    },
    ApprovalStatus.APPROVED: {ApprovalStatus.EXECUTING},
    ApprovalStatus.EXECUTING: {
        ApprovalStatus.COMPLETED,
        ApprovalStatus.FAILED,
        ApprovalStatus.REQUIRES_RECONCILIATION,
    },
    # Terminal states have no valid transitions
    ApprovalStatus.COMPLETED: set(),
    ApprovalStatus.FAILED: set(),
    ApprovalStatus.REJECTED: set(),
    ApprovalStatus.EXPIRED: set(),
    ApprovalStatus.REQUIRES_RECONCILIATION: set(),
}

TERMINAL_STATES: set[ApprovalStatus] = {
    ApprovalStatus.COMPLETED,
    ApprovalStatus.FAILED,
    ApprovalStatus.REJECTED,
    ApprovalStatus.EXPIRED,
    ApprovalStatus.REQUIRES_RECONCILIATION,
}


def _deep_freeze_arguments(v: dict[str, Any] | None) -> dict[str, Any]:
    """Create a deep copy of arguments to prevent external mutation."""
    if v is None:
        return {}
    # For now, use a simple deep copy approach
    # In Phase A2, this will be replaced with proper deep-freeze/thaw
    import copy

    return copy.deepcopy(v)


class ApprovalRequest(BaseModel):
    """Immutable approval request captured at creation time."""

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        description="Unique approval request identifier (16-char hex)",
    )
    tool_name: str = Field(description="Name of the tool requiring approval")
    arguments: dict[str, Any] = Field(description="Tool arguments captured at creation; immutable")
    status: ApprovalStatus = Field(
        default=ApprovalStatus.PENDING, description="Current lifecycle state"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    updated_at: datetime = Field(
        default_factory=datetime.utcnow, description="Last update timestamp"
    )
    expires_at: datetime | None = Field(default=None, description="Optional expiry timestamp")
    execution_result: Any | None = Field(default=None, description="Tool execution result data")
    execution_error: str | None = Field(
        default=None, description="Error message if execution failed"
    )
    executed_at: datetime | None = Field(
        default=None, description="Execution start/completion timestamp"
    )
    reconciliation_notes: str | None = Field(
        default=None, description="Notes for reconciliation state"
    )

    model_config = {
        "frozen": False,  # Status and timestamps updated by service layer
        "validate_assignment": True,
    }

    @field_validator("arguments", mode="before")
    @classmethod
    def _ensure_arguments_immutable(cls, v: dict[str, Any] | None) -> dict[str, Any]:
        """Create a deep copy to prevent external mutation."""
        return _deep_freeze_arguments(v)


class ApprovalResult(BaseModel):
    """Result of an approval operation (approve, reject, execute)."""

    status: ExecutionStatus = Field(description="Current execution status")
    execution_result: Any | None = Field(default=None, description="Tool execution result data")
    execution_error: str | None = Field(
        default=None, description="Error message if execution failed"
    )
    executed_at: datetime | None = Field(default=None, description="Execution timestamp")
    reconciliation_notes: str | None = Field(
        default=None, description="Notes for reconciliation state"
    )


class AuditEvent(BaseModel):
    """Audit log entry for approval lifecycle events."""

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        description="Unique audit event identifier",
    )
    approval_request_id: str = Field(description="Reference to approval request")
    event_type: str = Field(
        description="Event type: created, approved, rejected, expired, "
        "execution_claimed, completed, failed, reconciliation_required"
    )
    details: dict[str, Any] | None = Field(default=None, description="Sanitized event details")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Event timestamp")


def validate_transition(from_status: ApprovalStatus, to_status: ApprovalStatus) -> bool:
    """Validate that a state transition is allowed.

    Args:
        from_status: Current status.
        to_status: Proposed new status.

    Returns:
        True if transition is valid, False otherwise.
    """
    if from_status == to_status:
        return True  # No-op transitions are valid (idempotent)
    return to_status in VALID_TRANSITIONS.get(from_status, set())


def is_terminal(status: ApprovalStatus) -> bool:
    """Check if a status is terminal (no further transitions allowed)."""
    return status in TERMINAL_STATES
