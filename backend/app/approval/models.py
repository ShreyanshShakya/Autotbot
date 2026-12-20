"""Approval domain models and state machine."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator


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


def _deep_freeze(obj: Any) -> Any:
    """Recursively convert mutable containers to immutable equivalents.

    Dictionaries become ``MappingProxyType`` instances and lists become
    tuples. All other values, including immutable scalars, are preserved.
    """
    if isinstance(obj, dict):
        return MappingProxyType({key: _deep_freeze(value) for key, value in obj.items()})
    if isinstance(obj, list):
        return tuple(_deep_freeze(item) for item in obj)
    return obj


def _deep_thaw(obj: Any) -> Any:
    """Recursively convert immutable containers back to mutable equivalents.

    ``MappingProxyType`` instances become dicts and tuples become lists. All
    other values are preserved. The result is independent of the input.
    """
    if isinstance(obj, MappingProxyType):
        return {key: _deep_thaw(value) for key, value in obj.items()}
    if isinstance(obj, tuple):
        return [_deep_thaw(item) for item in obj]
    return obj


def _deep_freeze_arguments(v: Mapping[str, Any] | None) -> MappingProxyType[str, Any]:
    """Deep-freeze tool arguments into an immutable top-level mapping."""
    if v is None:
        return MappingProxyType({})
    return MappingProxyType({key: _deep_freeze(value) for key, value in v.items()})


class ApprovalRequest(BaseModel):
    """Immutable approval request captured at creation time.

    The arguments field is deep-frozen at construction so that neither the
    original input nor mutations through the model can alter it. Arguments
    cannot be reassigned after initialization; other fields remain mutable
    for lifecycle updates by the service layer.
    """

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        description="Unique approval request identifier (16-char hex)",
    )
    tool_name: str = Field(description="Name of the tool requiring approval")
    arguments: Mapping[str, Any] = Field(
        description="Tool arguments captured at creation; deep-immutable"
    )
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
    def _normalize_arguments(cls, v: Any) -> Any:
        """Treat explicit None arguments as an empty mapping."""
        return {} if v is None else v

    @field_validator("arguments", mode="after")
    @classmethod
    def _freeze_arguments(cls, v: Mapping[str, Any]) -> MappingProxyType[str, Any]:
        """Deep-freeze arguments so they cannot be mutated through the model."""
        return _deep_freeze_arguments(v)

    @model_validator(mode="after")
    def _mark_arguments_initialized(self) -> ApprovalRequest:
        """Record that arguments are locked against reassignment."""
        object.__setattr__(self, "_arguments_initialized", True)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Block reassignment of arguments after model initialization."""
        if name == "arguments" and getattr(self, "_arguments_initialized", False):
            raise AttributeError(
                "Cannot reassign 'arguments' after model initialization. "
                "Arguments are immutable once the approval request is created."
            )
        super().__setattr__(name, value)

    @field_serializer("arguments")
    def _serialize_arguments(self, v: Mapping[str, Any]) -> dict[str, Any]:
        """Serialize arguments as mutable, independent dicts and lists."""
        return cast(dict[str, Any], _deep_thaw(v))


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
