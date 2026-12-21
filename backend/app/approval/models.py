"""Approval domain models and state machine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator

from app.core.exceptions import InvalidStateTransitionError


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
    ApprovalStatus.APPROVED: {
        ApprovalStatus.EXECUTING,
        ApprovalStatus.EXPIRED,
    },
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

_ID_PATTERN = r"^[0-9a-f]{16}$"

_VALID_AUDIT_EVENT_TYPES = frozenset(
    {
        "created",
        "approved",
        "rejected",
        "expired",
        "execution_claimed",
        "completed",
        "failed",
        "reconciliation_required",
    }
)
_REDACTED = "[REDACTED]"
_SENSITIVE_DETAIL_KEY_MARKERS = (
    "argument",
    "secret",
    "password",
    "passwd",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
    "cookie",
    "session",
)

_EXECUTED_STATUS_VALUES = {
    "executing",
    "completed",
    "failed",
    "requires_reconciliation",
}
_REQUIRED_EXECUTED_AT_VALUES = {
    "completed",
    "failed",
    "requires_reconciliation",
}
_ERROR_STATUS_VALUES = {"failed", "requires_reconciliation"}


def _deep_freeze(obj: Any) -> Any:
    """Recursively convert mutable containers to immutable equivalents.

    Mappings become ``MappingProxyType`` instances and lists/tuples become
    tuples. All other values, including immutable scalars, are preserved.
    """
    if isinstance(obj, Mapping):
        return MappingProxyType({key: _deep_freeze(value) for key, value in obj.items()})
    if isinstance(obj, list | tuple):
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


def _validate_argument_value(value: Any, path: str) -> None:
    """Reject argument values that are not JSON-compatible or safely freezable."""
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_argument_value(nested, f"{path}.{key}")
        return
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _validate_argument_value(item, f"{path}[{index}]")
        return
    raise ValueError(f"{path} contains unsupported argument value type '{type(value).__name__}'")


def _deep_freeze_arguments(v: Mapping[str, Any] | None) -> MappingProxyType[str, Any]:
    """Validate and deep-freeze tool arguments into an immutable mapping."""
    if v is None:
        return MappingProxyType({})
    if not isinstance(v, Mapping):
        raise ValueError("arguments must be a mapping")
    _validate_argument_value(v, "arguments")
    return MappingProxyType({key: _deep_freeze(value) for key, value in v.items()})


def _normalized_timestamp(value: datetime) -> datetime:
    """Normalize a datetime to naive UTC for consistent comparisons."""
    if value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def _validate_timestamps(
    created_at: datetime,
    updated_at: datetime,
    expires_at: datetime | None,
    executed_at: datetime | None,
) -> None:
    """Validate ordering and consistency of request timestamps."""
    created = _normalized_timestamp(created_at)
    if _normalized_timestamp(updated_at) < created:
        raise ValueError("updated_at must not be earlier than created_at")
    if expires_at is not None and _normalized_timestamp(expires_at) <= created:
        raise ValueError("expires_at must be later than created_at")
    if executed_at is not None and _normalized_timestamp(executed_at) < created:
        raise ValueError("executed_at must not be earlier than created_at")


def _validate_execution_metadata(
    status: ApprovalStatus | ExecutionStatus,
    execution_result: Any,
    execution_error: str | None,
    executed_at: datetime | None,
    reconciliation_notes: str | None,
) -> None:
    """Validate that execution metadata is consistent with the lifecycle status."""
    status_value = status.value
    if execution_result is not None and status_value != "completed":
        raise ValueError("execution_result is only valid when status is 'completed'")
    if execution_error is not None:
        if not execution_error.strip():
            raise ValueError("execution_error must not be empty")
        if status_value not in _ERROR_STATUS_VALUES:
            raise ValueError(
                "execution_error is only valid when status is 'failed' "
                "or 'requires_reconciliation'"
            )
    if status_value == "failed" and execution_error is None:
        raise ValueError("status 'failed' requires execution_error")
    if reconciliation_notes is not None and status_value != "requires_reconciliation":
        raise ValueError(
            "reconciliation_notes are only valid when status is 'requires_reconciliation'"
        )
    if executed_at is not None and status_value not in _EXECUTED_STATUS_VALUES:
        raise ValueError("executed_at is only valid after execution has started")
    if status_value in _REQUIRED_EXECUTED_AT_VALUES and executed_at is None:
        raise ValueError(f"status '{status_value}' requires executed_at")


def _is_sensitive_detail_key(key: str) -> bool:
    """Return True if an audit detail key is sensitive and must be redacted."""
    normalized = key.lower().replace("-", "_")
    return any(marker in normalized for marker in _SENSITIVE_DETAIL_KEY_MARKERS)


def _sanitize_audit_details(value: Any) -> Any:
    """Recursively copy audit details, redacting sensitive keys."""
    if isinstance(value, Mapping):
        return {
            key: (
                _REDACTED
                if isinstance(key, str) and _is_sensitive_detail_key(key)
                else _sanitize_audit_details(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_audit_details(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_audit_details(item) for item in value)
    return value


class ApprovalRequest(BaseModel):
    """Immutable approval request captured at creation time.

    The arguments field is deep-frozen at construction so that neither the
    original input nor mutations through the model can alter it. Arguments
    cannot be reassigned after initialization; other fields remain mutable
    for lifecycle updates by the service layer.
    """

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        pattern=_ID_PATTERN,
        description="Unique approval request identifier (16-char hex)",
    )
    tool_name: str = Field(min_length=1, description="Name of the tool requiring approval")
    owner_id: str = Field(
        default="__legacy_unassigned__",
        min_length=1,
        description="Authenticated owner identifier for this approval request",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation identifier this approval is associated with",
    )
    batch_id: str | None = Field(
        default=None,
        description=(
            "Optional batch identifier linking this approval to its "
            "originating deferred-call batch"
        ),
    )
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

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, v: str) -> str:
        """Reject blank tool names."""
        if not v.strip():
            raise ValueError("tool_name must not be empty or whitespace")
        return v

    @field_validator("owner_id")
    @classmethod
    def _validate_owner_id(cls, v: str) -> str:
        """Reject blank owner IDs."""
        if not v.strip():
            raise ValueError("owner_id must not be empty or whitespace")
        return v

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

    @model_validator(mode="after")
    def _validate_request_invariants(self) -> ApprovalRequest:
        """Validate timestamp and execution metadata invariants."""
        _validate_timestamps(self.created_at, self.updated_at, self.expires_at, self.executed_at)
        _validate_execution_metadata(
            self.status,
            self.execution_result,
            self.execution_error,
            self.executed_at,
            self.reconciliation_notes,
        )
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """Block arguments reassignment and keep failed updates atomic."""
        if name == "arguments" and getattr(self, "_arguments_initialized", False):
            raise AttributeError(
                "Cannot reassign 'arguments' after model initialization. "
                "Arguments are immutable once the approval request is created."
            )
        if not getattr(self, "_arguments_initialized", False) or (
            name not in type(self).model_fields
        ):
            super().__setattr__(name, value)
            return

        had_previous = name in self.__dict__
        previous = self.__dict__.get(name)
        fields_set = set(self.__pydantic_fields_set__)
        try:
            super().__setattr__(name, value)
        except Exception:
            if had_previous:
                self.__dict__[name] = previous
            else:
                self.__dict__.pop(name, None)
            self.__pydantic_fields_set__.clear()
            self.__pydantic_fields_set__.update(fields_set)
            raise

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

    @model_validator(mode="after")
    def _validate_result_invariants(self) -> ApprovalResult:
        """Validate execution metadata consistency for the result status."""
        _validate_execution_metadata(
            self.status,
            self.execution_result,
            self.execution_error,
            self.executed_at,
            self.reconciliation_notes,
        )
        return self


class AuditEvent(BaseModel):
    """Audit log entry for approval lifecycle events."""

    id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        pattern=_ID_PATTERN,
        description="Unique audit event identifier",
    )
    approval_request_id: str = Field(min_length=1, description="Reference to approval request")
    event_type: str = Field(
        description="Event type: created, approved, rejected, expired, "
        "execution_claimed, completed, failed, reconciliation_required"
    )
    details: dict[str, Any] | None = Field(default=None, description="Sanitized event details")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Event timestamp")

    @field_validator("approval_request_id")
    @classmethod
    def _validate_approval_request_id(cls, v: str) -> str:
        """Reject blank approval request references."""
        if not v.strip():
            raise ValueError("approval_request_id must not be empty or whitespace")
        return v

    @field_validator("event_type")
    @classmethod
    def _validate_event_type(cls, v: str) -> str:
        """Restrict event types to the documented lifecycle event set."""
        if v not in _VALID_AUDIT_EVENT_TYPES:
            allowed = ", ".join(sorted(_VALID_AUDIT_EVENT_TYPES))
            raise ValueError(f"event_type must be one of: {allowed}")
        return v

    @field_validator("details", mode="after")
    @classmethod
    def _sanitize_details(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        """Recursively redact sensitive keys from stored audit details."""
        if v is None:
            return None
        return cast(dict[str, Any], _sanitize_audit_details(v))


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


def ensure_valid_transition(from_status: ApprovalStatus, to_status: ApprovalStatus) -> None:
    """Raise InvalidStateTransitionError when a transition is not allowed."""
    if not validate_transition(from_status, to_status):
        raise InvalidStateTransitionError(
            f"Invalid approval state transition from '{from_status.value}' "
            f"to '{to_status.value}'",
            from_status=from_status.value,
            to_status=to_status.value,
        )


def is_terminal(status: ApprovalStatus) -> bool:
    """Check if a status is terminal (no further transitions allowed)."""
    return status in TERMINAL_STATES
