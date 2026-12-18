"""Approval domain models and state machine."""

from app.approval.models import (
    ApprovalRequest,
    ApprovalResult,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    is_terminal,
    validate_transition,
)

__all__ = [
    "ApprovalRequest",
    "ApprovalResult",
    "ApprovalStatus",
    "AuditEvent",
    "ExecutionStatus",
    "is_terminal",
    "validate_transition",
]
