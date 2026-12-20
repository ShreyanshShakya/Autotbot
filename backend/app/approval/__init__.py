"""Approval domain models and state machine."""

from app.approval.models import (
    ApprovalRequest,
    ApprovalResult,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    ensure_valid_transition,
    is_terminal,
    validate_transition,
)

__all__ = [
    "ApprovalRequest",
    "ApprovalResult",
    "ApprovalStatus",
    "AuditEvent",
    "ExecutionStatus",
    "ensure_valid_transition",
    "is_terminal",
    "validate_transition",
]
