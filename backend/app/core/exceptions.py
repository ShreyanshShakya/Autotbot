"""Custom exceptions for Autobot."""

from typing import Any


class AutobotError(Exception):
    """Base exception for Autobot errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(AutobotError):
    """Raised when configuration is invalid or missing."""

    pass


class ToolError(AutobotError):
    """Raised when a tool execution fails.

    A generic ``ToolError`` does not imply that no external side effect
    occurred. Execution coordination therefore treats it as an ambiguous
    outcome unless it is the narrowly scoped
    :class:`ConfirmedNoSideEffectError` subclass.
    """

    def __init__(
        self,
        message: str,
        tool_name: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.tool_name = tool_name


class ConfirmedNoSideEffectError(ToolError):
    """Explicitly reports a tool failure that occurred before any side effect.

    Tools must use this subclass only when they can guarantee that no external
    state changed and no side effect remains in flight. Execution coordination
    persists such failures as terminal ``FAILED``. All other ``ToolError``
    instances are treated as ambiguous and require reconciliation.
    """


class ToolNotFoundError(AutobotError):
    """Raised when a requested tool is not registered."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(f"Tool '{tool_name}' not found", {"tool_name": tool_name})
        self.tool_name = tool_name


class ToolRegistrationError(AutobotError):
    """Raised when tool registration fails."""

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(
            f"Failed to register tool '{tool_name}': {reason}",
            {"tool_name": tool_name, "reason": reason},
        )
        self.tool_name = tool_name
        self.reason = reason


class AgentError(AutobotError):
    """Raised when agent execution fails."""

    pass


class LLMError(AutobotError):
    """Raised when LLM communication fails."""

    pass


class ValidationError(AutobotError):
    """Raised when input validation fails."""

    pass


class ApprovalRequiredError(AutobotError):
    """Raised when an action requires human approval."""

    def __init__(
        self,
        message: str,
        action: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.action = action


class ApprovalError(AutobotError):
    """Base exception for approval-related errors."""

    pass


class ConflictError(ApprovalError):
    """Raised when an operation conflicts with the current state."""

    def __init__(
        self,
        message: str,
        approval_id: str,
        current_status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.approval_id = approval_id
        self.current_status = current_status


class ApprovalExpiredError(ConflictError):
    """Raised when an approval request has passed its expiry timestamp."""


class ToolPolicyError(ApprovalError):
    """Raised when tool metadata or permissions conflict with approval policy."""

    def __init__(
        self,
        message: str,
        tool_name: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged_details: dict[str, Any] = {"tool_name": tool_name}
        if details is not None:
            merged_details.update(details)
        super().__init__(message, merged_details)
        self.tool_name = tool_name


class InvalidStateTransitionError(ApprovalError):
    """Raised when an invalid state transition is attempted."""

    def __init__(
        self,
        message: str,
        from_status: str,
        to_status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.from_status = from_status
        self.to_status = to_status


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval request is not found."""

    def __init__(self, approval_id: str) -> None:
        super().__init__(
            f"Approval request '{approval_id}' not found",
            {"approval_id": approval_id},
        )
        self.approval_id = approval_id


class ExecutionError(ApprovalError):
    """Raised when tool execution fails after approval."""

    def __init__(
        self,
        message: str,
        approval_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.approval_id = approval_id


class ReconciliationRequiredError(ApprovalError):
    """Raised when an approval request requires manual reconciliation."""

    def __init__(
        self,
        message: str,
        approval_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.approval_id = approval_id
