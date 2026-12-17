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
    """Raised when a tool execution fails."""

    def __init__(
        self,
        message: str,
        tool_name: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details)
        self.tool_name = tool_name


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
