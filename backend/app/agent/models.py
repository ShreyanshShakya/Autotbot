"""Data models for agent orchestration results."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ExecutionStatus(StrEnum):
    """Execution status of the agent."""

    COMPLETED = "completed"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    ERROR = "error"
    PENDING_APPROVAL = "pending_approval"


class ToolExecutionSummary(BaseModel):
    """Summary of a tool execution."""

    tool_name: str = Field(description="Name of the executed tool")
    arguments: dict[str, Any] = Field(description="Arguments passed to the tool")
    success: bool = Field(description="Whether execution succeeded")
    result_data: Any = Field(default=None, description="Result data if successful")
    error: str | None = Field(default=None, description="Error message if failed")
    requires_approval: bool = Field(default=False, description="Whether tool requires approval")
    approved: bool = Field(default=False, description="Whether tool was approved for execution")


class PendingAction(BaseModel):
    """Represents a pending action requiring approval.

    Deferred calls extend this model with original LLM tool-call correlation
    and batch lifecycle metadata so that deferred execution can be validated
    against approval decisions and recovered after restart.
    """

    tool_name: str = Field(description="Name of the tool requiring approval")
    arguments: dict[str, Any] = Field(description="Validated arguments for the tool")
    permission: str = Field(description="Permission level of the tool")
    approval_requirement: str = Field(description="Approval requirement")
    reason: str = Field(description="Reason why approval is needed")
    approval_id: str | None = Field(
        default=None,
        description="Persisted approval request identifier, if created",
    )
    tool_call_id: str | None = Field(
        default=None,
        description="Original LLM tool-call ID for correlation",
    )
    batch_id: str | None = Field(
        default=None,
        description="Batch identifier linking deferred calls to their originating approval batch",
    )
    created_at: datetime | None = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timestamp when the deferred call was created",
    )
    execution_state: str = Field(
        default="deferred",
        description=(
            "Execution lifecycle state: deferred, executed, failed, " "requires_reconciliation"
        ),
    )


class AgentResult(BaseModel):
    """Result of agent execution."""

    final_response: str = Field(description="Final response to the user")
    status: ExecutionStatus = Field(description="Execution status")
    iterations: int = Field(description="Number of iterations executed")
    tool_executions: list[ToolExecutionSummary] = Field(
        default_factory=list, description="Summaries of tool executions"
    )
    pending_actions: list[PendingAction] = Field(
        default_factory=list, description="Actions requiring approval"
    )
    deferred_calls: list[PendingAction] = Field(
        default_factory=list,
        description="READ + NONE calls deferred due to approval-required calls in batch",
    )
    conversation_history: list[dict[str, Any]] = Field(
        default_factory=list, description="Conversation history for continuation"
    )
    error: str | None = Field(default=None, description="Error message if execution failed")


class AgentExecutionError(Exception):
    """Exception for agent execution errors."""

    def __init__(
        self,
        message: str,
        status: ExecutionStatus = ExecutionStatus.ERROR,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details or {}
