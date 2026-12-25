"""Agent orchestrator for coordinating LLM and tool execution."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.agent.llm_client import LLMClient, LLMMessage
from app.agent.models import (
    AgentExecutionError,
    AgentResult,
    ExecutionStatus,
    PendingAction,
    ToolExecutionSummary,
)
from app.agent.system_prompt import get_system_prompt
from app.agent.trace_context import execution_trace_id
from app.approval.service import ApprovalService
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    ConfirmedNoSideEffectError,
    LLMError,
    ToolNotFoundError,
)
from app.tools.base import ToolApproval, ToolPermission, ToolResult, truncate_tool_result_data
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ProcessedToolCall:
    """Result of validating a single tool call without executing it."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    tool: Any
    permission: ToolPermission
    approval: ToolApproval
    can_execute: bool
    reason: str | None = None
    error: str | None = None


class AgentOrchestrator:
    """Orchestrates agent execution loop.

    Coordinates:
    - User instructions
    - LLM requests
    - Tool selection
    - Tool execution
    - Execution iteration limits
    - Approval-required action delegation to ApprovalService
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        registry: ToolRegistry | None = None,
        settings: Settings | None = None,
        max_iterations: int | None = None,
        approval_service: ApprovalService | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client or LLMClient(self._settings)
        self._registry = registry or ToolRegistry()
        self._max_iterations = max_iterations or self._settings.max_agent_iterations
        self._approval_service = approval_service

    @property
    def max_iterations(self) -> int:
        """Maximum execution iterations."""
        return self._max_iterations

    async def close(self) -> None:
        await self._llm_client.close()

    def is_ready(self) -> bool:
        """Check if orchestrator is ready for execution."""
        return self._llm_client.is_configured()

    async def execute(
        self,
        user_message: str,
        conversation_history: list[dict[str, Any]] | None = None,
        owner_id: str | None = None,
        batch_id: str | None = None,
    ) -> AgentResult:
        """Execute an agent task and emit a sanitized end-to-end duration event."""
        execution_id = uuid4().hex
        started = time.perf_counter()
        trace_token = execution_trace_id.set(execution_id)
        outcome = "failed"
        result: AgentResult | None = None
        try:
            result = await self._execute(
                user_message=user_message,
                conversation_history=conversation_history,
                owner_id=owner_id,
                batch_id=batch_id,
            )
            outcome = result.status.value
            return result
        finally:
            logger.info(
                "Agent execution completed",
                extra={
                    "execution_id": execution_id,
                    "operation": "agent_execute",
                    "outcome": outcome,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    "iterations": result.iterations if result is not None else None,
                    "tool_count": len(result.tool_executions) if result is not None else None,
                },
            )
            execution_trace_id.reset(trace_token)

    async def _execute(
        self,
        user_message: str,
        conversation_history: list[dict[str, Any]] | None = None,
        owner_id: str | None = None,
        batch_id: str | None = None,
    ) -> AgentResult:
        """Execute an agent task from a natural language instruction.

        Args:
            user_message: Natural language instruction from user.
            conversation_history: Optional previous conversation history.
            owner_id: Authenticated owner identifier.
            batch_id: Optional batch identifier linking deferred calls and
                approvals from the same LLM tool-call batch. Generated when
                not supplied.

        Returns:
            AgentResult with execution outcome.

        Raises:
            ConfigurationError: If LLM not configured.
            AgentExecutionError: If execution fails unexpectedly.
        """
        if batch_id is None:
            batch_id = uuid4().hex[:16]

        if not self.is_ready():
            raise ConfigurationError(
                "Agent not ready: OpenRouter credentials not configured. "
                "Set OPENROUTER_API_KEY to enable agent execution."
            )

        # Validate and sanitize conversation history
        validated_history = self._validate_conversation_history(conversation_history or [])

        # Initialize conversation
        current_user_message = LLMMessage(role="user", content=user_message)
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=get_system_prompt()),
            *validated_history,
            current_user_message,
        ]

        # Get tool definitions from injected registry
        tool_definitions = self._registry.get_llm_functions()

        tool_executions: list[ToolExecutionSummary] = []
        pending_actions: list[PendingAction] = []
        deferred_calls: list[PendingAction] = []
        # Signatures of auto-executed read calls, used to stop the model
        # burning iterations repeating an identical call.
        executed_signatures: set[str] = set()
        iterations = 0
        force_synthesis_next_iteration = False
        execution_deadline = time.monotonic() + self._settings.overall_execution_timeout_seconds

        try:
            while iterations < self._max_iterations:
                remaining_seconds = execution_deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise AgentExecutionError(
                        "Overall agent execution deadline exceeded",
                        status=ExecutionStatus.ERROR,
                        details={"iterations": iterations, "error_type": "ExecutionTimeout"},
                    )
                iterations += 1
                logger.debug(f"Agent iteration {iterations}/{self._max_iterations}")

                # Reserve the final iteration for synthesis: forbid further
                # tool calls so gathered results are turned into an answer
                # instead of the loop ending on an unanswered tool result.
                is_synthesis_iteration = (
                    iterations >= self._max_iterations or force_synthesis_next_iteration
                )
                force_synthesis_next_iteration = False
                if is_synthesis_iteration and tool_definitions:
                    messages.append(
                        LLMMessage(
                            role="system",
                            content=(
                                "This is the synthesis step. Do not call any more "
                                "tools. Answer the user now using the tool "
                                "results already gathered; if they are "
                                "insufficient, say what is missing."
                            ),
                        )
                    )
                request_messages = self._trim_conversation_context(
                    messages, current_user_message
                )
                request_timeout = min(
                    float(self._settings.llm_request_timeout_seconds),
                    max(0.001, execution_deadline - time.monotonic()),
                )
                try:
                    async with asyncio.timeout(request_timeout):
                        response = await self._llm_client.chat_completion(
                            messages=request_messages,
                            tools=tool_definitions if tool_definitions else None,
                            tool_choice=(
                                "none" if is_synthesis_iteration else "auto"
                            )
                            if tool_definitions
                            else None,
                        )
                except TimeoutError as exc:
                    if time.monotonic() >= execution_deadline:
                        raise AgentExecutionError(
                            "Overall agent execution deadline exceeded during LLM request",
                            status=ExecutionStatus.ERROR,
                            details={"iterations": iterations, "error_type": "ExecutionTimeout"},
                        ) from exc
                    raise LLMError(
                        f"LLM request exceeded {self._settings.llm_request_timeout_seconds} seconds"
                    ) from exc

                if is_synthesis_iteration and response.tool_calls:
                    # Model ignored tool_choice="none"; do not execute.
                    return AgentResult(
                        final_response=(
                            "Maximum iterations reached. The task may be incomplete. "
                            f"Executed {iterations} iterations."
                        ),
                        status=ExecutionStatus.MAX_ITERATIONS_REACHED,
                        iterations=iterations,
                        tool_executions=tool_executions,
                        pending_actions=pending_actions,
                        deferred_calls=deferred_calls,
                        conversation_history=self._messages_to_history(messages),
                    )

                # If no tool calls, return final response (handles empty content gracefully)
                if not response.tool_calls:
                    final_content = response.content or "No response generated."
                    # If there are pending actions, status should be PENDING_APPROVAL
                    status = (
                        ExecutionStatus.PENDING_APPROVAL
                        if pending_actions
                        else ExecutionStatus.COMPLETED
                    )
                    return AgentResult(
                        final_response=final_content,
                        status=status,
                        iterations=iterations,
                        tool_executions=tool_executions,
                        pending_actions=pending_actions,
                        deferred_calls=deferred_calls,
                        conversation_history=self._messages_to_history(messages),
                    )

                # Validate the complete batch before adding any tool-call envelope
                # to the conversation or executing any tool.
                batch_error = self._validate_tool_call_batch(response.tool_calls)
                if batch_error:
                    tool_executions.append(
                        ToolExecutionSummary(
                            tool_name="unknown",
                            arguments={},
                            success=False,
                            error=batch_error,
                        )
                    )
                    return AgentResult(
                        final_response=f"Rejected malformed tool-call response: {batch_error}",
                        status=ExecutionStatus.ERROR,
                        iterations=iterations,
                        tool_executions=tool_executions,
                        pending_actions=pending_actions,
                        deferred_calls=deferred_calls,
                        conversation_history=self._messages_to_history(messages),
                        error=batch_error,
                    )

                assistant_message = LLMMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                messages.append(assistant_message)

                # Phase 1: Validate all tool calls without executing any.
                processed_calls: list[_ProcessedToolCall] = []
                for tool_call in response.tool_calls:
                    processed = await self._process_tool_call(tool_call)
                    processed_calls.append(processed)

                # Phase 2: Apply the all-or-nothing batch execution gate.
                # Separate error cases from approval-required cases.
                # - Error cases (unknown tool, malformed args): fail immediately,
                #   do not create approval requests.
                # - Approval-required cases: persist via ApprovalService, do not execute.
                # - If ANY call requires approval, NONE of the READ + NONE calls execute.
                error_calls: list[_ProcessedToolCall] = []
                approval_calls: list[_ProcessedToolCall] = []
                auto_calls: list[_ProcessedToolCall] = []

                for processed in processed_calls:
                    if processed.error is not None:
                        error_calls.append(processed)
                    elif not processed.can_execute:
                        approval_calls.append(processed)
                    else:
                        auto_calls.append(processed)

                # Handle error calls first (they fail regardless of batch composition).
                for processed in error_calls:
                    tool_executions.append(
                        ToolExecutionSummary(
                            tool_name=processed.tool_name,
                            arguments=processed.arguments,
                            success=False,
                            error=processed.error,
                            requires_approval=False,
                            approved=False,
                        )
                    )
                    tool_response = LLMMessage(
                        role="tool",
                        tool_call_id=processed.tool_call_id,
                        content=json.dumps(
                            {
                                "success": False,
                                "error": processed.error,
                                "tool_name": processed.tool_name,
                            }
                        ),
                    )
                    messages.append(tool_response)

                # If any call requires approval, the entire batch is gated.
                # READ + NONE calls are deferred; approval-required calls are persisted.
                if approval_calls:
                    for processed in approval_calls:
                        if self._approval_service is not None:
                            approval = await self._approval_service.create(
                                processed.tool_name,
                                processed.arguments,
                                owner_id=owner_id or "__legacy_unassigned__",
                                actor=owner_id or "__legacy_unassigned__",
                                batch_id=batch_id,
                            )
                            approval_id = approval.id
                        else:
                            approval_id = None
                        pending_action = PendingAction(
                            tool_name=processed.tool_name,
                            arguments=processed.arguments,
                            permission=processed.permission.value,
                            approval_requirement=processed.approval.value,
                            reason=processed.reason
                            or (f"Tool '{processed.tool_name}' requires human approval"),
                            approval_id=approval_id,
                            tool_call_id=processed.tool_call_id,
                        )
                        pending_actions.append(pending_action)

                        tool_response = LLMMessage(
                            role="tool",
                            tool_call_id=processed.tool_call_id,
                            content=json.dumps(
                                {
                                    "status": "pending_approval",
                                    "message": pending_action.reason,
                                    "tool_name": processed.tool_name,
                                    "approval_id": approval_id,
                                }
                            ),
                        )
                        messages.append(tool_response)

                    for processed in auto_calls:
                        deferred_call = PendingAction(
                            tool_name=processed.tool_name,
                            arguments=processed.arguments,
                            permission=processed.permission.value,
                            approval_requirement=processed.approval.value,
                            reason=("Deferred due to approval-required calls in batch"),
                            approval_id=None,
                            tool_call_id=processed.tool_call_id,
                            batch_id=batch_id,
                        )
                        deferred_calls.append(deferred_call)

                        tool_response = LLMMessage(
                            role="tool",
                            tool_call_id=processed.tool_call_id,
                            content=json.dumps(
                                {
                                    "status": "deferred",
                                    "message": (
                                        "Batch contains approval-required calls; "
                                        "automatic calls deferred pending approval decisions."
                                    ),
                                    "tool_name": processed.tool_name,
                                }
                            ),
                        )
                        messages.append(tool_response)
                else:
                    # Preserve the all-or-nothing approval gate. Within an
                    # ungated batch, only explicitly opted-in contiguous runs
                    # may overlap; all other tools remain sequential.
                    index = 0
                    while index < len(auto_calls):
                        processed = auto_calls[index]
                        if not processed.tool.supports_concurrent_execution:
                            summary, tool_response = await self._execute_auto_tool_call(
                                processed, executed_signatures, execution_deadline
                            )
                            tool_executions.append(summary)
                            messages.append(tool_response)
                            index += 1
                            continue

                        concurrent_run: list[_ProcessedToolCall] = []
                        while (
                            index < len(auto_calls)
                            and auto_calls[index].tool.supports_concurrent_execution
                        ):
                            concurrent_run.append(auto_calls[index])
                            index += 1

                        # Reserve signatures before launching tasks so identical
                        # calls in the same batch can never race each other.
                        unique_calls: list[_ProcessedToolCall] = []
                        run_results: dict[str, tuple[ToolExecutionSummary, LLMMessage]] = {}
                        for candidate in concurrent_run:
                            signature = (
                                candidate.tool_name
                                + ":"
                                + json.dumps(candidate.arguments, sort_keys=True, default=str)
                            )
                            if signature in executed_signatures:
                                run_results[candidate.tool_call_id] = self._duplicate_tool_call_result(
                                    candidate
                                )
                            else:
                                executed_signatures.add(signature)
                                unique_calls.append(candidate)

                        semaphore = asyncio.Semaphore(
                            self._settings.max_concurrent_tool_executions
                        )

                        async def execute_bounded(
                            candidate: _ProcessedToolCall,
                        ) -> tuple[str, tuple[ToolExecutionSummary, LLMMessage]]:
                            async with semaphore:
                                result = await self._execute_auto_tool_call(
                                    candidate,
                                    executed_signatures,
                                    execution_deadline,
                                    signature_already_reserved=True,
                                )
                                return candidate.tool_call_id, result

                        if unique_calls:
                            completed = await asyncio.gather(
                                *(execute_bounded(candidate) for candidate in unique_calls)
                            )
                            run_results.update(completed)

                        # Emit results in the original LLM-declared order,
                        # independent of task completion order.
                        for candidate in concurrent_run:
                            summary, tool_response = run_results[candidate.tool_call_id]
                            tool_executions.append(summary)
                            messages.append(tool_response)

                # Repeated identical tool calls cannot make progress. Force
                # the next LLM request into synthesis instead of spending the
                # remaining iteration budget retrying the same operation.
                if any(
                    summary.error == "Duplicate tool call skipped"
                    for summary in tool_executions
                ):
                    force_synthesis_next_iteration = True

            if time.monotonic() >= execution_deadline:
                raise AgentExecutionError(
                    "Overall agent execution deadline exceeded",
                    status=ExecutionStatus.ERROR,
                    details={"iterations": iterations, "error_type": "ExecutionTimeout"},
                )

            # Max iterations reached
            # If there are pending actions, status should be PENDING_APPROVAL
            # (max iterations reached takes precedence over pending approval)
            status = ExecutionStatus.MAX_ITERATIONS_REACHED
            return AgentResult(
                final_response=(
                    "Maximum iterations reached. The task may be incomplete. "
                    f"Executed {iterations} iterations."
                ),
                status=status,
                iterations=iterations,
                tool_executions=tool_executions,
                pending_actions=pending_actions,
                deferred_calls=deferred_calls,
                conversation_history=self._messages_to_history(messages),
            )

        except AgentExecutionError:
            raise
        except LLMError as e:
            raise AgentExecutionError(
                f"LLM communication failed: {e}",
                status=ExecutionStatus.ERROR,
                details={"iterations": iterations, "error_type": "LLMError"},
            ) from e
        except Exception as e:
            logger.exception("Unexpected error during agent execution")
            raise AgentExecutionError(
                f"Agent execution failed: {e}",
                status=ExecutionStatus.ERROR,
                details={"iterations": iterations, "error_type": type(e).__name__},
            ) from e

    @staticmethod
    def _duplicate_tool_call_result(
        processed: _ProcessedToolCall,
    ) -> tuple[ToolExecutionSummary, LLMMessage]:
        """Build the stable response for an identical read already executed."""
        summary = ToolExecutionSummary(
            tool_name=processed.tool_name,
            arguments=processed.arguments,
            success=False,
            error="Duplicate tool call skipped",
            requires_approval=False,
            approved=False,
        )
        response = LLMMessage(
            role="tool",
            tool_call_id=processed.tool_call_id,
            content=json.dumps(
                {
                    "success": False,
                    "error": (
                        "This exact tool call was already executed earlier in this task. "
                        "Use that earlier result; do not repeat the call. Answer the user "
                        "now if you have enough information."
                    ),
                    "tool_name": processed.tool_name,
                }
            ),
        )
        return summary, response

    async def _execute_auto_tool_call(
        self,
        processed: _ProcessedToolCall,
        executed_signatures: set[str],
        execution_deadline: float,
        *,
        signature_already_reserved: bool = False,
    ) -> tuple[ToolExecutionSummary, LLMMessage]:
        """Execute one approved-for-auto read and normalize its bounded result."""
        signature = (
            processed.tool_name
            + ":"
            + json.dumps(processed.arguments, sort_keys=True, default=str)
        )
        if not signature_already_reserved:
            if signature in executed_signatures:
                return self._duplicate_tool_call_result(processed)
            executed_signatures.add(signature)

        tool_started = time.perf_counter()
        tool_outcome = "failed"
        try:
            tool_timeout = min(
                float(self._settings.tool_execution_timeout_seconds),
                max(0.001, execution_deadline - time.monotonic()),
            )
            async with asyncio.timeout(tool_timeout):
                tool_result = await processed.tool.execute(processed.arguments)
        except ConfirmedNoSideEffectError as exc:
            logger.warning(
                "Confirmed no-side-effect failure for '%s': %s",
                processed.tool_name,
                exc,
            )
            tool_result = ToolResult(
                success=False,
                error=str(exc),
                confirmed_no_side_effect=True,
            )
        except Exception as exc:
            logger.exception("Tool execution failed for '%s'", processed.tool_name)
            tool_result = ToolResult(
                success=False,
                error=f"Tool execution failed: {type(exc).__name__}",
            )
        finally:
            logger.info(
                "Agent tool execution completed",
                extra={
                    "operation": "tool_execute",
                    "execution_id": execution_trace_id.get(),
                    "tool_name": processed.tool_name,
                    "outcome": (
                        "success" if "tool_result" in locals() and tool_result.success
                        else "failed"
                    ),
                    "duration_ms": round((time.perf_counter() - tool_started) * 1000, 2),
                },
            )

        truncated_data, truncated_error, was_truncated = truncate_tool_result_data(
            tool_result.data,
            self._settings.max_tool_result_size_bytes,
            success=tool_result.success,
            error=tool_result.error,
        )
        if was_truncated or truncated_error is not None:
            tool_result = ToolResult(
                success=tool_result.success,
                data=truncated_data,
                error=truncated_error,
                confirmed_no_side_effect=tool_result.confirmed_no_side_effect,
            )

        summary = ToolExecutionSummary(
            tool_name=processed.tool_name,
            arguments=processed.arguments,
            success=tool_result.success,
            result_data=tool_result.data,
            error=tool_result.error,
            requires_approval=False,
            approved=True,
        )
        response = LLMMessage(
            role="tool",
            tool_call_id=processed.tool_call_id,
            content=json.dumps(
                {
                    "success": tool_result.success,
                    "data": tool_result.data,
                    "error": tool_result.error,
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
        return summary, response

    async def _process_tool_call(self, tool_call: dict[str, Any]) -> _ProcessedToolCall:
        """Validate a single tool call without executing it.

        Resolves the tool from the registry, validates arguments, and checks
        permission. Does not invoke the tool. Execution is deferred to the
        batch gate in ``execute()``.
        """
        tool_call_id = tool_call.get("id")
        if not tool_call_id:
            return _ProcessedToolCall(
                tool_call_id="",
                tool_name="unknown",
                arguments={},
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error="Tool call missing required 'id' field",
            )

        function = tool_call.get("function")
        if not function:
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name="unknown",
                arguments={},
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error="Tool call missing required 'function' field",
            )

        tool_name = function.get("name")
        if not tool_name:
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name="unknown",
                arguments={},
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error="Tool call missing required 'name' field",
            )

        arguments_str = function.get("arguments", "{}")
        try:
            if isinstance(arguments_str, str):
                arguments = json.loads(arguments_str)
            else:
                arguments = arguments_str
        except json.JSONDecodeError as e:
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name=tool_name,
                arguments={},
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error=f"Invalid JSON arguments: {e}",
            )

        # Validate that arguments is a dictionary
        if not isinstance(arguments, dict):
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name=tool_name,
                arguments={},
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error=(f"Tool arguments must be a JSON object, got {type(arguments).__name__}"),
            )

        # Retrieve tool from registry
        try:
            tool = self._registry.get(tool_name)
        except ToolNotFoundError:
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name=tool_name,
                arguments=arguments,
                tool=None,
                permission=ToolPermission.READ,
                approval=ToolApproval.NONE,
                can_execute=False,
                error=f"Unknown tool: '{tool_name}'",
            )

        # Validate arguments
        try:
            validated_args = tool.validate_arguments(arguments)
        except ValueError as e:
            return _ProcessedToolCall(
                tool_call_id=tool_call_id or "",
                tool_name=tool_name,
                arguments=arguments,
                tool=tool,
                permission=tool.permission,
                approval=tool.approval,
                can_execute=False,
                error=f"Argument validation failed: {e}",
            )

        # Check permission and approval
        permission = tool.permission
        approval = tool.approval
        can_execute, reason = self._check_execution_permission(
            tool_name, permission, approval, validated_args
        )

        return _ProcessedToolCall(
            tool_call_id=tool_call_id or "",
            tool_name=tool_name,
            arguments=validated_args,
            tool=tool,
            permission=permission,
            approval=approval,
            can_execute=can_execute,
            reason=reason,
        )

    def _check_execution_permission(
        self,
        tool_name: str,
        permission: ToolPermission,
        approval: ToolApproval,
        arguments: dict[str, Any],
    ) -> tuple[bool, str | None]:
        """Check if a tool can be executed based on permission and approval.

        Returns:
            Tuple of (can_execute, reason_if_blocked)
        """
        # Conservative policy for M1.1:
        # Only READ + NONE tools execute automatically
        # Everything else requires human approval

        if permission == ToolPermission.READ and approval == ToolApproval.NONE:
            return True, None

        # All other combinations require approval
        reason = (
            f"Tool '{tool_name}' requires human approval. "
            f"Permission: {permission.value}, Approval: {approval.value}. "
            "Approval functionality will be implemented in the next milestone."
        )
        return False, reason

    def _trim_conversation_context(
        self,
        messages: list[LLMMessage],
        current_user_message: LLMMessage,
    ) -> list[LLMMessage]:
        """Build a bounded LLM request without mutating the full execution history.

        System instructions and the current user request are mandatory. Older
        messages are considered newest-first. Assistant tool-call envelopes and
        all matching tool results are retained or discarded as one atomic unit;
        orphaned or incomplete tool messages are never sent.
        """
        max_messages = self._settings.max_conversation_messages
        max_bytes = self._settings.max_conversation_bytes

        def message_size(message: LLMMessage) -> int:
            payload = message.model_dump(exclude_none=True)
            return len(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )

        sizes = [message_size(message) for message in messages]
        required_indices = {
            index
            for index, message in enumerate(messages)
            if message.role == "system" or message is current_user_message
        }
        if not any(
            messages[index] is current_user_message for index in required_indices
        ):
            raise ValueError("Current user request is missing from conversation context")

        def total_size(indices: set[int]) -> int:
            count = len(indices)
            return 2 + sum(sizes[index] for index in indices) + max(0, count - 1)

        if len(required_indices) > max_messages or total_size(required_indices) > max_bytes:
            raise ValueError(
                "Required system instructions and current user request exceed "
                "the configured conversation context limits"
            )

        # Parse the message stream into atomic units. Plain user/assistant
        # messages are individual units; tool-call exchanges are indivisible.
        units: list[list[int]] = []
        index = 0
        while index < len(messages):
            message = messages[index]

            if message.role == "system":
                index += 1
                continue

            if message.role == "tool":
                # A tool result without its assistant tool-call envelope is
                # invalid context and must not be sent independently.
                index += 1
                continue

            if message.role == "assistant" and message.tool_calls:
                calls = message.tool_calls
                expected_ids = [
                    call.get("id") for call in calls if isinstance(call, dict)
                ]
                end = index + 1
                result_ids: list[str | None] = []
                while end < len(messages) and messages[end].role == "tool":
                    result_ids.append(messages[end].tool_call_id)
                    end += 1

                if (
                    len(expected_ids) == len(calls)
                    and all(isinstance(call_id, str) and call_id for call_id in expected_ids)
                    and len(set(expected_ids)) == len(expected_ids)
                    and len(result_ids) == len(expected_ids)
                    and set(result_ids) == set(expected_ids)
                ):
                    units.append(list(range(index, end)))
                # Incomplete or malformed exchanges are dropped atomically.
                index = end
                continue

            units.append([index])
            index += 1

        selected = set(required_indices)
        selected_size = total_size(selected)
        selected_count = len(selected)

        # Prefer the most recent complete units while preserving chronology
        # when the selected indices are reconstructed below.
        candidates = sorted(units, key=lambda unit: unit[-1], reverse=True)
        for unit in candidates:
            if any(item in required_indices for item in unit):
                continue
            additional_count = len(unit)
            proposed_count = selected_count + additional_count
            if proposed_count > max_messages:
                continue

            additional_bytes = sum(sizes[item] for item in unit)
            proposed_size = selected_size + additional_bytes + additional_count
            if proposed_size > max_bytes:
                continue

            selected.update(unit)
            selected_count = proposed_count
            selected_size = proposed_size

        trimmed = [message for position, message in enumerate(messages) if position in selected]
        if len(trimmed) < len(messages):
            original_size = 2 + sum(sizes) + max(0, len(messages) - 1)
            logger.debug(
                "Trimmed LLM conversation context from %d messages/%d bytes to %d messages/%d bytes",
                len(messages),
                original_size,
                len(trimmed),
                total_size(selected),
            )
        return trimmed

    def _validate_conversation_history(self, history: list[dict[str, Any]]) -> list[LLMMessage]:
        """Accept only plain-text user/assistant history supplied by the client.

        Tool-call exchanges are deliberately excluded: matching a tool_call_id
        proves protocol shape, not that the tool response was produced by this
        server. Until conversation state has server-side provenance, accepting
        client-supplied tool messages would allow fabricated execution results
        to be injected into the model context.
        """
        validated: list[LLMMessage] = []

        for msg in history:
            if not isinstance(msg, dict):
                logger.warning("Skipping malformed conversation history entry")
                continue

            role = msg.get("role")
            if role not in ("user", "assistant"):
                # This excludes system/developer/tool/function roles.
                logger.warning("Skipping untrusted history role: %s", role)
                continue

            # Never accept assistant tool-call envelopes from client history.
            # They must be paired with authentic server-generated tool results.
            if msg.get("tool_calls") or msg.get("tool_call_id"):
                logger.warning("Skipping client-supplied tool-call history")
                continue

            content = msg.get("content")
            if content is not None and not isinstance(content, str):
                logger.warning("Skipping history message with non-string content")
                continue

            validated.append(LLMMessage(role=role, content=content))

        return validated

    def _messages_to_history(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        """Convert LLMMessage list to serializable history format."""
        history: list[dict[str, Any]] = []
        for msg in messages:
            # Skip system message in returned history
            if msg.role == "system":
                continue
            history.append(
                {
                    "role": msg.role,
                    "content": msg.content,
                    "tool_calls": msg.tool_calls,
                    "tool_call_id": msg.tool_call_id,
                    "name": msg.name,
                }
            )
        return history

    def _validate_tool_call_batch(self, tool_calls: Any) -> str | None:
        """Validate all tool calls and IDs before mutating conversation state."""
        if not isinstance(tool_calls, list) or not tool_calls:
            return "Tool calls must be a non-empty list"

        seen_ids: set[str] = set()
        for index, tool_call in enumerate(tool_calls):
            error = self._validate_tool_call(tool_call)
            if error:
                return f"Tool call at index {index}: {error}"

            tool_call_id = tool_call["id"]
            if tool_call_id in seen_ids:
                return f"Duplicate tool call ID: '{tool_call_id}'"
            seen_ids.add(tool_call_id)

        return None

    def _validate_tool_call(self, tool_call: Any) -> str | None:
        """Validate one tool call without assuming its structure.

        Returns an error message when malformed, otherwise None.
        """
        if not isinstance(tool_call, dict):
            return f"Tool call must be a dictionary, got {type(tool_call).__name__}"

        tool_call_id = tool_call.get("id")
        if not isinstance(tool_call_id, str) or not tool_call_id.strip():
            return "Tool call missing or invalid 'id' field"

        call_type = tool_call.get("type")
        if call_type is not None and call_type != "function":
            return f"Tool call '{tool_call_id}' has unsupported type"

        function = tool_call.get("function")
        if not isinstance(function, dict):
            return f"Tool call '{tool_call_id}' missing or invalid 'function' field"

        func_name = function.get("name")
        if not isinstance(func_name, str) or not func_name.strip():
            return f"Tool call '{tool_call_id}' missing or invalid 'name' field"

        args = function.get("arguments")
        if args is None:
            return f"Tool call '{tool_call_id}' missing 'arguments' field"

        # JSON decoding and object-shape validation remain in
        # _process_tool_call so malformed JSON can be returned as a normal
        # tool error without corrupting the assistant/tool message protocol.
        if not isinstance(args, str | dict):
            return f"Tool call '{tool_call_id}' arguments must be a JSON string or object"

        return None


def get_orchestrator(
    llm_client: LLMClient | None = None,
    registry: ToolRegistry | None = None,
    settings: Settings | None = None,
    max_iterations: int | None = None,
) -> AgentOrchestrator:
    """Get an agent orchestrator instance."""
    return AgentOrchestrator(
        llm_client=llm_client,
        registry=registry,
        settings=settings,
        max_iterations=max_iterations,
    )
