"""Agent orchestrator for coordinating LLM and tool execution."""

import json
import logging
from typing import Any

from app.agent.llm_client import LLMClient, LLMMessage
from app.agent.models import (
    AgentExecutionError,
    AgentResult,
    ExecutionStatus,
    PendingAction,
    ToolExecutionSummary,
)
from app.agent.system_prompt import get_system_prompt
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    LLMError,
    ToolNotFoundError,
)
from app.tools.base import ToolApproval, ToolPermission, ToolResult
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """Orchestrates agent execution loop.

    Coordinates:
    - User instructions
    - LLM requests
    - Tool selection
    - Tool execution
    - Execution iteration limits
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        registry: ToolRegistry | None = None,
        settings: Settings | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client or LLMClient(self._settings)
        self._registry = registry or ToolRegistry()
        self._max_iterations = max_iterations or self._settings.max_agent_iterations

    @property
    def max_iterations(self) -> int:
        """Maximum execution iterations."""
        return self._max_iterations

    def is_ready(self) -> bool:
        """Check if orchestrator is ready for execution."""
        return self._llm_client.is_configured()

    async def execute(
        self,
        user_message: str,
        conversation_history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        """Execute an agent task from a natural language instruction.

        Args:
            user_message: Natural language instruction from user.
            conversation_history: Optional previous conversation history.

        Returns:
            AgentResult with execution outcome.

        Raises:
            ConfigurationError: If LLM not configured.
            AgentExecutionError: If execution fails unexpectedly.
        """
        if not self.is_ready():
            raise ConfigurationError(
                "Agent not ready: OpenRouter credentials not configured. "
                "Set OPENROUTER_API_KEY to enable agent execution."
            )

        # Validate and sanitize conversation history
        validated_history = self._validate_conversation_history(conversation_history or [])

        # Initialize conversation
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=get_system_prompt()),
            *validated_history,
            LLMMessage(role="user", content=user_message),
        ]

        # Get tool definitions from injected registry
        tool_definitions = self._registry.get_llm_functions()

        tool_executions: list[ToolExecutionSummary] = []
        pending_actions: list[PendingAction] = []
        iterations = 0

        try:
            while iterations < self._max_iterations:
                iterations += 1
                logger.debug(f"Agent iteration {iterations}/{self._max_iterations}")

                # Send request to LLM with tool definitions from injected registry
                response = await self._llm_client.chat_completion(
                    messages=messages,
                    tools=tool_definitions if tool_definitions else None,
                    tool_choice="auto" if tool_definitions else None,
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
                        conversation_history=self._messages_to_history(messages),
                        error=batch_error,
                    )

                assistant_message = LLMMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                messages.append(assistant_message)

                # Execute only fully validated tool calls.
                for tool_call in response.tool_calls:
                    tool_call_id = tool_call["id"]
                    tool_result, execution_summary, pending_action = await self._process_tool_call(
                        tool_call
                    )

                    tool_executions.append(execution_summary)

                    if pending_action:
                        pending_actions.append(pending_action)
                        # Add a tool response indicating pending approval
                        tool_response = LLMMessage(
                            role="tool",
                            tool_call_id=tool_call_id,
                            content=json.dumps(
                                {
                                    "status": "pending_approval",
                                    "message": pending_action.reason,
                                    "tool_name": pending_action.tool_name,
                                }
                            ),
                        )
                        messages.append(tool_response)
                    else:
                        # Add tool result to conversation
                        tool_response = LLMMessage(
                            role="tool",
                            tool_call_id=tool_call_id,
                            content=json.dumps(
                                {
                                    "success": tool_result.success,
                                    "data": tool_result.data,
                                    "error": tool_result.error,
                                }
                            ),
                        )
                        messages.append(tool_response)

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

    async def _process_tool_call(
        self, tool_call: dict[str, Any]
    ) -> tuple[Any, ToolExecutionSummary, PendingAction | None]:
        """Process a single tool call from the LLM.

        Returns:
            Tuple of (ToolResult, ToolExecutionSummary, PendingAction|None)
        """
        tool_call_id = tool_call.get("id")
        if not tool_call_id:
            error_result = ToolResult(
                success=False,
                error="Tool call missing required 'id' field",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name="unknown",
                    arguments={},
                    success=False,
                    error="Tool call missing required 'id' field",
                ),
                None,
            )

        function = tool_call.get("function")
        if not function:
            error_result = ToolResult(
                success=False,
                error="Tool call missing required 'function' field",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name="unknown",
                    arguments={},
                    success=False,
                    error="Tool call missing required 'function' field",
                ),
                None,
            )

        tool_name = function.get("name")
        if not tool_name:
            error_result = ToolResult(
                success=False,
                error="Tool call missing required 'name' field",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name="unknown",
                    arguments={},
                    success=False,
                    error="Tool call missing required 'name' field",
                ),
                None,
            )

        arguments_str = function.get("arguments", "{}")
        try:
            if isinstance(arguments_str, str):
                arguments = json.loads(arguments_str)
            else:
                arguments = arguments_str
        except json.JSONDecodeError as e:
            error_result = ToolResult(
                success=False,
                error=f"Invalid JSON arguments: {e}",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments={},
                    success=False,
                    error=f"Invalid JSON arguments: {e}",
                ),
                None,
            )

        # Validate that arguments is a dictionary
        if not isinstance(arguments, dict):
            error_result = ToolResult(
                success=False,
                error=f"Tool arguments must be a JSON object, got {type(arguments).__name__}",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments={},
                    success=False,
                    error=f"Tool arguments must be a JSON object, got {type(arguments).__name__}",
                ),
                None,
            )

        # Retrieve tool from registry
        try:
            tool = self._registry.get(tool_name)
        except ToolNotFoundError:
            error_result = ToolResult(
                success=False,
                error=f"Unknown tool: '{tool_name}'",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments=arguments,
                    success=False,
                    error=f"Unknown tool: '{tool_name}'",
                ),
                None,
            )

        # Validate arguments
        try:
            validated_args = tool.validate_arguments(arguments)
        except ValueError as e:
            error_result = ToolResult(
                success=False,
                error=f"Argument validation failed: {e}",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments=arguments,
                    success=False,
                    error=f"Argument validation failed: {e}",
                ),
                None,
            )

        # Check permission and approval
        permission = tool.permission
        approval = tool.approval

        # Determine if tool can execute automatically
        can_execute, pending_action = self._check_execution_permission(
            tool_name, permission, approval, validated_args
        )

        if not can_execute:
            error_msg = (
                f"Tool '{tool_name}' requires human approval "
                f"(permission: {permission.value}, approval: {approval.value})"
            )
            error_result = ToolResult(
                success=False,
                error=error_msg,
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments=validated_args,
                    success=False,
                    error=error_result.error,
                    requires_approval=True,
                    approved=False,
                ),
                pending_action,
            )

        # Execute the tool
        try:
            tool_result = await tool.execute(validated_args)
        except Exception as e:
            logger.exception(f"Tool execution failed for '{tool_name}'")
            error_result = ToolResult(
                success=False,
                error=f"Tool execution failed: {type(e).__name__}",
            )
            return (
                error_result,
                ToolExecutionSummary(
                    tool_name=tool_name,
                    arguments=validated_args,
                    success=False,
                    error=f"Tool execution failed: {type(e).__name__}",
                ),
                None,
            )

        execution_summary = ToolExecutionSummary(
            tool_name=tool_name,
            arguments=validated_args,
            success=tool_result.success,
            result_data=tool_result.data,
            error=tool_result.error,
            requires_approval=False,
            approved=True,
        )

        return tool_result, execution_summary, None

    def _check_execution_permission(
        self,
        tool_name: str,
        permission: ToolPermission,
        approval: ToolApproval,
        arguments: dict[str, Any],
    ) -> tuple[bool, PendingAction | None]:
        """Check if a tool can be executed based on permission and approval.

        Returns:
            Tuple of (can_execute, pending_action_if_any)
        """
        # Conservative policy for M1.1:
        # Only READ + NONE tools execute automatically
        # Everything else requires human approval

        if permission == ToolPermission.READ and approval == ToolApproval.NONE:
            return True, None

        # All other combinations require approval
        pending_action = PendingAction(
            tool_name=tool_name,
            arguments=arguments,
            permission=permission.value,
            approval_requirement=approval.value,
            reason=(
                f"Tool '{tool_name}' requires human approval. "
                f"Permission: {permission.value}, Approval: {approval.value}. "
                "Approval functionality will be implemented in the next milestone."
            ),
        )
        return False, pending_action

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

        if isinstance(args, str):
            try:
                parsed_args = json.loads(args)
            except json.JSONDecodeError as e:
                return f"Tool call '{tool_call_id}' has invalid JSON in arguments: {e}"
            if not isinstance(parsed_args, dict):
                return f"Tool call '{tool_call_id}' arguments must be a JSON object"
        elif not isinstance(args, dict):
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
