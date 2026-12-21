"""Deferred execution service for approval-gated deferred READ + NONE calls.

Owns deferred-call lifecycle validation and execution coordination.
Ensures deferred calls execute only after all associated approval requests
reach terminal success states, and prevents duplicate execution through
atomic database claims.
"""

from __future__ import annotations

import logging
from typing import Any

from app.agent.models import PendingAction
from app.approval.models import ApprovalStatus, ExecutionStatus
from app.core.exceptions import ToolNotFoundError
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.conversation_repository import ConversationRepository
from app.tools.base import ToolApproval, ToolPermission, ToolResult
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Terminal success: approval approved AND execution completed.
_TERMINAL_SUCCESS_STATUSES = frozenset(
    {
        ApprovalStatus.APPROVED,
    }
)
_TERMINAL_SUCCESS_EXECUTION_STATUSES = frozenset(
    {
        ExecutionStatus.COMPLETED,
    }
)

# States that permanently block deferred execution.
_BLOCKING_STATUSES = frozenset(
    {
        ApprovalStatus.REJECTED,
        ApprovalStatus.EXPIRED,
        ApprovalStatus.REQUIRES_RECONCILIATION,
    }
)
_BLOCKING_EXECUTION_STATUSES = frozenset(
    {
        ExecutionStatus.EXECUTING,
    }
)


class DeferredExecutionService:
    """Validate and execute deferred READ + NONE calls after approval batch completion."""

    def __init__(
        self,
        conversation_repository: ConversationRepository,
        approval_repository: ApprovalRepository,
        tool_registry: ToolRegistry,
    ) -> None:
        self._conversations = conversation_repository
        self._approvals = approval_repository
        self._registry = tool_registry

    async def resume_eligible_deferred_calls(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> tuple[list[PendingAction], list[dict[str, Any]]]:
        """Resume deferred calls whose approval batch has completed successfully.

        Loads the conversation, validates each deferred call's associated
        approval batch, executes eligible READ + NONE tools, and atomically
        persists the updated deferred-call state.

        Returns a tuple of ``(remaining_deferred, execution_results)`` where
        ``remaining_deferred`` are calls still awaiting execution and
        ``execution_results`` contains tool result data for successfully
        executed calls (to be appended as tool messages to the conversation).
        """
        conversation = await self._conversations.get_conversation(
            conversation_id, owner_id=owner_id
        )
        if conversation is None:
            return [], []

        deferred_calls = list(conversation.deferred_calls)
        execution_results: list[dict[str, Any]] = []
        changed = False

        for index, deferred_call in enumerate(deferred_calls):
            if deferred_call.execution_state != "deferred":
                continue

            eligible, _reason = await self._is_eligible(deferred_call, owner_id)
            if not eligible:
                continue

            # Atomic claim: mark as executing so concurrent callers skip it.
            deferred_calls[index] = deferred_call.model_copy(
                update={"execution_state": "executing"}
            )
            changed = True

            try:
                await self._claim_and_update(
                    conversation_id, owner_id, conversation.version, deferred_calls
                )
            except Exception:
                # Claim failed (concurrent modification); reload and retry.
                deferred_calls = await self._reload_deferred_calls(
                    conversation_id, owner_id, deferred_calls
                )
                continue

            # Execute the tool outside the transaction.
            tool_result, execution_state = await self._execute_tool(deferred_call)

            deferred_calls[index] = deferred_call.model_copy(
                update={"execution_state": execution_state}
            )
            changed = True

            if execution_state == "executed" and tool_result is not None:
                execution_results.append(
                    {
                        "tool_call_id": deferred_call.tool_call_id or deferred_call.tool_name,
                        "tool_name": deferred_call.tool_name,
                        "success": tool_result.success,
                        "data": tool_result.data,
                        "error": tool_result.error,
                        "deferred_executed": True,
                    }
                )

        if changed:
            try:
                conversation = await self._conversations.update_deferred_calls(
                    conversation_id=conversation_id,
                    owner_id=owner_id,
                    deferred_calls=deferred_calls,
                    expected_version=conversation.version,
                )
            except Exception:
                # Concurrent modification; callers will retry on next request.
                logger.exception(
                    "Failed to persist deferred call state for conversation %s",
                    conversation_id,
                )

        remaining = [dc for dc in deferred_calls if dc.execution_state == "deferred"]
        return remaining, execution_results

    async def _is_eligible(
        self,
        deferred_call: PendingAction,
        owner_id: str,
    ) -> tuple[bool, str | None]:
        """Check whether a deferred call is eligible for execution.

        A deferred call is eligible when:
        - It has a batch_id linking it to an approval batch.
        - All approvals in the batch are APPROVED with execution COMPLETED.
        - No approval is rejected, expired, or requires reconciliation.
        - No execution is still in progress.
        - The tool is registered and is READ + NONE.
        """
        batch_id = deferred_call.batch_id
        if batch_id is None:
            return False, "No batch association"

        try:
            approvals = await self._approvals.list_by_batch(batch_id, owner_id=owner_id)
        except Exception:
            logger.exception("Failed to load approvals for batch %s", batch_id)
            return False, "Approval lookup failed"

        if not approvals:
            return False, "No associated approval records"

        for approval in approvals:
            if approval.status in _BLOCKING_STATUSES:
                return False, f"Approval {approval.id} is {approval.status.value}"
            if approval.status != ApprovalStatus.APPROVED:
                return False, f"Approval {approval.id} is not approved"
            # APPROVED status implies execution_status == PENDING (not yet executed).
            # COMPLETED status implies execution_status == COMPLETED (execution done).
            # We need execution completed, so status must be COMPLETED.
            if approval.status != ApprovalStatus.COMPLETED:
                return False, f"Approval {approval.id} execution is not completed"

        # Revalidate tool against the current registry.
        try:
            tool = self._registry.get(deferred_call.tool_name)
        except ToolNotFoundError:
            return False, "Tool no longer registered"

        if not (tool.permission == ToolPermission.READ and tool.approval == ToolApproval.NONE):
            return False, "Tool is not READ + NONE"

        return True, None

    async def _execute_tool(
        self,
        deferred_call: PendingAction,
    ) -> tuple[ToolResult | None, str]:
        """Execute a deferred tool and return (result, execution_state)."""
        try:
            tool = self._registry.get(deferred_call.tool_name)
        except ToolNotFoundError:
            return None, "requires_reconciliation"

        try:
            result = await tool.execute(deferred_call.arguments or {})
        except Exception:
            logger.exception("Deferred tool %s raised an exception", deferred_call.tool_name)
            return None, "requires_reconciliation"

        if result.success:
            return result, "executed"
        if result.confirmed_no_side_effect:
            return result, "failed"
        return result, "requires_reconciliation"

    async def _claim_and_update(
        self,
        conversation_id: str,
        owner_id: str,
        expected_version: int,
        deferred_calls: list[PendingAction],
    ) -> None:
        """Atomically mark deferred calls as executing with version check."""
        await self._conversations.update_deferred_calls(
            conversation_id=conversation_id,
            owner_id=owner_id,
            deferred_calls=deferred_calls,
            expected_version=expected_version,
        )

    async def _reload_deferred_calls(
        self,
        conversation_id: str,
        owner_id: str,
        deferred_calls: list[PendingAction],
    ) -> list[PendingAction]:
        """Reload deferred calls from the database after a version conflict."""
        conversation = await self._conversations.get_conversation(
            conversation_id, owner_id=owner_id
        )
        if conversation is None:
            return deferred_calls
        return list(conversation.deferred_calls)


__all__ = ["DeferredExecutionService"]
