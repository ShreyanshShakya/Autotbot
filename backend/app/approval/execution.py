"""Safe coordination of approved tool execution outside database transactions."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any, NoReturn

from app.approval.models import ApprovalRequest, ApprovalStatus, ensure_valid_transition
from app.approval.service import (
    APPROVAL_REQUIREMENT_DETAIL_KEY,
    PERMISSION_DETAIL_KEY,
    normalize_now,
    requires_human_approval,
    resolve_tool_definition,
    revalidate_persisted_arguments,
)
from app.core.config import get_settings
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ConfirmedNoSideEffectError,
    ConflictError,
    ExecutionError,
    ReconciliationRequiredError,
    ToolError,
    ToolPolicyError,
    ValidationError,
)
from app.database.exceptions import SerializationError
from app.database.serialization import serialize_json
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditEventRecord, AuditRepository
from app.repositories.execution_repository import ExecutionRepository
from app.tools.base import BaseTool, ToolApproval, ToolPermission, ToolResult, truncate_tool_result_data
from app.tools.registry import ToolRegistry

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]+")
_AUTH_SCHEME_VALUE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
_URL_USERINFO = re.compile(r"(?i)(https?://)[^/@\s]+@")
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|authorization|credential|"
    r"private[_-]?key|cookie)\b(\s*[:=]\s*)([^\s,;]+)"
)
_MAX_DIAGNOSTIC_LENGTH = 500


@dataclass(frozen=True)
class _ResolvedExecutionTool:
    """Validated registry snapshot captured before claiming a request."""

    tool: BaseTool
    registry_generation: int
    permission: ToolPermission
    approval_requirement: ToolApproval


def _sanitize_diagnostic(value: str) -> str:
    """Bound free-text diagnostics and redact common credential patterns."""
    cleaned = _CONTROL_CHARACTERS.sub(" ", value)
    cleaned = " ".join(cleaned.split())
    cleaned = _AUTH_SCHEME_VALUE.sub(lambda match: f"{match.group(1)} [REDACTED]", cleaned)
    cleaned = _URL_USERINFO.sub(lambda match: f"{match.group(1)}[REDACTED]@", cleaned)
    cleaned = _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        cleaned,
    )
    if len(cleaned) > _MAX_DIAGNOSTIC_LENGTH:
        return f"{cleaned[: _MAX_DIAGNOSTIC_LENGTH - 3].rstrip()}..."
    return cleaned


def _permission_snapshot(
    events: list[AuditEventRecord],
    tool_name: str,
) -> tuple[ToolPermission, ToolApproval]:
    """Read the tool permission metadata captured on the creation audit event."""
    for event in events:
        if event.event_type != "created":
            continue
        details = event.details
        if not isinstance(details, Mapping):
            raise ToolPolicyError(
                "Approval request permission metadata is missing or invalid",
                tool_name,
                {"reason": "metadata_invalid"},
            )
        raw_permission = details.get(PERMISSION_DETAIL_KEY)
        raw_approval = details.get(APPROVAL_REQUIREMENT_DETAIL_KEY)
        if raw_permission is None and raw_approval is None:
            raise ToolPolicyError(
                "Approval request lacks persisted permission metadata",
                tool_name,
                {"reason": "metadata_missing"},
            )
        if not isinstance(raw_permission, str) or not isinstance(raw_approval, str):
            raise ToolPolicyError(
                "Approval request permission metadata is missing or invalid",
                tool_name,
                {"reason": "metadata_invalid"},
            )
        try:
            return ToolPermission(raw_permission), ToolApproval(raw_approval)
        except ValueError as exc:
            raise ToolPolicyError(
                "Approval request permission metadata is invalid",
                tool_name,
                {"reason": "metadata_invalid"},
            ) from exc
    raise ToolPolicyError(
        "Approval request has no creation audit metadata",
        tool_name,
        {"reason": "metadata_missing"},
    )


class ExecutionCoordinator:
    """Revalidate, claim, execute, and persist approved tool actions."""

    def __init__(
        self,
        approval_repository: ApprovalRepository,
        execution_repository: ExecutionRepository,
        audit_repository: AuditRepository,
        tool_registry: ToolRegistry,
    ) -> None:
        self._approvals = approval_repository
        self._executions = execution_repository
        self._audits = audit_repository
        self._registry = tool_registry

    async def execute(
        self,
        approval_id: str,
        *,
        actor: str | None = None,
        owner_id: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Execute an approved request once and persist its confirmed outcome.

        Raises:
            ApprovalNotFoundError: If no approval request exists for the ID
              owned by ``owner_id``.

        Tool execution happens strictly after the atomic claim transaction has
        committed. Only an explicit confirmed no-side-effect failure is
        persisted as ``FAILED`` and raised as ``ExecutionError``. Generic
        ``ToolError`` instances, unexpected exceptions, timeouts, unknown return
        values, serialization failures, and cancellation are ambiguous: the
        coordinator attempts to persist ``REQUIRES_RECONCILIATION`` and never
        retries automatically.
        """
        claim_time = normalize_now(now)
        approval = await self._approvals.get_by_id(approval_id, owner_id=owner_id)
        if approval is None:
            raise ApprovalNotFoundError(approval_id)
        await self._ensure_executable(
            approval,
            timestamp=claim_time,
            actor=actor,
            details=details,
        )

        resolved = await self._resolve_tool_for_execution(approval)
        validated_arguments = revalidate_persisted_arguments(resolved.tool, approval)
        self._ensure_validated_definition_unchanged(
            approval,
            resolved,
            validated_arguments,
        )

        await self._executions.claim(
            approval_id,
            actor=actor,
            now=claim_time,
            details=details,
        )

        # The claim transaction has committed. Recheck the validation snapshot
        # without holding a database transaction; a registry or tool change
        # during the claim await must never reach invocation.
        try:
            self._ensure_validated_definition_unchanged(
                approval,
                resolved,
                validated_arguments,
            )
        except Exception as exc:
            await self._raise_reconciliation(
                approval,
                error=(
                    "Tool registry or definition changed after validation; "
                    "the tool was not invoked"
                ),
                notes=(
                    "Revalidate the registered tool definition and create a new "
                    "approval request before retrying."
                ),
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )

        tool = resolved.tool
        try:
            async with asyncio.timeout(float(get_settings().tool_execution_timeout_seconds)):
                tool_result = await tool.execute(validated_arguments)
        except ConfirmedNoSideEffectError as exc:
            await self._raise_confirmed_failure(
                approval,
                error=str(exc),
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )
        except ToolError as exc:
            await self._raise_reconciliation(
                approval,
                error=(
                    "Tool raised ToolError during execution; external outcome is "
                    f"uncertain: {exc}"
                ),
                notes="Verify external side effects before attempting any retry.",
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )
        except asyncio.CancelledError:
            # Cancellation must propagate; if reconciliation persistence also
            # fails the request remains EXECUTING for manual resolution.
            with suppress(Exception):
                await self._persist_reconciliation(
                    approval,
                    error="Tool execution was cancelled; external outcome is uncertain",
                    notes="Verify external side effects before attempting any retry.",
                    actor=actor,
                    now=normalize_now(now),
                    details=details,
                )
            raise
        except Exception as exc:
            await self._raise_reconciliation(
                approval,
                error=(
                    f"Tool raised {type(exc).__name__} during execution; "
                    "external outcome is uncertain"
                ),
                notes="Verify external side effects before attempting any retry.",
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )

        if not isinstance(tool_result, ToolResult):
            await self._raise_reconciliation(
                approval,
                error="Tool returned an unrecognized result object; outcome is uncertain",
                notes="Verify external side effects before attempting any retry.",
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=None,
            )

        # Apply universal tool-result size limit before storing
        # or serializing. Tool arguments are never modified.
        try:
            truncated_data, truncated_error, _was_truncated = truncate_tool_result_data(
                tool_result.data,
                get_settings().max_tool_result_size_bytes,
                success=tool_result.success,
                error=tool_result.error,
            )
            if _was_truncated or truncated_error is not None:
                tool_result = ToolResult(
                    success=tool_result.success,
                    data=truncated_data,
                    error=truncated_error,
                    confirmed_no_side_effect=tool_result.confirmed_no_side_effect,
                )
        except (TypeError, ValueError):
            await self._raise_reconciliation(
                approval,
                error="Tool succeeded but returned a result that could not be serialized",
                notes="The external action may have completed; reconcile manually without automatically retrying.",
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=None,
            )

        if not tool_result.success:
            if tool_result.confirmed_no_side_effect:
                await self._raise_confirmed_failure(
                    approval,
                    error=(tool_result.error or "Tool reported a confirmed no-side-effect failure"),
                    actor=actor,
                    now=normalize_now(now),
                    details=details,
                    cause=None,
                )
            await self._raise_reconciliation(
                approval,
                error=(
                    tool_result.error
                    or "Tool reported an unsuccessful result without confirming that "
                    "no side effects occurred; outcome is uncertain"
                ),
                notes="Verify external side effects before attempting any retry.",
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=None,
            )

        try:
            serialize_json(tool_result.data)
        except SerializationError as exc:
            await self._raise_reconciliation(
                approval,
                error="Tool succeeded but returned a result that could not be serialized",
                notes=(
                    "The external action may have completed; reconcile manually "
                    "without automatically retrying."
                ),
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )

        try:
            return await self._executions.complete(
                approval_id,
                tool_result.data,
                actor=actor,
                now=normalize_now(now),
                details=details,
            )
        except Exception as exc:
            await self._raise_reconciliation(
                approval,
                error="Tool execution completed but its result could not be persisted",
                notes=(
                    "The external action may have completed; reconcile manually "
                    "without automatically retrying."
                ),
                actor=actor,
                now=normalize_now(now),
                details=details,
                cause=exc,
            )

    async def _ensure_executable(
        self,
        approval: ApprovalRequest,
        *,
        timestamp: datetime,
        actor: str | None,
        details: Mapping[str, Any] | None,
    ) -> None:
        status = approval.status
        if status == ApprovalStatus.APPROVED:
            if approval.expires_at is not None and approval.expires_at <= timestamp:
                await self._persist_expiry(
                    approval.id,
                    timestamp=timestamp,
                    actor=actor,
                    details=details,
                )
                raise ApprovalExpiredError(
                    "Approval request has expired",
                    approval.id,
                    ApprovalStatus.EXPIRED.value,
                )
            return
        if status == ApprovalStatus.EXECUTING:
            raise ConflictError(
                "Approval request is already executing",
                approval.id,
                status.value,
            )
        if status == ApprovalStatus.EXPIRED:
            raise ApprovalExpiredError(
                "Approval request is already expired",
                approval.id,
                status.value,
            )
        if (
            status == ApprovalStatus.PENDING
            and approval.expires_at is not None
            and approval.expires_at <= timestamp
        ):
            await self._persist_expiry(
                approval.id,
                timestamp=timestamp,
                actor=actor,
                details=details,
            )
            raise ApprovalExpiredError(
                "Approval request has expired",
                approval.id,
                ApprovalStatus.EXPIRED.value,
            )
        ensure_valid_transition(status, ApprovalStatus.EXECUTING)

    async def _persist_expiry(
        self,
        approval_id: str,
        *,
        timestamp: datetime,
        actor: str | None,
        details: Mapping[str, Any] | None,
    ) -> None:
        """Atomically persist expiry, tolerating a concurrent expiry winner."""
        try:
            await self._approvals.expire(
                approval_id,
                actor=actor,
                now=timestamp,
                details=details,
            )
        except ApprovalExpiredError:
            # Another caller already persisted the terminal EXPIRED state.
            return

    async def _resolve_tool_for_execution(
        self,
        approval: ApprovalRequest,
    ) -> _ResolvedExecutionTool:
        registry_generation = self._registry.generation
        tool, permission, approval_requirement = resolve_tool_definition(
            self._registry,
            approval.tool_name,
        )
        if not requires_human_approval(permission, approval_requirement):
            raise ToolPolicyError(
                f"Tool '{approval.tool_name}' no longer requires human approval",
                approval.tool_name,
                {"reason": "policy_changed", "approval_id": approval.id},
            )

        events = await self._audits.get_events_by_approval_id(approval.id)
        if not self._registry.is_unchanged(
            approval.tool_name,
            tool,
            registry_generation,
        ):
            raise ToolPolicyError(
                f"Tool '{approval.tool_name}' changed in the registry during validation",
                approval.tool_name,
                {"reason": "registry_changed", "approval_id": approval.id},
            )
        stored_permission, stored_approval = _permission_snapshot(
            events,
            approval.tool_name,
        )
        if stored_permission != permission or stored_approval != approval_requirement:
            raise ToolPolicyError(
                "Tool permission metadata changed since approval creation",
                approval.tool_name,
                {"reason": "metadata_changed", "approval_id": approval.id},
            )
        return _ResolvedExecutionTool(
            tool=tool,
            registry_generation=registry_generation,
            permission=permission,
            approval_requirement=approval_requirement,
        )

    def _ensure_validated_definition_unchanged(
        self,
        approval: ApprovalRequest,
        resolved: _ResolvedExecutionTool,
        validated_arguments: dict[str, Any],
    ) -> None:
        """Verify the registry and tool still match the validated snapshot."""
        if not self._registry.is_unchanged(
            approval.tool_name,
            resolved.tool,
            resolved.registry_generation,
        ):
            raise ToolPolicyError(
                f"Tool '{approval.tool_name}' changed in the registry after validation",
                approval.tool_name,
                {"reason": "registry_changed", "approval_id": approval.id},
            )
        current_tool, permission, approval_requirement = resolve_tool_definition(
            self._registry,
            approval.tool_name,
        )
        if current_tool is not resolved.tool:
            raise ToolPolicyError(
                f"Tool '{approval.tool_name}' was replaced after validation",
                approval.tool_name,
                {"reason": "registry_changed", "approval_id": approval.id},
            )
        if not requires_human_approval(permission, approval_requirement):
            raise ToolPolicyError(
                f"Tool '{approval.tool_name}' no longer requires human approval",
                approval.tool_name,
                {"reason": "policy_changed", "approval_id": approval.id},
            )
        if (
            permission != resolved.permission
            or approval_requirement != resolved.approval_requirement
        ):
            raise ToolPolicyError(
                "Tool permission metadata changed after validation",
                approval.tool_name,
                {"reason": "metadata_changed", "approval_id": approval.id},
            )
        current_arguments = revalidate_persisted_arguments(current_tool, approval)
        if serialize_json(current_arguments) != serialize_json(validated_arguments):
            raise ValidationError(
                "Validated arguments changed before tool invocation",
                {"tool_name": approval.tool_name, "approval_id": approval.id},
            )

    async def _raise_confirmed_failure(
        self,
        approval: ApprovalRequest,
        *,
        error: str,
        actor: str | None,
        now: datetime,
        details: Mapping[str, Any] | None,
        cause: BaseException | None,
    ) -> NoReturn:
        safe_error = _sanitize_diagnostic(error) or "Tool execution failed"
        await self._executions.fail(
            approval.id,
            safe_error,
            actor=actor,
            now=now,
            details=details,
        )
        execution_error = ExecutionError(
            f"Tool execution failed: {safe_error}",
            approval.id,
            details={"tool_name": approval.tool_name},
        )
        if cause is None:
            raise execution_error
        raise execution_error from cause

    async def _persist_reconciliation(
        self,
        approval: ApprovalRequest,
        *,
        error: str,
        notes: str,
        actor: str | None,
        now: datetime,
        details: Mapping[str, Any] | None,
    ) -> None:
        safe_error = _sanitize_diagnostic(error) or "Execution outcome is uncertain"
        safe_notes = _sanitize_diagnostic(notes) or None
        await self._executions.requires_reconciliation(
            approval.id,
            error=safe_error,
            notes=safe_notes,
            actor=actor,
            now=now,
            details=details,
        )

    async def _raise_reconciliation(
        self,
        approval: ApprovalRequest,
        *,
        error: str,
        notes: str,
        actor: str | None,
        now: datetime,
        details: Mapping[str, Any] | None,
        cause: BaseException | None,
    ) -> NoReturn:
        try:
            await self._persist_reconciliation(
                approval,
                error=error,
                notes=notes,
                actor=actor,
                now=now,
                details=details,
            )
        except Exception as persist_exc:
            raise ReconciliationRequiredError(
                "Tool execution outcome is uncertain and could not be persisted "
                "for reconciliation",
                approval.id,
                details={"tool_name": approval.tool_name, "recorded": False},
            ) from persist_exc
        raise ReconciliationRequiredError(
            "Tool execution outcome requires manual reconciliation",
            approval.id,
            details={"tool_name": approval.tool_name, "recorded": True},
        ) from cause


__all__ = ["ExecutionCoordinator"]
