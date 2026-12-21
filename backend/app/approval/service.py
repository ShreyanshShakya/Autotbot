"""Approval application service for validation, lifecycle, and expiry enforcement."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, cast

from pydantic import ValidationError as PydanticValidationError

from app.approval.models import ApprovalRequest, ApprovalStatus
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ToolPolicyError,
    ValidationError,
)
from app.database.exceptions import SerializationError
from app.database.serialization import normalize_utc, serialize_json, utc_now
from app.repositories.approval_repository import ApprovalRepository
from app.tools.base import BaseTool, ToolApproval, ToolPermission, ToolSchema
from app.tools.registry import ToolRegistry

PERMISSION_DETAIL_KEY = "permission"
APPROVAL_REQUIREMENT_DETAIL_KEY = "approval_requirement"


def normalize_now(now: datetime | None) -> datetime:
    """Return a naive UTC operation timestamp."""
    if now is None:
        return utc_now()
    try:
        return normalize_utc(now)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValidationError("Timestamp must be a valid datetime value") from exc


def requires_human_approval(permission: ToolPermission, approval: ToolApproval) -> bool:
    """Apply the conservative M1.1 permission policy.

    Only ``READ + NONE`` tools execute automatically. Every other registered
    permission/approval combination requires an approval request.
    """
    return not (permission == ToolPermission.READ and approval == ToolApproval.NONE)


def _parse_permission(value: ToolPermission | str) -> ToolPermission:
    try:
        return value if isinstance(value, ToolPermission) else ToolPermission(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "Invalid permission metadata",
            {"field": "permission"},
        ) from exc


def _parse_approval_requirement(value: ToolApproval | str) -> ToolApproval:
    try:
        return value if isinstance(value, ToolApproval) else ToolApproval(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "Invalid approval requirement metadata",
            {"field": "approval_requirement"},
        ) from exc


def resolve_tool_definition(
    registry: ToolRegistry,
    tool_name: str,
) -> tuple[BaseTool, ToolPermission, ToolApproval]:
    """Resolve a registered tool and verify its declared permission metadata."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValidationError("tool_name must not be blank", {"field": "tool_name"})

    tool = registry.get(tool_name)
    try:
        schema = tool.get_schema()
        declared_name = tool.name
        permission = tool.permission
        approval = tool.approval
    except Exception as exc:
        raise ToolPolicyError(
            "Tool definition could not be validated",
            tool_name,
            {"reason": "tool_definition_unavailable"},
        ) from exc

    if not isinstance(schema, ToolSchema):
        raise ToolPolicyError(
            "Tool schema metadata is invalid",
            tool_name,
            {"reason": "invalid_schema"},
        )
    if not isinstance(permission, ToolPermission) or not isinstance(approval, ToolApproval):
        raise ToolPolicyError(
            "Tool permission metadata is invalid",
            tool_name,
            {"reason": "invalid_metadata"},
        )
    if schema.name != tool_name or declared_name != tool_name:
        raise ToolPolicyError(
            "Tool schema name does not match its registration name",
            tool_name,
            {"reason": "name_mismatch"},
        )
    if schema.permission != permission or schema.approval != approval:
        raise ToolPolicyError(
            "Tool schema permission metadata conflicts with the tool definition",
            tool_name,
            {"reason": "metadata_mismatch"},
        )
    return tool, permission, approval


def _plain_arguments(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate JSON-compatible arguments and return an independent plain copy."""
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise ValidationError(
            "Tool arguments must be a mapping",
            {"tool_name": tool_name},
        )
    try:
        prototype = ApprovalRequest(tool_name=tool_name, arguments=arguments)
    except PydanticValidationError as exc:
        raise ValidationError(
            "Tool arguments must contain only JSON-compatible values",
            {"tool_name": tool_name},
        ) from exc
    plain = prototype.model_dump(mode="python")["arguments"]
    if not isinstance(plain, dict):
        raise ValidationError(
            "Tool arguments must be a mapping",
            {"tool_name": tool_name},
        )
    return cast(dict[str, Any], plain)


def validate_tool_arguments(
    tool: BaseTool,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate tool arguments with the existing BaseTool schema validator."""
    plain_arguments = _plain_arguments(tool_name, arguments)
    try:
        validated = tool.validate_arguments(plain_arguments)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid arguments for tool '{tool_name}'",
            {"tool_name": tool_name},
        ) from exc
    except Exception as exc:
        raise ToolPolicyError(
            "Tool argument validation failed unexpectedly",
            tool_name,
            {"reason": "validation_failed"},
        ) from exc
    if not isinstance(validated, dict):
        raise ValidationError(
            f"Tool '{tool_name}' did not return validated argument mapping",
            {"tool_name": tool_name},
        )
    try:
        serialize_json(validated)
    except SerializationError as exc:
        raise ValidationError(
            f"Validated arguments for tool '{tool_name}' are not JSON-serializable",
            {"tool_name": tool_name},
        ) from exc
    return cast(dict[str, Any], validated)


def revalidate_persisted_arguments(
    tool: BaseTool,
    approval: ApprovalRequest,
) -> dict[str, Any]:
    """Revalidate immutable persisted arguments against the current tool schema."""
    persisted = _plain_arguments(approval.tool_name, approval.arguments)
    try:
        validated = tool.validate_arguments(persisted)
    except ValueError as exc:
        raise ValidationError(
            f"Stored arguments are no longer valid for tool '{approval.tool_name}'",
            {"tool_name": approval.tool_name, "approval_id": approval.id},
        ) from exc
    except Exception as exc:
        raise ToolPolicyError(
            "Tool argument revalidation failed unexpectedly",
            approval.tool_name,
            {"reason": "validation_failed", "approval_id": approval.id},
        ) from exc
    if not isinstance(validated, dict):
        raise ToolPolicyError(
            "Tool argument revalidation returned an invalid result",
            approval.tool_name,
            {"reason": "validation_result_invalid", "approval_id": approval.id},
        )
    try:
        if serialize_json(validated) != serialize_json(persisted):
            raise ValidationError(
                "Tool schema changed so validated arguments no longer match the approval",
                {"tool_name": approval.tool_name, "approval_id": approval.id},
            )
    except SerializationError as exc:
        raise ValidationError(
            "Stored arguments could not be revalidated safely",
            {"tool_name": approval.tool_name, "approval_id": approval.id},
        ) from exc
    return cast(dict[str, Any], validated)


class ApprovalService:
    """Coordinate approval creation, retrieval, decisions, and expiry.

    Read-only ``get_by_id`` is an optional lookup that returns ``None`` when
    the request does not exist. Operations that require an existing request
    (``approve``, ``reject``, and ``expire``) raise ``ApprovalNotFoundError``.
    Future M1.2D HTTP adapters should map that exception to HTTP 404 without
    changing this service contract.
    """

    def __init__(
        self,
        approval_repository: ApprovalRepository,
        tool_registry: ToolRegistry,
    ) -> None:
        self._approvals = approval_repository
        self._registry = tool_registry

    async def create(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        permission: ToolPermission | str | None = None,
        approval_requirement: ToolApproval | str | None = None,
        actor: str | None = None,
        owner_id: str | None = None,
        conversation_id: str | None = None,
        batch_id: str | None = None,
        expires_at: datetime | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Validate and persist an approval request for an approval-gated tool."""
        tool, actual_permission, actual_approval = resolve_tool_definition(
            self._registry,
            tool_name,
        )

        if details is not None and not isinstance(details, Mapping):
            raise ValidationError(
                "Audit details must be a mapping",
                {"tool_name": tool_name},
            )

        if permission is not None:
            expected_permission = _parse_permission(permission)
            if expected_permission != actual_permission:
                raise ToolPolicyError(
                    "Submitted permission metadata does not match the registered tool",
                    tool_name,
                    {"reason": "permission_mismatch"},
                )
        if approval_requirement is not None:
            expected_approval = _parse_approval_requirement(approval_requirement)
            if expected_approval != actual_approval:
                raise ToolPolicyError(
                    "Submitted approval metadata does not match the registered tool",
                    tool_name,
                    {"reason": "approval_mismatch"},
                )

        if not requires_human_approval(actual_permission, actual_approval):
            raise ToolPolicyError(
                f"Tool '{tool_name}' does not require human approval",
                tool_name,
                {"reason": "approval_not_required"},
            )

        if owner_id is None:
            owner_id = "__legacy_unassigned__"

        validated_arguments = validate_tool_arguments(tool, tool_name, arguments)
        timestamp = normalize_now(now)
        try:
            normalized_expiry = normalize_utc(expires_at) if expires_at is not None else None
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValidationError(
                "Approval expiry must be a valid datetime value",
                {"tool_name": tool_name},
            ) from exc

        try:
            request = ApprovalRequest(
                tool_name=tool_name,
                arguments=validated_arguments,
                owner_id=owner_id,
                conversation_id=conversation_id,
                batch_id=batch_id,
                created_at=timestamp,
                updated_at=timestamp,
                expires_at=normalized_expiry,
            )
        except PydanticValidationError as exc:
            raise ValidationError(
                "Approval request could not be validated",
                {"tool_name": tool_name},
            ) from exc

        audit_details: dict[str, Any] = dict(details) if details is not None else {}
        # Trusted classification metadata always takes precedence over caller context.
        audit_details["tool_name"] = tool_name
        audit_details[PERMISSION_DETAIL_KEY] = actual_permission.value
        audit_details[APPROVAL_REQUIREMENT_DETAIL_KEY] = actual_approval.value
        return await self._approvals.create(
            request,
            actor=actor,
            details=audit_details,
        )

    async def get_by_id(
        self,
        approval_id: str,
        owner_id: str | None = None,
    ) -> ApprovalRequest | None:
        """Retrieve an approval request, returning None when absent.

        When ``owner_id`` is provided, only rows owned by that user are
        returned, enforcing user isolation.
        """
        return await self._approvals.get_by_id(approval_id, owner_id=owner_id)

    async def list_pending(
        self,
        *,
        now: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
        actor: str | None = None,
        owner_id: str | None = None,
    ) -> list[ApprovalRequest]:
        """Expire due requests and return actionable pending approvals.

        When ``owner_id`` is provided, only that user's pending approvals are
        returned, enforcing user isolation.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        if offset < 0:
            raise ValueError("offset must not be negative")
        timestamp = normalize_now(now)
        await self._approvals.expire_due(actor=actor, now=timestamp)
        return await self._approvals.list_pending(
            now=timestamp,
            include_expired=False,
            limit=limit,
            offset=offset,
            owner_id=owner_id,
        )

    async def approve(
        self,
        approval_id: str,
        *,
        actor: str | None = None,
        owner_id: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Approve a pending, unexpired request; expire it if already due.

        Raises:
            ApprovalNotFoundError: If no request exists for ``approval_id``
              owned by ``owner_id``.
            ApprovalExpiredError: If the request is already or becomes due.
            InvalidStateTransitionError: If the request is not ``PENDING``.
        """
        timestamp = normalize_now(now)
        current = await self._approvals.get_by_id(approval_id, owner_id=owner_id)
        if current is None:
            raise ApprovalNotFoundError(approval_id)
        await self._expire_if_due(
            approval_id,
            current=current,
            timestamp=timestamp,
            actor=actor,
            owner_id=owner_id,
            details=details,
        )
        return await self._approvals.approve(
            approval_id,
            owner_id=owner_id,
            actor=actor,
            now=timestamp,
            details=details,
        )

    async def reject(
        self,
        approval_id: str,
        *,
        actor: str | None = None,
        owner_id: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Reject a pending, unexpired request; expire it if already due.

        Raises:
            ApprovalNotFoundError: If no request exists for ``approval_id``
              owned by ``owner_id``.
            ApprovalExpiredError: If the request is already or becomes due.
            InvalidStateTransitionError: If the request is not ``PENDING``.
        """
        timestamp = normalize_now(now)
        current = await self._approvals.get_by_id(approval_id, owner_id=owner_id)
        if current is None:
            raise ApprovalNotFoundError(approval_id)
        await self._expire_if_due(
            approval_id,
            current=current,
            timestamp=timestamp,
            actor=actor,
            owner_id=owner_id,
            details=details,
        )
        return await self._approvals.reject(
            approval_id,
            owner_id=owner_id,
            actor=actor,
            now=timestamp,
            details=details,
        )

    async def expire(
        self,
        approval_id: str,
        *,
        actor: str | None = None,
        owner_id: str | None = None,
        now: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ApprovalRequest:
        """Transition a due PENDING or APPROVED request to EXPIRED.

        Raises:
            ApprovalNotFoundError: If no request exists for ``approval_id``
              owned by ``owner_id``.
            ApprovalExpiredError: If the request is already expired.
            ConflictError: If the request has no expiry or is not yet due.
            InvalidStateTransitionError: If the state cannot transition to
                ``EXPIRED``.
        """
        return await self._approvals.expire(
            approval_id,
            owner_id=owner_id,
            actor=actor,
            now=normalize_now(now),
            details=details,
        )

    async def expire_due(
        self,
        *,
        actor: str | None = None,
        now: datetime | None = None,
    ) -> list[ApprovalRequest]:
        """Expire all due pending requests using atomic repository updates."""
        return await self._approvals.expire_due(
            actor=actor,
            now=normalize_now(now),
        )

    async def _expire_if_due(
        self,
        approval_id: str,
        *,
        current: ApprovalRequest,
        timestamp: datetime,
        actor: str | None,
        owner_id: str | None,
        details: Mapping[str, Any] | None,
    ) -> None:
        if current.status == ApprovalStatus.EXPIRED:
            raise ApprovalExpiredError(
                "Approval request is already expired",
                approval_id,
                current.status.value,
            )
        if (
            current.status == ApprovalStatus.PENDING
            and current.expires_at is not None
            and current.expires_at <= timestamp
        ):
            await self._approvals.expire(
                approval_id,
                owner_id=owner_id,
                actor=actor,
                now=timestamp,
                details=details,
            )
            raise ApprovalExpiredError(
                "Approval request has expired",
                approval_id,
                ApprovalStatus.EXPIRED.value,
            )


__all__ = [
    "APPROVAL_REQUIREMENT_DETAIL_KEY",
    "PERMISSION_DETAIL_KEY",
    "ApprovalService",
    "normalize_now",
    "requires_human_approval",
    "resolve_tool_definition",
    "revalidate_persisted_arguments",
    "validate_tool_arguments",
]
