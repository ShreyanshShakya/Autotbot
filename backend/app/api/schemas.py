"""Strict Pydantic v2 schemas for the approval HTTP API.

These models define the public transport contract. They deliberately stay
separate from SQLite persistence records and from the domain ``ApprovalRequest``
model, and never expose trusted permission metadata as client input.
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.approval.models import ApprovalRequest, ApprovalStatus

_ID_PATTERN = r"^[0-9a-f]{16}$"


class ErrorCode(StrEnum):
    """Stable machine-readable error codes returned by the HTTP API."""

    REQUEST_VALIDATION_ERROR = "request_validation_error"
    VALIDATION_ERROR = "validation_error"
    APPROVAL_NOT_FOUND = "approval_not_found"
    TOOL_NOT_FOUND = "tool_not_found"
    INVALID_STATE_TRANSITION = "invalid_state_transition"
    APPROVAL_EXPIRED = "approval_expired"
    CONFLICT = "conflict"
    TOOL_POLICY_ERROR = "tool_policy_error"
    EXECUTION_FAILED = "execution_failed"
    RECONCILIATION_REQUIRED = "reconciliation_required"
    INTERNAL_ERROR = "internal_error"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    HTTP_ERROR = "http_error"


def _reject_blank(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace")
    return value


def _validate_json_value(value: Any, path: str) -> None:
    """Reject values that are not finite, JSON-compatible data."""
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_json_value(nested, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    raise ValueError(f"{path} must contain only JSON-compatible values")


class ApprovalCreateRequest(BaseModel):
    """Request body for creating an approval-gated action.

    Trusted permission metadata and lifecycle fields are intentionally absent;
    supplying them as additional properties is rejected. ``actor`` and
    ``details`` are unauthenticated audit context only.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tool_name": "create_note",
                    "arguments": {
                        "title": "Meeting notes",
                        "body": "Follow up with the team",
                    },
                    "actor": "requester@example.com",
                    "details": {"source": "web"},
                }
            ]
        },
    )

    tool_name: str = Field(
        min_length=1,
        max_length=128,
        description="Name of a registered tool that requires human approval",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Tool arguments as a JSON object. Validated against the registered "
            "tool schema and stored immutable."
        ),
    )
    actor: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description=(
            "Optional audit label for the requester. This is self-asserted and "
            "is not an authenticated identity."
        ),
    )
    expires_at: datetime | None = Field(
        default=None,
        description=(
            "Optional ISO 8601 expiry timestamp. It must be later than the "
            "server-side creation time; naive values are interpreted as UTC."
        ),
    )
    details: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional JSON audit context. It cannot override trusted permission "
            "metadata, tool_name, or sensitive-key redaction."
        ),
    )

    @field_validator("tool_name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        return _reject_blank(value, "tool_name")

    @field_validator("actor")
    @classmethod
    def _validate_actor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _reject_blank(value, "actor")

    @field_validator("arguments")
    @classmethod
    def _validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_json_value(value, "arguments")
        return value

    @field_validator("expires_at", mode="before")
    @classmethod
    def _validate_expires_at_type(cls, value: Any) -> Any:
        if value is None or isinstance(value, datetime | str):
            return value
        raise ValueError("expires_at must be an ISO 8601 datetime string")

    @field_validator("details")
    @classmethod
    def _validate_details(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        _validate_json_value(value, "details")
        return value


class ApprovalActionRequest(BaseModel):
    """Optional request body for approve, reject, and execute operations."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "actor": "reviewer@example.com",
                    "details": {"comment": "Looks good"},
                }
            ]
        },
    )

    actor: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description=(
            "Optional audit label for the acting caller. This is self-asserted "
            "and is not an authenticated identity."
        ),
    )
    details: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional JSON audit context. It cannot override trusted permission "
            "metadata, tool_name, or sensitive-key redaction."
        ),
    )

    @field_validator("actor")
    @classmethod
    def _validate_actor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _reject_blank(value, "actor")

    @field_validator("details")
    @classmethod
    def _validate_details(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        _validate_json_value(value, "details")
        return value


class ApprovalResponse(BaseModel):
    """Serialized approval request state returned by the API."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=_ID_PATTERN, description="Unique approval request identifier")
    tool_name: str = Field(description="Name of the approval-gated tool")
    arguments: dict[str, Any] = Field(
        description="Immutable tool arguments captured at creation time"
    )
    status: ApprovalStatus = Field(description="Current approval lifecycle status")
    created_at: datetime = Field(description="Creation timestamp (UTC)")
    updated_at: datetime = Field(description="Last update timestamp (UTC)")
    expires_at: datetime | None = Field(default=None, description="Optional expiry timestamp")
    batch_id: str | None = Field(
        default=None, description="Optional batch identifier linking to a deferred-call batch"
    )
    execution_result: Any | None = Field(
        default=None, description="Tool result data when status is completed"
    )
    execution_error: str | None = Field(
        default=None,
        description="Sanitized error when status is failed or requires_reconciliation",
    )
    executed_at: datetime | None = Field(
        default=None, description="Execution timestamp after an atomic claim"
    )
    reconciliation_notes: str | None = Field(
        default=None, description="Notes when manual reconciliation is required"
    )

    @classmethod
    def from_domain(cls, approval: ApprovalRequest) -> ApprovalResponse:
        """Build an independent transport copy from a domain approval request."""
        payload = approval.model_dump(
            mode="python", exclude={"owner_id", "conversation_id"}
        )
        return cls.model_validate(payload)


class ApprovalListResponse(BaseModel):
    """Paginated pending-approval response envelope."""

    model_config = ConfigDict(extra="forbid")

    items: list[ApprovalResponse] = Field(description="Pending approval requests")
    limit: int = Field(ge=1, description="Maximum number of items requested")
    offset: int = Field(ge=0, description="Number of items skipped")


class ErrorDetail(BaseModel):
    """Structured error payload with a stable machine-readable code."""

    model_config = ConfigDict(extra="forbid")

    code: ErrorCode = Field(description="Stable machine-readable error code")
    message: str = Field(description="Safe human-readable error message")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Safe structured error context without secrets or stack traces",
    )


class ErrorResponse(BaseModel):
    """Consistent error envelope used by every API error response."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail = Field(description="Structured error information")


__all__ = [
    "ApprovalActionRequest",
    "ApprovalCreateRequest",
    "ApprovalListResponse",
    "ApprovalResponse",
    "ErrorCode",
    "ErrorDetail",
    "ErrorResponse",
]
