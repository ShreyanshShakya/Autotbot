"""Centralized structured error handling for the FastAPI application."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.schemas import ErrorCode, ErrorDetail, ErrorResponse
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    AutobotError,
    ConflictError,
    ExecutionError,
    InvalidStateTransitionError,
    ReconciliationRequiredError,
    ToolNotFoundError,
    ToolPolicyError,
)
from app.core.exceptions import (
    ValidationError as DomainValidationError,
)

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]+")
_SAFE_DETAIL_KEYS = frozenset(
    {
        "approval_id",
        "current_status",
        "field",
        "from_status",
        "reason",
        "recorded",
        "to_status",
        "tool_name",
    }
)
_MAX_VALIDATION_ERRORS = 50
_SAFE_HTTP_DETAILS = frozenset({
    "Authentication failed", "Authentication handoff is not initialized",
    "Authentication services are not initialized", "Chat request could not be completed",
    "Connection not found", "Conversation not found or not owned by you",
    "Frontend redirect URL is invalid", "Google OIDC service is not initialized",
    "Google OAuth service is not initialized",
    "Google Workspace authorization could not be completed",
    "Google Workspace authorization is unavailable",
    "Google Workspace integration is unavailable",
    "Idempotency key already in use with different payload or in progress",
    "Request already in progress", "Token issuance is disabled in production",
    "User repository is not initialized",
    "message is required and must be a non-empty string",
})
_HTTP_STATUS_MESSAGES = {
    400: ("Bad request", ErrorCode.HTTP_ERROR),
    401: ("Unauthorized", ErrorCode.HTTP_ERROR),
    403: ("Forbidden", ErrorCode.HTTP_ERROR),
    404: ("Resource not found", ErrorCode.NOT_FOUND),
    405: ("Method not allowed", ErrorCode.METHOD_NOT_ALLOWED),
    409: ("Conflict", ErrorCode.CONFLICT),
    422: ("Validation failed", ErrorCode.REQUEST_VALIDATION_ERROR),
}


def _safe_text(value: str, *, max_length: int = 300) -> str:
    """Normalize free text to a single bounded line without control characters."""
    cleaned = _CONTROL_CHARACTERS.sub(" ", value)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_length:
        return f"{cleaned[: max_length - 3].rstrip()}..."
    return cleaned


def _filtered_details(details: Mapping[str, Any]) -> dict[str, Any]:
    """Copy only allowlisted, JSON-safe scalar detail values."""
    filtered: dict[str, Any] = {}
    for key in sorted(details):
        if key not in _SAFE_DETAIL_KEYS:
            continue
        value = details[key]
        if isinstance(value, str):
            filtered[key] = _safe_text(value, max_length=200)
        elif isinstance(value, bool | int):
            filtered[key] = value
    return filtered


def _error_response(
    status_code: int,
    code: ErrorCode,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=_safe_text(message, max_length=500) or "Request failed",
            details=details or {},
        )
    ).model_dump(mode="json")
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


async def request_validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return sanitized validation errors without raw input values."""
    sanitized_errors: list[dict[str, Any]] = []
    for error in exc.errors()[:_MAX_VALIDATION_ERRORS]:
        raw_loc = error.get("loc", ())
        loc: list[str | int] = []
        for part in raw_loc:
            if isinstance(part, int):
                loc.append(part)
            else:
                loc.append(_safe_text(str(part), max_length=100))
        sanitized_errors.append(
            {
                "loc": loc,
                "msg": _safe_text(str(error.get("msg", "Invalid value")), max_length=300),
                "type": _safe_text(str(error.get("type", "value_error")), max_length=100),
            }
        )
    return _error_response(
        422,
        ErrorCode.REQUEST_VALIDATION_ERROR,
        "Request validation failed",
        details={"errors": sanitized_errors},
    )


def _validation_error_handler(
    request: Request,
    exc: DomainValidationError,
) -> JSONResponse:
    return _error_response(
        422,
        ErrorCode.VALIDATION_ERROR,
        exc.message or "Validation failed",
        details=_filtered_details(exc.details),
    )


def _approval_not_found_handler(
    request: Request,
    exc: ApprovalNotFoundError,
) -> JSONResponse:
    return _error_response(
        404,
        ErrorCode.APPROVAL_NOT_FOUND,
        "Approval request not found",
        details={"approval_id": _safe_text(str(exc.approval_id), max_length=64)},
    )


def _tool_not_found_handler(
    request: Request,
    exc: ToolNotFoundError,
) -> JSONResponse:
    return _error_response(
        404,
        ErrorCode.TOOL_NOT_FOUND,
        "Tool not found",
        details={"tool_name": _safe_text(str(exc.tool_name), max_length=128)},
    )


def _tool_policy_error_handler(
    request: Request,
    exc: ToolPolicyError,
) -> JSONResponse:
    return _error_response(
        409,
        ErrorCode.TOOL_POLICY_ERROR,
        exc.message or "Tool policy validation failed",
        details=_filtered_details(exc.details),
    )


def _invalid_state_transition_handler(
    request: Request,
    exc: InvalidStateTransitionError,
) -> JSONResponse:
    return _error_response(
        409,
        ErrorCode.INVALID_STATE_TRANSITION,
        exc.message or "Invalid approval state transition",
        details={
            "from_status": _safe_text(str(exc.from_status), max_length=64),
            "to_status": _safe_text(str(exc.to_status), max_length=64),
        },
    )


def _approval_expired_handler(
    request: Request,
    exc: ApprovalExpiredError,
) -> JSONResponse:
    return _error_response(
        409,
        ErrorCode.APPROVAL_EXPIRED,
        "Approval request has expired",
        details={
            "approval_id": _safe_text(str(exc.approval_id), max_length=64),
            "current_status": _safe_text(str(exc.current_status), max_length=64),
        },
    )


def _conflict_handler(
    request: Request,
    exc: ConflictError,
) -> JSONResponse:
    return _error_response(
        409,
        ErrorCode.CONFLICT,
        "Approval request state conflicts with this operation",
        details={
            "approval_id": _safe_text(str(exc.approval_id), max_length=64),
            "current_status": _safe_text(str(exc.current_status), max_length=64),
        },
    )


def _execution_error_handler(
    request: Request,
    exc: ExecutionError,
) -> JSONResponse:
    details: dict[str, Any] = {
        "approval_id": _safe_text(str(exc.approval_id), max_length=64),
    }
    tool_name = exc.details.get("tool_name")
    if isinstance(tool_name, str):
        details["tool_name"] = _safe_text(tool_name, max_length=128)
    return _error_response(
        409,
        ErrorCode.EXECUTION_FAILED,
        "Tool execution failed",
        details=details,
    )


def _reconciliation_required_handler(
    request: Request,
    exc: ReconciliationRequiredError,
) -> JSONResponse:
    recorded = exc.details.get("recorded") is True
    details: dict[str, Any] = {
        "approval_id": _safe_text(str(exc.approval_id), max_length=64),
        "recorded": recorded,
    }
    tool_name = exc.details.get("tool_name")
    if isinstance(tool_name, str):
        details["tool_name"] = _safe_text(tool_name, max_length=128)
    if recorded:
        return _error_response(
            409,
            ErrorCode.RECONCILIATION_REQUIRED,
            "Tool execution outcome requires manual reconciliation",
            details=details,
        )
    return _error_response(
        500,
        ErrorCode.RECONCILIATION_REQUIRED,
        "Tool execution outcome is uncertain and reconciliation could not be persisted",
        details=details,
    )


def _unhandled_autobot_error_handler(
    request: Request,
    exc: AutobotError,
) -> JSONResponse:
    """Fail closed for persistence and other unmapped application errors."""
    return _error_response(
        500,
        ErrorCode.INTERNAL_ERROR,
        "An unexpected internal error occurred",
    )


def _http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    message, code = _HTTP_STATUS_MESSAGES.get(
        exc.status_code,
        ("Request failed", ErrorCode.HTTP_ERROR),
    )
    # Surface only allowlisted authored details; any dynamic detail (provider
    # text, paths, DB errors, tokens) falls back to the generic status label.
    if isinstance(exc.detail, str) and exc.detail in _SAFE_HTTP_DETAILS:
        message = exc.detail
    return _error_response(
        exc.status_code,
        code,
        message,
        headers=exc.headers,
    )


def _unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Return a generic 500 body without exception text or stack details."""
    return _error_response(
        500,
        ErrorCode.INTERNAL_ERROR,
        "An unexpected internal error occurred",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install centralized handlers that always return the error envelope."""
    app.add_exception_handler(RequestValidationError, request_validation_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(DomainValidationError, _validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ApprovalNotFoundError, _approval_not_found_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ToolNotFoundError, _tool_not_found_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ToolPolicyError, _tool_policy_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(InvalidStateTransitionError, _invalid_state_transition_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ApprovalExpiredError, _approval_expired_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ConflictError, _conflict_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ExecutionError, _execution_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ReconciliationRequiredError, _reconciliation_required_handler)  # type: ignore[arg-type]
    app.add_exception_handler(AutobotError, _unhandled_autobot_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _unexpected_exception_handler)


__all__ = ["register_exception_handlers"]
