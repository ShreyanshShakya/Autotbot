"""Approval service for the Autobot Streamlit frontend.

Handles approval creation, retrieval, decisions, and execution through the
FastAPI backend API. All authentication is delegated to the backend; the
frontend never decodes or validates JWTs itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from services.api_client import (
    APIAuthenticationError,
    APIClient,
    APIClientError,
    APINotFoundError,
)

APPROVALS_PATH = "/api/v1/approvals"


class ApprovalServiceError(APIClientError):
    """Base exception for approval service errors."""


class ApprovalError(ApprovalServiceError):
    """Raised when an approval operation fails."""


class ApprovalAuthenticationError(APIAuthenticationError, ApprovalError):
    """An approval 401 that remains identifiable to UI and service callers."""


@dataclass(frozen=True)
class ApprovalRequest:
    """Result of fetching an approval request from the backend.

    Attributes:
        approval_id: The approval request identifier.
        tool_name: Name of the tool requiring approval.
        arguments: Tool arguments captured at creation time.
        status: Current approval lifecycle status.
        created_at: Creation timestamp (ISO 8601).
        updated_at: Last update timestamp (ISO 8601).
        expires_at: Optional expiry timestamp (ISO 8601).
        batch_id: Optional batch identifier linking to deferred-call batch.
        execution_result: Tool result data when status is completed.
        execution_error: Sanitized error when status is failed or requires_reconciliation.
        executed_at: Execution timestamp after an atomic claim.
        reconciliation_notes: Notes when manual reconciliation is required.
    """

    approval_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: str
    created_at: str
    updated_at: str
    expires_at: str | None
    batch_id: str | None
    execution_result: Any | None
    execution_error: str | None
    executed_at: str | None
    reconciliation_notes: str | None


@dataclass(frozen=True)
class ApprovalResult:
    """Result of an approval operation (approve, reject, execute).

    Attributes:
        approval_id: The approval request identifier.
        tool_name: Name of the tool.
        status: Current approval lifecycle status.
        execution_result: Tool result data when status is completed.
        execution_error: Error message if execution failed.
        executed_at: Execution timestamp after an atomic claim.
        reconciliation_notes: Notes when manual reconciliation is required.
    """

    approval_id: str
    tool_name: str
    status: str
    execution_result: Any | None = None
    execution_error: str | None = None
    executed_at: str | None = None
    reconciliation_notes: str | None = None


class ApprovalService:
    """Approval service coordinating approval creation, retrieval, decisions,
    and execution through the FastAPI backend.

    This service is intentionally free of Streamlit dependencies so it can be
    tested independently. Session-state updates are performed by the caller
    (the Streamlit UI layer).
    """

    def __init__(
        self,
        client: APIClient,
    ) -> None:
        """Initialize the approval service.

        Args:
            client: An APIClient configured with the backend base URL.
        """
        self._client = client

    def list_pending(
        self,
        bearer_token: str | None = None,
    ) -> list[ApprovalRequest]:
        """Retrieve pending approval requests.

        Calls GET /api/v1/approvals/pending with the authenticated user's
        bearer token.

        Args:
            bearer_token: Optional per-request bearer token override.

        Returns:
            A list of :class:`ApprovalRequest` objects.

        Raises:
            ApprovalError: If the request fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.get(
                f"{APPROVALS_PATH}/pending",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ApprovalError API.
            raise ApprovalAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            raise ApprovalError(f"Failed to list pending approvals: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApprovalError("Invalid approval list response from backend") from exc

        items_raw = payload.get("items", [])
        if not isinstance(items_raw, list):
            raise ApprovalError("Approval list response is not a list")

        requests: list[ApprovalRequest] = []
        for item in items_raw:
            if not isinstance(item, dict):
                continue
            raw_approval_id = item.get("id") or item.get("approval_id") or ""
            if not isinstance(raw_approval_id, str):
                continue
            requests.append(
                ApprovalRequest(
                    approval_id=raw_approval_id,
                    tool_name=item.get("tool_name", ""),
                    arguments=item.get("arguments", {}),
                    status=item.get("status", ""),
                    created_at=item.get("created_at", ""),
                    updated_at=item.get("updated_at", ""),
                    expires_at=item.get("expires_at"),
                    batch_id=item.get("batch_id"),
                    execution_result=item.get("execution_result"),
                    execution_error=item.get("execution_error"),
                    executed_at=item.get("executed_at"),
                    reconciliation_notes=item.get("reconciliation_notes"),
                )
            )

        return requests

    def get_by_id(
        self,
        approval_id: str,
        bearer_token: str | None = None,
    ) -> ApprovalRequest | None:
        """Retrieve an approval request by ID.

        Calls GET /api/v1/approvals/{approval_id} with the authenticated
        bearer token.

        Args:
            approval_id: The approval request identifier.
            bearer_token: Optional per-request bearer token override.

        Returns:
            An :class:`ApprovalRequest` if found, otherwise None.

        Raises:
            ApprovalError: If the request fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.get(
                f"{APPROVALS_PATH}/{approval_id}",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ApprovalError API.
            raise ApprovalAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APINotFoundError:
            return None
        except APIClientError as exc:
            raise ApprovalError(f"Failed to retrieve approval: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApprovalError("Invalid approval response from backend") from exc

        return ApprovalRequest(
            approval_id=payload.get("id", payload.get("approval_id", "")),
            tool_name=payload.get("tool_name", ""),
            arguments=payload.get("arguments", {}),
            status=payload.get("status", ""),
            created_at=payload.get("created_at", ""),
            updated_at=payload.get("updated_at", ""),
            expires_at=payload.get("expires_at"),
            batch_id=payload.get("batch_id"),
            execution_result=payload.get("execution_result"),
            execution_error=payload.get("execution_error"),
            executed_at=payload.get("executed_at"),
            reconciliation_notes=payload.get("reconciliation_notes"),
        )

    def approve(
        self,
        approval_id: str,
        bearer_token: str | None = None,
    ) -> ApprovalResult:
        """Approve a pending approval request.

        Calls POST /api/v1/approvals/{approval_id}/approve with the
        authenticated user's bearer token.

        Args:
            approval_id: The approval request identifier.
            bearer_token: Optional per-request bearer token override.

        Returns:
            An :class:`ApprovalResult` containing the outcome.

        Raises:
            ApprovalError: If the approval request fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.post(
                f"{APPROVALS_PATH}/{approval_id}/approve",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ApprovalError API.
            raise ApprovalAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            raise ApprovalError(f"Approval request failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApprovalError("Invalid approval response from backend") from exc

        return ApprovalResult(
            approval_id=payload.get("id", payload.get("approval_id", approval_id)),
            tool_name=payload.get("tool_name", ""),
            status=payload.get("status", ""),
            execution_result=payload.get("execution_result"),
            execution_error=payload.get("execution_error"),
            executed_at=payload.get("executed_at"),
            reconciliation_notes=payload.get("reconciliation_notes"),
        )

    def reject(
        self,
        approval_id: str,
        bearer_token: str | None = None,
    ) -> ApprovalResult:
        """Reject a pending approval request.

        Calls POST /api/v1/approvals/{approval_id}/reject with the
        authenticated user's bearer token.

        Args:
            approval_id: The approval request identifier.
            bearer_token: Optional per-request bearer token override.

        Returns:
            An :class:`ApprovalResult` containing the outcome.

        Raises:
            ApprovalError: If the rejection request fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.post(
                f"{APPROVALS_PATH}/{approval_id}/reject",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ApprovalError API.
            raise ApprovalAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            raise ApprovalError(f"Rejection request failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApprovalError("Invalid rejection response from backend") from exc

        return ApprovalResult(
            approval_id=payload.get("id", payload.get("approval_id", approval_id)),
            tool_name=payload.get("tool_name", ""),
            status=payload.get("status", ""),
            execution_result=payload.get("execution_result"),
            execution_error=payload.get("execution_error"),
            executed_at=payload.get("executed_at"),
            reconciliation_notes=payload.get("reconciliation_notes"),
        )

    def _reconcile_execution_outcome(
        self,
        approval_id: str,
        *,
        bearer_token: str | None,
        cause: Exception,
    ) -> ApprovalResult:
        """Resolve an ambiguous execute response from persisted backend state."""
        try:
            current = self.get_by_id(approval_id, bearer_token=bearer_token)
        except APIAuthenticationError:
            # The UI must still be able to clear an expired session.
            raise
        except ApprovalServiceError:
            current = None

        known_statuses = {
            "pending",
            "approved",
            "rejected",
            "expired",
            "executing",
            "completed",
            "failed",
            "requires_reconciliation",
        }
        if current is not None and current.status in known_statuses:
            return ApprovalResult(
                approval_id=current.approval_id,
                tool_name=current.tool_name,
                status=current.status,
                execution_result=current.execution_result,
                execution_error=current.execution_error,
                executed_at=current.executed_at,
                reconciliation_notes=current.reconciliation_notes,
            )

        raise ApprovalError(
            "Execution outcome is not confirmed by the backend. "
            "Do not retry automatically; refresh the approval state before "
            "deciding whether another execution attempt is safe."
        ) from cause

    def execute(
        self,
        approval_id: str,
        bearer_token: str | None = None,
    ) -> ApprovalResult:
        """Execute an approved approval request.

        Calls POST /api/v1/approvals/{approval_id}/execute with the
        authenticated user's bearer token.

        Args:
            approval_id: The approval request identifier.
            bearer_token: Optional per-request bearer token override.

        Returns:
            An :class:`ApprovalResult` containing the outcome.

        Raises:
            ApprovalError: If the execution request fails.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.post(
                f"{APPROVALS_PATH}/{approval_id}/execute",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ApprovalError API.
            raise ApprovalAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            # The coordinator may persist an outcome before returning an error.
            return self._reconcile_execution_outcome(
                approval_id, bearer_token=bearer_token, cause=exc
            )

        try:
            payload = response.json()
        except ValueError as exc:
            # A malformed 2xx body is also ambiguous: execution may already
            # have completed, so consult the owner-scoped persisted record.
            return self._reconcile_execution_outcome(
                approval_id, bearer_token=bearer_token, cause=exc
            )

        return ApprovalResult(
            approval_id=payload.get("id", payload.get("approval_id", approval_id)),
            tool_name=payload.get("tool_name", ""),
            status=payload.get("status", ""),
            execution_result=payload.get("execution_result"),
            execution_error=payload.get("execution_error"),
            executed_at=payload.get("executed_at"),
            reconciliation_notes=payload.get("reconciliation_notes"),
        )


__all__ = [
    "ApprovalService",
    "ApprovalServiceError",
    "ApprovalError",
    "ApprovalRequest",
    "ApprovalResult",
    "APPROVALS_PATH",
]
