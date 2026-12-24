"""Chat service for the Autobot Streamlit frontend.

Handles chat message submission and conversation retrieval through the
FastAPI backend API. All authentication is delegated to the backend; the
frontend never decodes or validates JWTs itself.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from services.api_client import (
    APIAuthenticationError,
    APIAuthorizationError,
    APIBadRequestError,
    APIClient,
    APIClientError,
    APINotFoundError,
    APIRateLimitError,
    APIValidationError,
)

CHAT_PATH = "/api/v1/chat"


class ChatServiceError(APIClientError):
    """Base exception for chat service errors."""


class ChatError(ChatServiceError):
    """Raised when a chat request fails.

    ``outcome_known`` is True only when the backend definitively rejected
    the submission (so no external action can have happened and the UI may
    safely clear its pending-submission guard). Timeouts, connection
    failures, conflicts and 5xx responses are ambiguous: the backend may
    still have processed the message, so the guard must be retained and
    the exact message retried with the same idempotency key.
    """

    def __init__(self, message: str, *, outcome_known: bool = False) -> None:
        super().__init__(message)
        self.outcome_known = outcome_known


class ChatAuthenticationError(APIAuthenticationError, ChatError):
    """A chat 401 that remains identifiable to both UI and service callers."""


@dataclass(frozen=True)
class ChatMessage:
    """A single message in a conversation.

    Attributes:
        role: Message role ("user", "assistant", "tool").
        content: Message text content.
        tool_calls: Tool calls requested by the assistant, if any.
        tool_call_id: Tool call ID this message responds to, if any.
        created_at: Message creation timestamp (ISO 8601), if present.
    """

    role: str
    content: str | None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class ChatResult:
    """Result of a chat message submission.

    Attributes:
        conversation_id: The conversation identifier.
        conversation_version: The conversation version after processing.
        message: The assistant's final response text.
        status: The execution status ("completed", "approval_required",
            "max_iterations_reached", "error").
        iterations: Number of agent iterations executed.
        tool_executions: Summaries of tools executed during this turn.
        pending_actions: Actions requiring human approval, if any.
        error: Error message if execution failed.
    """

    conversation_id: str
    conversation_version: int
    message: str
    status: str
    iterations: int
    tool_executions: list[dict[str, Any]] = field(default_factory=list)
    pending_actions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


class ChatService:
    """Chat service coordinating message submission and conversation
    retrieval through the FastAPI backend.

    This service is intentionally free of Streamlit dependencies so it can be
    tested independently. Session-state updates are performed by the caller
    (the Streamlit UI layer).
    """

    def __init__(
        self,
        client: APIClient,
        *,
        chat_timeout_seconds: float = 120.0,
    ) -> None:
        """Initialize the chat service.

        Args:
            client: An APIClient configured with the backend base URL.
        """
        if chat_timeout_seconds <= 0:
            raise ValueError("chat_timeout_seconds must be positive")
        self._client = client
        self._chat_timeout_seconds = chat_timeout_seconds

    def submit_message(
        self,
        message: str,
        conversation_id: str | None = None,
        bearer_token: str | None = None,
        idempotency_key: str | None = None,
    ) -> ChatResult:
        """Send a chat message to the backend.

        Calls POST /api/v1/chat with the authenticated user's bearer token.
        Uses a caller-supplied key for a pending logical submission, or generates
        one when called directly, so the backend can deduplicate retries.

        Args:
            message: The user's message text.
            conversation_id: Optional conversation ID. When omitted, the
                backend creates a new conversation.
            bearer_token: Optional per-request bearer token override.

        Returns:
            A :class:`ChatResult` containing the assistant's response and
            conversation metadata.

        Raises:
            ChatError: If the chat request fails.
            APIConnectionError: If the backend cannot be reached.
            APITimeoutError: If the request times out.
        """
        if not message or not message.strip():
            raise ChatError("message must not be empty")

        request_key = idempotency_key or str(uuid.uuid4())

        try:
            response = self._client.post(
                CHAT_PATH,
                json={
                    "message": message,
                    "conversation_id": conversation_id,
                },
                bearer_token=bearer_token,
                extra_headers={"Idempotency-Key": request_key},
                timeout_seconds=self._chat_timeout_seconds,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ChatError API.
            raise ChatAuthenticationError(
                "Authentication failed: invalid or expired token",
                outcome_known=True,
            ) from exc
        except APIAuthorizationError as exc:
            raise ChatError("Authorization failed", outcome_known=True) from exc
        except (
            APIBadRequestError,
            APINotFoundError,
            APIRateLimitError,
            APIValidationError,
        ) as exc:
            # Definitive rejection: nothing was processed.
            raise ChatError(
                f"Chat request failed: {exc}", outcome_known=True
            ) from exc
        except APIClientError as exc:
            # Timeout / connection / conflict / 5xx: outcome is ambiguous.
            raise ChatError(f"Chat request failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ChatError("Invalid chat response from backend") from exc

        return ChatResult(
            conversation_id=payload.get("conversation_id", conversation_id or ""),
            conversation_version=payload.get("conversation_version", 0),
            message=payload.get("message", ""),
            status=payload.get("status", "unknown"),
            iterations=payload.get("iterations", 0),
            tool_executions=payload.get("tool_executions", []),
            pending_actions=payload.get("pending_approvals", payload.get("pending_actions", [])),
            error=payload.get("error"),
        )

    def get_conversation(
        self,
        conversation_id: str,
        bearer_token: str | None = None,
    ) -> list[ChatMessage]:
        """Retrieve conversation history through the backend.

        Calls GET /api/v1/chat/{conversation_id} with the authenticated
        bearer token. The backend response is authoritative.

        Args:
            conversation_id: The conversation identifier.
            bearer_token: Optional per-request bearer token override.

        Returns:
            A list of :class:`ChatMessage` objects in chronological order.

        Raises:
            ChatError: If the conversation cannot be retrieved.
            APIClientError: For other client or network errors.
        """
        try:
            response = self._client.get(
                f"{CHAT_PATH}/{conversation_id}",
                bearer_token=bearer_token,
            )
        except APIAuthenticationError as exc:
            # Preserve HTTP 401 semantics while retaining the ChatError API.
            raise ChatAuthenticationError(
                "Authentication failed: invalid or expired token"
            ) from exc
        except APIClientError as exc:
            raise ChatError(f"Conversation retrieval failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ChatError("Invalid conversation response from backend") from exc

        messages_raw = payload.get("messages", [])
        if not isinstance(messages_raw, list):
            raise ChatError("Conversation history is not a list")

        messages: list[ChatMessage] = []
        for item in messages_raw:
            if not isinstance(item, dict):
                continue
            messages.append(
                ChatMessage(
                    role=item.get("role", "unknown"),
                    content=item.get("content"),
                    tool_calls=item.get("tool_calls"),
                    tool_call_id=item.get("tool_call_id"),
                    created_at=item.get("created_at"),
                )
            )

        return messages


__all__ = [
    "ChatResult",
    "ChatMessage",
    "ChatService",
    "ChatServiceError",
    "ChatError",
    "CHAT_PATH",
]
