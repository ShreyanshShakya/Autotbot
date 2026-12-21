"""Conversation domain model for persistent conversation state."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from app.agent.models import PendingAction
from pydantic import BaseModel, Field, field_validator


class ConversationStatus(StrEnum):
    """Conversation lifecycle states."""

    ACTIVE = "active"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class ConversationMessage(BaseModel):
    """A single message in a conversation."""

    role: str = Field(description="Message role: user, assistant, or tool")
    content: str | None = Field(default=None, description="Message text content")
    tool_calls: list[dict[str, Any]] | None = Field(
        default=None, description="Tool calls requested by the assistant"
    )
    tool_call_id: str | None = Field(
        default=None, description="Tool call ID this message responds to"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Message timestamp",
    )


class Conversation(BaseModel):
    """Persistent conversation state.

    Conversations are server-owned and survive application restarts.
    Clients reference conversations by ID but do not own or create them.
    """

    conversation_id: str = Field(
        default_factory=lambda: uuid4().hex[:16],
        description="Unique conversation identifier",
    )
    owner_id: str = Field(
        min_length=1,
        description="Authenticated user who owns this conversation",
    )
    messages: list[ConversationMessage] = Field(
        default_factory=list,
        description="Conversation message history",
    )
    deferred_calls: list[PendingAction] = Field(
        default_factory=list,
        description="Deferred tool calls awaiting approval decisions",
    )
    status: ConversationStatus = Field(
        default=ConversationStatus.ACTIVE, description="Conversation lifecycle state"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Conversation creation timestamp",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Last update timestamp",
    )
    version: int = Field(
        default=1,
        description="Optimistic concurrency version",
    )

    @field_validator("messages", mode="before")
    @classmethod
    def _parse_messages(cls, v: Any) -> list[ConversationMessage]:
        if v is None:
            return []
        if isinstance(v, list):
            return [
                ConversationMessage(**item) if isinstance(item, dict) else item
                for item in v
            ]
        return []

    def append_message(
        self,
        role: str,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        """Append a message to the conversation and bump the version."""
        self.messages.append(
            ConversationMessage(
                role=role,
                content=content,
                tool_calls=tool_calls,
                tool_call_id=tool_call_id,
            )
        )
        self.updated_at = datetime.now(UTC)
        self.version += 1


__all__ = [
    "Conversation",
    "ConversationMessage",
    "ConversationStatus",
]

Conversation.model_rebuild()
