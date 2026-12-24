"""Gmail thread retrieval tool tests."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from app.core.config import Settings
from app.integrations.google.gmail import tools as gmail_tools
from app.tools.base import ToolApproval, ToolPermission


class _Response:
    status_code = 200

    def json(self) -> dict[str, Any]:
        encoded = base64.urlsafe_b64encode(b"Thread message").decode().rstrip("=")
        return {
            "id": "thread-1",
            "messages": [
                {
                    "id": "message-1",
                    "snippet": "preview",
                    "payload": {
                        "mimeType": "text/plain",
                        "headers": [
                            {"name": "From", "value": "sender@example.com"},
                            {"name": "Subject", "value": "Thread subject"},
                        ],
                        "body": {"data": encoded},
                    },
                }
            ],
        }


class _Client:
    def __init__(self, settings: Any, token_manager: Any, user_id: str, **kwargs: Any) -> None:
        self.user_id = user_id
        self.scopes = kwargs["required_scopes"]
        self.path = ""
        self.params: dict[str, Any] = {}

    async def get(self, path: str, **kwargs: Any) -> _Response:
        self.path = path
        self.params = kwargs.get("params", {})
        return _Response()

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_get_email_thread_returns_parsed_messages_and_is_read_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _Client)
    tool = gmail_tools.GetEmailThreadTool(Settings(), object(), "owner-7")
    assert tool.permission == ToolPermission.READ
    assert tool.approval == ToolApproval.NONE

    result = await tool.execute({"thread_id": "thread/1"})

    assert result.success is True
    assert result.data["thread_id"] == "thread-1"
    assert result.data["message_count"] == 1
    assert result.data["messages"][0]["sender"] == "sender@example.com"
    assert result.data["messages"][0]["subject"] == "Thread subject"
    assert result.data["messages"][0]["body_text"] == "Thread message"
