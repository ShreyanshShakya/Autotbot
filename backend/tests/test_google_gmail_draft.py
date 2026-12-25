"""Gmail draft construction and header-injection tests."""

from __future__ import annotations

import base64
from email import message_from_bytes, policy
from typing import Any

import pytest

from app.core.config import Settings
from app.integrations.google.gmail import tools as gmail_tools
from app.tools.base import ToolApproval, ToolPermission


class _Response:
    status_code = 200

    def json(self) -> dict[str, Any]:
        return {"id": "draft-1", "message": {"id": "message-1", "threadId": "thread-1"}}


class _Client:
    instances: list["_Client"] = []

    def __init__(self, settings: Any, token_manager: Any, user_id: str, **kwargs: Any) -> None:
        self.user_id = user_id
        self.scopes = kwargs["required_scopes"]
        self.payload: dict[str, Any] = {}
        self.__class__.instances.append(self)

    async def post(self, path: str, *, json: dict[str, Any], **kwargs: Any) -> _Response:
        assert path == "/gmail/v1/users/me/drafts"
        self.payload = json
        return _Response()

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def clear_clients() -> None:
    _Client.instances.clear()


@pytest.mark.asyncio
async def test_create_email_draft_encodes_safe_mime_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _Client)
    tool = gmail_tools.CreateEmailDraftTool(Settings(), object(), "owner-1")
    assert tool.permission == ToolPermission.WRITE
    assert tool.approval == ToolApproval.HUMAN

    result = await tool.execute({
        "to": "recipient@example.com",
        "cc": "copy@example.com",
        "subject": "Project update ✓",
        "body": "Hello from Autobot",
    })

    assert result.success is True
    client = _Client.instances[0]
    assert client.user_id == "owner-1"
    assert client.scopes == ("https://www.googleapis.com/auth/gmail.compose",)
    raw = client.payload["message"]["raw"]
    decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    assert b"\r\n" in decoded
    message = message_from_bytes(decoded, policy=policy.default)
    assert message["To"] == "recipient@example.com"
    assert message["Cc"] == "copy@example.com"
    assert message["Subject"] == "Project update ✓"
    assert message.get_content().strip() == "Hello from Autobot"


@pytest.mark.asyncio
async def test_create_email_draft_rejects_header_injection_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _Client)
    tool = gmail_tools.CreateEmailDraftTool(Settings(), object(), "owner-1")
    result = await tool.execute({
        "to": "recipient@example.com",
        "subject": "Safe subject\r\nBcc: attacker@example.com",
        "body": "Body",
    })
    assert result.success is False
    assert result.confirmed_no_side_effect is True
    assert _Client.instances == []
