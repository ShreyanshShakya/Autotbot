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

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def json(self) -> dict[str, Any]:
        return self.payload


class _Client:
    requests: list[tuple[str, dict[str, Any]]] = []

    def __init__(self, settings: Any, token_manager: Any, user_id: str, **kwargs: Any) -> None:
        self.user_id = user_id
        self.scopes = kwargs["required_scopes"]
        self.__class__.requests = []

    async def get(self, path: str, **kwargs: Any) -> _Response:
        params = kwargs.get("params", {})
        self.__class__.requests.append((path, params))
        if "/threads/" in path:
            return _Response({
                "id": "thread-1",
                "messages": [
                    {
                        "id": "message-1",
                        "snippet": "preview",
                        "payload": {
                            "headers": [
                                {"name": "From", "value": "sender@example.com"},
                                {"name": "Subject", "value": "Thread subject"},
                            ],
                        },
                    }
                ],
            })

        encoded = base64.urlsafe_b64encode(b"Thread message").decode().rstrip("=")
        return _Response({
            "id": "message-1",
            "threadId": "thread-1",
            "snippet": "preview",
            "payload": {
                "mimeType": "text/plain",
                "headers": [
                    {"name": "From", "value": "sender@example.com"},
                    {"name": "Subject", "value": "Thread subject"},
                ],
                "body": {"data": encoded},
            },
        })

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
    assert result.data["messages_truncated"] is False
    assert _Client.requests[0][1]["format"] == "metadata"
    assert len(_Client.requests) == 2
    assert _Client.requests[1][1]["format"] == "full"


@pytest.mark.asyncio
async def test_get_email_thread_caps_message_fetches_and_reports_omissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _Client)

    class _LargeThreadClient(_Client):
        async def get(self, path: str, **kwargs: Any) -> _Response:
            params = kwargs.get("params", {})
            self.__class__.requests.append((path, params))
            if "/threads/" in path:
                return _Response({
                    "id": "large-thread",
                    "messages": [
                        {"id": f"message-{index}", "payload": {"headers": []}}
                        for index in range(40)
                    ],
                })
            return _Response({
                "id": path.rsplit("/", 1)[-1],
                "payload": {"mimeType": "text/plain", "body": {}},
            })

    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _LargeThreadClient)
    tool = gmail_tools.GetEmailThreadTool(Settings(), object(), "owner-7")

    result = await tool.execute({"thread_id": "large-thread", "max_messages": 500})

    assert result.success is True
    assert result.data["total_message_count"] == 40
    assert result.data["message_count"] == 25
    assert result.data["omitted_message_count"] == 15
    assert result.data["messages_truncated"] is True
    assert len(_LargeThreadClient.requests) == 26
    fetched_ids = [path.rsplit("/", 1)[-1] for path, _ in _LargeThreadClient.requests[1:]]
    assert fetched_ids == [f"message-{index}" for index in range(15, 40)]


@pytest.mark.asyncio
async def test_get_email_caps_returned_body_and_attachment_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LargeMessageClient(_Client):
        async def get(self, path: str, **kwargs: Any) -> _Response:
            self.__class__.requests.append((path, kwargs.get("params", {})))
            encoded = base64.urlsafe_b64encode(b"0123456789").decode().rstrip("=")
            return _Response({
                "id": "message-large",
                "threadId": "thread-large",
                "payload": {
                    "mimeType": "multipart/mixed",
                    "headers": [{"name": "Subject", "value": "Large message"}],
                    "parts": [
                        {"mimeType": "text/plain", "body": {"data": encoded}},
                        *[
                            {
                                "mimeType": "application/octet-stream",
                                "filename": f"file-{index}.bin",
                                "body": {"size": 1, "attachmentId": f"attachment-{index}"},
                            }
                            for index in range(25)
                        ],
                    ],
                },
            })

    monkeypatch.setattr(gmail_tools, "GoogleApiClient", _LargeMessageClient)
    tool = gmail_tools.GetEmailTool(Settings(), object(), "owner-7")

    result = await tool.execute({"message_id": "message-large", "max_body_chars": 4})

    assert result.success is True
    assert result.data["body_text"] == "0123"
    assert result.data["body_text_truncated"] is True
    assert result.data["attachment_count"] == 25
    assert len(result.data["attachments"]) == 20
    assert result.data["attachments_truncated"] is True
    assert _LargeMessageClient.requests[0][1]["format"] == "full"
