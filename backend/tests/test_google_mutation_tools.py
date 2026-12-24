"""Tests for approval-gated Google Workspace mutation tools."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.integrations.google.calendar import tools as calendar_tools
from app.integrations.google.sheets import tools as sheets_tools
from app.tools.base import ToolApproval, ToolPermission


class _Response:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeGoogleClient:
    instances: list["_FakeGoogleClient"] = []

    def __init__(self, settings: Any, token_manager: Any, user_id: str, **kwargs: Any) -> None:
        self.user_id = user_id
        self.required_scopes = kwargs.get("required_scopes", ())
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.response = _Response(200)
        self.__class__.instances.append(self)

    async def put(self, path: str, **kwargs: Any) -> _Response:
        self.calls.append(("PUT", path, kwargs))
        return self.response

    async def patch(self, path: str, **kwargs: Any) -> _Response:
        self.calls.append(("PATCH", path, kwargs))
        return self.response

    async def delete(self, path: str, **kwargs: Any) -> _Response:
        self.calls.append(("DELETE", path, kwargs))
        return self.response

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def reset_fake_clients() -> None:
    _FakeGoogleClient.instances.clear()


def _assert_human_write_tool(tool: Any) -> None:
    assert tool.permission == ToolPermission.WRITE
    assert tool.approval == ToolApproval.HUMAN
    schema = tool.get_schema()
    assert schema.permission == ToolPermission.WRITE
    assert schema.approval == ToolApproval.HUMAN


@pytest.mark.asyncio
async def test_write_sheet_range_uses_full_scope_and_put(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sheets_tools, "GoogleApiClient", _FakeGoogleClient)
    tool = sheets_tools.WriteSheetRangeTool(Settings(), object(), "owner-1")
    _assert_human_write_tool(tool)
    function_schema = tool.to_llm_function()["function"]["parameters"]["properties"]["values"]
    assert function_schema["items"]["type"] == "array"
    assert function_schema["items"]["items"]["type"] == "string"
    result = await tool.execute({
        "spreadsheet_id": "sheet-1",
        "range": "Sheet1!A1:B2",
        "values": [["Name", "Count"], ["Tea", "3"]],
        "value_input_option": "USER_ENTERED",
    })
    client = _FakeGoogleClient.instances[0]
    assert result.success is True
    assert client.user_id == "owner-1"
    assert client.required_scopes == ("https://www.googleapis.com/auth/spreadsheets",)
    method, path, kwargs = client.calls[0]
    assert method == "PUT"
    assert path == "/sheets/v4/spreadsheets/sheet-1/values/Sheet1!A1:B2"
    assert kwargs["params"] == {"valueInputOption": "USER_ENTERED"}
    assert kwargs["json"]["values"] == [["Name", "Count"], ["Tea", "3"]]


@pytest.mark.asyncio
async def test_update_calendar_event_is_approval_gated_and_patches_only_requested_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _FakeGoogleClient)
    tool = calendar_tools.UpdateCalendarEventTool(Settings(), object(), "owner-2")
    _assert_human_write_tool(tool)
    result = await tool.execute({
        "event_id": "event/123",
        "summary": "Updated meeting",
        "start_time": "2026-12-25T10:00:00+05:30",
        "end_time": "2026-12-25T11:00:00+05:30",
        "time_zone": "Asia/Kolkata",
    })
    assert result.success is True
    client = _FakeGoogleClient.instances[0]
    assert client.user_id == "owner-2"
    assert client.required_scopes == ("https://www.googleapis.com/auth/calendar.events.owned",)
    method, path, kwargs = client.calls[0]
    assert method == "PATCH"
    assert path.endswith("/events/event%2F123")
    assert kwargs["json"] == {
        "summary": "Updated meeting",
        "start": {"dateTime": "2026-12-25T10:00:00+05:30", "timeZone": "Asia/Kolkata"},
        "end": {"dateTime": "2026-12-25T11:00:00+05:30", "timeZone": "Asia/Kolkata"},
    }


@pytest.mark.asyncio
async def test_update_calendar_event_rejects_empty_update_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _FakeGoogleClient)
    tool = calendar_tools.UpdateCalendarEventTool(Settings(), object(), "owner-2")
    result = await tool.execute({"event_id": "event-1"})
    assert result.success is False
    assert result.confirmed_no_side_effect is True
    assert _FakeGoogleClient.instances == []


@pytest.mark.asyncio
async def test_update_calendar_event_rejects_unpaired_time_before_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _FakeGoogleClient)
    tool = calendar_tools.UpdateCalendarEventTool(Settings(), object(), "owner-2")
    result = await tool.execute({"event_id": "event-1", "start_time": "2026-12-25T10:00:00Z"})
    assert result.success is False
    assert result.confirmed_no_side_effect is True
    assert _FakeGoogleClient.instances == []


@pytest.mark.asyncio
async def test_delete_calendar_event_accepts_google_204(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _FakeGoogleClient)

    class _Delete204(_FakeGoogleClient):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.response = _Response(204)

    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _Delete204)
    tool = calendar_tools.DeleteCalendarEventTool(Settings(), object(), "owner-3")
    _assert_human_write_tool(tool)
    result = await tool.execute({"event_id": "event-9"})
    assert result.success is True
    assert result.data["deleted"] is True
    assert _Delete204.instances[0].calls[0][0] == "DELETE"
