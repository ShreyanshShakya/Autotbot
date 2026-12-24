"""Pagination tests for Google Workspace list tools."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.integrations.google.calendar import tools as calendar_tools
from app.integrations.google.sheets import tools as sheets_tools


class _Response:
    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def json(self) -> dict[str, Any]:
        return self.payload


class _Client:
    last: "_Client | None" = None

    def __init__(self, settings: Any, token_manager: Any, user_id: str, **kwargs: Any) -> None:
        self.params: dict[str, Any] = {}
        self.path = ""
        self.response = _Response({})
        self.__class__.last = self

    async def get(self, path: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> _Response:
        self.path = path
        self.params = params or {}
        return self.response

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_calendar_event_list_passes_page_token_and_returns_next_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _Client)
    tool = calendar_tools.ListCalendarEventsTool(Settings(), object(), "owner-1")
    client_payload = {
        "items": [{"id": "event-1", "summary": "Review", "start": {"dateTime": "2026-12-25T10:00:00Z"}, "end": {"dateTime": "2026-12-25T11:00:00Z"}}],
        "nextPageToken": "calendar-page-2",
    }

    class _CalendarClient(_Client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.response = _Response(client_payload)

    monkeypatch.setattr(calendar_tools, "GoogleApiClient", _CalendarClient)
    result = await tool.execute({
        "time_min": "2026-12-25T00:00:00Z",
        "time_max": "2026-12-26T00:00:00Z",
        "page_token": "calendar-page-1",
    })

    assert result.success is True
    assert result.data["next_page_token"] == "calendar-page-2"
    assert _CalendarClient.last is not None
    assert _CalendarClient.last.params["pageToken"] == "calendar-page-1"


@pytest.mark.asyncio
async def test_spreadsheet_list_passes_page_token_and_returns_next_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sheets_tools, "GoogleApiClient", _Client)
    tool = sheets_tools.ListSpreadsheetsTool(Settings(), object(), "owner-2")
    payload = {
        "files": [{"id": "sheet-1", "name": "Budget", "webViewLink": "https://docs.google.com/spreadsheets/d/sheet-1"}],
        "nextPageToken": "drive-page-2",
    }

    class _DriveClient(_Client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.response = _Response(payload)

    monkeypatch.setattr(sheets_tools, "GoogleApiClient", _DriveClient)
    result = await tool.execute({"page_token": "drive-page-1"})

    assert result.success is True
    assert result.data["next_page_token"] == "drive-page-2"
    assert _DriveClient.last is not None
    assert _DriveClient.last.params["pageToken"] == "drive-page-1"
