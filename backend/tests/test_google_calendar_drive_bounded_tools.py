"""Regression tests for bounded Google Calendar and Drive listing tools."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.integrations.google.calendar.tools import ListCalendarEventsTool
from app.integrations.google.sheets.tools import ListSpreadsheetsTool


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


@pytest.mark.asyncio
async def test_calendar_listing_caps_page_size_and_description_payload() -> None:
    long_description = "x" * 5000
    client = SimpleNamespace(
        get=AsyncMock(return_value=_Response(200, {
            "items": [{
                "id": "event-1",
                "summary": "Planning",
                "description": long_description,
                "start": {"dateTime": "2026-12-25T10:00:00Z"},
                "end": {"dateTime": "2026-12-25T11:00:00Z"},
                "attendees": [{"email": "a@example.com"}, {"email": "b@example.com"}],
            }],
            "nextPageToken": "next-page",
        })),
        close=AsyncMock(),
    )
    with patch(
        "app.integrations.google.calendar.tools.GoogleApiClient",
        return_value=client,
    ) as client_factory:
        tool = ListCalendarEventsTool(SimpleNamespace(), SimpleNamespace(), "user-1")
        result = await tool.execute({
            "calendar_id": "primary",
            "time_min": "2026-12-25T00:00:00Z",
            "time_max": "2026-12-26T00:00:00Z",
            "max_results": 9999,
            "max_description_chars": 1200,
        })

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["max_results"] == 100
    assert result.data["events"][0]["description"] == "x" * 1200
    assert result.data["events"][0]["description_truncated"] is True
    assert result.data["events"][0]["attendee_count"] == 2
    assert result.data["next_page_token"] == "next-page"

    request_url = client.get.await_args.args[0]
    request_params = client.get.await_args.kwargs["params"]
    assert request_url.endswith("/calendars/primary/events")
    assert request_params["maxResults"] == 100
    assert request_params["fields"] == (
        "items(id,summary,description,start,end,location,status,attendees(email)),nextPageToken"
    )
    client_factory.assert_called_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_drive_spreadsheet_listing_retains_bounded_page_and_field_mask() -> None:
    client = SimpleNamespace(
        get=AsyncMock(return_value=_Response(200, {
            "files": [{"id": "sheet-1", "name": "Budget"}],
            "nextPageToken": "next-page",
        })),
        close=AsyncMock(),
    )
    with patch(
        "app.integrations.google.sheets.tools.GoogleApiClient",
        return_value=client,
    ) as client_factory:
        tool = ListSpreadsheetsTool(SimpleNamespace(), SimpleNamespace(), "user-1")
        result = await tool.execute({"max_results": 9999})

    assert result.success is True
    assert result.data["count"] == 1
    assert result.data["next_page_token"] == "next-page"
    params = client.get.await_args.kwargs["params"]
    assert params["pageSize"] == 100
    assert params["fields"] == "files(id,name,modifiedTime,webViewLink),nextPageToken"
    client_factory.assert_called_once()
    client.close.assert_awaited_once()
