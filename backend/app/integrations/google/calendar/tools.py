"""Google Calendar integration tools for Autobot.

Provides read-only tools for accessing Google Calendar through the
existing ToolRegistry infrastructure, plus an approval-gated tool for
creating calendar events. All tools execute using the authenticated
user's Google credentials.
"""

from __future__ import annotations

from typing import Any

from app.integrations.google.client import GoogleApiClient
from app.integrations.google.token_manager import TokenManager
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)


class ListCalendarEventsTool(BaseTool):
    """List calendar events from a Google Calendar.

    Retrieves events within a specified time range from the user's
    calendar (default: primary).
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "list_calendar_events"

    @property
    def description(self) -> str:
        return "List calendar events within a specified time range"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "calendar_id": ToolArgumentSchema(
                    type="string",
                    description="Calendar ID to query (default: primary)",
                    required=False,
                    default="primary",
                ),
                "time_min": ToolArgumentSchema(
                    type="string",
                    description="Start time in ISO 8601 format (e.g., '2024-01-01T00:00:00Z')",
                    required=True,
                ),
                "time_max": ToolArgumentSchema(
                    type="string",
                    description="End time in ISO 8601 format (e.g., '2024-01-02T00:00:00Z')",
                    required=True,
                ),
                "max_results": ToolArgumentSchema(
                    type="integer",
                    description="Maximum number of events to return (default 10, maximum 100)",
                    required=False,
                    default=10,
                ),
                "max_description_chars": ToolArgumentSchema(
                    type="integer",
                    description="Maximum description characters per event (default 4000, maximum 12000)",
                    required=False,
                    default=4000,
                ),
                "page_token": ToolArgumentSchema(
                    type="string",
                    description="Page token returned by the previous list request",
                    required=False,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """List calendar events using the Google Calendar API."""
        calendar_id = arguments.get("calendar_id", "primary")
        time_min = arguments.get("time_min")
        time_max = arguments.get("time_max")
        page_token = arguments.get("page_token")
        if not time_min or not isinstance(time_min, str):
            return ToolResult(
                success=False,
                error="time_min is required and must be a string",
            )
        if not time_max or not isinstance(time_max, str):
            return ToolResult(
                success=False,
                error="time_max is required and must be a string",
            )

        try:
            max_results = int(arguments.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10

        max_results = min(max(max_results, 1), 100)
        try:
            max_description_chars = int(arguments.get("max_description_chars", 4000))
        except (TypeError, ValueError):
            max_description_chars = 4000
        max_description_chars = min(max(max_description_chars, 1), 12000)

        from urllib.parse import quote

        encoded_calendar_id = quote(str(calendar_id), safe="")
        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/calendar.readonly",),
        )
        try:
            response = await client.get(
                f"/calendar/v3/calendars/{encoded_calendar_id}/events",
                params={
                    "timeMin": time_min,
                    "timeMax": time_max,
                    "maxResults": max_results,
                    "singleEvents": "true",
                    "orderBy": "startTime",
                    "fields": "items(id,summary,description,start,end,location,status,attendees(email)),nextPageToken",
                    **({"pageToken": page_token} if isinstance(page_token, str) and page_token else {}),
                },
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(
                success=False,
                error=f"Calendar '{calendar_id}' not found or not accessible",
            )
        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Calendar API error: {response.status_code}",
            )

        data = response.json()
        items = data.get("items", [])
        events = []
        for item in items:
            start = item.get("start", {})
            end = item.get("end", {})
            events.append(
                {
                    "event_id": item.get("id"),
                    "summary": item.get("summary"),
                    "description": (
                        item.get("description", "")[:max_description_chars]
                        if isinstance(item.get("description"), str)
                        else item.get("description")
                    ),
                    "description_truncated": (
                        isinstance(item.get("description"), str)
                        and len(item.get("description", "")) > max_description_chars
                    ),
                    "start": start.get("dateTime") or start.get("date"),
                    "end": end.get("dateTime") or end.get("date"),
                    "location": item.get("location"),
                    "status": item.get("status"),
                    "attendee_count": len(item.get("attendees", [])),
                }
            )

        return ToolResult(
            success=True,
            data={
                "calendar_id": calendar_id,
                "time_min": time_min,
                "time_max": time_max,
                "events": events,
                "count": len(events),
                "max_results": max_results,
                "max_description_chars": max_description_chars,
                "next_page_token": data.get("nextPageToken"),
            },
        )


class GetCalendarEventTool(BaseTool):
    """Retrieve a specific calendar event by ID.

    Returns event details including title, description, start/end times,
    location, and attendee information.
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "get_calendar_event"

    @property
    def description(self) -> str:
        return "Retrieve a specific calendar event by ID"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "calendar_id": ToolArgumentSchema(
                    type="string",
                    description="Calendar ID (default: primary)",
                    required=False,
                    default="primary",
                ),
                "event_id": ToolArgumentSchema(
                    type="string",
                    description="The ID of the calendar event to retrieve",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Retrieve a calendar event using the Google Calendar API."""
        calendar_id = arguments.get("calendar_id", "primary")
        event_id = arguments.get("event_id")
        if not event_id or not isinstance(event_id, str):
            return ToolResult(
                success=False,
                error="event_id is required and must be a string",
            )

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/calendar.readonly",),
        )
        try:
            response = await client.get(
                f"/calendar/v3/calendars/{calendar_id}/events/{event_id}",
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(
                success=False,
                error=f"Event '{event_id}' not found or not accessible",
            )
        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Calendar API error: {response.status_code}",
            )

        data = response.json()
        start = data.get("start", {})
        end = data.get("end", {})

        return ToolResult(
            success=True,
            data={
                "event_id": data.get("id"),
                "calendar_id": calendar_id,
                "summary": data.get("summary"),
                "description": data.get("description"),
                "start": start.get("dateTime") or start.get("date"),
                "end": end.get("dateTime") or end.get("date"),
                "location": data.get("location"),
                "status": data.get("status"),
                "attendees": [
                    {
                        "email": a.get("email"),
                        "display_name": a.get("displayName"),
                        "response_status": a.get("responseStatus"),
                    }
                    for a in data.get("attendees", [])
                ],
            },
        )


class CreateCalendarEventTool(BaseTool):
    """Create a calendar event.

    Requires human approval before execution. The event is created in
    Google Calendar but NOT sent as an invitation unless attendees are
    specified and the calendar is configured to send invitations.
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "create_calendar_event"

    @property
    def description(self) -> str:
        return "Create a calendar event (requires human approval before execution)"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.WRITE

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.HUMAN

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "summary": ToolArgumentSchema(
                    type="string",
                    description="Event title",
                    required=True,
                ),
                "description": ToolArgumentSchema(
                    type="string",
                    description="Event description",
                    required=False,
                ),
                "start_time": ToolArgumentSchema(
                    type="string",
                    description="Start time in ISO 8601 format (e.g., '2024-01-01T10:00:00Z')",
                    required=True,
                ),
                "end_time": ToolArgumentSchema(
                    type="string",
                    description="End time in ISO 8601 format (e.g., '2024-01-01T11:00:00Z')",
                    required=True,
                ),
                "time_zone": ToolArgumentSchema(
                    type="string",
                    description="Time zone ID (e.g., 'America/New_York')",
                    required=False,
                    default="UTC",
                ),
                "location": ToolArgumentSchema(
                    type="string",
                    description="Event location",
                    required=False,
                ),
                "attendees": ToolArgumentSchema(
                    type="string",
                    description="Comma-separated list of attendee email addresses",
                    required=False,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Create a calendar event using the Google Calendar API.

        Called by ExecutionCoordinator after approval. The event is
        created in Google Calendar.
        """
        summary = arguments.get("summary")
        if not summary or not isinstance(summary, str):
            return ToolResult(
                success=False,
                error="summary is required and must be a string",
            )

        start_time = arguments.get("start_time")
        if not start_time or not isinstance(start_time, str):
            return ToolResult(
                success=False,
                error="start_time is required and must be a string",
            )

        end_time = arguments.get("end_time")
        if not end_time or not isinstance(end_time, str):
            return ToolResult(
                success=False,
                error="end_time is required and must be a string",
            )

        description = arguments.get("description", "")
        location = arguments.get("location", "")
        time_zone = arguments.get("time_zone", "UTC")
        attendees_str = arguments.get("attendees", "")

        attendees = []
        if attendees_str:
            attendees = [{"email": a.strip()} for a in attendees_str.split(",") if a.strip()]

        event_body = {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {
                "dateTime": start_time,
                "timeZone": time_zone,
            },
            "end": {
                "dateTime": end_time,
                "timeZone": time_zone,
            },
            "attendees": attendees,
        }

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/calendar.events.owned",),
        )
        try:
            response = await client.post(
                "/calendar/v3/calendars/primary/events",
                json=event_body,
            )
        finally:
            await client.close()

        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Calendar API error: {response.status_code}",
            )

        data = response.json()
        return ToolResult(
            success=True,
            data={
                "event_id": data.get("id"),
                "calendar_id": data.get("calendarId"),
                "summary": data.get("summary"),
                "html_link": data.get("htmlLink"),
                "start": data.get("start", {}).get("dateTime") or data.get("start", {}).get("date"),
                "end": data.get("end", {}).get("dateTime") or data.get("end", {}).get("date"),
            },
        )



class UpdateCalendarEventTool(BaseTool):
    """Update an event after explicit human approval."""

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "update_calendar_event"

    @property
    def description(self) -> str:
        return "Update a Google Calendar event (requires human approval)"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.WRITE

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.HUMAN

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "event_id": ToolArgumentSchema(type="string", description="Event ID", required=True),
                "calendar_id": ToolArgumentSchema(type="string", description="Calendar ID", required=False, default="primary"),
                "summary": ToolArgumentSchema(type="string", description="New event title", required=False),
                "description": ToolArgumentSchema(type="string", description="New event description", required=False),
                "start_time": ToolArgumentSchema(type="string", description="New ISO 8601 start time", required=False),
                "end_time": ToolArgumentSchema(type="string", description="New ISO 8601 end time", required=False),
                "time_zone": ToolArgumentSchema(type="string", description="IANA time zone for supplied times", required=False, default="UTC"),
                "location": ToolArgumentSchema(type="string", description="New event location", required=False),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        event_id = arguments.get("event_id")
        calendar_id = arguments.get("calendar_id", "primary")
        if not isinstance(event_id, str) or not event_id.strip():
            return ToolResult(success=False, error="event_id is required", confirmed_no_side_effect=True)
        body: dict[str, Any] = {}
        for field in ("summary", "description", "location"):
            if field in arguments and arguments[field] is not None:
                body[field] = arguments[field]
        time_zone = arguments.get("time_zone", "UTC")
        has_start = "start_time" in arguments
        has_end = "end_time" in arguments
        if has_start != has_end:
            return ToolResult(
                success=False,
                error="start_time and end_time must be supplied together",
                confirmed_no_side_effect=True,
            )
        if has_start and has_end:
            body["start"] = {"dateTime": arguments["start_time"], "timeZone": time_zone}
            body["end"] = {"dateTime": arguments["end_time"], "timeZone": time_zone}
        if not body:
            return ToolResult(success=False, error="At least one event field must be supplied", confirmed_no_side_effect=True)

        from urllib.parse import quote

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/calendar.events.owned",),
        )
        try:
            response = await client.patch(
                f"/calendar/v3/calendars/{quote(str(calendar_id), safe='')}/events/{quote(event_id, safe='')}",
                json=body,
            )
        finally:
            await client.close()
        if response.status_code == 404:
            return ToolResult(success=False, error="Calendar event not found or not accessible", confirmed_no_side_effect=True)
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Calendar API error: {response.status_code}")
        data = response.json()
        return ToolResult(
            success=True,
            data={
                "event_id": data.get("id"),
                "calendar_id": data.get("calendarId", calendar_id),
                "summary": data.get("summary"),
                "html_link": data.get("htmlLink"),
                "start": data.get("start", {}).get("dateTime") or data.get("start", {}).get("date"),
                "end": data.get("end", {}).get("dateTime") or data.get("end", {}).get("date"),
            },
        )


class DeleteCalendarEventTool(BaseTool):
    """Delete an event after explicit human approval."""

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "delete_calendar_event"

    @property
    def description(self) -> str:
        return "Delete a Google Calendar event (requires human approval)"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.WRITE

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.HUMAN

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "event_id": ToolArgumentSchema(type="string", description="Event ID to delete", required=True),
                "calendar_id": ToolArgumentSchema(type="string", description="Calendar ID", required=False, default="primary"),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        event_id = arguments.get("event_id")
        calendar_id = arguments.get("calendar_id", "primary")
        if not isinstance(event_id, str) or not event_id.strip():
            return ToolResult(success=False, error="event_id is required", confirmed_no_side_effect=True)
        from urllib.parse import quote

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/calendar.events.owned",),
        )
        try:
            response = await client.delete(
                f"/calendar/v3/calendars/{quote(str(calendar_id), safe='')}/events/{quote(event_id, safe='')}"
            )
        finally:
            await client.close()
        if response.status_code in (200, 204):
            return ToolResult(success=True, data={"event_id": event_id, "calendar_id": calendar_id, "deleted": True})
        if response.status_code == 404:
            return ToolResult(success=False, error="Calendar event not found or not accessible", confirmed_no_side_effect=True)
        return ToolResult(success=False, error=f"Google Calendar API error: {response.status_code}")


__all__ = [
    "ListCalendarEventsTool",
    "GetCalendarEventTool",
    "CreateCalendarEventTool",
    "UpdateCalendarEventTool",
    "DeleteCalendarEventTool",
]
