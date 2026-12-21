"""Google Sheets integration tools for Autobot.

Provides read-only tools for accessing Google Sheets through the
existing ToolRegistry and ApprovalService infrastructure. All tools
are registered as READ + NONE and execute using the authenticated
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


class ListSpreadsheetsTool(BaseTool):
    """List spreadsheets accessible through the connected Google account.

    Uses the Google Drive API to list spreadsheets the user has access to.
    Requires the https://www.googleapis.com/auth/drive.readonly scope.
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
        return "list_spreadsheets"

    @property
    def description(self) -> str:
        return "List spreadsheets accessible through the connected Google account"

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
                "max_results": ToolArgumentSchema(
                    type="integer",
                    description="Maximum number of spreadsheets to return",
                    required=False,
                    default=10,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """List spreadsheets using the Google Drive API."""
        try:
            max_results = int(arguments.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
        )
        try:
            response = await client.get(
                "/drive/v3/files",
                params={
                    "q": "mimeType='application/vnd.google-apps.spreadsheet' and trashed=false",
                    "fields": "files(id,name,modifiedTime,webViewLink),nextPageToken",
                    "pageSize": min(max_results, 100),
                    "orderBy": "modifiedTime desc",
                },
            )
        finally:
            await client.close()

        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Drive API error: {response.status_code}",
            )

        data = response.json()
        files = data.get("files", [])
        spreadsheets = [
            {
                "spreadsheet_id": f.get("id"),
                "title": f.get("name"),
                "url": f.get("webViewLink"),
                "last_modified": f.get("modifiedTime"),
            }
            for f in files
        ]

        return ToolResult(
            success=True,
            data={"spreadsheets": spreadsheets, "count": len(spreadsheets)},
        )


class GetSpreadsheetMetadataTool(BaseTool):
    """Get metadata for a specific spreadsheet.

    Retrieves spreadsheet title, sheet names, sheet IDs, and dimension
    information using the Google Sheets API.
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
        return "get_spreadsheet_metadata"

    @property
    def description(self) -> str:
        return "Get metadata for a specific spreadsheet including sheet names and dimensions"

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
                "spreadsheet_id": ToolArgumentSchema(
                    type="string",
                    description="The ID of the spreadsheet to retrieve metadata for",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Get spreadsheet metadata using the Google Sheets API."""
        spreadsheet_id = arguments.get("spreadsheet_id")
        if not spreadsheet_id or not isinstance(spreadsheet_id, str):
            return ToolResult(
                success=False,
                error="spreadsheet_id is required and must be a string",
            )

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={
                    "fields": "spreadsheetId,properties.title,sheets.properties,sheets.data",
                },
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(
                success=False,
                error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible",
            )
        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Sheets API error: {response.status_code}",
            )

        data = response.json()
        properties = data.get("properties", {})
        sheets = data.get("sheets", [])

        sheet_details = []
        for sheet in sheets:
            sheet_props = sheet.get("properties", {})
            grid_props = sheet_props.get("gridProperties", {})
            sheet_details.append(
                {
                    "sheet_id": sheet_props.get("sheetId"),
                    "title": sheet_props.get("title"),
                    "index": sheet_props.get("index"),
                    "row_count": grid_props.get("rowCount"),
                    "column_count": grid_props.get("columnCount"),
                }
            )

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": data.get("spreadsheetId"),
                "title": properties.get("title"),
                "sheets": sheet_details,
                "sheet_count": len(sheet_details),
            },
        )


__all__ = ["ListSpreadsheetsTool", "GetSpreadsheetMetadataTool"]
