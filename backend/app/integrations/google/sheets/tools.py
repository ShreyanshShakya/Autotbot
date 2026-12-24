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
    Requires the https://www.googleapis.com/auth/drive.metadata.readonly scope.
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
        """List spreadsheets using the Google Drive API."""
        try:
            max_results = int(arguments.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/drive.metadata.readonly",),
        )
        try:
            response = await client.get(
                "/drive/v3/files",
                params={
                    "q": "mimeType='application/vnd.google-apps.spreadsheet' and trashed=false",
                    "fields": "files(id,name,modifiedTime,webViewLink),nextPageToken",
                    "pageSize": min(max(max_results, 1), 100),
                    "orderBy": "modifiedTime desc",
                    **({"pageToken": arguments["page_token"]} if arguments.get("page_token") else {}),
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
            data={"spreadsheets": spreadsheets, "count": len(spreadsheets), "next_page_token": data.get("nextPageToken")},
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
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={
                    "fields": "spreadsheetId,properties.title,sheets.properties",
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


class ReadSheetRangeTool(BaseTool):
    """Read a range of cells from a spreadsheet.

    Uses the Google Sheets API to retrieve cell values from a specified
    range using A1 notation.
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
        return "read_sheet_range"

    @property
    def description(self) -> str:
        return "Read cell values from a spreadsheet range using A1 notation"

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
                    description="The ID of the spreadsheet to read from",
                    required=True,
                ),
                "range": ToolArgumentSchema(
                    type="string",
                    description="The A1 notation of the range to read (e.g., 'Sheet1!A1:C10')",
                    required=True,
                ),
                "value_render_option": ToolArgumentSchema(
                    type="string",
                    description=(
                        "How values should be rendered "
                        "(FORMATTED_VALUE, UNFORMATTED_VALUE, FORMULA)"
                    ),
                    required=False,
                    default="FORMATTED_VALUE",
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Read a range of cells using the Google Sheets API."""
        spreadsheet_id = arguments.get("spreadsheet_id")
        if not spreadsheet_id or not isinstance(spreadsheet_id, str):
            return ToolResult(
                success=False,
                error="spreadsheet_id is required and must be a string",
            )

        range_name = arguments.get("range")
        if not range_name or not isinstance(range_name, str):
            return ToolResult(
                success=False,
                error="range is required and must be a string",
            )

        value_render_option = arguments.get("value_render_option", "FORMATTED_VALUE")

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{range_name}",
                params={
                    "valueRenderOption": value_render_option,
                },
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(
                success=False,
                error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found",
            )
        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Google Sheets API error: {response.status_code}",
            )

        data = response.json()
        values = data.get("values", [])

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": range_name,
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search for data within a spreadsheet.

    Retrieves all values from specified sheets and performs a client-side
    search for matching cells. Returns matching cell locations and values.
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
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search for data within a spreadsheet and return matching cells"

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
                    description="The ID of the spreadsheet to search",
                    required=True,
                ),
                "query": ToolArgumentSchema(
                    type="string",
                    description="The search query to match against cell values",
                    required=True,
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string",
                    description="Optional sheet name to limit the search",
                    required=False,
                ),
                "max_results": ToolArgumentSchema(
                    type="integer",
                    description="Maximum number of results to return",
                    required=False,
                    default=50,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Search for data within a spreadsheet."""
        spreadsheet_id = arguments.get("spreadsheet_id")
        if not spreadsheet_id or not isinstance(spreadsheet_id, str):
            return ToolResult(
                success=False,
                error="spreadsheet_id is required and must be a string",
            )

        query = arguments.get("query")
        if not query or not isinstance(query, str):
            return ToolResult(
                success=False,
                error="query is required and must be a string",
            )

        max_results = int(arguments.get("max_results", 50))

        # First, get spreadsheet metadata to determine sheet names
        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={
                    "fields": "sheets.properties.title,sheets.properties.sheetId",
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
        sheets = data.get("sheets", [])
        sheet_name = arguments.get("sheet_name")

        matches: list[dict[str, Any]] = []
        query_lower = query.lower()

        for sheet in sheets:
            sheet_props = sheet.get("properties", {})
            sheet_title = sheet_props.get("title", "")
            if sheet_name and sheet_title != sheet_name:
                continue

            sheet_id = sheet_props.get("sheetId")
            range_name = f"{sheet_title}!A:Z"

            client2 = GoogleApiClient(
                self._settings,
                self._token_manager,
                self._user_id,
                required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
            )
            try:
                range_response = await client2.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{range_name}",
                    params={
                        "valueRenderOption": "FORMATTED_VALUE",
                    },
                )
            finally:
                await client2.close()

            if range_response.status_code != 200:
                continue

            range_data = range_response.json()
            values = range_data.get("values", [])

            for row_idx, row in enumerate(values):
                for col_idx, cell_value in enumerate(row):
                    if cell_value and query_lower in str(cell_value).lower():
                        matches.append(
                            {
                                "sheet_name": sheet_title,
                                "sheet_id": sheet_id,
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            }
                        )
                        if len(matches) >= max_results:
                            break
                if len(matches) >= max_results:
                    break
            if len(matches) >= max_results:
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "query": query,
                "matches": matches,
                "match_count": len(matches),
                "truncated": len(matches) >= max_results,
            },
        )



class WriteSheetRangeTool(BaseTool):
    """Write cell values to a spreadsheet after explicit human approval."""

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "write_sheet_range"

    @property
    def description(self) -> str:
        return "Write values to a Google Sheets range (requires human approval)"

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
                "spreadsheet_id": ToolArgumentSchema(type="string", description="Spreadsheet ID", required=True),
                "range": ToolArgumentSchema(type="string", description="Target A1 notation range", required=True),
                "values": ToolArgumentSchema(
                    type="array",
                    description="Two-dimensional array of cell values; provide each cell as text (USER_ENTERED parses numbers, dates, and formulas)",
                    required=True,
                    items=ToolArgumentSchema(
                        type="array",
                        description="A row of cell values",
                        required=True,
                        items=ToolArgumentSchema(
                            type="string",
                            description="Cell value",
                            required=True,
                        ),
                    ),
                ),
                "value_input_option": ToolArgumentSchema(
                    type="string",
                    description="RAW stores values literally; USER_ENTERED parses formulas and dates",
                    required=False,
                    default="USER_ENTERED",
                    enum=["RAW", "USER_ENTERED"],
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Update values; the approval coordinator is the only intended caller."""
        spreadsheet_id = arguments.get("spreadsheet_id")
        range_name = arguments.get("range")
        values = arguments.get("values")
        option = arguments.get("value_input_option", "USER_ENTERED")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required", confirmed_no_side_effect=True)
        if not isinstance(range_name, str) or not range_name.strip():
            return ToolResult(success=False, error="range is required", confirmed_no_side_effect=True)
        if not isinstance(values, list) or not values or any(not isinstance(row, list) for row in values):
            return ToolResult(success=False, error="values must be a non-empty two-dimensional array", confirmed_no_side_effect=True)
        if option not in ("RAW", "USER_ENTERED"):
            return ToolResult(success=False, error="value_input_option must be RAW or USER_ENTERED", confirmed_no_side_effect=True)

        from urllib.parse import quote

        encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
        encoded_range = quote(range_name, safe="!:$'")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets",),
        )
        try:
            response = await client.put(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueInputOption": option},
                json={"majorDimension": "ROWS", "values": values},
            )
        finally:
            await client.close()
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")
        data = response.json()
        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": data.get("spreadsheetId", spreadsheet_id),
                "updated_range": data.get("updatedRange", range_name),
                "updated_rows": data.get("updatedRows", 0),
                "updated_columns": data.get("updatedColumns", 0),
                "updated_cells": data.get("updatedCells", 0),
            },
        )


__all__ = [
    "ListSpreadsheetsTool",
    "GetSpreadsheetMetadataTool",
    "ReadSheetRangeTool",
    "SearchSheetDataTool",
    "WriteSheetRangeTool",
]
