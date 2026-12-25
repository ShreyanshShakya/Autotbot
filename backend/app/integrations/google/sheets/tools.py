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
    """Read a bounded number of cells from a spreadsheet range."""

    _DEFAULT_MAX_CELLS = 10000
    _MAX_CELLS = 50000

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "read_sheet_range"

    @property
    def description(self) -> str:
        return "Read cell values from a spreadsheet range using A1 notation (bounded result size)"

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
                    type="string", description="The ID of the spreadsheet to read from", required=True
                ),
                "range": ToolArgumentSchema(
                    type="string", description="The A1 notation of the range to read (e.g., 'Sheet1!A1:C10')",
                    required=True,
                ),
                "value_render_option": ToolArgumentSchema(
                    type="string",
                    description="How values should be rendered (FORMATTED_VALUE, UNFORMATTED_VALUE, FORMULA)",
                    required=False,
                    default="FORMATTED_VALUE",
                    enum=["FORMATTED_VALUE", "UNFORMATTED_VALUE", "FORMULA"],
                ),
                "max_cells": ToolArgumentSchema(
                    type="integer",
                    description="Maximum number of cells returned (default 10000, maximum 50000)",
                    required=False,
                    default=self._DEFAULT_MAX_CELLS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        range_name = arguments.get("range")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(range_name, str) or not range_name.strip():
            return ToolResult(success=False, error="range is required and must be a string")

        try:
            max_cells = int(arguments.get("max_cells", self._DEFAULT_MAX_CELLS))
        except (TypeError, ValueError):
            max_cells = self._DEFAULT_MAX_CELLS
        max_cells = min(max(max_cells, 1), self._MAX_CELLS)

        value_render_option = arguments.get("value_render_option", "FORMATTED_VALUE")
        if value_render_option not in ("FORMATTED_VALUE", "UNFORMATTED_VALUE", "FORMULA"):
            return ToolResult(success=False, error="value_render_option must be FORMATTED_VALUE, UNFORMATTED_VALUE, or FORMULA")

        from urllib.parse import quote

        encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
        encoded_range = quote(range_name, safe="!:$")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                escaped_title = title.replace("'", "''")
                range_name = f"'{escaped_title}'!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "matches_truncated": scan_truncated,
                    "scan_scope_limited": True,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                escaped_title = title.replace("'", "''")
                range_name = f"'{escaped_title}'!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "matches_truncated": scan_truncated,
                    "scan_scope_limited": True,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "matches_truncated": scan_truncated,
                    "scan_scope_limited": True,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                escaped_title = title.replace("'", "''")
                range_name = f"'{escaped_title}'!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "matches_truncated": scan_truncated,
                    "scan_scope_limited": True,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
                encoded_spreadsheet_id = quote(spreadsheet_id, safe="")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
")
        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            response = await client.get(
                f"/sheets/v4/spreadsheets/{encoded_spreadsheet_id}/values/{encoded_range}",
                params={"valueRenderOption": value_render_option},
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' or range '{range_name}' not found")
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Google Sheets API error: {response.status_code}")

        data = response.json()
        source_values = data.get("values", [])
        values: list[list[Any]] = []
        remaining = max_cells
        truncated = False
        for row in source_values:
            if remaining <= 0:
                truncated = True
                break
            row_values = list(row[:remaining])
            values.append(row_values)
            remaining -= len(row_values)
            if len(row_values) < len(row):
                truncated = True
                break

        return ToolResult(
            success=True,
            data={
                "spreadsheet_id": spreadsheet_id,
                "range": data.get("range", range_name),
                "values": values,
                "row_count": len(values),
                "column_count": max((len(row) for row in values), default=0),
                "cell_count": sum(len(row) for row in values),
                "max_cells": max_cells,
                "truncated": truncated,
            },
        )


class SearchSheetDataTool(BaseTool):
    """Search a bounded rectangular region across spreadsheet tabs."""

    _DEFAULT_MAX_RESULTS = 50
    _MAX_RESULTS = 100
    _DEFAULT_MAX_ROWS = 500
    _MAX_ROWS = 5000
    _DEFAULT_MAX_COLUMNS = 20
    _MAX_COLUMNS = 26

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "search_sheet_data"

    @property
    def description(self) -> str:
        return "Search a bounded range of spreadsheet cells and return matching locations"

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
                    type="string", description="The spreadsheet ID to search", required=True
                ),
                "query": ToolArgumentSchema(
                    type="string", description="The search query to match against cell values", required=True
                ),
                "sheet_name": ToolArgumentSchema(
                    type="string", description="Optional sheet name to limit the search", required=False
                ),
                "max_results": ToolArgumentSchema(
                    type="integer", description="Maximum matches to return (default 50, maximum 100)",
                    required=False, default=self._DEFAULT_MAX_RESULTS,
                ),
                "max_rows": ToolArgumentSchema(
                    type="integer", description="Maximum rows scanned per sheet (default 500, maximum 5000)",
                    required=False, default=self._DEFAULT_MAX_ROWS,
                ),
                "max_columns": ToolArgumentSchema(
                    type="integer", description="Maximum columns scanned per sheet (default 20, maximum 26)",
                    required=False, default=self._DEFAULT_MAX_COLUMNS,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    @staticmethod
    def _column_name(number: int) -> str:
        result = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            result = chr(65 + remainder) + result
        return result

    @staticmethod
    def _bounded_int(value: Any, default: int, maximum: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return min(max(parsed, 1), maximum)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        spreadsheet_id = arguments.get("spreadsheet_id")
        query = arguments.get("query")
        if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
            return ToolResult(success=False, error="spreadsheet_id is required and must be a string")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required and must be a string")

        max_results = self._bounded_int(arguments.get("max_results", self._DEFAULT_MAX_RESULTS), self._DEFAULT_MAX_RESULTS, self._MAX_RESULTS)
        max_rows = self._bounded_int(arguments.get("max_rows", self._DEFAULT_MAX_ROWS), self._DEFAULT_MAX_ROWS, self._MAX_ROWS)
        max_columns = self._bounded_int(arguments.get("max_columns", self._DEFAULT_MAX_COLUMNS), self._DEFAULT_MAX_COLUMNS, self._MAX_COLUMNS)
        sheet_filter = arguments.get("sheet_name")
        if sheet_filter is not None and (not isinstance(sheet_filter, str) or not sheet_filter.strip()):
            return ToolResult(success=False, error="sheet_name must be a non-empty string when provided")

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",),
        )
        try:
            metadata_response = await client.get(
                f"/sheets/v4/spreadsheets/{spreadsheet_id}",
                params={"fields": "sheets.properties.title,sheets.properties.sheetId"},
            )
            if metadata_response.status_code == 404:
                return ToolResult(success=False, error=f"Spreadsheet '{spreadsheet_id}' not found or not accessible")
            if metadata_response.status_code != 200:
                return ToolResult(success=False, error=f"Google Sheets API error: {metadata_response.status_code}")

            sheets = metadata_response.json().get("sheets", [])
            matches: list[dict[str, Any]] = []
            query_lower = query.casefold()
            scanned_sheets: list[str] = []
            scanned_cells = 0
            column_end = self._column_name(max_columns)
            scan_truncated = False

            for sheet in sheets:
                sheet_props = sheet.get("properties", {})
                title = sheet_props.get("title", "")
                if sheet_filter and title != sheet_filter:
                    continue
                if not isinstance(title, str) or not title:
                    continue

                from urllib.parse import quote
                range_name = f"{title}!A1:{column_end}{max_rows}"
                encoded_range = quote(range_name, safe="!:$'")
                range_response = await client.get(
                    f"/sheets/v4/spreadsheets/{spreadsheet_id}/values/{encoded_range}",
                    params={"valueRenderOption": "FORMATTED_VALUE"},
                )
                if range_response.status_code != 200:
                    continue

                scanned_sheets.append(title)
                values = range_response.json().get("values", [])
                scanned_cells += sum(len(row) for row in values)
                for row_idx, row in enumerate(values):
                    for col_idx, cell_value in enumerate(row):
                        if cell_value is not None and query_lower in str(cell_value).casefold():
                            matches.append({
                                "sheet_name": title,
                                "sheet_id": sheet_props.get("sheetId"),
                                "row": row_idx + 1,
                                "column": col_idx + 1,
                                "value": cell_value,
                            })
                            if len(matches) >= max_results:
                                scan_truncated = True
                                break
                    if scan_truncated:
                        break
                if scan_truncated:
                    break

            return ToolResult(
                success=True,
                data={
                    "spreadsheet_id": spreadsheet_id,
                    "query": query,
                    "matches": matches,
                    "match_count": len(matches),
                    "truncated": scan_truncated,
                    "scanned_sheets": scanned_sheets,
                    "scanned_cells": scanned_cells,
                    "scan_limits": {"rows_per_sheet": max_rows, "columns_per_sheet": max_columns},
                },
            )
        finally:
            await client.close()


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
