"""Regression tests for bounded Google Sheets read/search tools."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.integrations.google.sheets.tools import ReadSheetRangeTool, SearchSheetDataTool


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


@pytest.mark.asyncio
async def test_read_sheet_range_caps_returned_cells_and_closes_client() -> None:
    client = SimpleNamespace(
        get=AsyncMock(return_value=_Response(200, {
            "range": "Sheet1!A1:B3",
            "values": [["a", "b"], ["c", "d"], ["e", "f"]],
        })),
        close=AsyncMock(),
    )
    with patch(
        "app.integrations.google.sheets.tools.GoogleApiClient",
        return_value=client,
    ) as client_factory:
        tool = ReadSheetRangeTool(SimpleNamespace(), SimpleNamespace(), "user-1")
        result = await tool.execute({
            "spreadsheet_id": "sheet-id",
            "range": "Sheet1!A1:B3",
            "max_cells": 3,
        })

    assert result.success is True
    assert result.data["values"] == [["a", "b"], ["c"]]
    assert result.data["cell_count"] == 3
    assert result.data["truncated"] is True
    client_factory.assert_called_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_sheet_data_uses_one_client_and_bounded_quoted_ranges() -> None:
    client = SimpleNamespace(
        get=AsyncMock(side_effect=[
            _Response(200, {
                "sheets": [
                    {"properties": {"title": "Budget Q1", "sheetId": 7}},
                    {"properties": {"title": "Other", "sheetId": 8}},
                ],
            }),
            _Response(200, {"values": [["Revenue", "100"], ["Cost", "50"]]}),
            _Response(200, {"values": [["No match"]]}),
        ]),
        close=AsyncMock(),
    )
    with patch(
        "app.integrations.google.sheets.tools.GoogleApiClient",
        return_value=client,
    ) as client_factory:
        tool = SearchSheetDataTool(SimpleNamespace(), SimpleNamespace(), "user-1")
        result = await tool.execute({
            "spreadsheet_id": "sheet-id",
            "query": "revenue",
            "max_rows": 2,
            "max_columns": 3,
        })

    assert result.success is True
    assert result.data["matches"] == [{
        "sheet_name": "Budget Q1",
        "sheet_id": 7,
        "row": 1,
        "column": 1,
        "value": "Revenue",
    }]
    assert result.data["scan_limits"] == {"rows_per_sheet": 2, "columns_per_sheet": 3}
    assert result.data["scan_scope_limited"] is True
    assert client.get.await_count == 3
    search_url = client.get.await_args_list[1].args[0]
    assert "'Budget%20Q1'!A1:C2" in search_url
    client_factory.assert_called_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_sheet_data_clamps_requested_scan_and_result_limits() -> None:
    client = SimpleNamespace(
        get=AsyncMock(side_effect=[
            _Response(200, {"sheets": []}),
        ]),
        close=AsyncMock(),
    )
    with patch(
        "app.integrations.google.sheets.tools.GoogleApiClient",
        return_value=client,
    ):
        tool = SearchSheetDataTool(SimpleNamespace(), SimpleNamespace(), "user-1")
        result = await tool.execute({
            "spreadsheet_id": "sheet-id",
            "query": "x",
            "max_results": 9999,
            "max_rows": 999999,
            "max_columns": 999,
        })

    assert result.success is True
    assert result.data["scan_limits"] == {"rows_per_sheet": 5000, "columns_per_sheet": 26}
    assert result.data["matches"] == []
