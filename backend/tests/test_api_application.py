"""Tests for API application lifecycle and dependency wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import Request

from app.api.dependencies import get_approval_service, get_execution_coordinator
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.core.config import Settings
from app.database import SCHEMA_VERSION, get_schema_version
from app.main import create_app
from app.tools.base import ToolApproval, ToolPermission
from app.tools.mock_tools import CreateNoteTool, SystemInfoTool
from app.tools.registry import ToolRegistry


def _request_for(app: Any) -> Request:
    return Request({"type": "http", "app": app})


class TestApplicationLifecycle:
    """Startup, shutdown, database, and shared dependency lifecycle."""

    async def test_lifespan_initializes_shared_resources_and_closes_database(
        self,
        tmp_path: Path,
    ) -> None:
        settings = Settings(database_path=str(tmp_path / "lifecycle.db"))
        app = create_app(settings=settings)

        with pytest.raises(RuntimeError, match="not initialized"):
            get_approval_service(_request_for(app))
        with pytest.raises(RuntimeError, match="not initialized"):
            get_execution_coordinator(_request_for(app))

        async with app.router.lifespan_context(app):
            database = app.state.database
            assert database.initialized is True
            assert database.path == str(tmp_path / "lifecycle.db")
            assert await get_schema_version(database) == SCHEMA_VERSION
            assert app.state.tool_registry.list_tools() == [
                "calculate",
                "create_note",
                "get_system_info",
            ]
            assert isinstance(app.state.approval_service, ApprovalService)
            assert isinstance(app.state.execution_coordinator, ExecutionCoordinator)
            assert app.state.approval_repository is not None
            assert app.state.execution_repository is not None
            assert app.state.audit_repository is not None

            request = _request_for(app)
            assert get_approval_service(request) is app.state.approval_service
            assert get_execution_coordinator(request) is app.state.execution_coordinator

        assert app.state.database is database
        assert database.initialized is False

    async def test_supplied_registry_is_used_without_default_mock_registration(
        self,
        tmp_path: Path,
    ) -> None:
        registry = ToolRegistry()
        registry.register(SystemInfoTool())
        settings = Settings(database_path=str(tmp_path / "custom-registry.db"))
        app = create_app(settings=settings, registry=registry)

        async with app.router.lifespan_context(app):
            assert app.state.tool_registry is registry
            assert app.state.tool_registry.list_tools() == ["get_system_info"]
            service = get_approval_service(_request_for(app))
            coordinator = get_execution_coordinator(_request_for(app))
            assert service is app.state.approval_service
            assert coordinator is app.state.execution_coordinator

    async def test_approval_state_persists_across_application_restart(
        self,
        tmp_path: Path,
    ) -> None:
        settings = Settings(database_path=str(tmp_path / "restart.db"))
        first_app = create_app(settings=settings)

        async with first_app.router.lifespan_context(first_app):
            created = await first_app.state.approval_service.create(
                "create_note",
                {"title": "Persisted", "body": "Survives restart"},
                actor="requester",
            )
            approval_id = created.id

        second_app = create_app(settings=settings)
        try:
            async with second_app.router.lifespan_context(second_app):
                loaded = await second_app.state.approval_service.get_by_id(approval_id)
                assert loaded is not None
                assert loaded.id == approval_id
                assert loaded.tool_name == "create_note"
                assert loaded.arguments == {
                    "title": "Persisted",
                    "body": "Survives restart",
                }
                assert loaded.status.value == "pending"
        finally:
            assert second_app.state.database.initialized is False

    def test_default_registry_contains_expected_mock_tool_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        registry = ToolRegistry()
        registry.register(CreateNoteTool())
        tool = registry.get("create_note")
        assert tool.permission == ToolPermission.WRITE
        assert tool.approval == ToolApproval.HUMAN
