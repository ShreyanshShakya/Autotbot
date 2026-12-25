"""Integration tests for the request-scoped registry dependency chain.

Verifies that within a single FastAPI request, ``AgentOrchestrator``,
``ApprovalService``, ``ExecutionCoordinator``, and ``DeferredExecutionService``
all receive the exact same :class:`ToolRegistry` instance produced by
``get_tool_registry`` (which transitively resolves ``get_current_user``).

Also verifies user isolation: separate requests authenticated as different
users receive separate tool instances instantiated with each user's ID.
"""

from __future__ import annotations

from typing import Annotated, Any, cast

from cryptography.fernet import Fernet
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

from app.agent.orchestrator import AgentOrchestrator
from app.api.dependencies import (
    get_agent_orchestrator,
    get_approval_service,
    get_deferred_execution_service,
    get_execution_coordinator,
    get_tool_registry,
)
from app.approval.deferred_service import DeferredExecutionService
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings
from app.main import create_app
from app.tools.registry import ToolRegistry

GOOGLE_TOOL_NAMES = {
    "list_spreadsheets",
    "get_spreadsheet_metadata",
    "read_sheet_range",
    "search_sheet_data",
    "search_emails",
    "get_email",
    "get_email_thread",
    "create_email_draft",
    "list_calendar_events",
    "get_calendar_event",
    "create_calendar_event",
    "update_calendar_event",
    "delete_calendar_event",
    "write_sheet_range",
}


def _make_settings(tmp_path: Any) -> Settings:
    """Create settings with Google encryption configured so TokenManager is wired."""
    return Settings(
        database_path=str(tmp_path / "dep-chain.db"),
        app_env="development",
        google_oauth_client_id="test-client-id-1234567890abcdef",
        google_oauth_client_secret="test-client-secret-1234567890abcdef",
        google_oauth_redirect_uri="http://localhost:8000/callback",
        google_credential_encryption_key=Fernet.generate_key().decode(),
        openrouter_api_key="test-openrouter-key",
    )


def _make_app(tmp_path: Any, user_id: str = "user-0000000000000001") -> FastAPI:
    """Create a real FastAPI app with debug routes exposing the dependency chain."""
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings)

    # Auth override: all requests on this app authenticate as ``user_id``.
    app.dependency_overrides[get_current_user] = lambda: User(
        user_id=user_id, active=True, role="user"
    )

    router = APIRouter()

    @router.get("/deps/registry-identity")
    async def registry_identity(
        registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
        approval_service: Annotated[ApprovalService, Depends(get_approval_service)],
        orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
        execution_coordinator: Annotated[ExecutionCoordinator, Depends(get_execution_coordinator)],
        deferred_service: Annotated[
            DeferredExecutionService, Depends(get_deferred_execution_service)
        ],
    ) -> dict[str, Any]:
        """Expose dependency identity for cross-service comparison."""
        return {
            "request_registry_id": id(registry),
            "approval_registry_id": id(approval_service._registry),
            "orchestrator_registry_id": id(orchestrator._registry),
            "execution_coordinator_registry_id": id(execution_coordinator._registry),
            "deferred_service_registry_id": id(deferred_service._registry),
            "registry_tool_names": registry.list_tools(),
        }

    app.include_router(router)
    return app


def _google_user_id(registry: ToolRegistry, tool_name: str) -> str | None:
    """Return the authenticated user ID baked into a Google tool instance."""
    tool = registry.get(tool_name)
    return getattr(tool, "_user_id", None)


class TestRegistryIdentityAcrossServices:
    """Within one request, every service receives the same registry instance."""

    def test_all_services_share_the_same_registry_instance(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path, user_id="user-0000000000000001")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/deps/registry-identity")
        assert resp.status_code == 200, resp.text
        payload = resp.json()

        ids = [
            payload["request_registry_id"],
            payload["approval_registry_id"],
            payload["orchestrator_registry_id"],
            payload["execution_coordinator_registry_id"],
            payload["deferred_service_registry_id"],
        ]
        # All five services must reference the exact same registry object.
        assert len(set(ids)) == 1, f"Registry instances diverged: {ids}"

    def test_registry_contains_google_tools_for_current_user(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path, user_id="user-0000000000000001")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/deps/registry-identity")
        assert resp.status_code == 200, resp.text
        payload = resp.json()

        registered = set(payload["registry_tool_names"])
        assert GOOGLE_TOOL_NAMES.issubset(
            registered
        ), f"Missing Google tools: {GOOGLE_TOOL_NAMES - registered}"

    def test_google_tools_baked_with_authenticated_user_id(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path, user_id="user-0000000000000001")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/deps/registry-identity")
        assert resp.status_code == 200, resp.text

        # Re-resolve the registry through the dependency chain to inspect tools.

        # Build a fresh request-scoped registry directly to inspect tool user_id.
        # We reuse the same app state by making another request through a route
        # that returns the registry's tool user IDs.
        router = APIRouter()

        @router.get("/deps/tool-user-ids")
        async def tool_user_ids(
            registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
        ) -> dict[str, str | None]:
            return {name: _google_user_id(registry, name) for name in sorted(GOOGLE_TOOL_NAMES)}

        app.include_router(router)
        resp2 = client.get("/deps/tool-user-ids")
        assert resp2.status_code == 200, resp2.text
        user_ids = resp2.json()

        for tool_name in GOOGLE_TOOL_NAMES:
            assert (
                user_ids[tool_name] == "user-0000000000000001"
            ), f"Tool '{tool_name}' not bound to authenticated user: {user_ids[tool_name]}"


class TestUserIsolationAcrossRequests:
    """Separate requests for different users receive separate tool instances."""

    def test_different_users_receive_separate_tool_instances(self, tmp_path: Any) -> None:
        app_a = _make_app(tmp_path, user_id="user-0000000000000001")
        app_b = _make_app(tmp_path, user_id="user-0000000000000002")

        with TestClient(app_a, raise_server_exceptions=False) as client_a:
            resp_a = client_a.get("/deps/registry-identity")
        assert resp_a.status_code == 200, resp_a.text
        registry_a_tools = set(resp_a.json()["registry_tool_names"])

        with TestClient(app_b, raise_server_exceptions=False) as client_b:
            resp_b = client_b.get("/deps/registry-identity")
        assert resp_b.status_code == 200, resp_b.text
        registry_b_tools = set(resp_b.json()["registry_tool_names"])

        # Both registries contain the same Google tool names...
        assert GOOGLE_TOOL_NAMES.issubset(registry_a_tools)
        assert GOOGLE_TOOL_NAMES.issubset(registry_b_tools)
        # ...but they are distinct per-request registry instances (different IDs).
        assert (
            resp_a.json()["request_registry_id"] != resp_b.json()["request_registry_id"]
        ), "Different users must not share a registry instance"

    def test_tool_user_id_matches_authenticated_user_per_request(self, tmp_path: Any) -> None:
        # User A
        app_a = _make_app(tmp_path, user_id="user-alpha-00000000000001")
        with TestClient(app_a, raise_server_exceptions=False) as client_a:
            resp_a = client_a.get("/deps/registry-identity")
        assert resp_a.status_code == 200, resp_a.text

        # User B
        app_b = _make_app(tmp_path, user_id="user-beta-00000000000002")
        with TestClient(app_b, raise_server_exceptions=False) as client_b:
            resp_b = client_b.get("/deps/registry-identity")
        assert resp_b.status_code == 200, resp_b.text

        # Inspect tool user_id per app via an additional route on each app.
        def _tool_user_ids_for(app: FastAPI, tool_name: str) -> str | None:
            router = APIRouter()

            @router.get("/deps/single-tool-user-id")
            async def single_tool_user_id(
                registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
            ) -> dict[str, str | None]:
                return {tool_name: _google_user_id(registry, tool_name)}

            app.include_router(router)
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/deps/single-tool-user-id")
            assert resp.status_code == 200, resp.text
            return cast("str | None", resp.json()[tool_name])

        uid_a = _tool_user_ids_for(app_a, "list_spreadsheets")
        uid_b = _tool_user_ids_for(app_b, "list_spreadsheets")

        assert uid_a == "user-alpha-00000000000001", uid_a
        assert uid_b == "user-beta-00000000000002", uid_b
        assert uid_a != uid_b, "Different users must receive user-scoped tools"


class TestDeferredExecutionUsesRequestRegistry:
    """DeferredExecutionService resolves tools from the request-scoped registry."""

    def test_deferred_service_receives_request_scoped_registry(self, tmp_path: Any) -> None:
        app = _make_app(tmp_path, user_id="user-0000000000000001")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/deps/registry-identity")
        assert resp.status_code == 200, resp.text
        payload = resp.json()

        assert (
            payload["deferred_service_registry_id"] == payload["request_registry_id"]
        ), "DeferredExecutionService must use the request-scoped registry"

    def test_deferred_service_registry_contains_user_scoped_google_tools(
        self, tmp_path: Any
    ) -> None:
        app = _make_app(tmp_path, user_id="user-0000000000000001")
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/deps/registry-identity")
        assert resp.status_code == 200, resp.text
        payload = resp.json()

        deferred_registry_id = payload["deferred_service_registry_id"]
        request_registry_id = payload["request_registry_id"]
        assert deferred_registry_id == request_registry_id

        # The deferred service's registry is the same object as the request
        # registry, so it contains the same user-scoped Google tools.
        registered = set(payload["registry_tool_names"])
        assert GOOGLE_TOOL_NAMES.issubset(registered)


__all__ = [
    "TestRegistryIdentityAcrossServices",
    "TestUserIsolationAcrossRequests",
    "TestDeferredExecutionUsesRequestRegistry",
]
