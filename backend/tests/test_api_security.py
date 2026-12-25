"""Security, error-handling, and OpenAPI contract tests for the approval API."""

from __future__ import annotations

from typing import Any, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_approval_service
from app.database.exceptions import PersistenceError


def _assert_error_envelope(response: Any, status_code: int, code: str) -> dict[str, Any]:
    assert response.status_code == status_code
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "details"}
    assert error["code"] == code
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["details"], dict)
    return cast(dict[str, Any], error)


def _assert_no_internal_leak(response: Any, secrets: list[str]) -> None:
    text = response.text
    for secret in secrets:
        assert secret not in text
    for marker in ("Traceback", "sqlite3", "PersistenceError", "RuntimeError"):
        assert marker not in text


def _resolve_schema(document: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    if "anyOf" in schema:
        referenced = [item for item in schema["anyOf"] if "$ref" in item]
        assert len(referenced) == 1
        return _resolve_schema(document, referenced[0])
    ref = schema.get("$ref")
    if ref is None:
        return schema
    assert ref.startswith("#/")
    node: Any = document
    for part in ref[2:].split("/"):
        node = node[part]
    assert isinstance(node, dict)
    return node


class _ExplodingApprovalService:
    """Dependency replacement that raises an unexpected implementation error."""

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sqlite database C:/secret/path/autobot.db password=super-secret-value")


class _FailingPersistenceService:
    """Dependency replacement that raises a persistence-layer error."""

    async def list_pending(self, *args: Any, **kwargs: Any) -> Any:
        raise PersistenceError(
            "sqlite3.OperationalError: unable to open C:/secret/autobot.db "
            "password=super-secret-value"
        )


class TestStructuredErrors:
    """Centralized error envelope behavior for framework and domain errors."""

    def test_unknown_route_and_wrong_method_use_error_envelope(
        self,
        approval_client: TestClient,
    ) -> None:
        not_found = approval_client.get("/api/v1/does-not-exist")
        error = _assert_error_envelope(not_found, 404, "not_found")
        assert error["details"] == {}

        wrong_method = approval_client.get("/api/v1/approvals")
        error = _assert_error_envelope(wrong_method, 405, "method_not_allowed")
        assert error["details"] == {}

        wrong_delete = approval_client.delete("/api/v1/health")
        _assert_error_envelope(wrong_delete, 405, "method_not_allowed")

    def test_request_validation_errors_do_not_echo_input_values(
        self,
        approval_client: TestClient,
    ) -> None:
        payload = {
            "tool_name": "create_note",
            "arguments": ["super-secret-argument-value"],
            "expires_at": "super-secret-expiry-value",
            "unexpected": "super-secret-extra-value",
        }
        response = approval_client.post("/api/v1/approvals", json=payload)
        error = _assert_error_envelope(response, 422, "request_validation_error")
        errors = error["details"]["errors"]
        assert errors
        assert all(set(item) == {"loc", "msg", "type"} for item in errors)
        assert "super-secret-argument-value" not in response.text
        assert "super-secret-expiry-value" not in response.text
        assert "super-secret-extra-value" not in response.text
        assert '"input"' not in response.text
        assert '"ctx"' not in response.text

    def test_malformed_json_does_not_echo_raw_body(
        self,
        approval_client: TestClient,
    ) -> None:
        raw_body = '{"actor": "super-secret-raw-body", invalid'
        response = approval_client.post(
            "/api/v1/approvals",
            content=raw_body,
            headers={"content-type": "application/json"},
        )
        error = _assert_error_envelope(response, 422, "request_validation_error")
        assert error["details"]["errors"]
        assert "super-secret-raw-body" not in response.text
        assert raw_body not in response.text

    def test_query_and_path_validation_do_not_leak_inputs(
        self,
        approval_client: TestClient,
    ) -> None:
        query = approval_client.get("/api/v1/approvals/pending?limit=super-secret-limit&offset=-1")
        _assert_error_envelope(query, 422, "request_validation_error")
        assert "super-secret-limit" not in query.text

        missing_tool = approval_client.post(
            "/api/v1/approvals",
            json={
                "tool_name": "missing_tool",
                "arguments": {"value": "something"},
            },
        )
        error = _assert_error_envelope(missing_tool, 404, "tool_not_found")
        assert error["details"] == {"tool_name": "missing_tool"}

    def test_unexpected_exception_returns_generic_500_without_internals(
        self,
        approval_app: FastAPI,
        approval_client: TestClient,
    ) -> None:
        approval_app.dependency_overrides[get_approval_service] = lambda: (
            _ExplodingApprovalService()
        )
        try:
            response = approval_client.post(
                "/api/v1/approvals",
                json={
                    "tool_name": "create_note",
                    "arguments": {"title": "T", "body": "B"},
                },
            )
        finally:
            approval_app.dependency_overrides.clear()

        assert response.status_code == 500
        assert response.json() == {
            "error": {
                "code": "internal_error",
                "message": "An unexpected internal error occurred",
                "details": {},
            }
        }
        _assert_no_internal_leak(
            response,
            [
                "super-secret-value",
                "C:/secret/path/autobot.db",
                "sqlite database",
            ],
        )

        health = approval_client.get("/api/v1/health")
        assert health.status_code == 200

    def test_persistence_error_returns_generic_500_without_sql_details(
        self,
        approval_app: FastAPI,
        approval_client: TestClient,
    ) -> None:
        approval_app.dependency_overrides[get_approval_service] = lambda: (
            _FailingPersistenceService()
        )
        try:
            response = approval_client.get("/api/v1/approvals/pending")
        finally:
            approval_app.dependency_overrides.clear()

        assert response.status_code == 500
        assert response.json() == {
            "error": {
                "code": "internal_error",
                "message": "An unexpected internal error occurred",
                "details": {},
            }
        }
        _assert_no_internal_leak(
            response,
            [
                "super-secret-value",
                "C:/secret/autobot.db",
                "unable to open",
                "sqlite3.OperationalError",
            ],
        )


class TestOpenAPIContract:
    """Verify the generated OpenAPI document matches the documented API."""

    def test_openapi_documents_routes_schemas_and_error_responses(
        self,
        approval_client: TestClient,
    ) -> None:
        response = approval_client.get("/openapi.json")
        assert response.status_code == 200
        document = response.json()
        paths = document["paths"]
        assert set(paths) == {
            "/api/v1/auth/google/authorize",
            "/api/v1/auth/google/callback",
            "/api/v1/auth/me",
            "/api/v1/auth/logout",
            "/api/v1/auth/token",
            "/api/v1/auth/exchange",
            "/api/v1/chat",
            "/api/v1/chat/{conversation_id}",
            "/api/v1/health",
            "/api/v1/approvals",
            "/api/v1/approvals/pending",
            "/api/v1/approvals/{approval_id}",
            "/api/v1/approvals/{approval_id}/approve",
            "/api/v1/approvals/{approval_id}/reject",
            "/api/v1/approvals/{approval_id}/execute",
            "/api/v1/integrations/google/auth",
            "/api/v1/integrations/google/authorize",
            "/api/v1/integrations/google/callback",
            "/api/v1/integrations/google/connections",
            "/api/v1/integrations/google/connections/{connection_id}",
        }

        create_operation = paths["/api/v1/approvals"]["post"]
        assert set(create_operation["responses"]) == {
            "201",
            "401",
            "403",
            "404",
            "409",
            "422",
            "500",
        }
        create_schema = _resolve_schema(
            document,
            create_operation["requestBody"]["content"]["application/json"]["schema"],
        )
        assert set(create_schema["properties"]) == {
            "tool_name",
            "arguments",
            "actor",
            "expires_at",
            "details",
        }
        assert create_schema["additionalProperties"] is False
        assert create_schema["required"] == ["tool_name"]
        assert "permission" not in create_schema["properties"]
        assert "approval_requirement" not in create_schema["properties"]
        assert "status" not in create_schema["properties"]

        list_operation = paths["/api/v1/approvals/pending"]["get"]
        query_params = {
            param["name"]: param["schema"]
            for param in list_operation["parameters"]
            if param["in"] == "query"
        }
        assert query_params["limit"]["minimum"] == 1
        assert query_params["limit"]["maximum"] == 100
        assert query_params["limit"]["default"] == 100
        assert query_params["offset"]["minimum"] == 0
        assert query_params["offset"]["default"] == 0

        for method, path in (
            ("get", "/api/v1/approvals/{approval_id}"),
            ("post", "/api/v1/approvals/{approval_id}/approve"),
            ("post", "/api/v1/approvals/{approval_id}/reject"),
            ("post", "/api/v1/approvals/{approval_id}/execute"),
        ):
            operation = paths[path][method]
            assert "422" in operation["responses"]
            assert "500" in operation["responses"]
            validation_schema = operation["responses"]["422"]["content"]["application/json"][
                "schema"
            ]
            error_schema = _resolve_schema(document, validation_schema)
            assert "error" in error_schema["properties"]

        for path, method in (
            ("/api/v1/approvals", "post"),
            ("/api/v1/approvals/{approval_id}/approve", "post"),
            ("/api/v1/approvals/{approval_id}/reject", "post"),
            ("/api/v1/approvals/{approval_id}/execute", "post"),
        ):
            expires = paths[path][method]["responses"]
            for status_code in ("404", "409"):
                if status_code in expires:
                    assert (
                        "ErrorResponse"
                        in expires[status_code]["content"]["application/json"]["schema"]["$ref"]
                    )

        success_schema = _resolve_schema(
            document,
            create_operation["responses"]["201"]["content"]["application/json"]["schema"],
        )
        assert set(success_schema["properties"]) == {
            "id",
            "tool_name",
            "arguments",
            "status",
            "created_at",
            "updated_at",
            "expires_at",
            "batch_id",
            "execution_result",
            "execution_error",
            "executed_at",
            "reconciliation_notes",
        }
        assert success_schema["additionalProperties"] is False

        list_success_schema = _resolve_schema(
            document,
            list_operation["responses"]["200"]["content"]["application/json"]["schema"],
        )
        assert set(list_success_schema["properties"]) == {"items", "limit", "offset"}

        action_schema = _resolve_schema(
            document,
            paths["/api/v1/approvals/{approval_id}/approve"]["post"]["requestBody"]["content"][
                "application/json"
            ]["schema"],
        )
        assert set(action_schema["properties"]) == {"actor", "details"}
        assert action_schema["additionalProperties"] is False
        assert action_schema["properties"]["actor"].get("anyOf") is not None

        components = document["components"]["schemas"]
        error_response_schema = components["ErrorResponse"]
        assert error_response_schema["additionalProperties"] is False
        assert error_response_schema["required"] == ["error"]
        error_codes = components["ErrorCode"]["enum"]
        for code in (
            "approval_not_found",
            "tool_not_found",
            "validation_error",
            "request_validation_error",
            "invalid_state_transition",
            "approval_expired",
            "conflict",
            "tool_policy_error",
            "execution_failed",
            "reconciliation_required",
            "internal_error",
            "not_found",
            "method_not_allowed",
            "http_error",
        ):
            assert code in error_codes

        for operation in (
            create_operation,
            list_operation,
            paths["/api/v1/approvals/{approval_id}"]["get"],
            paths["/api/v1/approvals/{approval_id}/approve"]["post"],
            paths["/api/v1/approvals/{approval_id}/reject"]["post"],
            paths["/api/v1/approvals/{approval_id}/execute"]["post"],
        ):
            serialized = str(operation)
            assert "HTTPValidationError" not in serialized

        assert document.get("components", {}).get("securitySchemes", {}) == {
            "HTTPBearer": {"scheme": "bearer", "type": "http"}
        }
        assert "security" not in document


def test_dependency_overrides_are_honored_by_approval_routes(
    approval_app: FastAPI,
    approval_client: TestClient,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    real_service = approval_app.state.approval_service

    class _RecordingService:
        async def create(self, tool_name: str, arguments: dict[str, Any], **kwargs: Any) -> Any:
            calls.append((tool_name, dict(arguments)))
            return await real_service.create(tool_name, arguments, **kwargs)

    recording_service = _RecordingService()
    approval_app.dependency_overrides[get_approval_service] = lambda: recording_service
    try:
        response = approval_client.post(
            "/api/v1/approvals",
            json={
                "tool_name": "create_note",
                "arguments": {"title": "Override", "body": "Routed"},
                "actor": "requester",
            },
        )
    finally:
        approval_app.dependency_overrides.clear()

    assert response.status_code == 201
    assert calls == [
        ("create_note", {"title": "Override", "body": "Routed"}),
    ]
