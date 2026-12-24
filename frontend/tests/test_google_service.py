"""Tests for Google Workspace frontend connection service."""

from __future__ import annotations

import httpx
import pytest
from services.api_client import APIClient
from services.google_service import GoogleWorkspaceService, GoogleWorkspaceServiceError


def _client(handler) -> APIClient:
    return APIClient(
        base_url="http://backend",
        bearer_token="test-token",
        transport=httpx.MockTransport(handler),
    )


def test_create_authorization_url_uses_authenticated_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/integrations/google/authorize"
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(
            200,
            json={"authorization_url": "https://accounts.google.com/o/oauth2/v2/auth?state=abc"},
        )

    client = _client(handler)
    service = GoogleWorkspaceService(client)
    assert service.create_authorization_url("test-token").startswith("https://accounts.google.com/")
    client.close()


def test_create_authorization_url_rejects_untrusted_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"authorization_url": "https://attacker.example/"})

    client = _client(handler)
    service = GoogleWorkspaceService(client)
    with pytest.raises(GoogleWorkspaceServiceError, match="invalid"):
        service.create_authorization_url("test-token")
    client.close()


def test_list_connections_parses_safe_metadata() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(
            200,
            json={
                "connections": [
                    {
                        "connection_id": "abc123",
                        "google_email": "user@example.com",
                        "status": "connected",
                        "granted_scopes": "gmail.readonly",
                        "token_expiry": None,
                    }
                ]
            },
        )

    client = _client(handler)
    connections = GoogleWorkspaceService(client).list_connections("test-token")
    assert len(connections) == 1
    assert connections[0].google_email == "user@example.com"
    client.close()


def test_disconnect_uses_authenticated_delete() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "DELETE"
        assert request.url.path.endswith("/abc123")
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(200, json={"status": "disconnected"})

    client = _client(handler)
    GoogleWorkspaceService(client).disconnect("abc123", "test-token")
    client.close()
