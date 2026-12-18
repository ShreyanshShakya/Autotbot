"""Tests for health check endpoint."""

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_endpoint_exists(self, client: TestClient) -> None:
        """Test that health endpoint returns 200."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client: TestClient) -> None:
        """Test health response has expected structure."""
        response = client.get("/api/v1/health")
        data = response.json()

        assert "status" in data
        assert "service" in data
        assert data["status"] == "ok"
        assert data["service"] == "autobot"

    def test_health_content_type(self, client: TestClient) -> None:
        """Test health endpoint returns JSON."""
        response = client.get("/api/v1/health")
        assert response.headers["content-type"] == "application/json"

    @pytest.mark.asyncio
    async def test_health_async_client(self, async_client: AsyncClient) -> None:
        """Test health endpoint with async client."""
        response = await async_client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "autobot"
