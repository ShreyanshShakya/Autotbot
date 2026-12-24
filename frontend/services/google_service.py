"""Google Workspace connection service for the Streamlit frontend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from services.api_client import APIClient, APIClientError

AUTHORIZE_PATH = "/api/v1/integrations/google/authorize"
CONNECTIONS_PATH = "/api/v1/integrations/google/connections"


class GoogleWorkspaceServiceError(Exception):
    """Raised when a Google Workspace connection operation fails."""


@dataclass(frozen=True)
class GoogleConnectionView:
    """Safe connection metadata returned by the backend."""

    connection_id: str
    google_email: str
    status: str
    granted_scopes: str
    token_expiry: str | None


class GoogleWorkspaceService:
    """Call authenticated Google Workspace connection endpoints."""

    def __init__(self, client: APIClient) -> None:
        self._client = client

    def create_authorization_url(self, bearer_token: str) -> str:
        """Ask the backend for a stateful, PKCE-protected consent URL."""
        try:
            response = self._client.post(AUTHORIZE_PATH, bearer_token=bearer_token)
            payload: Any = response.json()
            url = payload.get("authorization_url") if isinstance(payload, dict) else None
            if not isinstance(url, str) or not url.startswith("https://accounts.google.com/"):
                raise GoogleWorkspaceServiceError(
                    "Backend returned an invalid Google authorization URL"
                )
            return url
        except APIClientError as exc:
            raise GoogleWorkspaceServiceError(
                "Could not start Google Workspace authorization"
            ) from exc

    def list_connections(self, bearer_token: str) -> list[GoogleConnectionView]:
        """List Google accounts connected to the current Autobot user."""
        try:
            response = self._client.get(CONNECTIONS_PATH, bearer_token=bearer_token)
            payload: Any = response.json()
            raw = payload.get("connections", []) if isinstance(payload, dict) else None
            if not isinstance(raw, list):
                raise GoogleWorkspaceServiceError(
                    "Backend returned an invalid connections response"
                )
            return [
                GoogleConnectionView(
                    connection_id=str(item["connection_id"]),
                    google_email=str(item["google_email"]),
                    status=str(item["status"]),
                    granted_scopes=str(item.get("granted_scopes", "")),
                    token_expiry=item.get("token_expiry"),
                )
                for item in raw
                if isinstance(item, dict)
                and item.get("connection_id")
                and item.get("google_email")
                and item.get("status")
            ]
        except APIClientError as exc:
            raise GoogleWorkspaceServiceError(
                "Could not load Google Workspace connections"
            ) from exc

    def disconnect(self, connection_id: str, bearer_token: str) -> None:
        """Disconnect one Google account owned by the authenticated user."""
        try:
            response = self._client.delete(
                f"{CONNECTIONS_PATH}/{connection_id}",
                bearer_token=bearer_token,
            )
            payload: Any = response.json()
            if not isinstance(payload, dict) or payload.get("status") != "disconnected":
                raise GoogleWorkspaceServiceError("Backend did not confirm the disconnection")
        except APIClientError as exc:
            raise GoogleWorkspaceServiceError("Could not disconnect the Google account") from exc


__all__ = [
    "GoogleConnectionView",
    "GoogleWorkspaceService",
    "GoogleWorkspaceServiceError",
]
