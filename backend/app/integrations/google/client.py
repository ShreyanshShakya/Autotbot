"""Google API client foundation for authenticated requests.

Provides an async HTTP client that automatically resolves and attaches
Google OAuth credentials for the authenticated Autobot user. All requests
are made on behalf of the user's connected Google account.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.core.config import Settings
from app.integrations.google.token_manager import TokenManager


class GoogleApiClient:
    """Authenticated HTTP client for Google Workspace APIs.

    Wraps httpx.AsyncClient and automatically resolves OAuth credentials
    via the TokenManager before each request. Credentials are scoped to
    the authenticated Autobot user, ensuring user isolation.
    """

    def __init__(
        self,
        settings: Settings,
        token_manager: TokenManager,
        user_id: str,
        *,
        base_url: str = "https://www.googleapis.com",
        timeout: float | None = None,
        required_scopes: tuple[str, ...] = (),
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._required_scopes = required_scopes
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout or settings.google_api_timeout_seconds,
            trust_env=False,
        )

    async def _get_headers(self) -> dict[str, str]:
        """Resolve valid credentials and build authorization headers."""
        credentials = await self._token_manager.get_valid_credentials(
            self._user_id, required_scopes=self._required_scopes
        )
        access_token = credentials.get("access_token")
        if not access_token:
            raise TokenError(
                "No access token available for user",
                user_id=self._user_id,
            )
        return {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
        }

    async def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Perform an authenticated GET request."""
        auth_headers = await self._get_headers()
        if headers:
            auth_headers.update(headers)
        url = f"{self._base_url}{path}"
        return await self._client.get(url, params=params, headers=auth_headers)

    async def post(
        self,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Perform an authenticated POST request."""
        auth_headers = await self._get_headers()
        if headers:
            auth_headers.update(headers)
        url = f"{self._base_url}{path}"
        return await self._client.post(url, json=json, headers=auth_headers)

    async def put(self, path: str, *, json: dict[str, Any] | None = None, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
        """Perform an authenticated PUT request."""
        auth_headers = await self._get_headers()
        if headers:
            auth_headers.update(headers)
        return await self._client.put(f"{self._base_url}{path}", json=json, params=params, headers=auth_headers)

    async def patch(self, path: str, *, json: dict[str, Any] | None = None, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
        """Perform an authenticated PATCH request."""
        auth_headers = await self._get_headers()
        if headers:
            auth_headers.update(headers)
        return await self._client.patch(f"{self._base_url}{path}", json=json, params=params, headers=auth_headers)

    async def delete(self, path: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
        """Perform an authenticated DELETE request."""
        auth_headers = await self._get_headers()
        if headers:
            auth_headers.update(headers)
        return await self._client.delete(f"{self._base_url}{path}", params=params, headers=auth_headers)
    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()


class TokenError(Exception):
    """Raised when no valid OAuth token is available for a user."""

    def __init__(self, message: str, user_id: str) -> None:
        super().__init__(message)
        self.user_id = user_id


__all__ = ["GoogleApiClient", "TokenError"]
