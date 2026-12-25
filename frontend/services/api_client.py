"""Autobot HTTP API client.

Provides a small, testable HTTP client for communicating with the Autobot
FastAPI backend. The client is intentionally free of global mutable
authentication state: bearer tokens are supplied per-client or per-request.

Responsibilities:
- Base URL management
- JSON request/response serialization
- Bounded request timeouts
- HTTP status normalization
- Bearer token attachment
- Backend error envelope parsing
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from utils.config import AppConfig


class APIClientError(Exception):
    """Base exception for API client errors."""


class APIConnectionError(APIClientError):
    """Raised when the backend cannot be reached."""


class APITimeoutError(APIClientError):
    """Raised when a request to the backend times out."""


class APIAuthenticationError(APIClientError):
    """Raised when the backend returns HTTP 401."""


class APIAuthorizationError(APIClientError):
    """Raised when the backend returns HTTP 403."""


class APINotFoundError(APIClientError):
    """Raised when the backend returns HTTP 404."""


class APIBadRequestError(APIClientError):
    """Raised when the backend returns HTTP 400."""


class APIConflictError(APIClientError):
    """Raised when the backend returns HTTP 409."""


class APIValidationError(APIClientError):
    """Raised when the backend returns HTTP 422."""


class APIRateLimitError(APIClientError):
    """Raised when the backend returns HTTP 429."""


class APIServerError(APIClientError):
    """Raised when the backend returns HTTP 500+."""


class APIClient:
    """HTTP client for the Autobot backend API.

    Uses an internal :class:`httpx.Client` so that a custom transport
    (e.g. :class:`httpx.MockTransport`) can be injected for testing.

    Args:
        base_url: Base URL of the backend API (e.g. ``http://localhost:8000``).
        timeout_seconds: Request timeout in seconds.
        bearer_token: Optional bearer token attached to every request.
        transport: Optional custom transport (useful for testing).
    """

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 10.0,
        bearer_token: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must not be empty")
        self._base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout_seconds)
        self._bearer_token = bearer_token
        # Sanitize bracketed-IPv6 NO_PROXY only during construction so
        # httpx does not crash, while keeping proxy/CA env behaviour.
        _saved = {k: os.environ.get(k) for k in ("NO_PROXY", "no_proxy")}
        for _k, _v in _saved.items():
            if _v:
                os.environ[_k] = ",".join(
                    (part.strip()[1:].replace("]", "", 1)
                     if part.strip().startswith("[") else part.strip())
                    for part in _v.split(",") if part.strip()
                )
        try:
            self._client = httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=transport,
            )
        finally:
            for _k, _v in _saved.items():
                if _v is None:
                    os.environ.pop(_k, None)
                else:
                    os.environ[_k] = _v

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        bearer_token: str | None = None,
    ) -> APIClient:
        """Build a client from application configuration.

        Args:
            config: Application configuration.
            bearer_token: Optional bearer token attached to every request.

        Returns:
            A configured :class:`APIClient`.
        """
        return cls(
            base_url=config.api_base_url,
            timeout_seconds=config.request_timeout_seconds,
            bearer_token=bearer_token,
        )

    @property
    def base_url(self) -> str:
        """Return the configured base URL."""
        return self._base_url

    def set_bearer_token(self, token: str | None) -> None:
        """Update the bearer token attached to requests."""
        self._bearer_token = token

    def close(self) -> None:
        """Close the internal HTTP client."""
        self._client.close()

    def __enter__(self) -> APIClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        if extra:
            headers.update(extra)
        return headers

    def _build_url(self, path: str) -> str:
        return f"{self._base_url}{path if path.startswith('/') else '/' + path}"

    def _normalize_error(
        self,
        status_code: int,
        response_text: str,
    ) -> APIClientError:
        """Normalize an HTTP error response into a typed exception.

        Preserves machine-readable backend error codes when available.
        """
        message = response_text or f"HTTP {status_code}"

        try:
            import json

            payload = json.loads(response_text)
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict):
                    message = error.get("message", message)
                elif isinstance(error, str):
                    message = error
        except (ValueError, TypeError):
            pass

        if status_code == 400:
            return APIBadRequestError(message)
        if status_code == 401:
            return APIAuthenticationError(message)
        if status_code == 403:
            return APIAuthorizationError(message)
        if status_code == 404:
            return APINotFoundError(message)
        if status_code == 409:
            return APIConflictError(message)
        if status_code == 422:
            return APIValidationError(message)
        if status_code == 429:
            return APIRateLimitError(message)
        if 500 <= status_code < 600:
            return APIServerError(message)
        return APIClientError(f"HTTP {status_code}: {message}")

    def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Perform a GET request.

        Args:
            path: API path (with or without leading slash).
            params: Optional query parameters.
            bearer_token: Optional per-request bearer token override.
            extra_headers: Optional additional headers to include in the request.

        Returns:
            The raw HTTP response.

        Raises:
            APIConnectionError: If the backend cannot be reached.
            APITimeoutError: If the request times out.
            APIClientError: For non-2xx responses.
        """
        token = bearer_token if bearer_token is not None else self._bearer_token
        headers = self._headers(extra_headers)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._client.get(
                self._build_url(path),
                params=params,
                headers=headers,
            )
        except httpx.ConnectError as exc:
            raise APIConnectionError(f"Cannot reach backend at {self._base_url}") from exc
        except httpx.TimeoutException as exc:
            raise APITimeoutError(f"Request to {path} timed out") from exc

        if response.is_error:
            raise self._normalize_error(response.status_code, response.text)
        return response

    def post(
        self,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> httpx.Response:
        """Perform a POST request.

        Args:
            path: API path (with or without leading slash).
            json: Optional JSON request body.
            params: Optional query parameters.
            bearer_token: Optional per-request bearer token override.
            extra_headers: Optional additional headers to include in the request.

        Returns:
            The raw HTTP response.

        Raises:
            APIConnectionError: If the backend cannot be reached.
            APITimeoutError: If the request times out.
            APIClientError: For non-2xx responses.
        """
        token = bearer_token if bearer_token is not None else self._bearer_token
        headers = self._headers(extra_headers)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._client.post(
                self._build_url(path),
                json=json,
                params=params,
                headers=headers,
                timeout=(
                    httpx.Timeout(timeout_seconds)
                    if timeout_seconds is not None
                    else self._timeout
                ),
            )
        except httpx.ConnectError as exc:
            raise APIConnectionError(f"Cannot reach backend at {self._base_url}") from exc
        except httpx.TimeoutException as exc:
            raise APITimeoutError(f"Request to {path} timed out") from exc

        if response.is_error:
            raise self._normalize_error(response.status_code, response.text)
        return response

    def delete(
        self,
        path: str,
        *,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Perform an authenticated DELETE request."""
        token = bearer_token if bearer_token is not None else self._bearer_token
        headers = self._headers(extra_headers)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._client.delete(self._build_url(path), headers=headers)
        except httpx.ConnectError as exc:
            raise APIConnectionError(f"Cannot reach backend at {self._base_url}") from exc
        except httpx.TimeoutException as exc:
            raise APITimeoutError(f"Request to {path} timed out") from exc
        if response.is_error:
            raise self._normalize_error(response.status_code, response.text)
        return response

    def health(self) -> httpx.Response:
        """Check backend health.

        Returns:
            The raw HTTP response from ``GET /api/v1/health``.

        Raises:
            APIConnectionError: If the backend cannot be reached.
            APITimeoutError: If the request times out.
            APIClientError: For non-2xx responses.
        """
        return self.get("/api/v1/health")


__all__ = [
    "APIClient",
    "APIClientError",
    "APIBadRequestError",
    "APIConnectionError",
    "APITimeoutError",
    "APIAuthenticationError",
    "APIAuthorizationError",
    "APINotFoundError",
    "APIConflictError",
    "APIValidationError",
    "APIRateLimitError",
    "APIServerError",
]
