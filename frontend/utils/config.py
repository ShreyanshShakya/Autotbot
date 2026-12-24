"""Frontend configuration for the Autobot Streamlit application.

Reads configuration from environment variables with sensible defaults
for local development. No secrets are stored in this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration loaded from environment variables."""

    api_base_url: str
    request_timeout_seconds: float
    health_check_interval_seconds: float
    chat_timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> AppConfig:
        """Build configuration from environment variables.

        Returns:
            A populated :class:`AppConfig` instance.

        Raises:
            ValueError: If ``api_base_url`` is empty or invalid.
        """
        api_base_url = os.getenv("AUTOBOT_API_BASE_URL", "http://localhost:8000").strip()
        if not api_base_url:
            raise ValueError("AUTOBOT_API_BASE_URL must not be empty")

        # Normalize trailing slash so URL joining is predictable.
        api_base_url = api_base_url.rstrip("/")

        try:
            request_timeout_seconds = float(os.getenv("AUTOBOT_REQUEST_TIMEOUT_SECONDS", "10"))
        except ValueError as exc:
            raise ValueError("AUTOBOT_REQUEST_TIMEOUT_SECONDS must be a number") from exc

        try:
            chat_timeout_seconds = float(
                os.getenv("AUTOBOT_CHAT_TIMEOUT_SECONDS", "120")
            )
        except ValueError as exc:
            raise ValueError("AUTOBOT_CHAT_TIMEOUT_SECONDS must be a number") from exc
        if request_timeout_seconds <= 0:
            raise ValueError("AUTOBOT_REQUEST_TIMEOUT_SECONDS must be positive")
        if chat_timeout_seconds <= 0:
            raise ValueError("AUTOBOT_CHAT_TIMEOUT_SECONDS must be positive")

        try:
            health_check_interval_seconds = float(
                os.getenv("AUTOBOT_HEALTH_CHECK_INTERVAL_SECONDS", "30")
            )
        except ValueError as exc:
            raise ValueError("AUTOBOT_HEALTH_CHECK_INTERVAL_SECONDS must be a number") from exc

        return cls(
            api_base_url=api_base_url,
            request_timeout_seconds=request_timeout_seconds,
            chat_timeout_seconds=chat_timeout_seconds,
            health_check_interval_seconds=health_check_interval_seconds,
        )


__all__ = ["AppConfig"]
