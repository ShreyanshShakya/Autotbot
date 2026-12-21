"""Tests for application configuration."""

from typing import Any

import pytest

from app.core.config import Settings, validate_critical_config


class TestValidateCriticalConfig:
    def test_development_accepts_default_secret(self) -> None:
        """Development mode allows the default secret for local testing."""
        settings = Settings(app_env="development")
        # Should not raise in development
        validate_critical_config(settings)

    def test_production_rejects_default_secret(self) -> None:
        """Production rejects the default insecure secret."""
        settings = Settings(
            app_env="production",
            auth_secret_key="dev-insecure-secret-change-me",
        )
        with pytest.raises(ValueError, match="default insecure"):
            validate_critical_config(settings)

    def test_production_rejects_empty_secret(self) -> None:
        """Production rejects empty secret key."""
        settings = Settings(app_env="production", auth_secret_key="")
        with pytest.raises(ValueError, match="non-empty"):
            validate_critical_config(settings)

    def test_production_rejects_placeholder_secret(self) -> None:
        """Production rejects known placeholder secret values."""
        for placeholder in ["change-me", "your-secret-key", "secret", "password"]:
            settings = Settings(app_env="production", auth_secret_key=placeholder)
            with pytest.raises(ValueError):
                validate_critical_config(settings)

    def test_production_rejects_short_secret(self) -> None:
        """Production rejects secrets shorter than minimum length."""
        settings = Settings(app_env="production", auth_secret_key="short")
        with pytest.raises(ValueError, match="characters long"):
            validate_critical_config(settings)

    def test_production_accepts_strong_secret(self) -> None:
        """Production accepts a strong secret key."""
        settings = Settings(
            app_env="production",
            auth_secret_key="a-very-strong-secret-key-that-is-at-least-32-chars-long",
        )
        # Should not raise
        validate_critical_config(settings)

    def test_application_startup_rejects_insecure_production_secret(self, tmp_path: Any) -> None:
        """Application rejects insecure production secret."""
        from app.core.config import validate_critical_config

        settings = Settings(
            app_env="production",
            auth_secret_key="dev-insecure-secret-change-me",
        )
        with pytest.raises(ValueError, match="default insecure"):
            validate_critical_config(settings)

    def test_application_startup_accepts_strong_production_secret(self, tmp_path: Any) -> None:
        """Application accepts strong production secret."""
        from app.core.config import validate_critical_config

        settings = Settings(
            app_env="production",
            auth_secret_key="a-very-strong-secret-key-that-is-at-least-32-chars-long",
        )
        # Should not raise
        validate_critical_config(settings)
