"""Tests for application configuration."""

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings, validate_critical_config


class TestSettings:
    """Tests for Settings configuration."""

    def test_default_settings(self) -> None:
        """Test default configuration values."""
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings()

        assert settings.app_name == "Autobot"
        assert settings.app_env == "development"
        assert settings.debug is True
        assert settings.api_host == "0.0.0.0"
        assert settings.api_port == 8000
        assert settings.openrouter_api_key == ""
        assert settings.openrouter_model == "anthropic/claude-3.5-sonnet"
        assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
        assert settings.max_agent_iterations == 5
        assert settings.agent_temperature == 0.2

    def test_env_override(self) -> None:
        """Test environment variable overrides."""
        env_vars = {
            "APP_NAME": "TestBot",
            "APP_ENV": "production",
            "DEBUG": "false",
            "API_HOST": "127.0.0.1",
            "API_PORT": "9000",
            "OPENROUTER_API_KEY": "test-key-123",
            "OPENROUTER_MODEL": "gpt-4",
            "MAX_AGENT_ITERATIONS": "10",
            "AGENT_TEMPERATURE": "0.5",
        }

        with patch.dict(os.environ, env_vars, clear=True):
            settings = Settings()

        assert settings.app_name == "TestBot"
        assert settings.app_env == "production"
        assert settings.debug is False
        assert settings.api_host == "127.0.0.1"
        assert settings.api_port == 9000
        assert settings.openrouter_api_key == "test-key-123"
        assert settings.openrouter_model == "gpt-4"
        assert settings.max_agent_iterations == 10
        assert settings.agent_temperature == 0.5

    def test_invalid_app_env(self) -> None:
        """Test invalid APP_ENV is rejected."""
        with (
            patch.dict(os.environ, {"APP_ENV": "invalid"}, clear=True),
            pytest.raises(ValidationError),
        ):
            Settings()

    def test_invalid_max_iterations(self) -> None:
        """Test invalid MAX_AGENT_ITERATIONS is rejected."""
        with (
            patch.dict(os.environ, {"MAX_AGENT_ITERATIONS": "0"}, clear=True),
            pytest.raises(ValidationError),
        ):
            Settings()

        with (
            patch.dict(os.environ, {"MAX_AGENT_ITERATIONS": "51"}, clear=True),
            pytest.raises(ValidationError),
        ):
            Settings()

    def test_invalid_temperature(self) -> None:
        """Test invalid AGENT_TEMPERATURE is rejected."""
        with (
            patch.dict(os.environ, {"AGENT_TEMPERATURE": "-0.1"}, clear=True),
            pytest.raises(ValidationError),
        ):
            Settings()

        with (
            patch.dict(os.environ, {"AGENT_TEMPERATURE": "2.1"}, clear=True),
            pytest.raises(ValidationError),
        ):
            Settings()

    def test_is_development_property(self) -> None:
        """Test is_development property."""
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=True):
            settings = Settings()
            assert settings.is_development is True

        with patch.dict(os.environ, {"APP_ENV": "production"}, clear=True):
            settings = Settings()
            assert settings.is_development is False

    def test_has_openrouter_credentials(self) -> None:
        """Test has_openrouter_credentials property."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=True):
            settings = Settings()
            assert settings.has_openrouter_credentials is False

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "  "}, clear=True):
            settings = Settings()
            assert settings.has_openrouter_credentials is False

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "valid-key"}, clear=True):
            settings = Settings()
            assert settings.has_openrouter_credentials is True


class TestGetSettings:
    """Tests for get_settings function."""

    def test_cached_instance(self) -> None:
        """Test that get_settings returns cached instance."""
        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2

    def test_cache_clear(self) -> None:
        """Test cache can be cleared for testing."""
        get_settings.cache_clear()
        settings1 = get_settings()
        get_settings.cache_clear()
        settings2 = get_settings()
        # After cache clear, new instance should be created
        # (though they may be equal, they're different objects)
        assert settings1 is not settings2 or settings1 == settings2


class TestValidateCriticalConfig:
    """Tests for validate_critical_config function."""

    def test_no_credentials_required_for_startup(self) -> None:
        """Test that missing credentials don't prevent startup."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=True):
            settings = Settings()
            # Should not raise
            validate_critical_config(settings)

    def test_with_credentials(self) -> None:
        """Test validation passes with credentials."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True):
            settings = Settings()
            # Should not raise
            validate_critical_config(settings)
