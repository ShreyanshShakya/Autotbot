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
            google_oauth_client_id="prod-client-id-1234567890abcdef",
            google_oauth_client_secret="prod-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="https://autobot.example.com/auth/google/callback",
            google_credential_encryption_key="strong-prod-encryption-key-1234567890abcdef",
            google_oidc_client_id="prod-oidc-client-id",
            google_oidc_client_secret="prod-oidc-client-secret",
            google_oidc_redirect_uri="https://autobot.example.com/api/v1/auth/google/callback",
            auth_frontend_url="https://autobot.example.com",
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
            google_oauth_client_id="prod-client-id-1234567890abcdef",
            google_oauth_client_secret="prod-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="https://autobot.example.com/auth/google/callback",
            google_credential_encryption_key="strong-prod-encryption-key-1234567890abcdef",
            google_oidc_client_id="prod-oidc-client-id",
            google_oidc_client_secret="prod-oidc-client-secret",
            google_oidc_redirect_uri="https://autobot.example.com/api/v1/auth/google/callback",
            auth_frontend_url="https://autobot.example.com",
        )
        # Should not raise
        validate_critical_config(settings)


class TestEnvironmentDefaults:
    """Environment selection must fail safely."""

    def test_default_environment_is_staging_not_development(self) -> None:
        """Unspecified APP_ENV must default to staging, never development."""
        settings = Settings()
        assert settings.app_env == "staging"

    def test_default_debug_is_false(self) -> None:
        """Debug mode must be disabled by default."""
        settings = Settings()
        assert settings.debug is False

    def test_explicit_development_environment(self) -> None:
        """Explicitly configured development is allowed for local workflows."""
        settings = Settings(app_env="development")
        assert settings.app_env == "development"
        assert settings.is_development

    def test_staging_is_not_development(self) -> None:
        """Staging environment is not development mode."""
        settings = Settings(app_env="staging")
        assert settings.app_env == "staging"
        assert not settings.is_development

    def test_production_is_not_development(self) -> None:
        """Production environment is not development mode."""
        settings = Settings(app_env="production")
        assert settings.app_env == "production"
        assert not settings.is_development


class TestConversationContextSettings:
    def test_conversation_context_limits_have_safe_defaults(self) -> None:
        settings = Settings()
        assert settings.max_conversation_messages == 50
        assert settings.max_conversation_bytes == 32768

    def test_conversation_context_limits_reject_values_below_minimum(self) -> None:
        with pytest.raises(ValueError):
            Settings(max_conversation_messages=1)
        with pytest.raises(ValueError):
            Settings(max_conversation_bytes=1023)


class TestExecutionTimeoutSettings:
    def test_execution_timeouts_have_safe_defaults(self) -> None:
        settings = Settings()
        assert settings.llm_request_timeout_seconds == 60
        assert settings.tool_execution_timeout_seconds == 30
        assert settings.overall_execution_timeout_seconds == 300

    def test_execution_timeouts_reject_values_outside_bounds(self) -> None:
        with pytest.raises(ValueError):
            Settings(llm_request_timeout_seconds=0)
        with pytest.raises(ValueError):
            Settings(tool_execution_timeout_seconds=301)
        with pytest.raises(ValueError):
            Settings(overall_execution_timeout_seconds=1801)
