"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Autobot", description="Application name")
    app_env: Literal["development", "staging", "production"] = Field(
        default="development", description="Application environment"
    )
    debug: bool = Field(default=True, description="Enable debug mode")

    # API Server
    api_host: str = Field(default="0.0.0.0", description="API host address")
    api_port: int = Field(default=8000, description="API port number")

    # OpenRouter LLM Configuration
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    openrouter_model: str = Field(
        default="anthropic/claude-3.5-sonnet", description="OpenRouter model identifier"
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", description="OpenRouter API base URL"
    )

    # Agent Configuration
    max_agent_iterations: int = Field(
        default=5, ge=1, le=50, description="Maximum agent execution iterations"
    )
    agent_temperature: float = Field(
        default=0.2, ge=0.0, le=2.0, description="LLM temperature for agent responses"
    )

    # Persistence Configuration
    database_path: str = Field(default="data/autobot.db", description="SQLite database file path")
    database_busy_timeout_ms: int = Field(
        default=5000, ge=0, description="SQLite busy timeout in milliseconds"
    )

    # Authentication Configuration
    auth_secret_key: str = Field(
        default="dev-insecure-secret-change-me",
        description="Secret key for signing JWT access tokens",
    )
    auth_algorithm: str = Field(
        default="HS256", description="JWT signing algorithm"
    )
    auth_access_token_expire_minutes: int = Field(
        default=30, ge=1, description="Access token lifetime in minutes"
    )
    auth_issuer: str = Field(
        default="autobot", description="JWT issuer claim"
    )
    auth_audience: str = Field(
        default="autobot-api", description="JWT audience claim"
    )

    @property
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.app_env == "development"

    @property
    def has_openrouter_credentials(self) -> bool:
        """Check if OpenRouter credentials are configured."""
        return bool(self.openrouter_api_key and self.openrouter_api_key.strip())

    @property
    def auth_secret_is_insecure(self) -> bool:
        """Whether the signing secret is the insecure development default."""
        return self.auth_secret_key == "dev-insecure-secret-change-me"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Known placeholder/insecure secret values that must be rejected.
# Note: "dev-insecure-secret-change-me" is intentionally NOT here because it is
# caught by the auth_secret_is_insecure check with a more specific message.
_INSECURE_SECRET_PLACEHOLDERS = frozenset(
    {
        "change-me",
        "changeme",
        "change me",
        "secret",
        "password",
        "your-secret-key",
        "your_secret_key",
        "replace-me",
        "replaceme",
        "replace me",
        "default-secret",
        "default_secret",
        "insecure",
        "test",
        "example",
        "sample",
        "placeholder",
        "insert-secret-here",
        "insert secret here",
    }
)

_MIN_SECRET_LENGTH = 32


def validate_critical_config(settings: Settings) -> None:
    """Validate critical configuration for features that require it.

    Args:
        settings: Application settings instance.

    Raises:
        ValueError: If critical configuration is missing for enabled features,
            or if the signing secret is insecure (default, empty, placeholder,
            or too short) in production.
    """
    secret = settings.auth_secret_key

    # Reject empty secrets.
    if not secret or not secret.strip():
        raise ValueError(
            "AUTH_SECRET_KEY must be set to a non-empty value in production."
        )

    # Only enforce production-grade secrets when running in production mode.
    if settings.app_env != "production":
        return

    if secret in _INSECURE_SECRET_PLACEHOLDERS:
        raise ValueError(
            "Refusing to start in production with a placeholder "
            "auth_secret_key. Set AUTOBOT_AUTH_SECRET_KEY to a strong, "
            "random value before deploying."
        )

    if settings.auth_secret_is_insecure:
        raise ValueError(
            "Refusing to start in production with the default insecure "
            "auth_secret_key. Set AUTOBOT_AUTH_SECRET_KEY to a strong, "
            "random value before deploying."
        )

    if len(secret) < _MIN_SECRET_LENGTH:
        raise ValueError(
            f"AUTH_SECRET_KEY must be at least {_MIN_SECRET_LENGTH} "
            f"characters long in production. Current length: {len(secret)}."
        )
