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
        default="staging", description="Application environment"
    )
    debug: bool = Field(default=False, description="Enable debug mode")

    # API Server
    api_host: str = Field(default="0.0.0.0", description="API host address")
    api_port: int = Field(default=8000, description="API port number")

    # OpenRouter LLM Configuration
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    openrouter_model: str = Field(
        default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", description="OpenRouter model identifier"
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
    max_tool_result_size_bytes: int = Field(
        default=65536,
        ge=256,
        description="Maximum UTF-8 bytes for a serialized tool result",
    )
    max_concurrent_tool_executions: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Maximum concurrent executions in an explicitly opted-in read-only tool batch",
    )

    llm_request_timeout_seconds: int = Field(
        default=60,
        ge=1,
        le=300,
        description="Maximum duration of one LLM API request in seconds",
    )
    llm_retry_attempts: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum additional attempts for transient LLM transport/API failures",
    )
    llm_retry_backoff_seconds: float = Field(
        default=0.25,
        ge=0.05,
        le=2.0,
        description="Base delay for bounded exponential backoff between LLM retries",
    )
    tool_execution_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Maximum duration of one automatically executed read-only tool in seconds",
    )
    overall_execution_timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=1800,
        description="Deadline budget for LLM and tool operations during one agent execution",
    )

    max_conversation_messages: int = Field(
        default=50,
        ge=2,
        description="Maximum number of messages sent in one LLM conversation request",
    )
    max_conversation_bytes: int = Field(
        default=32768,
        ge=1024,
        description="Maximum UTF-8 bytes for serialized LLM conversation messages",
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
    auth_algorithm: str = Field(default="HS256", description="JWT signing algorithm")
    auth_access_token_expire_minutes: int = Field(
        default=30, ge=1, description="Access token lifetime in minutes"
    )
    auth_issuer: str = Field(default="autobot", description="JWT issuer claim")
    auth_audience: str = Field(default="autobot-api", description="JWT audience claim")

    # Google OAuth Configuration (Workspace integration, M2)
    google_oauth_client_id: str = Field(
        default="",
        description="Google OAuth 2.0 client ID",
    )
    google_oauth_client_secret: str = Field(
        default="",
        description="Google OAuth 2.0 client secret",
    )
    google_oauth_redirect_uri: str = Field(
        default="",
        description="Google OAuth 2.0 redirect URI",
    )
    google_oauth_scopes: str = Field(
        default=(
            "openid,email,"
            "https://www.googleapis.com/auth/spreadsheets,"
            "https://www.googleapis.com/auth/drive.metadata.readonly,"
            "https://www.googleapis.com/auth/gmail.readonly,"
            "https://www.googleapis.com/auth/gmail.compose,"
            "https://www.googleapis.com/auth/calendar.readonly,"
            "https://www.googleapis.com/auth/calendar.events.owned"
        ),
        description="Comma-separated Google OAuth scopes",
    )
    google_connection_transfer_from_user_ids: str = Field(
        default="",
        description=(
            "Comma-separated stale development/test user IDs whose active "
            "Google connection may be transferred after OAuth consent; "
            "empty (default) forbids all cross-user transfer"
        ),
    )
    google_credential_encryption_key: str = Field(
        default="",
        description="Base64-encoded 32-byte encryption key for Google credentials",
    )
    google_api_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Google API request timeout in seconds",
    )

    # Google OIDC Configuration (Autobot login, Phase 1B)
    google_oidc_client_id: str = Field(
        default="",
        description="Google OpenID Connect client ID",
    )
    google_oidc_client_secret: str = Field(
        default="",
        description="Google OpenID Connect client secret",
    )
    google_oidc_redirect_uri: str = Field(
        default="",
        description="Google OpenID Connect redirect URI",
    )
    google_oidc_issuer: str = Field(
        default="https://accounts.google.com",
        description="Google OpenID Connect issuer",
    )

    auth_frontend_url: str = Field(
        default="http://localhost:8501",
        description="Trusted Streamlit frontend URL for OIDC handoff redirects",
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

    @property
    def google_oauth_configured(self) -> bool:
        """Whether Google OAuth client credentials are configured."""
        return bool(
            self.google_oauth_client_id
            and self.google_oauth_client_id.strip()
            and self.google_oauth_client_secret
            and self.google_oauth_client_secret.strip()
        )

    @property
    def google_connection_transfer_from(self) -> frozenset[str]:
        """Explicit stale dev/test owners allowed to transfer a connection."""
        return frozenset(
            item.strip()
            for item in self.google_connection_transfer_from_user_ids.split(",")
            if item.strip()
        )

    @property
    def google_oauth_redirect_configured(self) -> bool:
        """Whether the Google OAuth redirect URI is configured."""
        return bool(self.google_oauth_redirect_uri and self.google_oauth_redirect_uri.strip())

    @property
    def google_encryption_key_configured(self) -> bool:
        """Whether the Google credential encryption key is configured."""
        return bool(
            self.google_credential_encryption_key and self.google_credential_encryption_key.strip()
        )

    @property
    def google_encryption_key_is_insecure(self) -> bool:
        """Whether the encryption key is the insecure development default."""
        return self.google_credential_encryption_key == "dev-insecure-encryption-key-change-me"

    @property
    def google_oidc_configured(self) -> bool:
        """Whether Google OIDC client credentials are configured."""
        return bool(
            self.google_oidc_client_id
            and self.google_oidc_client_id.strip()
            and self.google_oidc_client_secret
            and self.google_oidc_client_secret.strip()
        )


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
        raise ValueError("AUTH_SECRET_KEY must be set to a non-empty value in production.")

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

    # Only enforce production-grade Google OAuth configuration in production.
    if settings.app_env == "production":
        if not settings.google_oauth_configured:
            raise ValueError(
                "GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET must be "
                "set in production to enable Google Workspace integrations."
            )
        if not settings.google_oauth_redirect_configured:
            raise ValueError(
                "GOOGLE_OAUTH_REDIRECT_URI must be set in production to enable "
                "Google Workspace integrations."
            )
        if not settings.google_oauth_redirect_uri.strip().startswith("https://"):
            raise ValueError("GOOGLE_OAUTH_REDIRECT_URI must use HTTPS in production.")
        if not settings.google_encryption_key_configured:
            raise ValueError(
                "GOOGLE_CREDENTIAL_ENCRYPTION_KEY must be set in production to "
                "encrypt Google credentials at rest."
            )
        if settings.google_encryption_key_is_insecure:
            raise ValueError(
                "Refusing to start in production with the default insecure "
                "Google credential encryption key. Set "
                "AUTOBOT_GOOGLE_CREDENTIAL_ENCRYPTION_KEY to a strong, random "
                "value before deploying."
            )

        if not settings.google_oidc_configured:
            raise ValueError(
                "GOOGLE_OIDC_CLIENT_ID and GOOGLE_OIDC_CLIENT_SECRET must be "
                "set in production to enable Google sign-in."
            )
        if not settings.google_oidc_redirect_uri.strip().startswith("https://"):
            raise ValueError("GOOGLE_OIDC_REDIRECT_URI must use HTTPS in production.")
        if not settings.auth_frontend_url.strip().startswith("https://"):
            raise ValueError("AUTH_FRONTEND_URL must use HTTPS in production.")
