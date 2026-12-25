"""Autobot FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import register_exception_handlers
from app.api.routes.approvals import router as approvals_router
from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.google import router as google_router
from app.api.routes.health import router as health_router
from app.approval.deferred_service import DeferredExecutionService
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.auth.oidc import GoogleOIDCService
from app.core.config import Settings, get_settings, validate_critical_config
from app.database import Database
from app.integrations.google.credentials import (
    CredentialEncryptionKeyError,
    GoogleCredentialManager,
)
from app.integrations.google.oauth import GoogleOAuthService
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.state_repository import GoogleOAuthStateRepository
from app.integrations.google.token_manager import TokenManager
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.execution_repository import ExecutionRepository
from app.repositories.idempotency_repository import IdempotencyRepository
from app.tools.registry import ToolRegistry, get_registry


def _initialize_default_registry(registry: ToolRegistry) -> None:
    """Populate the default registry with the built-in mock tools."""
    from app.tools.mock_tools import CalculatorTool, CreateNoteTool, SystemInfoTool

    registry.clear()
    registry.register(CalculatorTool())
    registry.register(SystemInfoTool())
    registry.register(CreateNoteTool())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize shared approval resources and close the database on shutdown."""
    settings: Settings = app.state.settings
    print(f"Starting {settings.app_name} v0.1.0")
    print(f"Environment: {settings.app_env}")
    print(f"Debug mode: {settings.debug}")

    # Fail fast on invalid production configuration.
    validate_critical_config(settings)

    configured_registry: ToolRegistry | None = app.state.configured_registry
    if configured_registry is None:
        registry = get_registry()
        _initialize_default_registry(registry)
    else:
        registry = configured_registry
    app.state.tool_registry = registry
    tools = registry.list_tools()
    print(f"Tool registry initialized with {len(tools)} tools: {tools}")

    oauth_service: GoogleOAuthService | None = None
    token_manager: TokenManager | None = None
    oidc_service = None

    database = Database(
        settings.database_path,
        busy_timeout_ms=settings.database_busy_timeout_ms,
    )
    app.state.database = database

    try:
        await database.initialize()
        approval_repository = ApprovalRepository(database)
        execution_repository = ExecutionRepository(database)
        audit_repository = AuditRepository(database)
        conversation_repository = ConversationRepository(database)
        idempotency_repository = IdempotencyRepository(database)
        approval_service = ApprovalService(approval_repository, registry)
        execution_coordinator = ExecutionCoordinator(
            approval_repository,
            execution_repository,
            audit_repository,
            registry,
        )

        app.state.approval_repository = approval_repository
        app.state.execution_repository = execution_repository
        app.state.audit_repository = audit_repository
        app.state.conversation_repository = conversation_repository
        app.state.idempotency_repository = idempotency_repository
        app.state.approval_service = approval_service
        app.state.execution_coordinator = execution_coordinator
        app.state.deferred_execution_service = DeferredExecutionService(
            conversation_repository,
            approval_repository,
            registry,
        )

        # Initialize Google Workspace integration services
        credential_manager = None
        connection_repository = None
        oauth_state_repository = None
        oauth_service = None
        token_manager = None

        # Google services require encryption key configuration
        if settings.google_encryption_key_configured:
            try:
                credential_manager = GoogleCredentialManager(settings)
                connection_repository = GoogleConnectionRepository(database)
                oauth_state_repository = GoogleOAuthStateRepository(database, credential_manager)
                oauth_service = GoogleOAuthService(
                    settings, credential_manager, connection_repository,
                    state_repository=oauth_state_repository,
                )
                token_manager = TokenManager(settings, credential_manager, connection_repository)
            except CredentialEncryptionKeyError:
                if settings.app_env == "production":
                    raise
                # Keep local development bootable when Google is not configured.

        app.state.credential_manager = credential_manager
        app.state.connection_repository = connection_repository
        app.state.oauth_state_repository = oauth_state_repository
        app.state.oauth_service = oauth_service
        app.state.token_manager = token_manager

        # Initialize persistent authentication services (Phase 1C).
        from app.auth.session import SessionService
        from app.repositories.session_repository import SessionRepository
        from app.repositories.user_repository import UserRepository

        user_repository = UserRepository(database)
        session_repository = SessionRepository(database)
        session_service = SessionService(session_repository)
        app.state.user_repository = user_repository
        app.state.session_repository = session_repository
        app.state.session_service = session_service

        # OIDC provider configuration is optional until Google login is used.
        try:
            oidc_service = GoogleOIDCService(settings)
        except Exception:
            oidc_service = None
        app.state.oidc_service = oidc_service

        from app.auth.handoff import AuthHandoffStore

        app.state.auth_handoff_store = AuthHandoffStore()

        yield
    finally:
        if oauth_service is not None:
            await oauth_service.close()
        if token_manager is not None:
            await token_manager.close()
        if oidc_service is not None:
            await oidc_service.close()
        await database.close()
        print(f"Shutting down {settings.app_name}")


def create_app(
    settings: Settings | None = None,
    registry: ToolRegistry | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional settings instance for deterministic configuration.
        registry: Optional tool registry. When omitted, startup initializes the
            global registry with the built-in mock tools; when supplied, the
            registry is used as-is (useful for tests and custom wiring).
    """
    resolved_settings = settings if settings is not None else get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        description=(
            "Secure AI Workspace Agent for automating workspace operations "
            "through natural-language instructions"
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.configured_registry = registry
    app.state.tool_registry = None

    register_exception_handlers(app)

    # Register routers
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(approvals_router, prefix="/api/v1")
    app.include_router(google_router, prefix="/api/v1")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
