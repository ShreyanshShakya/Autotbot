"""Autobot FastAPI application entry point."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    settings = get_settings()
    print(f"Starting {settings.app_name} v0.1.0")
    print(f"Environment: {settings.app_env}")
    print(f"Debug mode: {settings.debug}")

    # Initialize tool registry and register mock tools
    from app.tools.mock_tools import CalculatorTool, CreateNoteTool, SystemInfoTool
    from app.tools.registry import get_registry

    registry = get_registry()
    registry.clear()  # Clear any existing tools (e.g., from tests)
    registry.register(CalculatorTool())
    registry.register(SystemInfoTool())
    registry.register(CreateNoteTool())
    tools = registry.list_tools()
    print(f"Tool registry initialized with {len(tools)} tools: {tools}")

    yield

    # Shutdown
    print(f"Shutting down {settings.app_name}")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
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

    # Register routers
    app.include_router(health_router, prefix="/api/v1")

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
