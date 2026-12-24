"""Pytest configuration and fixtures."""

from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient


@pytest.fixture(autouse=True)
def isolate_settings_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    """Keep tests hermetic from the developer's ``.env`` and shell environment.

    ``Settings`` loads ``.env`` from the working directory plus OS
    environment variables, so a real local configuration (APP_ENV,
    DEBUG, DATABASE_PATH, Google OAuth/OIDC credentials, encryption
    key, auth secret, ...) leaks into tests that construct ``Settings``
    expecting defaults. That made default/configured assertions fail
    only on machines with a populated ``.env``.

    Disable the env file and delete every ``Settings`` field's
    environment variable for the duration of each test. Tests that
    need specific values pass them explicitly or set them with
    ``monkeypatch``/``patch.dict`` inside the test, which still works
    because those run after this fixture. Production configuration
    loading is unchanged.
    """
    from app.core.config import Settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
        monkeypatch.delenv(field_name.lower(), raising=False)
    yield


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Generator[None, None, None]:
    """Clear settings cache before and after each test."""
    from app.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def reset_global_registry() -> Generator[None, None, None]:
    """Reset global tool registry before and after each test."""
    from app.tools.registry import ToolRegistry, get_registry, set_registry

    # Save original registry
    original_registry = get_registry()
    # Create fresh registry
    set_registry(ToolRegistry())
    yield
    # Restore original registry
    set_registry(original_registry)


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI app with an isolated database."""
    from app.core.config import Settings
    from app.main import create_app

    settings = Settings(database_path=str(tmp_path / "client.db"))
    app = create_app(settings=settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
async def async_client(tmp_path: Path) -> AsyncGenerator[AsyncClient, None]:
    """Create an async test client with an isolated database and active lifespan."""
    from app.core.config import Settings
    from app.main import create_app

    settings = Settings(database_path=str(tmp_path / "async-client.db"))
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.fixture
def approval_app(tmp_path: Path) -> FastAPI:
    """Create an approval API app backed by an isolated SQLite database."""
    from app.auth.dependency import get_current_user
    from app.auth.models import User
    from app.core.config import Settings
    from app.main import create_app

    settings = Settings(database_path=str(tmp_path / "approval-api.db"))
    app = create_app(settings=settings)

    # Override authentication with a test user so existing API tests
    # operate as an authenticated owner without needing bearer tokens.
    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="test-user-0000000000000001",
        active=True,
        role="user",
    )
    return app


@pytest.fixture
def approval_client(approval_app: FastAPI) -> Generator[TestClient, None, None]:
    """Create a TestClient whose lifespan initializes the approval API app."""
    with TestClient(approval_app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
async def approval_async_client(
    approval_app: FastAPI,
) -> AsyncGenerator[AsyncClient, None]:
    """Create an AsyncClient sharing the approval app under its active lifespan."""
    async with approval_app.router.lifespan_context(approval_app):
        transport = ASGITransport(app=approval_app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.fixture
def mock_openai_client() -> Generator[AsyncMock, None, None]:
    """Mock OpenAI client for testing."""
    with patch("app.agent.llm_client.AsyncOpenAI") as mock:
        client_instance = AsyncMock()
        mock.return_value = client_instance
        yield client_instance
