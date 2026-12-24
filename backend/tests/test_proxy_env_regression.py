"""Regression: bracketed IPv6 in NO_PROXY must not crash HTTP clients.

httpx 0.28 raises InvalidURL when parsing a NO_PROXY entry like ``[::1]``
while constructing a client with ``trust_env=True`` (the default), which
previously took down Google OAuth/OIDC/token refresh at startup in
environments that export such a value.
"""

from __future__ import annotations

import pytest

from app.auth.oidc import GoogleOIDCService
from app.core.config import Settings
from app.integrations.google.oauth import GoogleOAuthService


@pytest.fixture(autouse=True)
def _bracketed_ipv6_no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,[::1]")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,[::1]")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:3128")


async def test_oidc_client_constructs_with_bracketed_ipv6_no_proxy() -> None:
    service = GoogleOIDCService(Settings())
    await service._http_client.aclose()


async def test_oauth_client_constructs_with_bracketed_ipv6_no_proxy() -> None:
    service = GoogleOAuthService(Settings(), credential_manager=None)  # type: ignore[arg-type]
    await service.close()


async def test_llm_openrouter_client_constructs_and_closes() -> None:
    from app.agent.llm_client import LLMClient

    llm = LLMClient(Settings(openrouter_api_key="test-key"))
    _ = llm.client  # constructs AsyncOpenAI with explicit httpx client
    assert llm._http_client is not None and not llm._http_client.is_closed
    await llm.close()
    assert llm._http_client is None


async def test_google_api_and_token_manager_clients_construct() -> None:
    from app.integrations.google.client import GoogleApiClient
    from app.integrations.google.token_manager import TokenManager

    api = GoogleApiClient(Settings(), token_manager=None, user_id="u1")  # type: ignore[arg-type]
    await api.close()
    tm = TokenManager(Settings(), credential_manager=None, connection_repository=None)  # type: ignore[arg-type]
    await tm.close()


def test_http_exception_handler_does_not_leak_dynamic_detail() -> None:
    import json

    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.requests import Request

    from app.api.errors import _http_exception_handler

    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    secret = "token=abc123 /home/user/data/autobot.db provider-body"
    resp = _http_exception_handler(request, StarletteHTTPException(500, detail=secret))
    assert secret not in resp.body.decode()
    assert json.loads(resp.body)["error"]["message"] == "Request failed"
    ok = _http_exception_handler(
        request, StarletteHTTPException(401, detail="Authentication failed")
    )
    assert json.loads(ok.body)["error"]["message"] == "Authentication failed"
