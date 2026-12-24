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
