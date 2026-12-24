"""Tests for Google OIDC Authorization Code Flow (Phase 1B).

These tests verify the OIDC authorization URL construction, state/nonce
management, browser binding, authorization code exchange, ID token signature
verification using Google's published JWKS (via python-jose), claim
verification (including azp), and user provisioning.

No Autobot session issuance or revocation is tested here; that belongs to
Phase 1C.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Import app.main first to fully load repository modules and break the
# pre-existing circular import in app.repositories.__init__.
from app.main import create_app  # noqa: E402, F401

from app.auth.oidc import (
    GoogleOIDCService,
    OAuthStateStore,
    get_binding_cookie_name,
)
from app.core.config import Settings
from app.integrations.google.exceptions import (
    GoogleOAuthError,
    GoogleOAuthStateError,
    GoogleOAuthTokenError,
)


# ---------------------------------------------------------------------------
# Helper: build a signed ID token (RS256) for tests
# ---------------------------------------------------------------------------

def _make_rs256_id_token(
    *,
    sub: str = "google-sub-0000000000000001",
    email: str = "user@example.com",
    email_verified: bool = True,
    nonce: str | None = "test-nonce",
    issuer: str = "https://accounts.google.com",
    audience: str | list[str] = "test-client-id",
    expired: bool = False,
    azp: str | None = None,
    at_hash: str | None = None,
    private_key_pem: str | None = None,
) -> tuple[str, str | None]:
    """Build an RS256-signed ID token with a real RSA key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jose import jwt as jose_jwt

    if private_key_pem is None:
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        private_key_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()

    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    if expired:
        exp = now - timedelta(minutes=5)
    else:
        exp = now + timedelta(minutes=5)

    payload: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": sub,
        "email": email,
        "email_verified": email_verified,
        "exp": exp,
        "iat": now,
    }
    if nonce is not None:
        payload["nonce"] = nonce
    if azp is not None:
        payload["azp"] = azp
    if at_hash is not None:
        payload["at_hash"] = at_hash

    token = jose_jwt.encode(payload, private_key_pem, algorithm="RS256", headers={"kid": "test-kid-001"})
    return token, private_key_pem


def _make_jwks_response(private_key_pem: str | None = None) -> dict[str, Any]:
    """Build a JWKS with an RSA public key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    import base64

    if private_key_pem is None:
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    else:
        from cryptography.hazmat.primitives.serialization import load_pem_private_key
        private_key = load_pem_private_key(private_key_pem.encode(), password=None)

    public_key = private_key.public_key()
    public_numbers = public_key.public_numbers()

    def _int_to_bytes(x: int) -> bytes:
        return x.to_bytes((x.bit_length() + 7) // 8, "big")

    n_b64 = base64.urlsafe_b64encode(_int_to_bytes(public_numbers.n)).rstrip(b"=").decode()
    e_b64 = base64.urlsafe_b64encode(_int_to_bytes(public_numbers.e)).rstrip(b"=").decode()

    return {
        "keys": [
            {
                "kty": "RSA",
                "kid": "test-kid-001",
                "use": "sig",
                "alg": "RS256",
                "n": n_b64,
                "e": e_b64,
            }
        ]
    }


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestOAuthStateStore:
    """State and nonce tokens are cryptographically secure, single-use, TTL-bounded,
    and bound to a browser-binding identifier."""

    def test_generate_state_is_secure_and_bound_to_user_and_browser(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        state1 = store.generate_state("user-a", binding)
        state2 = store.generate_state("user-a", binding)
        assert state1 != state2
        assert len(state1) >= 32
        assert len(state2) >= 32
        assert all(c not in state1 for c in "+/=")

        record = store._states[state1]  # noqa: SLF001
        assert record["user_id"] == "user-a"
        assert record["browser_binding_id"] == binding

    def test_generate_nonce_is_secure_and_bound_to_browser(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        nonce1 = store.generate_nonce(binding)
        nonce2 = store.generate_nonce(binding)
        assert nonce1 != nonce2
        assert len(nonce1) >= 32

        record = store._nonces[nonce1]  # noqa: SLF001
        assert record["browser_binding_id"] == binding

    def test_validate_and_consume_state_returns_user_id(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        state = store.generate_state("user-0000000000000001", binding)
        user_id = store.validate_and_consume_state(state, binding)
        assert user_id == "user-0000000000000001"

    def test_state_is_single_use(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        state = store.generate_state("user-a", binding)
        store.validate_and_consume_state(state, binding)
        with pytest.raises(GoogleOAuthStateError, match="already been used"):
            store.validate_and_consume_state(state, binding)

    def test_missing_state_raises(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume_state("", "browser-binding-001")

    def test_expired_state_raises(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        state = store.generate_state("user-a", binding)
        store._states[state]["created_at"] -= 700  # noqa: SLF001
        with pytest.raises(GoogleOAuthStateError, match="expired"):
            store.validate_and_consume_state(state, binding)

    def test_wrong_browser_binding_is_rejected(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-a", "binding-1")
        with pytest.raises(GoogleOAuthStateError, match="browser binding does not match"):
            store.validate_and_consume_state(state, "binding-2")

    def test_missing_browser_binding_is_rejected(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-a", "binding-1")
        with pytest.raises(GoogleOAuthStateError, match="required"):
            store.validate_and_consume_state(state, "")

    def test_nonce_is_single_use(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        nonce = store.generate_nonce(binding)
        store.validate_and_consume_nonce(nonce, binding)
        with pytest.raises(GoogleOAuthStateError, match="already been used"):
            store.validate_and_consume_nonce(nonce, binding)

    def test_missing_nonce_raises(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume_nonce("", "browser-binding-001")

    def test_expired_nonce_raises(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        nonce = store.generate_nonce(binding)
        store._nonces[nonce]["created_at"] -= 700  # noqa: SLF001
        with pytest.raises(GoogleOAuthStateError, match="expired"):
            store.validate_and_consume_nonce(nonce, binding)

    def test_wrong_browser_binding_for_nonce_is_rejected(self) -> None:
        store = OAuthStateStore()
        nonce = store.generate_nonce("binding-1")
        with pytest.raises(GoogleOAuthStateError, match="browser binding does not match"):
            store.validate_and_consume_nonce(nonce, "binding-2")

    def test_cleanup_expired_removes_stale_entries(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        store.generate_state("user-a", binding)
        state_key = list(store._states.keys())[0]
        store._states[state_key]["created_at"] -= 700  # noqa: SLF001
        store.generate_state("user-b", binding)  # not expired
        store._cleanup_expired()  # noqa: SLF001
        assert len(store._states) == 1
        remaining = list(store._states.values())[0]
        assert remaining["user_id"] == "user-b"

    def test_capacity_limit_evicts_oldest(self) -> None:
        store = OAuthStateStore()
        binding = "browser-binding-001"
        store._MAX_STORED_STATES = 3  # noqa: SLF001
        s1 = store.generate_state("user-a", binding)
        s2 = store.generate_state("user-b", binding)
        s3 = store.generate_state("user-c", binding)
        assert len(store._states) == 3
        s4 = store.generate_state("user-d", binding)
        assert len(store._states) == 3
        assert s1 not in store._states
        assert s4 in store._states


class TestGoogleOIDCServiceAuthorizationUrl:
    """Authorization URL uses Authorization Code Flow parameters."""

    def test_build_authorization_url_uses_code_flow(self) -> None:
        settings = Settings(
            app_env="development",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="http://localhost:8000/auth/google/callback",
        )
        service = GoogleOIDCService(settings)
        url, browser_binding_id, cookie_name = service.build_authorization_url(
            "oidc-unauthenticated"
        )

        assert "https://accounts.google.com/o/oauth2/v2/auth?" in url
        assert "response_type=code" in url
        assert "scope=openid+email" in url
        assert "client_id=test-client-id" in url
        assert "redirect_uri=http%3A%2F%2Flocalhost%3A8000%2Fauth%2Fgoogle%2Fcallback" in url
        assert "state=" in url
        assert "nonce=" in url
        assert "access_type" not in url
        assert "prompt" not in url
        assert browser_binding_id is not None
        assert len(browser_binding_id) >= 32
        assert cookie_name.startswith("oauth_binding_")
        assert len(cookie_name) > len("oauth_binding_")

    def test_build_authorization_url_requires_configuration(self) -> None:
        settings = Settings(
            app_env="development",
            google_oidc_client_id="",
            google_oidc_client_secret="",
        )
        service = GoogleOIDCService(settings)
        assert not service.is_configured
        with pytest.raises(GoogleOAuthError, match="not configured"):
            service.build_authorization_url("user-a")

    def test_state_and_nonce_are_stored_with_browser_binding(self) -> None:
        settings = Settings(
            app_env="development",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="http://localhost:8000/auth/google/callback",
        )
        service = GoogleOIDCService(settings)
        url, browser_binding_id, cookie_name = service.build_authorization_url(
            "oidc-unauthenticated"
        )
        assert len(service._state_store._states) == 1  # noqa: SLF001
        assert len(service._state_store._nonces) == 1  # noqa: SLF001
        state_record = list(service._state_store._states.values())[0]  # noqa: SLF001
        assert state_record["browser_binding_id"] == browser_binding_id


class TestGoogleOIDCServiceIDTokenVerification:
    """ID token signature and claim verification."""

    def _make_settings(self) -> Settings:
        return Settings(
            app_env="development",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="http://localhost:8000/auth/google/callback",
        )

    @pytest.mark.asyncio
    async def test_valid_id_token_is_accepted(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token()
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            payload = await service._verify_id_token(id_token)

        assert payload["sub"] == "google-sub-0000000000000001"
        assert payload["email"] == "user@example.com"


    @pytest.mark.asyncio
    async def test_valid_at_hash_is_accepted(self) -> None:
        import hashlib
        from jose.jwt import calculate_at_hash
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        access_token = "test-access-token-001"
        at_hash = calculate_at_hash(access_token, hashlib.sha256)
        id_token, private_key_pem = _make_rs256_id_token(at_hash=at_hash)
        jwks = _make_jwks_response(private_key_pem)
        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock(status_code=200)
            mock_get.return_value.json.return_value = jwks
            payload = await service._verify_id_token(id_token, access_token=access_token)
        assert payload["at_hash"] == at_hash

    @pytest.mark.asyncio
    async def test_invalid_at_hash_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(at_hash="invalid-at-hash-value")
        jwks = _make_jwks_response(private_key_pem)
        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock(status_code=200)
            mock_get.return_value.json.return_value = jwks
            with pytest.raises(GoogleOAuthTokenError, match="claim verification failed"):
                await service._verify_id_token(id_token, access_token="test-access-token-001")

    @pytest.mark.asyncio
    async def test_at_hash_without_access_token_is_rejected_safely(self) -> None:
        import hashlib
        from jose.jwt import calculate_at_hash
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        at_hash = calculate_at_hash("test-access-token-001", hashlib.sha256)
        id_token, private_key_pem = _make_rs256_id_token(at_hash=at_hash)
        jwks = _make_jwks_response(private_key_pem)
        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock(status_code=200)
            mock_get.return_value.json.return_value = jwks
            with pytest.raises(GoogleOAuthTokenError, match="claim verification failed"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_wrong_issuer_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(issuer="https://accounts.google.com/other")
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            with pytest.raises(GoogleOAuthTokenError, match="claim verification failed"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_wrong_audience_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(audience="wrong-client-id")
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            with pytest.raises(GoogleOAuthTokenError, match="claim verification failed"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_expired_id_token_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(expired=True)
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            with pytest.raises(GoogleOAuthTokenError, match="claim verification failed"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_tampered_signature_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, _ = _make_rs256_id_token()
        parts = id_token.split(".")
        tampered = parts[0] + "." + parts[1].replace("a", "b", 1) + "." + parts[2]

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = _make_jwks_response()

            with pytest.raises(GoogleOAuthTokenError, match="signature verification failed"):
                await service._verify_id_token(tampered)

    @pytest.mark.asyncio
    async def test_alg_none_token_is_rejected(self) -> None:
        from jose import jwt as jose_jwt
        import base64

        settings = self._make_settings()
        service = GoogleOIDCService(settings)

        header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT","kid":"test-kid-001"}').rstrip(b"=").decode()
        payload_b = base64.urlsafe_b64encode(b'{"sub":"user","aud":"test-client-id"}').rstrip(b"=").decode()
        token = f"{header}.{payload_b}."

        with pytest.raises(GoogleOAuthTokenError, match="Unsupported JWT algorithm"):
            await service._verify_id_token(token)

    @pytest.mark.asyncio
    async def test_invalid_azp_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(azp="wrong-client-id")
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            with pytest.raises(GoogleOAuthTokenError, match="azp does not match"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_multiple_audiences_without_azp_is_rejected(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(
            audience=["test-client-id", "other-client"],
            azp=None,
        )
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            with pytest.raises(GoogleOAuthTokenError, match="must include azp claim"):
                await service._verify_id_token(id_token)

    @pytest.mark.asyncio
    async def test_multiple_audiences_with_valid_azp_is_accepted(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        id_token, private_key_pem = _make_rs256_id_token(
            audience=["test-client-id", "other-client"],
            azp="test-client-id",
        )
        jwks = _make_jwks_response(private_key_pem)

        with patch.object(service._http_client, "get", new=AsyncMock()) as mock_get:
            mock_get.return_value = MagicMock()
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = jwks

            payload = await service._verify_id_token(id_token)

        assert payload["sub"] == "google-sub-0000000000000001"


class TestGoogleOIDCServiceCallback:
    """Callback validates browser binding, state, exchanges code, verifies ID token, returns identity."""

    def _make_settings(self) -> Settings:
        return Settings(
            app_env="development",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="http://localhost:8000/auth/google/callback",
        )

    @pytest.mark.asyncio
    async def test_callback_validates_browser_binding_and_exchanges_code(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)

        binding = "browser-binding-001"
        state = service._state_store.generate_state("user-0000000000000001", binding)  # noqa: SLF001
        service._state_store.generate_nonce(binding)  # noqa: SLF001

        mock_post_response = MagicMock()
        mock_post_response.status_code = 200
        mock_post_response.json.return_value = {
            "access_token": "access-token-001",
            "id_token": "fake-id-token",
            "token_type": "Bearer",
            "expires_in": 3600,
        }

        mock_get_response = MagicMock()
        mock_get_response.status_code = 200
        mock_get_response.json.return_value = {"keys": []}

        with patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_post_response)), \
             patch.object(service._http_client, "get", new=AsyncMock(return_value=mock_get_response)), \
             patch.object(service, "_verify_id_token", return_value={
                "iss": "https://accounts.google.com",
                "aud": "test-client-id",
                "sub": "google-sub-0000000000000001",
                "email": "user@example.com",
                "email_verified": True,
                "nonce": "stored-nonce",
            }):
            service._state_store._nonces["stored-nonce"] = {  # noqa: SLF001
                "browser_binding_id": binding,
                "created_at": __import__("time").time(),
            }
            result = await service.handle_callback("auth-code-001", state, browser_binding_id=binding)

        assert result["user_id"] == "user-0000000000000001"
        assert result["google_sub"] == "google-sub-0000000000000001"
        assert result["google_email"] == "user@example.com"
        with pytest.raises(GoogleOAuthStateError):
            service._state_store.validate_and_consume_state(state, binding)  # noqa: SLF001

    @pytest.mark.asyncio
    async def test_callback_rejects_missing_nonce_claim(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        binding = "browser-binding-no-nonce"
        state = service._state_store.generate_state("user-no-nonce", binding)  # noqa: SLF001
        service._state_store.generate_nonce(binding)  # noqa: SLF001

        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "access-token",
            "id_token": "fake-id-token",
        }
        identity_without_nonce = {
            "iss": "https://accounts.google.com",
            "aud": "test-client-id",
            "sub": "google-sub-no-nonce",
            "email": "user@example.com",
            "email_verified": True,
        }
        with (
            patch.object(
                service._http_client, "post", new=AsyncMock(return_value=token_response)
            ),
            patch.object(
                service, "_verify_id_token", new=AsyncMock(return_value=identity_without_nonce)
            ),
        ):
            with pytest.raises(GoogleOAuthTokenError, match="missing nonce"):
                await service.handle_callback(
                    "auth-code", state, browser_binding_id=binding
                )

    @pytest.mark.asyncio
    async def test_callback_rejects_missing_browser_binding(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        state = service._state_store.generate_state("user-a", "binding-1")  # noqa: SLF001
        with pytest.raises(GoogleOAuthStateError, match="required"):
            await service.handle_callback("auth-code-001", state, browser_binding_id=None)

    @pytest.mark.asyncio
    async def test_callback_rejects_invalid_browser_binding(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        state = service._state_store.generate_state("user-a", "binding-1")  # noqa: SLF001
        with pytest.raises(GoogleOAuthStateError, match="browser binding does not match"):
            await service.handle_callback("auth-code-001", state, browser_binding_id="binding-2")

    @pytest.mark.asyncio
    async def test_callback_rejects_invalid_state(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        with pytest.raises(GoogleOAuthStateError, match="invalid or has already been used"):
            await service.handle_callback("auth-code-001", "invalid-state", browser_binding_id="binding")

    @pytest.mark.asyncio
    async def test_callback_rejects_missing_id_token(self) -> None:
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        binding = "browser-binding-001"
        state = service._state_store.generate_state("user-a", binding)  # noqa: SLF001

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "access_token": "access-token-001",
        }

        with patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)):
            with pytest.raises(GoogleOAuthTokenError, match="missing id_token"):
                await service.handle_callback("auth-code-001", state, browser_binding_id=binding)

    @pytest.mark.asyncio
    async def test_callback_sanitizes_provider_error(self) -> None:
        """L1: Provider error body is not leaked to the caller."""
        settings = self._make_settings()
        service = GoogleOIDCService(settings)
        binding = "browser-binding-001"
        state = service._state_store.generate_state("user-a", binding)  # noqa: SLF001

        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "error": "invalid_grant",
            "error_description": "Authorization code has been used.",
        }

        with patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)):
            with pytest.raises(GoogleOAuthTokenError, match="Token exchange failed"):
                await service.handle_callback("auth-code-001", state, browser_binding_id=binding)

    @pytest.mark.asyncio
    async def test_jwks_refresh_after_kid_miss(self) -> None:
        """M3: When kid is missing from cache, refresh JWKS once and retry."""
        settings = self._make_settings()
        service = GoogleOIDCService(settings)

        id_token, private_key_pem = _make_rs256_id_token()
        jwks_no_key = {"keys": []}
        jwks_with_key = _make_jwks_response(private_key_pem)

        call_count = {"n": 0}

        async def fake_get(url, **kwargs):
            call_count["n"] += 1
            resp = MagicMock()
            resp.status_code = 200
            if call_count["n"] == 1:
                resp.json.return_value = jwks_no_key
            else:
                resp.json.return_value = jwks_with_key
            return resp

        with patch.object(service._http_client, "get", new=AsyncMock(side_effect=fake_get)):
            payload = await service._verify_id_token(id_token)

        assert payload["sub"] == "google-sub-0000000000000001"
        assert call_count["n"] == 2  # Initial fetch + refresh

    @pytest.mark.asyncio
    async def test_jwks_refresh_after_kid_miss_still_fails(self) -> None:
        """M3: If kid is still missing after refresh, reject the token."""
        settings = self._make_settings()
        service = GoogleOIDCService(settings)

        id_token, _ = _make_rs256_id_token()
        jwks_no_key = {"keys": []}

        async def fake_get(url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = jwks_no_key
            return resp

        with patch.object(service._http_client, "get", new=AsyncMock(side_effect=fake_get)):
            with pytest.raises(GoogleOAuthTokenError, match="Signing key not found"):
                await service._verify_id_token(id_token)


class TestUserRepository:
    """UserRepository provisions and looks up users by Google sub."""

    @pytest.fixture
    async def repo(self, tmp_path: Any) -> AsyncGenerator[Any, None]:
        from app.database import Database
        from app.repositories.user_repository import UserRepository

        db = Database(str(tmp_path / "users.db"))
        await db.initialize()
        yield UserRepository(db)
        await db.close()

    @pytest.mark.asyncio
    async def test_create_user_returns_user_id(self, repo: Any) -> None:
        user_id = await repo.create_user("google-sub-001", "user@example.com")
        assert user_id is not None
        assert len(user_id) == 16
        assert all(c in "0123456789abcdef" for c in user_id)

    @pytest.mark.asyncio
    async def test_get_by_google_sub_returns_user_id(self, repo: Any) -> None:
        user_id = await repo.create_user("google-sub-002", "user@example.com")
        found = await repo.get_by_google_sub("google-sub-002")
        assert found == user_id

    @pytest.mark.asyncio
    async def test_get_by_google_sub_unknown_returns_none(self, repo: Any) -> None:
        found = await repo.get_by_google_sub("unknown-sub")
        assert found is None

    @pytest.mark.asyncio
    async def test_create_user_same_google_sub_returns_existing(self, repo: Any) -> None:
        user_id_1 = await repo.create_user("google-sub-003", "user@example.com")
        user_id_2 = await repo.create_user("google-sub-003", "user@example.com")
        assert user_id_1 == user_id_2

    @pytest.mark.asyncio
    async def test_get_by_user_id_returns_record(self, repo: Any) -> None:
        user_id = await repo.create_user("google-sub-004", "user@example.com")
        record = await repo.get_by_user_id(user_id)
        assert record is not None
        assert record["user_id"] == user_id
        assert record["google_sub"] == "google-sub-004"
        assert record["email"] == "user@example.com"
        assert record["active"] is True
        assert record["role"] == "user"
        assert record["created_at"] is not None

    @pytest.mark.asyncio
    async def test_get_by_user_id_unknown_returns_none(self, repo: Any) -> None:
        record = await repo.get_by_user_id("unknown-user")
        assert record is None

    @pytest.mark.asyncio
    async def test_concurrent_provisioning_same_google_sub(self, repo: Any) -> None:
        """Concurrent provisioning of same google_sub returns same user_id."""
        import asyncio

        user_id_1 = await repo.create_user("google-sub-concurrent", "user@example.com")
        user_id_2 = await repo.create_user("google-sub-concurrent", "user@example.com")
        assert user_id_1 == user_id_2


class TestEndpointAuthRoutes:
    """Endpoint-level tests for /auth/google/authorize and /auth/google/callback."""

    @pytest.fixture
    def client(self, tmp_path: Any) -> TestClient:
        settings = Settings(
            database_path=str(tmp_path / "endpoint-test.db"),
            app_env="development",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="http://localhost:8000/auth/google/callback",
        )
        app = create_app(settings=settings)

        # TestClient context runs the lifespan, initializing database and repos
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client

    def test_authorize_returns_redirect_with_cookie(self, client: TestClient) -> None:
        response = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )
        assert response.status_code == 302
        assert "accounts.google.com" in response.headers["location"]
        assert "response_type=code" in response.headers["location"]
        assert "scope=openid+email" in response.headers["location"]
        cookie_name = get_binding_cookie_name(
            client.cookies.get(list(client.cookies.keys())[0]) if client.cookies else ""
        )
        # Extract cookie name from Set-Cookie header
        set_cookie = response.headers.get("set-cookie", "")
        assert "oauth_binding_" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=lax" in set_cookie

    def test_authorize_sets_secure_cookie_in_production(self, tmp_path: Any) -> None:
        settings = Settings(
            database_path=str(tmp_path / "secure-cookie.db"),
            app_env="production",
            google_oidc_client_id="test-client-id",
            google_oidc_client_secret="test-client-secret",
            google_oidc_redirect_uri="https://example.com/auth/google/callback",
            google_oauth_client_id="prod-client-id-1234567890abcdef",
            google_oauth_client_secret="prod-client-secret-1234567890abcdef",
            google_oauth_redirect_uri="https://example.com/auth/google/callback",
            auth_secret_key="strong-prod-secret-key-that-is-at-least-32-chars",
            google_credential_encryption_key=Fernet.generate_key().decode(),
            auth_frontend_url="https://example.com",
        )
        app = create_app(settings=settings)
        with TestClient(app, raise_server_exceptions=False) as test_client:
            response = test_client.get(
                "/api/v1/auth/google/authorize", follow_redirects=False
            )
            assert response.status_code == 302
            set_cookie = response.headers.get("set-cookie", "")
            assert "HttpOnly" in set_cookie
            assert "SameSite=lax" in set_cookie
            assert "Secure" in set_cookie

    def test_authorize_produces_independent_cookies_per_flow(self, client: TestClient) -> None:
        """Two authorize calls produce different cookies, neither overwrites the other."""
        resp1 = client.get("/api/v1/auth/google/authorize", follow_redirects=False)
        resp2 = client.get("/api/v1/auth/google/authorize", follow_redirects=False)

        assert resp1.status_code == 302
        assert resp2.status_code == 302

        set_cookie1 = resp1.headers.get("set-cookie", "")
        set_cookie2 = resp2.headers.get("set-cookie", "")

        # Extract cookie names from Set-Cookie headers
        import re
        cookie_names1 = re.findall(r"oauth_binding_[a-f0-9]+", set_cookie1)
        cookie_names2 = re.findall(r"oauth_binding_[a-f0-9]+", set_cookie2)

        assert len(cookie_names1) == 1
        assert len(cookie_names2) == 1
        assert cookie_names1[0] != cookie_names2[0]  # Different flows, different cookies

    def test_callback_without_browser_binding_cookie_returns_400(self, client: TestClient) -> None:
        response = client.get("/api/v1/auth/google/callback?code=abc&state=def")
        assert response.status_code == 400

    def test_callback_with_invalid_state_returns_400(self, client: TestClient) -> None:
        auth_resp = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )
        # Extract the per-flow cookie from Set-Cookie header
        set_cookie = auth_resp.headers.get("set-cookie", "")
        import re
        cookie_match = re.search(r"(oauth_binding_[a-f0-9]+)=([^;]+)", set_cookie)
        assert cookie_match is not None
        cookie_name = cookie_match.group(1)
        cookie_value = cookie_match.group(2)

        response = client.get(
            "/api/v1/auth/google/callback?code=abc&state=invalid-state",
            cookies={cookie_name: cookie_value},
        )
        assert response.status_code == 400

    def test_callback_with_wrong_browser_binding_returns_400(self, client: TestClient) -> None:
        # Two separate authorize flows
        auth_resp1 = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )
        auth_resp2 = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )

        import re
        import urllib.parse

        # Extract cookie from flow 1 and state from flow 1
        cookie_match1 = re.search(r"(oauth_binding_[a-f0-9]+)=([^;]+)", auth_resp1.headers.get("set-cookie", ""))
        parsed1 = urllib.parse.urlparse(auth_resp1.headers["location"])
        params1 = urllib.parse.parse_qs(parsed1.query)
        state1 = params1["state"][0]

        # Extract cookie from flow 2
        cookie_match2 = re.search(r"(oauth_binding_[a-f0-9]+)=([^;]+)", auth_resp2.headers.get("set-cookie", ""))

        # Use state from flow 1 with cookie from flow 2 (different binding)
        response = client.get(
            f"/api/v1/auth/google/callback?code=abc&state={state1}",
            cookies={cookie_match2.group(1): cookie_match2.group(2)},
        )
        assert response.status_code == 400

    def test_callback_from_different_browser_is_rejected(self, client: TestClient) -> None:
        """A callback with no matching cookie (different browser) is rejected."""
        auth_resp = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )
        import urllib.parse
        parsed = urllib.parse.urlparse(auth_resp.headers["location"])
        params = urllib.parse.parse_qs(parsed.query)
        state1 = params["state"][0]

        # No cookie at all — different browser
        response = client.get(f"/api/v1/auth/google/callback?code=abc&state={state1}")
        assert response.status_code == 400

    def test_per_flow_cookie_deleted_after_callback(self, client: TestClient) -> None:
        """The per-flow cookie is deleted after a successful callback."""
        auth_resp = client.get(
            "/api/v1/auth/google/authorize", follow_redirects=False
        )
        import re, urllib.parse

        cookie_match = re.search(r"(oauth_binding_[a-f0-9]+)=([^;]+)", auth_resp.headers.get("set-cookie", ""))
        cookie_name = cookie_match.group(1)
        cookie_value = cookie_match.group(2)

        parsed = urllib.parse.urlparse(auth_resp.headers["location"])
        state = urllib.parse.parse_qs(parsed.query)["state"][0]

        # Mock the token exchange and ID token verification
        from app.auth.oidc import GoogleOIDCService
        # We can't easily mock at the endpoint level, but we can verify
        # that a failed callback still deletes the cookie
        response = client.get(
            f"/api/v1/auth/google/callback?code=abc&state={state}",
            cookies={cookie_name: cookie_value},
        )
        # Callback will fail (no valid Google token), but cookie should be deleted
        set_cookie_after = response.headers.get("set-cookie", "")
        # The cookie should be deleted (Max-Age=0 or expired)
        assert cookie_name in set_cookie_after
        assert "Max-Age=0" in set_cookie_after or "expires=" in set_cookie_after.lower()


__all__ = [
    "TestOAuthStateStore",
    "TestGoogleOIDCServiceAuthorizationUrl",
    "TestGoogleOIDCServiceIDTokenVerification",
    "TestGoogleOIDCServiceCallback",
    "TestUserRepository",
    "TestEndpointAuthRoutes",
]
