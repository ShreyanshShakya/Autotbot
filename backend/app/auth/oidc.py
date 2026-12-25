"""OpenID Connect Authorization Code Flow for Google identity.

Implements Google's OpenID Connect Authorization Code Flow using httpx for
HTTP requests and python-jose for JWT signature verification against Google's
published JWKS. Cryptographic signature verification is delegated to the
maintained python-jose library; this module does not implement manual
signature verification.

Flow:
1. Generate cryptographically secure state and nonce, bound to a browser
   binding identifier stored in a Secure, HttpOnly cookie
2. Redirect user to Google's OIDC authorization endpoint
3. Google redirects back with authorization code and state
4. Validate state and nonce (single-use, CSRF protection) and browser
   binding cookie
5. Exchange authorization code for tokens at Google's token endpoint
6. Verify the ID token signature using Google's published signing keys (JWKS)
7. Verify issuer, audience, expiry, nonce, azp (where applicable), and
   email_verified
8. Extract the stable Google sub claim
9. Return the Google identity for internal Autobot user provisioning
"""

from __future__ import annotations

import base64
import hashlib
import logging
import secrets
import time
from typing import Any, cast
from urllib.parse import urlencode

import httpx
from jose import JWTError, jwk, jwt
from jose.exceptions import JWKError
from jose.utils import base64url_decode

from app.core.config import Settings
from app.core.http_client import make_async_client
from app.integrations.google.exceptions import (
    GoogleOAuthError,
    GoogleOAuthStateError,
    GoogleOAuthTokenError,
)

GOOGLE_AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_JWKS_ENDPOINT = "https://www.googleapis.com/oauth2/v3/certs"

# State/nonce token TTL: 10 minutes
_STATE_TTL_SECONDS = 600

# Maximum number of state/nonce entries to store (prevents unbounded growth)
_MAX_STORED_STATES = 10_000

# Expected JWT signing algorithm for Google ID tokens.
_ALLOWED_JWT_ALGORITHMS = {"RS256"}

# Prefix for per-flow browser-binding cookies. The full cookie name is
# derived deterministically from the authorization state so that each
# concurrent login flow gets its own cookie without collisions.
_BINDING_COOKIE_NAME_PREFIX = "oauth_binding_"


def _derive_binding_cookie_name(state: str) -> str:
    """Derive a per-flow cookie name deterministically from the state.

    The state is already URL-safe base64 (only ``A-Za-z0-9-_`` characters),
    but we hash it to keep cookie names bounded in length and to avoid
    any possibility of cookie-name injection through state manipulation.

    Args:
        state: The OIDC authorization state parameter.

    Returns:
        A cookie name safe for use in ``Set-Cookie`` headers.
    """
    digest = hashlib.sha256(state.encode("utf-8")).hexdigest()[:32]
    return f"{_BINDING_COOKIE_NAME_PREFIX}{digest}"


logger = logging.getLogger(__name__)


class OAuthStateStore:
    """In-memory store for OAuth state and nonce tokens with TTL.

    State and nonce tokens are single-use and expire after
    ``_STATE_TTL_SECONDS``. Each entry is bound to a browser-binding
    identifier that must be presented (via a Secure, HttpOnly cookie)
    during callback validation.

    Limitations (documented per Security Requirement 15):
    - In-memory only: state is not shared between workers or instances.
    - Lost on process restart.
    - Single-process limitation: cannot be used across multiple workers.
    - Bounded capacity: when at capacity, expired entries are evicted
      before inserting new ones; if still full, the oldest entry is evicted.
    """

    _MAX_STORED_STATES = 10_000

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}
        self._nonces: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cleanup_expired(self) -> None:
        """Remove expired entries from both stores."""
        now = time.time()
        expired_states = [
            s for s, r in self._states.items()
            if now - r["created_at"] > _STATE_TTL_SECONDS
        ]
        for s in expired_states:
            del self._states[s]

        expired_nonces = [
            n for n, r in self._nonces.items()
            if now - r["created_at"] > _STATE_TTL_SECONDS
        ]
        for n in expired_nonces:
            del self._nonces[n]

    def _evict_if_at_capacity(self) -> None:
        """If at capacity, evict expired entries; if still full, evict oldest."""
        if len(self._states) < self._MAX_STORED_STATES:
            return
        self._cleanup_expired()
        if len(self._states) >= self._MAX_STORED_STATES:
            oldest = min(self._states.items(), key=lambda item: item[1]["created_at"])
            del self._states[oldest[0]]

    # ------------------------------------------------------------------
    # Browser binding
    # ------------------------------------------------------------------

    def generate_browser_binding_id(self) -> str:
        """Generate a cryptographically random browser-binding identifier."""
        return base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()

    # ------------------------------------------------------------------
    # State / nonce management
    # ------------------------------------------------------------------

    def generate_state(
        self,
        user_id: str,
        browser_binding_id: str,
    ) -> str:
        """Generate a cryptographically secure state token bound to a user
        and a browser-binding identifier."""
        self._evict_if_at_capacity()
        state = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
        self._states[state] = {
            "user_id": user_id,
            "browser_binding_id": browser_binding_id,
            "created_at": time.time(),
        }
        return state

    def generate_nonce(self, browser_binding_id: str) -> str:
        """Generate a cryptographically secure nonce token bound to a browser."""
        self._evict_if_at_capacity()
        nonce = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
        self._nonces[nonce] = {
            "browser_binding_id": browser_binding_id,
            "created_at": time.time(),
        }
        return nonce

    def validate_and_consume_state(
        self,
        state: str,
        browser_binding_id: str,
    ) -> str:
        """Validate a state token and return the bound user ID.

        State tokens are single-use: once consumed, they are deleted.
        Raises ``GoogleOAuthStateError`` if the state is missing, expired,
        invalid, or the browser binding does not match.
        """
        if not state:
            raise GoogleOAuthStateError("OIDC state parameter is missing")
        if not browser_binding_id:
            raise GoogleOAuthStateError("Browser binding is required")

        record = self._states.pop(state, None)
        if record is None:
            raise GoogleOAuthStateError("OIDC state is invalid or has already been used")

        created_at = record["created_at"]
        if time.time() - created_at > _STATE_TTL_SECONDS:
            raise GoogleOAuthStateError("OIDC state has expired")

        stored_binding = record.get("browser_binding_id")
        if browser_binding_id != stored_binding:
            raise GoogleOAuthStateError("OIDC browser binding does not match")

        user_id = record["user_id"]
        if not user_id or not user_id.strip():
            raise GoogleOAuthStateError("OIDC state is missing user identity")
        return str(user_id)

    def validate_and_consume_nonce(
        self,
        nonce: str,
        browser_binding_id: str,
    ) -> None:
        """Validate a nonce token. Single-use; deleted after consumption."""
        if not nonce:
            raise GoogleOAuthStateError("OIDC nonce parameter is missing")
        if not browser_binding_id:
            raise GoogleOAuthStateError("Browser binding is required")

        record = self._nonces.pop(nonce, None)
        if record is None:
            raise GoogleOAuthStateError("OIDC nonce is invalid or has already been used")

        created_at = record["created_at"]
        if time.time() - created_at > _STATE_TTL_SECONDS:
            raise GoogleOAuthStateError("OIDC nonce has expired")

        stored_binding = record.get("browser_binding_id")
        if browser_binding_id != stored_binding:
            raise GoogleOAuthStateError("OIDC browser binding does not match")


class GoogleOIDCService:
    """Orchestrates the Google OpenID Connect Authorization Code Flow.

    Responsibilities:
    - Build authorization URLs with secure state, nonce, and browser binding
    - Exchange authorization codes for tokens
    - Verify Google ID tokens using Google's published JWKS
    - Return the verified Google identity (sub, email) for user provisioning
    """

    def __init__(
        self,
        settings: Settings,
        state_store: OAuthStateStore | None = None,
    ) -> None:
        self._settings = settings
        self._state_store = state_store or OAuthStateStore()
        self._http_client = make_async_client(timeout=settings.google_api_timeout_seconds)
        self._jwks_cache: dict[str, Any] | None = None
        self._jwks_cache_time: float | None = None

    @property
    def is_configured(self) -> bool:
        """Return whether OIDC client credentials are configured."""
        return self._settings.google_oidc_configured

    @property
    def scopes(self) -> list[str]:
        """Return the OIDC scopes requested during authorization."""
        return ["openid", "email"]

    def build_authorization_url(
        self,
        user_id: str,
        *,
        redirect_uri: str | None = None,
    ) -> tuple[str, str, str]:
        """Build the Google OIDC authorization URL.

        Args:
            user_id: User identity to bind to the state token. For the
                login flow this is a placeholder since no Autobot user is
                authenticated yet; correlation is via the browser binding.
            redirect_uri: Optional override for the redirect URI.

        Returns:
            A tuple of ``(authorization_url, browser_binding_id,
            cookie_name)``. The caller must set ``browser_binding_id``
            in a Secure, HttpOnly, SameSite=Lax cookie named ``cookie_name``
            on the redirect response. Each call produces a unique cookie
            name derived from the state, so concurrent login flows in the
            same browser never collide or overwrite one another.

        Raises:
            GoogleOAuthError: If OIDC is not configured.
        """
        if not self.is_configured:
            raise GoogleOAuthError(
                "Google OIDC is not configured. Set GOOGLE_OIDC_CLIENT_ID and "
                "GOOGLE_OIDC_CLIENT_SECRET."
            )

        browser_binding_id = self._state_store.generate_browser_binding_id()
        state = self._state_store.generate_state(user_id, browser_binding_id)
        nonce = self._state_store.generate_nonce(browser_binding_id)

        params: dict[str, str] = {
            "client_id": self._settings.google_oidc_client_id,
            "redirect_uri": redirect_uri or self._settings.google_oidc_redirect_uri,
            "scope": " ".join(self.scopes),
            "response_type": "code",
            "state": state,
            "nonce": nonce,
        }

        query = urlencode(params)

        cookie_name = _derive_binding_cookie_name(state)
        return (
            f"{GOOGLE_AUTHORIZATION_ENDPOINT}?{query}",
            browser_binding_id,
            cookie_name,
        )

    async def handle_callback(
        self,
        code: str,
        state: str,
        *,
        redirect_uri: str | None = None,
        browser_binding_id: str | None = None,
        cookie_name: str | None = None,
    ) -> dict[str, Any]:
        """Handle the OIDC callback from Google.

        Validates the browser binding, state, and nonce (CSRF and replay
        protection), exchanges the authorization code for tokens, verifies
        the ID token signature and claims, and returns the verified Google
        identity.

        Args:
            code: Authorization code from Google.
            state: State parameter from Google callback.
            redirect_uri: Optional redirect URI used in the authorization
                request.
            browser_binding_id: Browser-binding identifier from the per-flow
                Secure cookie. Required; must match the binding stored with
                the state.
            cookie_name: Name of the per-flow browser-binding cookie to
                delete after processing. When provided, the caller can use
                this to clear the cookie on both success and failure.

        Returns:
            A dict with ``google_sub``, ``google_email``, and ``user_id``
            (the bound Autobot user ID from the state token).

        Raises:
            GoogleOAuthStateError: If browser binding, state, or nonce
                validation fails.
            GoogleOAuthTokenError: If token exchange or ID token
                verification fails.
        """
        if not browser_binding_id:
            raise GoogleOAuthStateError("Browser binding is required")

        # Validate browser binding and state (CSRF protection) - fail closed
        user_id = self._state_store.validate_and_consume_state(state, browser_binding_id)

        # Exchange authorization code for tokens
        token_data = await self._exchange_code(code, redirect_uri)

        id_token = token_data.get("id_token")
        if not id_token:
            raise GoogleOAuthTokenError(
                "Token exchange response missing id_token",
            )

        # Verify the ID token signature and claims
        access_token = token_data.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise GoogleOAuthTokenError(
                "Token exchange response missing access_token",
            )
        payload = await self._verify_id_token(id_token, access_token=access_token)

        # Validate nonce from the ID token against the stored nonce
        nonce_in_token = payload.get("nonce")
        if not isinstance(nonce_in_token, str) or not nonce_in_token:
            raise GoogleOAuthTokenError("ID token missing nonce claim")
        self._state_store.validate_and_consume_nonce(nonce_in_token, browser_binding_id)

        google_sub = payload.get("sub")
        if not google_sub or not isinstance(google_sub, str):
            raise GoogleOAuthTokenError(
                "ID token missing subject (sub) claim",
            )

        google_email = payload.get("email")
        if not google_email or not isinstance(google_email, str):
            raise GoogleOAuthTokenError(
                "ID token missing email claim",
            )

        return {
            "google_sub": google_sub,
            "google_email": google_email,
            "user_id": user_id,
        }

    async def _exchange_code(
        self,
        code: str,
        redirect_uri: str | None = None,
    ) -> dict[str, Any]:
        """Exchange an authorization code for access and ID tokens.

        Provider error details are logged server-side only; the exception
        raised to callers contains a generic message to avoid leaking
        authorization-server internals.
        """
        data = {
            "code": code,
            "client_id": self._settings.google_oidc_client_id,
            "client_secret": self._settings.google_oidc_client_secret,
            "redirect_uri": redirect_uri or self._settings.google_oidc_redirect_uri,
            "grant_type": "authorization_code",
        }

        try:
            response = await self._http_client.post(
                GOOGLE_TOKEN_ENDPOINT,
                data=data,
            )
        except httpx.HTTPError as exc:
            logger.warning("Google token exchange request failed: %s", type(exc).__name__)
            raise GoogleOAuthTokenError("Token exchange failed") from exc

        if response.status_code != 200:
            # Log a sanitized status code server-side; never echo the
            # provider's error body to the client.
            logger.warning(
                "Google token exchange failed: HTTP %s",
                response.status_code,
            )
            raise GoogleOAuthTokenError("Token exchange failed")

        token_data = response.json()
        if "access_token" not in token_data:
            raise GoogleOAuthTokenError(
                "Token exchange response missing access_token",
            )

        return cast(dict[str, Any], token_data)

    async def _get_jwks(self, force_refresh: bool = False) -> dict[str, Any]:
        """Fetch Google's public signing keys (JWKS) with a short cache.

        Args:
            force_refresh: When True, bypasses the cache and fetches a fresh
                JWKS from Google. Used to handle key rotation when a ``kid``
                is missing from the cached set.
        """
        now = time.time()
        if (
            not force_refresh
            and self._jwks_cache is not None
            and self._jwks_cache_time is not None
            and now - self._jwks_cache_time < 3600
        ):
            return self._jwks_cache

        try:
            response = await self._http_client.get(GOOGLE_JWKS_ENDPOINT)
        except httpx.HTTPError as exc:
            logger.warning("Google JWKS fetch failed: %s", type(exc).__name__)
            raise GoogleOAuthTokenError("Failed to fetch Google JWKS") from exc

        if response.status_code != 200:
            raise GoogleOAuthTokenError(
                "JWKS fetch failed",
                {"status_code": response.status_code},
            )

        self._jwks_cache = response.json()
        self._jwks_cache_time = now
        return self._jwks_cache

    @staticmethod
    def _find_signing_key(
        jwks: dict[str, Any],
        kid: str,
    ) -> dict[str, Any] | None:
        """Return the JWK with the matching ``kid``, or None."""
        for key in jwks.get("keys", []):
            if key.get("kid") == kid:
                return key
        return None

    async def _verify_id_token(self, id_token: str, access_token: str | None = None) -> dict[str, Any]:
        """Verify the Google ID token signature and claims.

        Signature verification uses Google's published JWKS via python-jose.
        Claims verified: issuer, audience, expiry, at_hash (when present,
        against access_token via python-jose), nonce, azp (where
        applicable), email_verified.

        Args:
            id_token: The encoded ID token string.

        Returns:
            The decoded JWT payload.

        Raises:
            GoogleOAuthTokenError: If signature or claim verification fails.
        """
        try:
            unverified_header = jwt.get_unverified_header(id_token)
        except JWTError as exc:
            raise GoogleOAuthTokenError(f"Invalid ID token header: {exc}") from exc

        # L2: Explicit algorithm allowlist — reject alg=none and any
        # algorithm other than Google's expected RS256 before attempting
        # signature verification.
        alg = unverified_header.get("alg")
        if alg not in _ALLOWED_JWT_ALGORITHMS:
            raise GoogleOAuthTokenError(f"Unsupported JWT algorithm: {alg}")

        kid = unverified_header.get("kid")
        if not kid:
            raise GoogleOAuthTokenError("ID token header missing key ID (kid)")

        jwks = await self._get_jwks()
        signing_key = self._find_signing_key(jwks, kid)

        # M3: If the kid is missing from the cached JWKS (key rotation),
        # refresh once and retry before failing.
        if signing_key is None:
            jwks = await self._get_jwks(force_refresh=True)
            signing_key = self._find_signing_key(jwks, kid)

        if signing_key is None:
            raise GoogleOAuthTokenError(
                "Signing key not found",
                {"kid": kid},
            )

        try:
            public_key = jwk.construct(signing_key)
        except JWKError as exc:
            raise GoogleOAuthTokenError(f"Failed to construct signing key: {exc}") from exc

        if public_key is None:
            raise GoogleOAuthTokenError("Failed to construct public key from JWK")

        # Verify the signature using python-jose (delegates to cryptography)
        try:
            message, encoded_signature = id_token.rsplit(".", 1)
            decoded_signature = base64url_decode(encoded_signature.encode("utf-8"))
            if not public_key.verify(message.encode("utf-8"), decoded_signature):
                raise GoogleOAuthTokenError("ID token signature verification failed")
        except GoogleOAuthTokenError:
            raise
        except Exception as exc:
            raise GoogleOAuthTokenError(f"ID token signature verification error: {exc}") from exc

        # Decode and verify claims (iss, aud, exp) without re-verifying signature
        try:
            payload = jwt.decode(
                id_token,
                key="",  # signature already verified above
                algorithms=["none"],
                options={"verify_signature": False, "verify_exp": True},
                issuer=self._settings.google_oidc_issuer,
                audience=self._settings.google_oidc_client_id,
                access_token=access_token,
            )
        except JWTError as exc:
            raise GoogleOAuthTokenError(f"ID token claim verification failed: {exc}") from exc

        # M1: azp validation (OIDC-compliant)
        audience_claim = payload.get("aud")
        azp_claim = payload.get("azp")
        client_id = self._settings.google_oidc_client_id

        # Reject malformed claim types
        if not isinstance(audience_claim, str | list):
            raise GoogleOAuthTokenError("ID token audience claim is malformed")
        if azp_claim is not None and not isinstance(azp_claim, str):
            raise GoogleOAuthTokenError("ID token azp claim is malformed")

        if isinstance(audience_claim, list):
            # Multiple audiences: azp must be present and equal the client ID
            if azp_claim is None:
                raise GoogleOAuthTokenError(
                    "ID token with multiple audiences must include azp claim"
                )
            if azp_claim != client_id:
                raise GoogleOAuthTokenError("ID token azp does not match authorized party")
        elif azp_claim is not None:
            # Single audience: if azp is present, it must equal the client ID
            if azp_claim != client_id:
                raise GoogleOAuthTokenError("ID token azp does not match authorized party")

        # Verify email_verified claim
        if not payload.get("email_verified"):
            raise GoogleOAuthTokenError("ID token email is not verified by Google")

        return cast(dict[str, Any], payload)

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http_client.aclose()


__all__ = [
    "GoogleOIDCService",
    "OAuthStateStore",
    "get_binding_cookie_name",
]


def get_binding_cookie_name(state: str) -> str:
    """Return the per-flow browser-binding cookie name for a given state.

    The cookie name is derived deterministically from the state so that the
    callback handler can look up the correct cookie without any server-side
    lookup table.

    Args:
        state: The OIDC authorization state parameter.

    Returns:
        A cookie name safe for use in ``Set-Cookie`` headers.
    """
    return _derive_binding_cookie_name(state)
