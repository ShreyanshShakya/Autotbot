"""Credential encryption for Google Workspace integrations.

Uses Fernet symmetric authenticated encryption (AES-128 in CBC mode with
HMAC-SHA256) from the cryptography library to encrypt OAuth credential
payloads at rest. Never reuses the JWT signing secret as the encryption key.
"""

from __future__ import annotations

from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import Settings
from app.integrations.google.exceptions import GoogleCredentialsError


class CredentialEncryptionKeyError(GoogleCredentialsError):
    """Raised when the credential encryption key is missing or invalid."""


class GoogleCredentialManager:
    """Encrypt and decrypt Google OAuth credentials at rest.

    Uses Fernet authenticated encryption. The encryption key must be a
    URL-safe base64-encoded 32-byte key. The key is validated on
    construction and must not be the insecure development default.
    """

    _INSECURE_DEFAULT_KEY = "dev-insecure-encryption-key-change-me"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._fernet: Fernet | None = None
        self._initialize_fernet()

    def _initialize_fernet(self) -> None:
        """Initialize the Fernet instance from the configured encryption key."""
        key = self._settings.google_credential_encryption_key
        if not key or not key.strip():
            raise CredentialEncryptionKeyError(
                "GOOGLE_CREDENTIAL_ENCRYPTION_KEY must be set to encrypt "
                "Google credentials at rest"
            )
        if key == self._INSECURE_DEFAULT_KEY:
            raise CredentialEncryptionKeyError(
                "Refusing to use the default insecure encryption key. Set "
                "AUTOBOT_GOOGLE_CREDENTIAL_ENCRYPTION_KEY to a strong, "
                "random value."
            )
        try:
            self._fernet = Fernet(key.encode("utf-8"))
        except (ValueError, TypeError) as exc:
            raise CredentialEncryptionKeyError(
                "GOOGLE_CREDENTIAL_ENCRYPTION_KEY must be a URL-safe " "base64-encoded 32-byte key"
            ) from exc

    def encrypt(self, credentials: dict[str, Any]) -> str:
        """Encrypt a credentials dictionary and return a Fernet token string.

        Raises:
            CredentialEncryptionKeyError: If the encryption key is not configured.
            GoogleCredentialsError: If the credentials are not JSON-serializable.
        """
        if self._fernet is None:
            raise CredentialEncryptionKeyError("Encryption key is not initialized")
        import json

        try:
            plaintext = json.dumps(credentials, sort_keys=True).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise GoogleCredentialsError("Credentials are not JSON-serializable") from exc
        return self._fernet.encrypt(plaintext).decode("utf-8")

    def decrypt(self, token: str) -> dict[str, Any]:
        """Decrypt a Fernet token string and return the credentials dictionary.

        Raises:
            CredentialEncryptionKeyError: If the encryption key is not configured.
            GoogleCredentialsError: If the token is invalid, expired, or
                the decrypted payload is not a JSON object.
        """
        if self._fernet is None:
            raise CredentialEncryptionKeyError("Encryption key is not initialized")
        import json

        try:
            plaintext = self._fernet.decrypt(token.encode("utf-8"))
        except InvalidToken as exc:
            raise GoogleCredentialsError(
                "Stored credential token is invalid or has been tampered with"
            ) from exc
        try:
            credentials = json.loads(plaintext.decode("utf-8"))
        except (TypeError, ValueError, UnicodeDecodeError) as exc:
            raise GoogleCredentialsError("Decrypted credential payload is not valid JSON") from exc
        if not isinstance(credentials, dict):
            raise GoogleCredentialsError("Decrypted credential payload is not a JSON object")
        return credentials

    def is_configured(self) -> bool:
        """Return whether the encryption key is configured and valid."""
        return self._fernet is not None


__all__ = [
    "CredentialEncryptionKeyError",
    "GoogleCredentialManager",
]
