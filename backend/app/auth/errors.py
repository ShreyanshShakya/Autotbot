"""Authentication-related exceptions for Autobot."""

from typing import Any

from fastapi import HTTPException, status


class AuthenticationError(HTTPException):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, detail: str, headers: dict[str, Any] | None = None) -> None:
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers=headers or {"WWW-Authenticate": 'Bearer realm="autobot"'},
        )


__all__ = ["AuthenticationError"]
