"""Authentication and authorization package for Autobot."""

from app.auth.dependency import (
    AuthenticationError,
    User,
    create_access_token,
    create_user_access_token,
    get_current_user,
    verify_access_token,
)

__all__ = [
    "AuthenticationError",
    "User",
    "create_access_token",
    "create_user_access_token",
    "get_current_user",
    "verify_access_token",
]
