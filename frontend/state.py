"""Session-state management for the Autobot Streamlit frontend.

Centralizes session-state key names and initialization so that
user-specific information is never stored in module-level mutable state.
Each Streamlit browser session gets its own isolated :attr:`st.session_state`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, cast

import streamlit as st

# Session-state keys reserved for current and future milestones.
_ACCESS_TOKEN_KEY = "access_token"
_CURRENT_USER_KEY = "current_user"
_AUTHENTICATED_KEY = "authenticated"
_CONVERSATION_ID_KEY = "conversation_id"
_MESSAGES_KEY = "messages"
_CHAT_IDEMPOTENCY_KEY = "chat_idempotency_key"
_CHAT_PENDING_MESSAGE_KEY = "chat_pending_message"
_HISTORY_LOADED_CONVERSATION_KEY = "history_loaded_conversation_id"

# Approval state keys.
_PENDING_APPROVALS_KEY = "pending_approvals"
_CURRENT_APPROVAL_KEY = "current_approval"
_APPROVAL_ACTION_RESULTS_KEY = "approval_action_results"

# Token lifecycle metadata keys.
_TOKEN_RECEIVED_AT_KEY = "token_received_at"
_TOKEN_EXPIRES_AT_KEY = "token_expires_at"

# Keys that should be cleared on logout.
_LOGOUT_KEYS = (
    _ACCESS_TOKEN_KEY,
    _CURRENT_USER_KEY,
    _AUTHENTICATED_KEY,
    _CONVERSATION_ID_KEY,
    _MESSAGES_KEY,
    _CHAT_IDEMPOTENCY_KEY,
    _CHAT_PENDING_MESSAGE_KEY,
    _HISTORY_LOADED_CONVERSATION_KEY,
    _PENDING_APPROVALS_KEY,
    _CURRENT_APPROVAL_KEY,
    _APPROVAL_ACTION_RESULTS_KEY,
    _TOKEN_RECEIVED_AT_KEY,
    _TOKEN_EXPIRES_AT_KEY,
)


def initialize_session_state() -> None:
    """Initialize reserved session-state keys if not already present.

    Safe to call on every Streamlit rerun: existing values are never
    overwritten.
    """
    defaults: dict[str, Any] = {
        _ACCESS_TOKEN_KEY: None,
        _CURRENT_USER_KEY: None,
        _AUTHENTICATED_KEY: False,
        _CONVERSATION_ID_KEY: None,
        _MESSAGES_KEY: [],
        _CHAT_IDEMPOTENCY_KEY: None,
        _CHAT_PENDING_MESSAGE_KEY: None,
        _HISTORY_LOADED_CONVERSATION_KEY: None,
        _PENDING_APPROVALS_KEY: [],
        _CURRENT_APPROVAL_KEY: None,
        _APPROVAL_ACTION_RESULTS_KEY: {},
        _TOKEN_RECEIVED_AT_KEY: None,
        _TOKEN_EXPIRES_AT_KEY: None,
    }
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def get_access_token() -> str | None:
    """Return the current access token, or None if not authenticated."""
    return st.session_state.get(_ACCESS_TOKEN_KEY)


def set_access_token(token: str | None) -> None:
    """Store the access token in session state."""
    st.session_state[_ACCESS_TOKEN_KEY] = token
    st.session_state[_AUTHENTICATED_KEY] = bool(token)


def get_current_user() -> dict[str, Any] | None:
    """Return the current user profile, or None if not authenticated."""
    return st.session_state.get(_CURRENT_USER_KEY)


def set_current_user(user: dict[str, Any] | None) -> None:
    """Store the current user profile in session state."""
    st.session_state[_CURRENT_USER_KEY] = user


def is_authenticated() -> bool:
    """Return True if the user is currently authenticated."""
    return bool(st.session_state.get(_AUTHENTICATED_KEY))


def get_conversation_id() -> str | None:
    """Return the current conversation ID, or None."""
    return st.session_state.get(_CONVERSATION_ID_KEY)


def set_conversation_id(conversation_id: str | None) -> None:
    """Store the current conversation ID in session state."""
    st.session_state[_CONVERSATION_ID_KEY] = conversation_id


def get_chat_submission() -> tuple[str | None, str | None]:
    """Return the pending logical chat message and its idempotency key."""
    return (
        st.session_state.get(_CHAT_PENDING_MESSAGE_KEY),
        st.session_state.get(_CHAT_IDEMPOTENCY_KEY),
    )


def set_chat_submission(message: str, idempotency_key: str) -> None:
    """Persist a logical chat submission so ambiguous retries reuse its key."""
    st.session_state[_CHAT_PENDING_MESSAGE_KEY] = message
    st.session_state[_CHAT_IDEMPOTENCY_KEY] = idempotency_key


def clear_chat_submission() -> None:
    """Clear a chat submission after the backend returns a definitive response."""
    st.session_state[_CHAT_PENDING_MESSAGE_KEY] = None
    st.session_state[_CHAT_IDEMPOTENCY_KEY] = None


def get_history_loaded_conversation_id() -> str | None:
    """Return the conversation ID whose persisted history was last loaded."""
    return st.session_state.get(_HISTORY_LOADED_CONVERSATION_KEY)


def set_history_loaded_conversation_id(conversation_id: str | None) -> None:
    """Mark a conversation's persisted history as loaded."""
    st.session_state[_HISTORY_LOADED_CONVERSATION_KEY] = conversation_id


def get_messages() -> list[dict[str, Any]]:
    """Return the conversation message history."""
    return cast("list[dict[str, Any]]", st.session_state.get(_MESSAGES_KEY, []))


def replace_messages(messages: list[dict[str, Any]]) -> None:
    """Replace local transcript with backend-authoritative history."""
    st.session_state[_MESSAGES_KEY] = list(messages)


def append_message(message: dict[str, Any]) -> None:
    """Append a message to the conversation history."""
    messages = st.session_state.get(_MESSAGES_KEY, [])
    messages.append(message)
    st.session_state[_MESSAGES_KEY] = messages


def clear_session() -> None:
    """Clear all user-specific session state (logout equivalent)."""
    for key in _LOGOUT_KEYS:
        if key in st.session_state:
            del st.session_state[key]
    # Re-initialize defaults so downstream reads do not KeyError.
    initialize_session_state()


def get_token_received_at() -> datetime | None:
    """Return the UTC datetime when the access token was received."""
    value = st.session_state.get(_TOKEN_RECEIVED_AT_KEY)
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def set_token_received_at(received_at: datetime | None) -> None:
    """Store the UTC datetime when the access token was received."""
    st.session_state[_TOKEN_RECEIVED_AT_KEY] = (
        received_at.isoformat() if received_at is not None else None
    )


def get_token_expires_at() -> datetime | None:
    """Return the UTC datetime when the access token is expected to expire."""
    value = st.session_state.get(_TOKEN_EXPIRES_AT_KEY)
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def set_token_expires_at(expires_at: datetime | None) -> None:
    """Store the UTC datetime when the access token is expected to expire."""
    st.session_state[_TOKEN_EXPIRES_AT_KEY] = (
        expires_at.isoformat() if expires_at is not None else None
    )


def is_token_expired() -> bool:
    """Return True if the current token is expected to have expired.

    Uses the backend-provided expires_in window stored at login time.
    Does not contact the backend; the backend remains authoritative for
    actual token validity.
    """
    expires_at = get_token_expires_at()
    if expires_at is None:
        return True
    now = datetime.now(timezone.utc)  # noqa: UP017
    return now >= expires_at


def get_pending_approvals() -> list[dict[str, Any]]:
    """Return pending approval requests from session state."""
    return cast("list[dict[str, Any]]", st.session_state.get(_PENDING_APPROVALS_KEY, []))


def set_pending_approvals(approvals: list[dict[str, Any]]) -> None:
    """Store pending approval requests in session state."""
    st.session_state[_PENDING_APPROVALS_KEY] = approvals


def get_approval_action_results() -> dict[str, dict[str, Any]]:
    """Return action outcomes keyed by approval ID for rerun-safe rendering."""
    return cast(
        "dict[str, dict[str, Any]]",
        st.session_state.get(_APPROVAL_ACTION_RESULTS_KEY, {}),
    )


def set_approval_action_result(approval_id: str, result: dict[str, Any]) -> None:
    """Persist an approval action outcome across Streamlit reruns.

    Keep only the most recent 20 outcomes to bound per-session state.
    """
    results = dict(get_approval_action_results())
    results.pop(approval_id, None)
    results[approval_id] = dict(result)
    while len(results) > 20:
        results.pop(next(iter(results)))
    st.session_state[_APPROVAL_ACTION_RESULTS_KEY] = results


def get_current_approval() -> dict[str, Any] | None:
    """Return the currently selected approval request, or None."""
    return st.session_state.get(_CURRENT_APPROVAL_KEY)


def set_current_approval(approval: dict[str, Any] | None) -> None:
    """Store the currently selected approval request in session state."""
    st.session_state[_CURRENT_APPROVAL_KEY] = approval


__all__ = [
    "initialize_session_state",
    "get_access_token",
    "set_access_token",
    "get_current_user",
    "set_current_user",
    "is_authenticated",
    "get_conversation_id",
    "set_conversation_id",
    "get_messages",
    "get_chat_submission",
    "set_chat_submission",
    "clear_chat_submission",
    "get_history_loaded_conversation_id",
    "set_history_loaded_conversation_id",
    "append_message",
    "replace_messages",
    "clear_session",
    "get_token_received_at",
    "set_token_received_at",
    "get_token_expires_at",
    "set_token_expires_at",
    "is_token_expired",
    "get_pending_approvals",
    "set_pending_approvals",
    "get_approval_action_results",
    "set_approval_action_result",
    "get_current_approval",
    "set_current_approval",
]
