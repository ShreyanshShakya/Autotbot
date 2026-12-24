"""Autobot Streamlit frontend — authenticated chat and approval workspace.

The frontend communicates with the FastAPI backend through HTTP services.
The backend remains authoritative for authentication, conversation history,
approval ownership, lifecycle transitions, and execution outcomes. Google
Workspace connections are managed through authenticated backend endpoints.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import streamlit as st
from services.api_client import (
    APIAuthenticationError,
    APIClient,
    APIClientError,
    APIConnectionError,
    APITimeoutError,
)
from services.approval_service import ApprovalService, ApprovalServiceError
from services.auth_service import AuthService, LoginError, TokenVerificationError
from services.chat_service import ChatService, ChatServiceError
from services.google_service import GoogleWorkspaceService, GoogleWorkspaceServiceError
from state import (
    append_message,
    clear_chat_submission,
    clear_session,
    get_access_token,
    get_approval_action_results,
    get_chat_submission,
    get_conversation_id,
    get_current_user,
    get_history_loaded_conversation_id,
    get_messages,
    get_token_expires_at,
    initialize_session_state,
    is_authenticated,
    is_token_expired,
    replace_messages,
    set_access_token,
    set_approval_action_result,
    set_chat_submission,
    set_conversation_id,
    set_current_user,
    set_history_loaded_conversation_id,
    set_pending_approvals,
    set_token_expires_at,
    set_token_received_at,
)
from utils.config import AppConfig

PAGE_TITLE = "Autobot"
PAGE_ICON = "🤖"


def _render_sidebar(auth_service: AuthService) -> None:
    """Render the sidebar navigation and connectivity status."""
    with st.sidebar:
        st.title(PAGE_TITLE)
        st.caption("Secure AI Workspace Agent")

        st.divider()
        st.subheader("Navigation")
        st.page_link("streamlit_app.py", label="System Status", icon="📊")

        st.divider()
        st.subheader("Session")
        if is_authenticated():
            user = get_current_user() or {}
            st.success(f"Authenticated as {user.get('user_id', 'unknown')}")
            st.caption(f"Role: {user.get('role', 'user')}")
            expires_at = get_token_expires_at()
            if expires_at:
                st.caption(f"Token expires: {expires_at.isoformat()}")
            if st.button("Logout", use_container_width=True):
                try:
                    auth_service.logout(get_access_token())
                except APIClientError as exc:
                    st.warning(f"Server logout could not be confirmed: {exc}")
                finally:
                    clear_session()
                st.rerun()
        else:
            st.info("Not authenticated")

        st.divider()
        st.subheader("Backend")
        backend_url = st.text_input(
            "Backend URL",
            value=AppConfig.from_env().api_base_url,
            help="URL of the running Autobot FastAPI backend",
        )
        if st.button("Check Connectivity", use_container_width=True):
            _check_backend_connectivity(backend_url)


def _check_backend_connectivity(base_url: str) -> None:
    """Check backend connectivity and display the result."""
    try:
        client = APIClient(base_url=base_url, timeout_seconds=5.0)
        try:
            response = client.health()
            st.success(f"Backend reachable: {response.status_code}")
            st.json(response.json())
        finally:
            client.close()
    except APIConnectionError as exc:
        st.error(f"Cannot reach backend: {exc}")
    except APITimeoutError as exc:
        st.warning(f"Backend timed out: {exc}")
    except APIClientError as exc:
        st.error(f"Backend error: {exc}")


def _render_login_form(auth_service: AuthService) -> None:
    """Render the development-mode login form.

    This is the only entry point for authentication in M3.2. Production
    login is not supported.
    """
    st.title("🔐 Login")
    st.caption("Development authentication only")

    st.info("Sign in with your Google account to create a secure Autobot session.")
    google_authorize_url = f"{AppConfig.from_env().api_base_url}/api/v1/auth/google/authorize"
    st.link_button("Continue with Google", google_authorize_url, use_container_width=True)

    st.divider()
    st.caption("Local development fallback")
    st.warning(
        "Development login uses a caller-supplied user ID and is disabled by "
        "the backend outside development mode."
    )

    with st.form("login_form"):
        user_id = st.text_input(
            "User ID",
            placeholder="Enter your user ID",
            help="Development-only: any non-empty user ID is accepted",
        )
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        if not user_id or not user_id.strip():
            st.error("User ID is required")
            return

        with st.spinner("Authenticating..."):
            try:
                auth_result = auth_service.login(user_id.strip())
            except LoginError as exc:
                st.error(f"Login failed: {exc}")
                return
            except TokenVerificationError as exc:
                st.error(f"Login verification failed: {exc}")
                return
            except (APIConnectionError, APITimeoutError) as exc:
                st.error(f"Cannot reach backend: {exc}")
                return
            except APIClientError as exc:
                st.error(f"Login request failed: {exc}")
                return

        # Store the authenticated session.
        set_access_token(auth_result.access_token)
        set_current_user(
            {
                "user_id": auth_result.user_id,
                "active": auth_result.active,
                "role": auth_result.role,
            }
        )
        set_token_received_at(datetime.now(UTC))  # noqa: UP017
        set_token_expires_at(auth_result.expires_at)

        st.success(f"Logged in as {auth_result.user_id}")
        st.rerun()


def _render_auth_gate(auth_service: AuthService) -> str | None:
    """Render the login page when unauthenticated, or return None if authenticated."""
    if is_authenticated():
        # Check token expiration; if expired, clear the session.
        if is_token_expired():
            clear_session()
            st.warning("Your session has expired. Please log in again.")
            st.rerun()
        return None  # Authenticated: proceed to main shell

    _render_login_form(auth_service)
    return "login"  # Unauthenticated: stop here


def _render_authenticated_shell(client: APIClient) -> None:
    """Render the authenticated application shell."""
    user = get_current_user() or {}

    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.caption("Secure AI Workspace Agent — Streamlit Frontend (M3.3)")

    # Authenticated user header
    st.subheader("Authenticated Session")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("User ID", user.get("user_id", "unknown"))
    with col2:
        st.metric("Role", user.get("role", "user"))
    with col3:
        st.metric("Active", "Yes" if user.get("active") else "No")

    expires_at = get_token_expires_at()
    if expires_at:
        st.caption(f"Token expires: {expires_at.isoformat()}")

    st.divider()

    # Reuse the per-run API client created by main().
    chat_service = ChatService(
        client, chat_timeout_seconds=AppConfig.from_env().chat_timeout_seconds
    )
    approval_service = ApprovalService(client)

    # System status section
    st.subheader("System Status")
    try:
        response = client.health()
        st.success(f"Backend reachable (HTTP {response.status_code})")
        st.json(response.json())
    except APIAuthenticationError:
        # HTTP 401: session expired or invalid token. Clear session and
        # return to login.
        st.error("Session expired or invalid token. Please log in again.")
        clear_session()
        st.rerun()
    except APIConnectionError as exc:
        st.error(f"Cannot reach backend: {exc}")
    except APITimeoutError as exc:
        st.warning(f"Backend request timed out: {exc}")
    except APIClientError as exc:
        st.error(f"Backend returned an error: {exc}")

    st.divider()

    # Google Workspace connection management
    _render_google_workspace_panel(client)

    st.divider()

    # Chat interface
    _render_chat_interface(chat_service)

    st.divider()

    # Approval panel
    _render_approval_panel(approval_service)

    st.divider()
    st.caption(
        "Frontend communicates exclusively through the backend REST API. "
        "No direct database access. No secrets stored in this module."
    )


def _render_google_workspace_panel(client: APIClient) -> None:
    """Render owner-scoped Google Workspace connection management."""
    st.subheader("Google Workspace")
    st.caption(
        "Connect Gmail, Calendar, and Sheets. Read operations run directly; "
        "email drafts and calendar event creation require explicit approval."
    )
    service = GoogleWorkspaceService(client)
    token = get_access_token()
    if not token:
        st.info("Sign in to manage Google Workspace connections.")
        return

    try:
        connections = service.list_connections(token)
    except GoogleWorkspaceServiceError as exc:
        st.error(str(exc))
        return

    active_connections = [item for item in connections if item.status != "revoked"]
    if active_connections:
        st.session_state.pop("google_authorization_url", None)
        st.info(
            "One active Google Workspace account is supported at a time. "
            "Disconnect it before connecting a different account."
        )
    elif st.button("Connect Google Workspace", key="connect_google_workspace"):
        try:
            st.session_state["google_authorization_url"] = service.create_authorization_url(token)
        except GoogleWorkspaceServiceError as exc:
            st.error(str(exc))

    authorization_url = st.session_state.get("google_authorization_url")
    if authorization_url and not active_connections:
        st.link_button(
            "Continue to Google consent",
            authorization_url,
            help="The authorization request uses one-time state and PKCE protection.",
        )

    if not connections:
        st.caption("No Google Workspace account is connected.")
        return

    for connection in connections:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.write(connection.google_email)
                st.caption(f"Status: {connection.status}")
                st.caption(f"Granted scopes: {connection.granted_scopes or 'Unavailable'}")
                if connection.token_expiry:
                    st.caption(f"Access token expiry: {connection.token_expiry}")
            with right:
                if connection.status != "revoked" and st.button(
                    "Disconnect",
                    key=f"disconnect_google_{connection.connection_id}",
                ):
                    try:
                        service.disconnect(connection.connection_id, token)
                        st.session_state.pop("google_authorization_url", None)
                        st.success("Google account disconnected.")
                        st.rerun()
                    except GoogleWorkspaceServiceError as exc:
                        st.error(str(exc))


def _render_chat_interface(chat_service: ChatService) -> None:
    """Render the chat interface for authenticated users.

    Displays existing conversation messages and provides a chat input
    for sending new messages to the backend. Handles message submission,
    conversation ID tracking, and error display.
    """
    st.subheader("Chat")

    # Rehydrate an empty local transcript from the backend's persisted
    # conversation. This also supports a restored conversation ID in session.
    conversation_id = get_conversation_id()
    if (
        conversation_id
        and get_history_loaded_conversation_id() != conversation_id
        and not get_messages()
    ):
        try:
            history = chat_service.get_conversation(
                conversation_id, bearer_token=get_access_token()
            )
            replace_messages(
                [
                    {
                        "role": item.role,
                        "content": item.content,
                        "tool_calls": item.tool_calls,
                        "tool_call_id": item.tool_call_id,
                        "created_at": item.created_at,
                    }
                    for item in history
                ]
            )
            set_history_loaded_conversation_id(conversation_id)
        except APIAuthenticationError:
            st.error("Session expired. Please log in again.")
            clear_session()
            st.rerun()
            return
        except ChatServiceError as exc:
            st.error(f"Failed to restore conversation history: {exc}")

    # Display existing conversation messages
    messages = get_messages()
    if messages:
        for message in messages:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            with st.chat_message(role):
                st.write(content)
    else:
        st.caption("No conversation yet. Send a message to start.")

    st.divider()

    # Safe recovery for an ambiguous prior submission: one click retries
    # the exact pending message with its original idempotency key, so the
    # backend replays/deduplicates instead of duplicating an action.
    pending_message, pending_key = get_chat_submission()
    retry_prompt = None
    if pending_message and pending_key:
        st.warning(
            "A previous chat submission has an unresolved outcome. "
            "Retry it to confirm the result before sending a different message."
        )
        if st.button("Retry pending message"):
            retry_prompt = pending_message

    # Chat input
    prompt = st.chat_input("Type a message...") or retry_prompt

    if prompt:
        if not prompt or not prompt.strip():
            st.error("Message cannot be empty.")
            return

        conversation_id = get_conversation_id()
        pending_message, pending_key = get_chat_submission()
        if pending_message and pending_key and pending_message != prompt.strip():
            st.error(
                "A previous chat submission has an unresolved outcome. "
                "Retry that exact message first; sending a different message "
                "could duplicate an external action."
            )
            return
        if pending_message == prompt.strip() and pending_key:
            idempotency_key = pending_key
        else:
            idempotency_key = str(uuid.uuid4())
            set_chat_submission(prompt.strip(), idempotency_key)

        with st.spinner("Sending message..."):
            try:
                result = chat_service.submit_message(
                    prompt.strip(),
                    conversation_id=conversation_id,
                    bearer_token=get_access_token(),
                    idempotency_key=idempotency_key,
                )
            except APIAuthenticationError:
                st.error("Session expired or invalid token. Please log in again.")
                clear_session()
                st.rerun()
                return
            except ChatServiceError as exc:
                if getattr(exc, "outcome_known", False):
                    # Backend definitively rejected it; nothing was processed.
                    clear_chat_submission()
                    st.error(f"Failed to send message: {exc}")
                else:
                    st.error(
                        f"Failed to send message: {exc}. The outcome is "
                        "unresolved, so use 'Retry pending message' to "
                        "confirm it safely with the same idempotency key."
                    )
                return

        # A successful response resolves this logical submission; the next
        # user message receives a fresh idempotency key.
        clear_chat_submission()

        # Store the conversation ID for subsequent messages
        if result.conversation_id:
            set_conversation_id(result.conversation_id)

        # Append user message and assistant response to session state
        append_message({"role": "user", "content": prompt.strip()})
        if result.message:
            append_message({"role": "assistant", "content": result.message})

        if result.error:
            st.warning(f"Agent note: {result.error}")

        # Store pending approvals from the chat response so they can be
        # acted upon in the approval panel below.
        pending_actions = result.pending_actions or []
        set_pending_approvals(pending_actions)

        st.rerun()


def _render_approval_panel(approval_service: ApprovalService) -> None:
    """Render the approval panel for pending approval requests.

    Displays pending approvals from the backend, allows the user to approve
    or reject each one, and shows execution results for completed actions.
    """
    st.subheader("Pending Approvals")

    try:
        pending_approvals = approval_service.list_pending(bearer_token=get_access_token())
    except APIAuthenticationError:
        st.error("Session expired or invalid token. Please log in again.")
        clear_session()
        st.rerun()
        return
    except ApprovalServiceError as exc:
        st.error(f"Failed to load pending approvals: {exc}")
        return

    _render_approval_action_results(approval_service)

    if not pending_approvals:
        st.caption("No pending approvals.")
        return

    st.caption(f"{len(pending_approvals)} pending approval(s)")

    for approval in pending_approvals:
        approval_id = approval.approval_id
        tool_name = approval.tool_name
        status = approval.status

        with st.container():
            st.divider()
            st.subheader(f"Tool: {tool_name}")
            st.caption(f"Approval ID: {approval_id}")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Status", status.title())
            with col2:
                st.metric("Created At", approval.created_at or "—")

            if approval.arguments:
                with st.expander("View arguments"):
                    st.json(approval.arguments)

            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button(
                    "Approve",
                    key=f"approve_{approval_id}",
                    use_container_width=True,
                    disabled=approval.status != "pending",
                ):
                    try:
                        action = approval_service.approve(
                            approval_id, bearer_token=get_access_token()
                        )
                        set_approval_action_result(
                            approval_id,
                            {"action": "approve", "status": action.status},
                        )
                        st.rerun()
                    except APIAuthenticationError:
                        st.error("Session expired. Please log in again.")
                        clear_session()
                        st.rerun()
                    except ApprovalServiceError as exc:
                        st.error(f"Failed to approve: {exc}")

            with col2:
                if st.button(
                    "Reject",
                    key=f"reject_{approval_id}",
                    use_container_width=True,
                    disabled=approval.status != "pending",
                ):
                    try:
                        action = approval_service.reject(
                            approval_id, bearer_token=get_access_token()
                        )
                        set_approval_action_result(
                            approval_id,
                            {"action": "reject", "status": action.status},
                        )
                        st.rerun()
                    except APIAuthenticationError:
                        st.error("Session expired. Please log in again.")
                        clear_session()
                        st.rerun()
                    except ApprovalServiceError as exc:
                        st.error(f"Failed to reject: {exc}")

            with col3:
                if st.button(
                    "Execute",
                    key=f"execute_{approval_id}",
                    use_container_width=True,
                    disabled=approval.status != "approved",
                ):
                    try:
                        action = approval_service.execute(
                            approval_id, bearer_token=get_access_token()
                        )
                        set_approval_action_result(
                            approval_id,
                            {
                                "action": "execute",
                                "status": action.status,
                                "execution_result": action.execution_result,
                                "execution_error": action.execution_error,
                                "reconciliation_notes": action.reconciliation_notes,
                                "executed_at": action.executed_at,
                            },
                        )
                        st.rerun()
                    except APIAuthenticationError:
                        st.error("Session expired. Please log in again.")
                        clear_session()
                        st.rerun()
                    except ApprovalServiceError as exc:
                        st.error(f"Failed to execute: {exc}")


def _render_approval_action_results(
    approval_service: ApprovalService | None = None,
) -> None:
    """Render persisted approval outcomes after Streamlit reruns."""
    results = get_approval_action_results()
    if not results:
        return

    st.subheader("Recent Approval Actions")
    for approval_id, result in results.items():
        action = result.get("action", "action")
        status = str(result.get("status", "unknown"))
        st.caption(f"{action.title()} — {approval_id}: {status}")

        if action == "execute":
            if status == "completed":
                st.success(f"Execution completed for {approval_id}.")
                execution_result = result.get("execution_result")
                if execution_result is not None:
                    with st.expander(f"Execution result — {approval_id}"):
                        st.json(execution_result)
            elif status == "requires_reconciliation":
                st.warning(
                    f"Execution for {approval_id} requires manual reconciliation."
                )
                if result.get("reconciliation_notes"):
                    st.write(result["reconciliation_notes"])
            elif status == "failed":
                st.error(
                    result.get("execution_error")
                    or f"Execution failed for {approval_id}."
                )
            else:
                st.info(f"Execution status for {approval_id}: {status}")
        elif action == "approve":
            st.success(f"Approval action recorded: {status}.")
            # Approved items no longer appear in GET /approvals/pending.
            # Keep the approved ID in session action results and execute from
            # here, using the backend's owner-scoped current state as authority.
            if (
                status == "approved"
                and approval_service is not None
                and st.button(
                    "Execute approved action",
                    key=f"execute_approved_{approval_id}",
                    use_container_width=True,
                )
            ):
                try:
                    current = approval_service.get_by_id(
                        approval_id, bearer_token=get_access_token()
                    )
                    if current is None:
                        st.error("Approval no longer exists or is inaccessible.")
                    elif current.status != "approved":
                        st.warning(
                            f"Execution is unavailable: current approval status is "
                            f"{current.status}."
                        )
                    else:
                        action_result = approval_service.execute(
                            approval_id, bearer_token=get_access_token()
                        )
                        set_approval_action_result(
                            approval_id,
                            {
                                "action": "execute",
                                "status": action_result.status,
                                "execution_result": action_result.execution_result,
                                "execution_error": action_result.execution_error,
                                "reconciliation_notes": action_result.reconciliation_notes,
                                "executed_at": action_result.executed_at,
                            },
                        )
                        st.rerun()
                except APIAuthenticationError:
                    st.error("Session expired. Please log in again.")
                    clear_session()
                    st.rerun()
                except ApprovalServiceError as exc:
                    st.error(f"Execution outcome could not be confirmed: {exc}")
        elif action == "reject":
            st.info(f"Rejection action recorded: {status}.")


def _render_system_status_standalone(auth_service: AuthService) -> None:
    """Render the standalone system status page (accessible without auth)."""
    st.title("📊 System Status")

    config = AppConfig.from_env()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Application", "Autobot")
        st.metric("Frontend Status", "Running")
    with col2:
        st.metric("Backend URL", config.api_base_url)
        st.metric("Authenticated", "Yes" if is_authenticated() else "No")

    st.divider()
    st.subheader("Backend Health")

    try:
        client = APIClient.from_config(config, bearer_token=get_access_token())
        try:
            response = client.health()
            st.success(f"Backend reachable (HTTP {response.status_code})")
            st.json(response.json())
        finally:
            client.close()
    except APIAuthenticationError:
        st.error("Session expired or invalid token. Please log in again.")
        clear_session()
        st.rerun()
    except APIConnectionError as exc:
        st.error(f"Cannot reach backend: {exc}")
    except APITimeoutError as exc:
        st.warning(f"Backend request timed out: {exc}")
    except APIClientError as exc:
        st.error(f"Backend returned an error: {exc}")


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Initialize session state exactly once per session.
    initialize_session_state()

    # One per-run client is shared by the auth, chat, and approval services.
    config = AppConfig.from_env()
    client = APIClient.from_config(config, bearer_token=get_access_token())
    try:
        auth_service = AuthService(client)

        # Consume a Google OIDC handoff code immediately and remove it from
        # the browser URL before rendering any authenticated content.
        handoff_code = st.query_params.get("auth_code")
        if handoff_code:
            st.query_params.clear()
            try:
                auth_result = auth_service.exchange_google_code(str(handoff_code))
            except (LoginError, TokenVerificationError, APIClientError) as exc:
                clear_session()
                st.error(f"Google sign-in failed: {exc}")
                return
            set_access_token(auth_result.access_token)
            set_current_user(
                {
                    "user_id": auth_result.user_id,
                    "active": auth_result.active,
                    "role": auth_result.role,
                }
            )
            set_token_received_at(datetime.now(UTC))
            set_token_expires_at(auth_result.expires_at)
            st.rerun()

        # Render the sidebar (always visible).
        _render_sidebar(auth_service)

        # Route based on authentication state.
        route = _render_auth_gate(auth_service)
        if route == "login":
            return  # Client is closed by finally.

        # Authenticated: render the main shell.
        _render_authenticated_shell(client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
