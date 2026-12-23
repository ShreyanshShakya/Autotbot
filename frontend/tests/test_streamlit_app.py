"""Regression tests for Streamlit rendering paths."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import streamlit as st

import streamlit_app
from state import get_messages, initialize_session_state, set_conversation_id


class _FakeStreamlit:
    """Minimal Streamlit surface needed by the approval panel renderer."""

    def __init__(self, clicked_button: str | None = None) -> None:
        self.rendered: list[tuple[str, Any]] = []
        self.clicked_button = clicked_button

    def __getattr__(self, name: str) -> Any:
        if name in {"container", "expander", "chat_message"}:
            return lambda *args, **kwargs: nullcontext()
        if name == "columns":
            return lambda count: [nullcontext() for _ in range(count)]
        if name == "button":
            def button(*args: Any, **kwargs: Any) -> bool:
                label = args[0] if args else ""
                self.rendered.append(("button", label))
                return label == self.clicked_button

            return button

        def record(*args: Any, **kwargs: Any) -> None:
            self.rendered.append((name, args[0] if args else None))

        return record


def test_pending_approval_panel_renders_without_action_click() -> None:
    """Rendering an approval must not depend on a button assigning a result."""
    st.session_state.clear()
    initialize_session_state()

    fake_st = _FakeStreamlit()
    original_st = getattr(streamlit_app, "st")  # noqa: B009
    setattr(streamlit_app, "st", fake_st)  # noqa: B010

    approval = SimpleNamespace(
        approval_id="0123456789abcdef",
        tool_name="create_email_draft",
        status="pending",
        created_at="2026-12-22T10:00:00Z",
        arguments={"to": "user@example.com"},
    )

    class _ApprovalService:
        def list_pending(self, bearer_token: str | None = None) -> list[Any]:
            return [approval]

    try:
        streamlit_app._render_approval_panel(_ApprovalService())  # type: ignore[arg-type]
    finally:
        setattr(streamlit_app, "st", original_st)  # noqa: B010

    assert ("subheader", "Pending Approvals") in fake_st.rendered
    assert any(
        name == "caption" and "1 pending approval" in str(value)
        for name, value in fake_st.rendered
    )


def test_execution_outcomes_are_rendered_from_session_state() -> None:
    """Completed, failed, and reconciliation outcomes remain visible on rerun."""
    from state import set_approval_action_result

    cases: list[tuple[dict[str, Any], str, str]] = [
        (
            {"action": "execute", "status": "completed", "execution_result": {"draft_id": "d1"}},
            "success",
            "Execution completed",
        ),
        (
            {"action": "execute", "status": "failed", "execution_error": "Tool failed"},
            "error",
            "Tool failed",
        ),
        (
            {
                "action": "execute",
                "status": "requires_reconciliation",
                "reconciliation_notes": "Check provider state",
            },
            "warning",
            "requires manual reconciliation",
        ),
    ]

    original_st = getattr(streamlit_app, "st")  # noqa: B009
    try:
        for result, expected_method, expected_text in cases:
            st.session_state.clear()
            initialize_session_state()
            set_approval_action_result("0123456789abcdef", result)
            fake_st = _FakeStreamlit()
            setattr(streamlit_app, "st", fake_st)  # noqa: B010

            streamlit_app._render_approval_action_results()

            assert any(
                name == expected_method and expected_text in str(value)
                for name, value in fake_st.rendered
            )
    finally:
        setattr(streamlit_app, "st", original_st)  # noqa: B010


def test_chat_interface_rehydrates_persisted_history() -> None:
    """An empty local transcript is restored from the backend conversation."""
    st.session_state.clear()
    initialize_session_state()
    set_conversation_id("conv-restore")

    fake_st = _FakeStreamlit()
    original_st = getattr(streamlit_app, "st")  # noqa: B009
    setattr(streamlit_app, "st", fake_st)  # noqa: B010

    class _ChatService:
        def get_conversation(
            self, conversation_id: str, bearer_token: str | None = None
        ) -> list[Any]:
            assert conversation_id == "conv-restore"
            return [
                SimpleNamespace(
                    role="user",
                    content="Persisted question",
                    tool_calls=None,
                    tool_call_id=None,
                    created_at="2026-12-22T10:00:00",
                ),
                SimpleNamespace(
                    role="assistant",
                    content="Persisted answer",
                    tool_calls=None,
                    tool_call_id=None,
                    created_at="2026-12-22T10:00:01",
                ),
            ]

    try:
        streamlit_app._render_chat_interface(_ChatService())  # type: ignore[arg-type]
    finally:
        setattr(streamlit_app, "st", original_st)  # noqa: B010

    assert [item["content"] for item in get_messages()] == [
        "Persisted question",
        "Persisted answer",
    ]
    assert any(
        name == "write" and value == "Persisted question"
        for name, value in fake_st.rendered
    )

def test_approved_action_remains_executable_after_pending_list_refresh() -> None:
    """The approved action panel offers execution after pending list removal."""
    from state import get_approval_action_results, set_approval_action_result

    st.session_state.clear()
    initialize_session_state()
    approval_id = "0123456789abcdef"
    set_approval_action_result(
        approval_id, {"action": "approve", "status": "approved"}
    )

    class _ApprovalService:
        def get_by_id(
            self, requested_id: str, bearer_token: str | None = None
        ) -> Any:
            assert requested_id == approval_id
            return SimpleNamespace(status="approved")

        def execute(
            self, requested_id: str, bearer_token: str | None = None
        ) -> Any:
            assert requested_id == approval_id
            return SimpleNamespace(
                status="completed",
                execution_result={"draft_id": "draft-1"},
                execution_error=None,
                reconciliation_notes=None,
                executed_at="2026-12-22T10:00:00",
            )

    fake_st = _FakeStreamlit(clicked_button="Execute approved action")
    original_st = getattr(streamlit_app, "st")  # noqa: B009
    setattr(streamlit_app, "st", fake_st)  # noqa: B010
    try:
        streamlit_app._render_approval_action_results(
            _ApprovalService()  # type: ignore[arg-type]
        )
    finally:
        setattr(streamlit_app, "st", original_st)  # noqa: B010

    assert get_approval_action_results()[approval_id]["status"] == "completed"
    assert ("button", "Execute approved action") in fake_st.rendered

def test_chat_submission_state_retains_and_clears_retry_key() -> None:
    """A pending logical submission keeps its key until explicitly resolved."""
    from state import (
        clear_chat_submission,
        get_chat_submission,
        set_chat_submission,
    )

    st.session_state.clear()
    initialize_session_state()

    set_chat_submission("Create a draft", "stable-key")
    assert get_chat_submission() == ("Create a draft", "stable-key")

    clear_chat_submission()
    assert get_chat_submission() == (None, None)

