"""Regression tests for Streamlit rendering paths."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import streamlit as st

import streamlit_app
from state import initialize_session_state


class _FakeStreamlit:
    """Minimal Streamlit surface needed by the approval panel renderer."""

    def __init__(self) -> None:
        self.rendered: list[tuple[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        if name in {"container", "expander"}:
            return lambda *args, **kwargs: nullcontext()
        if name == "columns":
            return lambda count: [nullcontext() for _ in range(count)]
        if name == "button":
            return lambda *args, **kwargs: False

        def record(*args: Any, **kwargs: Any) -> None:
            self.rendered.append((name, args[0] if args else None))

        return record


def test_pending_approval_panel_renders_without_action_click() -> None:
    """Rendering an approval must not depend on a button assigning a result."""
    st.session_state.clear()
    initialize_session_state()

    fake_st = _FakeStreamlit()
    original_st = streamlit_app.st
    streamlit_app.st = fake_st  # type: ignore[assignment]

    approval = SimpleNamespace(
        approval_id="appr-123",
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
        streamlit_app.st = original_st

    assert ("subheader", "Pending Approvals") in fake_st.rendered
    assert any(
        name == "caption" and "1 pending approval" in str(value)
        for name, value in fake_st.rendered
    )


def test_execution_outcomes_are_rendered_from_session_state() -> None:
    """Completed, failed, and reconciliation outcomes remain visible on rerun."""
    from state import set_approval_action_result

    cases = [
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

    original_st = streamlit_app.st
    try:
        for result, expected_method, expected_text in cases:
            st.session_state.clear()
            initialize_session_state()
            set_approval_action_result("appr-123", result)
            fake_st = _FakeStreamlit()
            streamlit_app.st = fake_st  # type: ignore[assignment]

            streamlit_app._render_approval_action_results()

            assert any(
                name == expected_method and expected_text in str(value)
                for name, value in fake_st.rendered
            )
    finally:
        streamlit_app.st = original_st
