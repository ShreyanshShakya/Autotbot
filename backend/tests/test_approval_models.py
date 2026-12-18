"""Tests for approval domain models and state machine."""

from datetime import datetime, timedelta

from app.approval.models import (
    ApprovalRequest,
    ApprovalResult,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    is_terminal,
    validate_transition,
)


class TestApprovalStatus:
    """Tests for ApprovalStatus enum."""

    def test_all_eight_statuses_exist(self) -> None:
        """Test all eight expected statuses exist."""
        expected = {
            "pending",
            "approved",
            "executing",
            "completed",
            "failed",
            "rejected",
            "expired",
            "requires_reconciliation",
        }
        actual = {s.value for s in ApprovalStatus}
        assert actual == expected

    def test_str_enum_behavior(self) -> None:
        """Test that ApprovalStatus behaves as string enum."""
        assert ApprovalStatus.PENDING == "pending"
        assert str(ApprovalStatus.APPROVED) == "approved"


class TestExecutionStatus:
    """Tests for ExecutionStatus enum."""

    def test_seven_statuses_exist(self) -> None:
        """Test all seven expected execution statuses exist."""
        expected = {
            "pending",
            "executing",
            "completed",
            "failed",
            "rejected",
            "expired",
            "requires_reconciliation",
        }
        actual = {s.value for s in ExecutionStatus}
        assert actual == expected


class TestApprovalRequest:
    """Tests for ApprovalRequest model."""

    def test_minimal_creation(self) -> None:
        """Test creating a minimal approval request."""
        request = ApprovalRequest(
            tool_name="create_note",
            arguments={"title": "Test", "body": "Content"},
        )

        assert request.tool_name == "create_note"
        assert request.arguments == {"title": "Test", "body": "Content"}
        assert request.status == ApprovalStatus.PENDING
        assert isinstance(request.created_at, datetime)
        assert isinstance(request.updated_at, datetime)
        assert request.expires_at is None
        assert request.execution_result is None
        assert request.execution_error is None
        assert request.executed_at is None
        assert request.reconciliation_notes is None
        # ID should be auto-generated 16-char hex
        assert len(request.id) == 16
        assert all(c in "0123456789abcdef" for c in request.id)

    def test_full_creation_with_all_fields(self) -> None:
        """Test creating approval request with all fields."""
        expires = datetime.utcnow() + timedelta(hours=24)
        executed = datetime.utcnow()
        request = ApprovalRequest(
            id="custom_id_12345",
            tool_name="delete_file",
            arguments={"path": "/tmp/test.txt"},
            status=ApprovalStatus.APPROVED,
            created_at=datetime(2024, 1, 1, 12, 0, 0),
            updated_at=datetime(2024, 1, 1, 12, 0, 0),
            expires_at=expires,
            execution_result={"deleted": True},
            execution_error=None,
            executed_at=executed,
            reconciliation_notes="Reconciled manually",
        )

        assert request.id == "custom_id_12345"
        assert request.tool_name == "delete_file"
        assert request.arguments == {"path": "/tmp/test.txt"}
        assert request.status == ApprovalStatus.APPROVED
        assert request.expires_at == expires
        assert request.execution_result == {"deleted": True}
        assert request.execution_error is None
        assert request.executed_at == executed
        assert request.reconciliation_notes == "Reconciled manually"

    def test_arguments_deep_copied(self) -> None:
        """Test that arguments dict is deep-copied to prevent external mutation."""
        original_args = {"nested": {"key": "value"}}
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments=original_args,
        )

        # Modify original nested dict
        original_args["nested"]["key"] = "mutated"

        # Request arguments should be unchanged (deep copy)
        assert request.arguments["nested"]["key"] == "value"

    def test_arguments_none_becomes_empty_dict(self) -> None:
        """Test that None arguments becomes empty dict."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments=None,  # type: ignore[arg-type]
        )
        assert request.arguments == {}


class TestApprovalResult:
    """Tests for ApprovalResult model."""

    def test_default_creation(self) -> None:
        """Test creating a default approval result."""
        result = ApprovalResult(status=ExecutionStatus.PENDING)
        assert result.status == ExecutionStatus.PENDING
        assert result.execution_result is None
        assert result.execution_error is None
        assert result.executed_at is None
        assert result.reconciliation_notes is None

    def test_full_creation(self) -> None:
        """Test creating approval result with all fields."""
        executed = datetime.utcnow()
        result = ApprovalResult(
            status=ExecutionStatus.COMPLETED,
            execution_result={"note_id": "123"},
            execution_error=None,
            executed_at=executed,
            reconciliation_notes=None,
        )
        assert result.status == ExecutionStatus.COMPLETED
        assert result.execution_result == {"note_id": "123"}
        assert result.executed_at == executed


class TestAuditEvent:
    """Tests for AuditEvent model."""

    def test_creation(self) -> None:
        """Test creating an audit event."""
        event = AuditEvent(
            approval_request_id="req_123",
            event_type="approved",
            details={"user": "test_user"},
        )
        assert event.approval_request_id == "req_123"
        assert event.event_type == "approved"
        assert event.details == {"user": "test_user"}
        assert isinstance(event.created_at, datetime)
        # ID should be auto-generated 16-char hex
        assert len(event.id) == 16
        assert all(c in "0123456789abcdef" for c in event.id)

    def test_optional_details(self) -> None:
        """Test audit event with no details."""
        event = AuditEvent(
            approval_request_id="req_123",
            event_type="created",
        )
        assert event.details is None


class TestStateMachine:
    """Tests for state machine transition validation."""

    def test_pending_to_approved_valid(self) -> None:
        """Test PENDING -> APPROVED is valid."""
        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.APPROVED) is True

    def test_pending_to_rejected_valid(self) -> None:
        """Test PENDING -> REJECTED is valid."""
        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.REJECTED) is True

    def test_pending_to_expired_valid(self) -> None:
        """Test PENDING -> EXPIRED is valid."""
        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.EXPIRED) is True

    def test_approved_to_executing_valid(self) -> None:
        """Test APPROVED -> EXECUTING is valid."""
        assert validate_transition(ApprovalStatus.APPROVED, ApprovalStatus.EXECUTING) is True

    def test_executing_to_completed_valid(self) -> None:
        """Test EXECUTING -> COMPLETED is valid."""
        assert validate_transition(ApprovalStatus.EXECUTING, ApprovalStatus.COMPLETED) is True

    def test_executing_to_failed_valid(self) -> None:
        """Test EXECUTING -> FAILED is valid."""
        assert validate_transition(ApprovalStatus.EXECUTING, ApprovalStatus.FAILED) is True

    def test_executing_to_requires_reconciliation_valid(self) -> None:
        """Test EXECUTING -> REQUIRES_RECONCILIATION is valid."""
        assert (
            validate_transition(ApprovalStatus.EXECUTING, ApprovalStatus.REQUIRES_RECONCILIATION)
            is True
        )

    def test_noop_transitions_valid(self) -> None:
        """Test that same-state transitions are valid (idempotent)."""
        for status in ApprovalStatus:
            assert validate_transition(status, status) is True

    def test_pending_to_executing_invalid(self) -> None:
        """Test PENDING -> EXECUTING is invalid (must go through APPROVED)."""
        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.EXECUTING) is False

    def test_pending_to_completed_invalid(self) -> None:
        """Test PENDING -> COMPLETED is invalid."""
        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.COMPLETED) is False

    def test_approved_to_completed_invalid(self) -> None:
        """Test APPROVED -> COMPLETED is invalid (must go through EXECUTING)."""
        assert validate_transition(ApprovalStatus.APPROVED, ApprovalStatus.COMPLETED) is False

    def test_approved_to_rejected_invalid(self) -> None:
        """Test APPROVED -> REJECTED is invalid."""
        assert validate_transition(ApprovalStatus.APPROVED, ApprovalStatus.REJECTED) is False

    def test_terminal_states_no_outgoing(self) -> None:
        """Test that terminal states have no valid outgoing transitions."""
        for status in [
            ApprovalStatus.COMPLETED,
            ApprovalStatus.FAILED,
            ApprovalStatus.REJECTED,
            ApprovalStatus.EXPIRED,
            ApprovalStatus.REQUIRES_RECONCILIATION,
        ]:
            # Only same-state (noop) should be valid
            for other in ApprovalStatus:
                if other == status:
                    assert validate_transition(status, other) is True
                else:
                    assert (
                        validate_transition(status, other) is False
                    ), f"Terminal state {status} should not transition to {other}"

    def test_is_terminal(self) -> None:
        """Test is_terminal function."""
        for status in [
            ApprovalStatus.COMPLETED,
            ApprovalStatus.FAILED,
            ApprovalStatus.REJECTED,
            ApprovalStatus.EXPIRED,
            ApprovalStatus.REQUIRES_RECONCILIATION,
        ]:
            assert is_terminal(status) is True

        for status in [
            ApprovalStatus.PENDING,
            ApprovalStatus.APPROVED,
            ApprovalStatus.EXECUTING,
        ]:
            assert is_terminal(status) is False


class TestApprovalRequestDatetimeHandling:
    """Tests for datetime handling in ApprovalRequest."""

    def test_created_at_auto_set(self) -> None:
        """Test created_at is auto-set on creation."""
        before = datetime.utcnow()
        request = ApprovalRequest(tool_name="test", arguments={})
        after = datetime.utcnow()
        assert before <= request.created_at <= after

    def test_updated_at_auto_set(self) -> None:
        """Test updated_at is auto-set on creation."""
        before = datetime.utcnow()
        request = ApprovalRequest(tool_name="test", arguments={})
        after = datetime.utcnow()
        assert before <= request.updated_at <= after

    def test_expires_at_optional(self) -> None:
        """Test expires_at is optional."""
        request = ApprovalRequest(tool_name="test", arguments={})
        assert request.expires_at is None

        future = datetime.utcnow() + timedelta(hours=1)
        request2 = ApprovalRequest(tool_name="test", arguments={}, expires_at=future)
        assert request2.expires_at == future
