"""Tests for approval domain models and state machine."""

import json
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, cast

import pytest

from app.approval.models import (
    ApprovalRequest,
    ApprovalResult,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    _deep_freeze_arguments,
    _deep_thaw,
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

    def test_original_top_level_input_mutation_does_not_affect_model(self) -> None:
        """Mutating the original top-level input must not alter model arguments."""
        original_args: dict[str, Any] = {
            "title": "Test",
            "items": ["a", "b"],
        }
        request = ApprovalRequest(tool_name="create_note", arguments=original_args)

        original_args["title"] = "Modified"
        original_args["items"].append("c")

        assert request.arguments["title"] == "Test"
        assert list(request.arguments["items"]) == ["a", "b"]

    def test_original_nested_input_mutation_does_not_affect_model(self) -> None:
        """Mutating nested original input must not alter model arguments."""
        original_args: dict[str, Any] = {
            "nested": {"key": "value"},
            "deep": {"level": {"items": ["a"]}},
        }
        request = ApprovalRequest(tool_name="create_note", arguments=original_args)

        original_args["nested"]["key"] = "mutated"
        original_args["deep"]["level"]["items"].append("b")

        assert isinstance(request.arguments, MappingProxyType)
        nested: Any = request.arguments["nested"]
        assert isinstance(nested, MappingProxyType)
        assert nested["key"] == "value"
        deep = request.arguments["deep"]["level"]
        assert isinstance(deep, MappingProxyType)
        assert isinstance(deep["items"], tuple)
        assert list(deep["items"]) == ["a"]

    def test_top_level_mutation_through_model_fails(self) -> None:
        """Top-level mutation through model arguments must fail."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"key": "value"})
        assert isinstance(request.arguments, MappingProxyType)

        with pytest.raises(TypeError):
            cast(Any, request.arguments)["key"] = "mutated"

        assert request.arguments["key"] == "value"

    def test_nested_dict_mutation_fails(self) -> None:
        """Mutation of a nested dictionary through the model must fail."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"nested": {"key": "value"}})
        assert isinstance(request.arguments["nested"], MappingProxyType)

        with pytest.raises(TypeError):
            cast(Any, request.arguments["nested"])["key"] = "mutated"

        assert request.arguments["nested"]["key"] == "value"

    def test_list_mutation_fails(self) -> None:
        """Lists are stored as immutable tuples and cannot be mutated."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"items": ["a", "b"]})
        assert isinstance(request.arguments["items"], tuple)

        with pytest.raises(AttributeError):
            cast(Any, request.arguments["items"]).append("c")
        with pytest.raises(TypeError):
            cast(Any, request.arguments["items"])[0] = "mutated"

        assert request.arguments["items"] == ("a", "b")

    def test_deeply_nested_mutation_fails(self) -> None:
        """Deeply nested dictionaries and lists are recursively immutable."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={"level1": {"level2": {"level3": ["a", {"deep": "value"}]}}},
        )
        arguments = cast(Any, request.arguments)
        level3 = arguments["level1"]["level2"]["level3"]
        assert isinstance(level3, tuple)
        assert isinstance(level3[1], MappingProxyType)

        with pytest.raises(AttributeError):
            arguments["level1"]["level2"]["level3"].append("mutated")
        with pytest.raises(TypeError):
            arguments["level1"]["level2"]["level3"][1]["deep"] = "mutated"

        assert level3[0] == "a"
        assert level3[1]["deep"] == "value"

    def test_arguments_reassignment_fails(self) -> None:
        """Reassigning arguments after initialization must fail."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"key": "value"})

        with pytest.raises(AttributeError) as exc_info:
            request.arguments = {"new": "dict"}  # type: ignore[assignment]

        assert "Cannot reassign 'arguments'" in str(exc_info.value)
        assert dict(request.arguments) == {"key": "value"}

    def test_other_field_assignment_still_works(self) -> None:
        """Other fields remain assignable while arguments stay locked."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"key": "value"})

        request.status = ApprovalStatus.APPROVED
        request.execution_result = {"result": "success"}
        request.reconciliation_notes = "Checked"

        assert request.status == ApprovalStatus.APPROVED
        assert request.execution_result == {"result": "success"}
        assert request.reconciliation_notes == "Checked"
        assert isinstance(request.arguments, MappingProxyType)
        assert request.arguments["key"] == "value"

    def test_arguments_none_becomes_empty_mapping(self) -> None:
        """Test that None arguments becomes an empty immutable mapping."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments=None,  # type: ignore[arg-type]
        )

        assert isinstance(request.arguments, MappingProxyType)
        assert dict(request.arguments) == {}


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


class TestApprovalRequestSerialization:
    """Tests for serialization, deserialization, and thawing of arguments."""

    def test_model_dump_returns_mutable_nested_copies(self) -> None:
        """model_dump returns ordinary mutable dicts and lists."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={"nested": {"key": "value"}, "items": ["a", "b"]},
        )

        data = request.model_dump()
        dumped_args = data["arguments"]
        assert isinstance(dumped_args, dict)
        assert isinstance(dumped_args["nested"], dict)
        assert isinstance(dumped_args["items"], list)

        dumped_args["nested"]["key"] = "mutated"
        dumped_args["items"].append("c")

        assert dumped_args == {
            "nested": {"key": "mutated"},
            "items": ["a", "b", "c"],
        }
        assert request.arguments["nested"]["key"] == "value"
        assert list(request.arguments["items"]) == ["a", "b"]

    def test_model_dump_json_produces_valid_json(self) -> None:
        """model_dump_json produces valid JSON with nested arguments intact."""
        request = ApprovalRequest(
            tool_name="create_note",
            arguments={"title": "Test", "nested": {"items": [1, 2]}},
        )

        parsed = json.loads(request.model_dump_json())

        assert parsed["tool_name"] == "create_note"
        assert parsed["arguments"] == {
            "title": "Test",
            "nested": {"items": [1, 2]},
        }
        assert isinstance(parsed["arguments"]["nested"]["items"], list)

    def test_round_trip_serialization_reconstructs_frozen_arguments(self) -> None:
        """Python and JSON round trips reconstruct recursively frozen arguments."""
        original_args: dict[str, Any] = {
            "nested": {"key": "value"},
            "items": ["a", "b"],
            "deep": {"level": [{"flag": True}]},
        }
        request = ApprovalRequest(tool_name="test_tool", arguments=original_args)

        reconstructed_models = (
            ApprovalRequest.model_validate(request.model_dump()),
            ApprovalRequest.model_validate_json(request.model_dump_json()),
        )

        for reconstructed in reconstructed_models:
            assert reconstructed.tool_name == request.tool_name
            assert _deep_thaw(reconstructed.arguments) == original_args
            assert isinstance(reconstructed.arguments, MappingProxyType)
            assert isinstance(reconstructed.arguments["nested"], MappingProxyType)
            assert isinstance(reconstructed.arguments["items"], tuple)
            assert isinstance(reconstructed.arguments["deep"]["level"], tuple)
            assert isinstance(reconstructed.arguments["deep"]["level"][0], MappingProxyType)

            with pytest.raises(TypeError):
                cast(Any, reconstructed.arguments["nested"])["key"] = "mutated"
            with pytest.raises(AttributeError):
                cast(Any, reconstructed.arguments["items"]).append("c")

    def test_mutation_of_serialized_output_does_not_affect_model(self) -> None:
        """Mutating a model_dump result must not affect the original model."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={"nested": {"key": "value"}, "items": ["a", "b"]},
        )

        data = request.model_dump()
        data["arguments"]["nested"]["key"] = "mutated"
        data["arguments"]["items"].append("c")

        assert request.arguments["nested"]["key"] == "value"
        assert list(request.arguments["items"]) == ["a", "b"]
        assert request.model_dump()["arguments"] == {
            "nested": {"key": "value"},
            "items": ["a", "b"],
        }

    def test_thawed_execution_arguments_are_mutable_and_independent(self) -> None:
        """Thawed arguments are mutable and do not share state with the model."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={
                "nested": {"key": "value"},
                "items": ["a", "b"],
                "deep": {"level": [{"flag": True}]},
            },
        )

        thawed: Any = _deep_thaw(request.arguments)
        assert isinstance(thawed, dict)
        assert isinstance(thawed["nested"], dict)
        assert isinstance(thawed["items"], list)
        assert isinstance(thawed["deep"]["level"], list)
        assert isinstance(thawed["deep"]["level"][0], dict)

        thawed["nested"]["key"] = "mutated"
        thawed["items"].append("c")
        thawed["deep"]["level"][0]["flag"] = False

        assert thawed == {
            "nested": {"key": "mutated"},
            "items": ["a", "b", "c"],
            "deep": {"level": [{"flag": False}]},
        }
        assert request.arguments["nested"]["key"] == "value"
        assert list(request.arguments["items"]) == ["a", "b"]
        assert request.arguments["deep"]["level"][0]["flag"] is True

    def test_freeze_thaw_round_trip_preserves_structure_and_independence(self) -> None:
        """Deep freeze/thaw preserves scalars and nested structures independently."""
        original_args: dict[str, Any] = {
            "string": "value",
            "number": 42,
            "bool": True,
            "null": None,
            "nested": {"inner": "data"},
            "list": [1, 2, 3],
            "deep": {"level1": {"level2": [{"item": "value"}]}},
        }
        expected = {
            "string": "value",
            "number": 42,
            "bool": True,
            "null": None,
            "nested": {"inner": "data"},
            "list": [1, 2, 3],
            "deep": {"level1": {"level2": [{"item": "value"}]}},
        }

        frozen = _deep_freeze_arguments(original_args)

        assert isinstance(frozen, MappingProxyType)
        assert isinstance(frozen["nested"], MappingProxyType)
        assert isinstance(frozen["list"], tuple)
        deep_level2 = frozen["deep"]["level1"]["level2"]
        assert isinstance(deep_level2, tuple)
        assert isinstance(deep_level2[0], MappingProxyType)

        original_args["nested"]["inner"] = "mutated"
        original_args["list"].append(4)
        assert frozen["nested"]["inner"] == "data"
        assert frozen["list"] == (1, 2, 3)

        thawed = _deep_thaw(frozen)
        assert thawed == expected
        assert thawed is not original_args
        assert thawed["nested"] is not original_args["nested"]
        assert thawed["list"] is not original_args["list"]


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
