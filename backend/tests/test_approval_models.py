"""Tests for approval domain models and state machine."""

import json
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any, cast

import pytest
from pydantic import ValidationError

from app.approval.models import (
    ApprovalRequest,
    ApprovalResult,
    ApprovalStatus,
    AuditEvent,
    ExecutionStatus,
    _deep_freeze_arguments,
    _deep_thaw,
    ensure_valid_transition,
    is_terminal,
    validate_transition,
)
from app.core.exceptions import InvalidStateTransitionError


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
            id="0123456789abcdef",
            tool_name="delete_file",
            arguments={"path": "/tmp/test.txt"},
            status=ApprovalStatus.COMPLETED,
            created_at=datetime(2024, 1, 1, 12, 0, 0),
            updated_at=datetime(2024, 1, 1, 12, 0, 0),
            expires_at=expires,
            execution_result={"deleted": True},
            execution_error=None,
            executed_at=executed,
            reconciliation_notes=None,
        )

        assert request.id == "0123456789abcdef"
        assert request.tool_name == "delete_file"
        assert request.arguments == {"path": "/tmp/test.txt"}
        assert request.status == ApprovalStatus.COMPLETED
        assert request.expires_at == expires
        assert request.execution_result == {"deleted": True}
        assert request.execution_error is None
        assert request.executed_at == executed
        assert request.reconciliation_notes is None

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
        """Other fields remain assignable through valid transitions while arguments stay locked."""
        request = ApprovalRequest(tool_name="test_tool", arguments={"key": "value"})
        executed = request.created_at + timedelta(seconds=1)

        request.status = ApprovalStatus.APPROVED
        request.status = ApprovalStatus.EXECUTING
        request.executed_at = executed
        request.status = ApprovalStatus.COMPLETED
        request.execution_result = {"result": "success"}
        request.updated_at = executed

        assert request.status == ApprovalStatus.COMPLETED
        assert request.executed_at == executed
        assert request.execution_result == {"result": "success"}
        assert request.updated_at == executed
        assert isinstance(request.arguments, MappingProxyType)
        assert request.arguments["key"] == "value"

        with pytest.raises(ValidationError):
            request.status = ApprovalStatus.PENDING

        assert request.status == ApprovalStatus.COMPLETED
        assert request.executed_at == executed
        assert request.execution_result == {"result": "success"}

    def test_arguments_none_becomes_empty_mapping(self) -> None:
        """Test that None arguments becomes an empty immutable mapping."""
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments=None,  # type: ignore[arg-type]
        )

        assert isinstance(request.arguments, MappingProxyType)
        assert dict(request.arguments) == {}


class TestApprovalRequestValidation:
    """Tests for ApprovalRequest validation invariants."""

    def test_id_must_be_16_char_lowercase_hex(self) -> None:
        """Explicit IDs must be 16 lowercase hex characters."""
        request = ApprovalRequest(
            id="0123456789abcdef",
            tool_name="test_tool",
            arguments={},
        )
        assert request.id == "0123456789abcdef"

        for invalid_id in (
            "",
            "abc",
            "0123456789abcde",
            "0123456789abcdef0",
            "0123456789ABCDEF",
            "0123456789abcdeg",
            "custom_id_12345",
        ):
            with pytest.raises(ValidationError):
                ApprovalRequest(
                    id=invalid_id,
                    tool_name="test_tool",
                    arguments={},
                )

    def test_tool_name_must_not_be_blank(self) -> None:
        """Empty or whitespace-only tool names are rejected."""
        for tool_name in ("", "   "):
            with pytest.raises(ValidationError):
                ApprovalRequest(tool_name=tool_name, arguments={})

    @pytest.mark.parametrize(
        "bad_arguments",
        [
            "not-a-mapping",
            ["not", "a", "mapping"],
            {1: "value"},
            {"nested": {1: "value"}},
            {"nested": {"items": {"a", "b"}}},
            {"nested": {"when": datetime(2026, 1, 1)}},
            {"nested": {"value": float("nan")}},
            {"nested": {"value": float("inf")}},
        ],
    )
    def test_invalid_arguments_rejected(self, bad_arguments: Any) -> None:
        """Arguments must be mappings containing only JSON-compatible values."""
        with pytest.raises(ValidationError):
            ApprovalRequest(tool_name="test_tool", arguments=bad_arguments)
        with pytest.raises(ValueError):
            _deep_freeze_arguments(bad_arguments)

    def test_frozen_arguments_can_be_copied_to_new_request(self) -> None:
        """Existing frozen arguments can be reused and are re-frozen independently."""
        original = ApprovalRequest(
            tool_name="test_tool",
            arguments={"nested": {"items": [1, 2]}},
        )
        copied = ApprovalRequest(tool_name="test_tool", arguments=original.arguments)

        assert copied.arguments == original.arguments
        assert copied.arguments is not original.arguments
        nested: Any = copied.arguments["nested"]
        assert isinstance(nested, MappingProxyType)
        assert isinstance(nested["items"], tuple)

    def test_tuple_arguments_are_recursively_frozen(self) -> None:
        """Tuples are traversed so nested mutable containers are frozen too."""
        source_nested: dict[str, Any] = {"items": [1, 2]}
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={"data": (source_nested,)},
        )
        source_nested["items"].append(3)

        data: Any = request.arguments["data"]
        assert isinstance(data, tuple)
        nested: Any = data[0]
        assert isinstance(nested, MappingProxyType)
        assert isinstance(nested["items"], tuple)
        assert list(nested["items"]) == [1, 2]

    def test_updated_at_cannot_predate_created_at(self) -> None:
        """updated_at must be greater than or equal to created_at."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            created_at=created,
            updated_at=created,
        )
        assert request.updated_at == created

        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                created_at=created,
                updated_at=created - timedelta(seconds=1),
            )
        with pytest.raises(ValidationError):
            request.updated_at = created - timedelta(seconds=1)
        assert request.updated_at == created

    def test_expires_at_must_be_after_created_at(self) -> None:
        """expires_at must be strictly later than created_at."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        for expires_at in (created, created - timedelta(seconds=1)):
            with pytest.raises(ValidationError):
                ApprovalRequest(
                    tool_name="test_tool",
                    arguments={},
                    created_at=created,
                    updated_at=created,
                    expires_at=expires_at,
                )

        expires_at = created + timedelta(seconds=1)
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            created_at=created,
            updated_at=created,
            expires_at=expires_at,
        )
        assert request.expires_at == expires_at

    def test_timezone_aware_timestamps_are_compared_consistently(self) -> None:
        """Timezone-aware timestamps compare correctly against each other."""
        created = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            created_at=created,
            updated_at=created + timedelta(minutes=5),
            expires_at=created + timedelta(hours=1),
        )
        assert request.created_at == created

        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                created_at=created,
                updated_at=created,
                expires_at=created,
            )

    def test_executed_at_cannot_predate_created_at(self) -> None:
        """executed_at must not be earlier than created_at."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.EXECUTING,
                created_at=created,
                updated_at=created,
                executed_at=created - timedelta(seconds=1),
            )

    @pytest.mark.parametrize(
        "status",
        [
            ApprovalStatus.PENDING,
            ApprovalStatus.APPROVED,
            ApprovalStatus.REJECTED,
            ApprovalStatus.EXPIRED,
        ],
    )
    def test_pre_execution_statuses_reject_execution_metadata(self, status: ApprovalStatus) -> None:
        """States before execution cannot carry execution metadata."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        metadata_cases: list[dict[str, Any]] = [
            {"execution_result": {"ok": True}},
            {"execution_error": "failed"},
            {"executed_at": created},
            {"reconciliation_notes": "note"},
        ]
        for metadata in metadata_cases:
            with pytest.raises(ValidationError):
                ApprovalRequest(
                    tool_name="test_tool",
                    arguments={},
                    status=status,
                    created_at=created,
                    updated_at=created,
                    **metadata,
                )

    def test_executing_allows_executed_at_but_no_outcome_metadata(self) -> None:
        """EXECUTING may record started timestamp but no outcome yet."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        executed_at = created + timedelta(seconds=1)
        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            status=ApprovalStatus.EXECUTING,
            created_at=created,
            updated_at=created,
            executed_at=executed_at,
        )
        assert request.executed_at == executed_at

        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.EXECUTING,
                created_at=created,
                updated_at=created,
                execution_result={"ok": True},
            )

    def test_completed_requires_executed_at_and_rejects_error_or_notes(self) -> None:
        """COMPLETED requires executed_at and only allows result metadata."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        completed_at = created + timedelta(seconds=5)
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.COMPLETED,
                created_at=created,
                updated_at=completed_at,
            )
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.COMPLETED,
                created_at=created,
                updated_at=completed_at,
                executed_at=completed_at,
                execution_error="oops",
            )
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.COMPLETED,
                created_at=created,
                updated_at=completed_at,
                executed_at=completed_at,
                reconciliation_notes="note",
            )

        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            status=ApprovalStatus.COMPLETED,
            created_at=created,
            updated_at=completed_at,
            executed_at=completed_at,
            execution_result={"ok": True},
        )
        assert request.execution_result == {"ok": True}

    def test_failed_requires_error_and_allows_no_result(self) -> None:
        """FAILED requires a non-blank execution_error and no result."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        failed_at = created + timedelta(seconds=5)
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.FAILED,
                created_at=created,
                updated_at=failed_at,
                executed_at=failed_at,
            )
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.FAILED,
                created_at=created,
                updated_at=failed_at,
                executed_at=failed_at,
                execution_error="  ",
            )
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.FAILED,
                created_at=created,
                updated_at=failed_at,
                executed_at=failed_at,
                execution_error="boom",
                execution_result={"partial": True},
            )

        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            status=ApprovalStatus.FAILED,
            created_at=created,
            updated_at=failed_at,
            executed_at=failed_at,
            execution_error="boom",
        )
        assert request.execution_error == "boom"

    def test_requires_reconciliation_allows_notes_and_requires_executed_at(self) -> None:
        """REQUIRES_RECONCILIATION requires executed_at and permits notes/error."""
        created = datetime(2026, 1, 1, 12, 0, 0)
        executed_at = created + timedelta(seconds=5)
        with pytest.raises(ValidationError):
            ApprovalRequest(
                tool_name="test_tool",
                arguments={},
                status=ApprovalStatus.REQUIRES_RECONCILIATION,
                created_at=created,
                updated_at=executed_at,
            )

        request = ApprovalRequest(
            tool_name="test_tool",
            arguments={},
            status=ApprovalStatus.REQUIRES_RECONCILIATION,
            created_at=created,
            updated_at=executed_at,
            executed_at=executed_at,
            execution_error="timeout",
            reconciliation_notes="Verify whether the side effect occurred",
        )
        assert request.execution_error == "timeout"
        assert request.reconciliation_notes == "Verify whether the side effect occurred"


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


class TestApprovalResultValidation:
    """Tests for ApprovalResult validation invariants."""

    def test_completed_requires_executed_at(self) -> None:
        """COMPLETED results require executed_at and allow result data."""
        executed = datetime(2026, 1, 1, 12, 0, 0)
        with pytest.raises(ValidationError):
            ApprovalResult(status=ExecutionStatus.COMPLETED)

        result = ApprovalResult(
            status=ExecutionStatus.COMPLETED,
            executed_at=executed,
            execution_result={"ok": True},
        )
        assert result.executed_at == executed
        assert result.execution_result == {"ok": True}

    def test_failed_requires_execution_error(self) -> None:
        """FAILED results require a non-empty execution_error."""
        executed = datetime(2026, 1, 1, 12, 0, 0)
        with pytest.raises(ValidationError):
            ApprovalResult(status=ExecutionStatus.FAILED, executed_at=executed)
        with pytest.raises(ValidationError):
            ApprovalResult(
                status=ExecutionStatus.FAILED,
                executed_at=executed,
                execution_error="  ",
            )

        result = ApprovalResult(
            status=ExecutionStatus.FAILED,
            executed_at=executed,
            execution_error="boom",
        )
        assert result.execution_error == "boom"

    def test_requires_reconciliation_accepts_notes(self) -> None:
        """REQUIRES_RECONCILIATION permits reconciliation notes."""
        executed = datetime(2026, 1, 1, 12, 0, 0)
        result = ApprovalResult(
            status=ExecutionStatus.REQUIRES_RECONCILIATION,
            executed_at=executed,
            reconciliation_notes="Verify side effect",
        )
        assert result.reconciliation_notes == "Verify side effect"

    @pytest.mark.parametrize(
        "status",
        [
            ExecutionStatus.PENDING,
            ExecutionStatus.REJECTED,
            ExecutionStatus.EXPIRED,
        ],
    )
    def test_pre_execution_statuses_reject_execution_metadata(
        self, status: ExecutionStatus
    ) -> None:
        """Statuses before execution cannot carry execution metadata."""
        executed = datetime(2026, 1, 1, 12, 0, 0)
        metadata_cases: list[dict[str, Any]] = [
            {"execution_result": {"ok": True}},
            {"execution_error": "failed"},
            {"executed_at": executed},
            {"reconciliation_notes": "note"},
        ]
        for metadata in metadata_cases:
            with pytest.raises(ValidationError):
                ApprovalResult(status=status, **metadata)

    def test_executing_allows_only_executed_at(self) -> None:
        """EXECUTING results may record executed_at but no outcome metadata."""
        executed = datetime(2026, 1, 1, 12, 0, 0)
        result = ApprovalResult(status=ExecutionStatus.EXECUTING, executed_at=executed)
        assert result.executed_at == executed

        for metadata in (
            {"execution_result": {"ok": True}},
            {"execution_error": "failed"},
            {"reconciliation_notes": "note"},
        ):
            with pytest.raises(ValidationError):
                ApprovalResult(status=ExecutionStatus.EXECUTING, **metadata)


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
        assert (
            AuditEvent(
                approval_request_id="req_123",
                event_type="created",
                details=None,
            ).details
            is None
        )


class TestAuditEventValidation:
    """Tests for AuditEvent validation and sanitization."""

    def test_id_must_be_16_char_lowercase_hex(self) -> None:
        """Audit event IDs use the same 16-character lowercase hex format."""
        event = AuditEvent(
            id="fedcba9876543210",
            approval_request_id="req_123",
            event_type="created",
        )
        assert event.id == "fedcba9876543210"

        for invalid_id in ("", "abc", "0123456789ABCDEF", "custom_id_12345"):
            with pytest.raises(ValidationError):
                AuditEvent(
                    id=invalid_id,
                    approval_request_id="req_123",
                    event_type="created",
                )

    def test_approval_request_id_must_not_be_blank(self) -> None:
        """Audit events must reference a non-blank approval request ID."""
        for request_id in ("", "   "):
            with pytest.raises(ValidationError):
                AuditEvent(approval_request_id=request_id, event_type="created")

    def test_all_documented_event_types_are_accepted(self) -> None:
        """Every documented lifecycle event type is valid."""
        event_types = (
            "created",
            "approved",
            "rejected",
            "expired",
            "execution_claimed",
            "completed",
            "failed",
            "reconciliation_required",
        )
        for event_type in event_types:
            event = AuditEvent(
                approval_request_id="req_123",
                event_type=event_type,
            )
            assert event.event_type == event_type

    @pytest.mark.parametrize(
        "invalid_event_type",
        ["", "unknown", "APPROVED", "executing"],
    )
    def test_unknown_event_types_are_rejected(self, invalid_event_type: str) -> None:
        """Unknown or miscased event types are rejected."""
        with pytest.raises(ValidationError):
            AuditEvent(
                approval_request_id="req_123",
                event_type=invalid_event_type,
            )

    def test_sensitive_details_are_redacted_recursively(self) -> None:
        """Sensitive keys in nested audit details are replaced with a redaction marker."""
        event = AuditEvent(
            approval_request_id="req_123",
            event_type="approved",
            details={
                "user": "alice",
                "arguments": {"path": "/secret"},
                "nested": {
                    "password": "hunter2-password",
                    "api-key": "api-key-secret",
                    "items": [
                        {"access_token": "access-token-value"},
                        {"note": "ok"},
                    ],
                },
                "tuple_data": ("visible", {"secret": "hidden-secret"}),
            },
        )

        assert event.details == {
            "user": "alice",
            "arguments": "[REDACTED]",
            "nested": {
                "password": "[REDACTED]",
                "api-key": "[REDACTED]",
                "items": [
                    {"access_token": "[REDACTED]"},
                    {"note": "ok"},
                ],
            },
            "tuple_data": ("visible", {"secret": "[REDACTED]"}),
        }

    def test_sanitized_details_are_independent_and_not_serialized(self) -> None:
        """Sanitized details are copied and sensitive values never serialize."""
        source_details: dict[str, Any] = {
            "user": "alice",
            "arguments": {"path": "/secret-path-value"},
            "nested": {"password": "hunter2-password"},
        }
        event = AuditEvent(
            approval_request_id="req_123",
            event_type="approved",
            details=source_details,
        )

        source_details["user"] = "mallory"
        source_details["nested"]["password"] = "changed-password"

        assert event.details == {
            "user": "alice",
            "arguments": "[REDACTED]",
            "nested": {"password": "[REDACTED]"},
        }
        serialized = event.model_dump_json()
        assert "/secret-path-value" not in serialized
        assert "hunter2-password" not in serialized
        assert "changed-password" not in serialized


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

    def test_approved_to_expired_valid(self) -> None:
        """Test APPROVED -> EXPIRED is valid."""
        assert validate_transition(ApprovalStatus.APPROVED, ApprovalStatus.EXPIRED) is True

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

    def test_ensure_valid_transition_covers_all_ordered_pairs(self) -> None:
        """Allowed pairs pass silently; disallowed pairs raise the domain exception."""
        for from_status in ApprovalStatus:
            for to_status in ApprovalStatus:
                if validate_transition(from_status, to_status):
                    ensure_valid_transition(from_status, to_status)
                else:
                    with pytest.raises(InvalidStateTransitionError):
                        ensure_valid_transition(from_status, to_status)

    def test_invalid_transition_error_contains_statuses(self) -> None:
        """InvalidStateTransitionError exposes from/to statuses and message details."""
        with pytest.raises(InvalidStateTransitionError) as exc_info:
            ensure_valid_transition(ApprovalStatus.PENDING, ApprovalStatus.EXECUTING)

        error = exc_info.value
        assert error.from_status == "pending"
        assert error.to_status == "executing"
        assert "pending" in str(error)
        assert "executing" in str(error)

    def test_lifecycle_and_execution_statuses_are_separate(self) -> None:
        """Approval lifecycle and execution status enums remain distinct concepts."""
        assert ApprovalStatus is not ExecutionStatus
        assert not issubclass(ApprovalStatus, ExecutionStatus)
        assert not issubclass(ExecutionStatus, ApprovalStatus)
        assert {s.value for s in ApprovalStatus} != {s.value for s in ExecutionStatus}
        assert "approved" not in {s.value for s in ExecutionStatus}

        result = ApprovalResult(status=ExecutionStatus.PENDING)
        assert result.status == ExecutionStatus.PENDING
        with pytest.raises(ValidationError):
            ApprovalResult(status=ApprovalStatus.APPROVED)  # type: ignore[arg-type]

    def test_transition_validation_is_pure(self) -> None:
        """Domain validation does not mutate requests or produce execution metadata."""
        request = ApprovalRequest(
            tool_name="create_note",
            arguments={"title": "Test"},
        )

        assert validate_transition(ApprovalStatus.PENDING, ApprovalStatus.APPROVED) is True
        ensure_valid_transition(ApprovalStatus.PENDING, ApprovalStatus.APPROVED)
        with pytest.raises(InvalidStateTransitionError):
            ensure_valid_transition(ApprovalStatus.PENDING, ApprovalStatus.COMPLETED)

        assert request.status == ApprovalStatus.PENDING
        assert request.execution_result is None
        assert request.execution_error is None
        assert request.executed_at is None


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
            "float": 3.5,
            "bool": True,
            "null": None,
            "nested": {"inner": "data"},
            "list": [1, 2, 3],
            "deep": {"level1": {"level2": [{"item": "value"}]}},
        }
        expected = {
            "string": "value",
            "number": 42,
            "float": 3.5,
            "bool": True,
            "null": None,
            "nested": {"inner": "data"},
            "list": [1, 2, 3],
            "deep": {"level1": {"level2": [{"item": "value"}]}},
        }
        assert dict(_deep_freeze_arguments(None)) == {}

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
