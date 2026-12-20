"""Tests for approval application service validation, lifecycle, and expiry."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest

from app.approval.models import ApprovalRequest, ApprovalStatus
from app.approval.service import (
    APPROVAL_REQUIREMENT_DETAIL_KEY,
    PERMISSION_DETAIL_KEY,
    ApprovalService,
    normalize_now,
    requires_human_approval,
    resolve_tool_definition,
    revalidate_persisted_arguments,
)
from app.core.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ConflictError,
    InvalidStateTransitionError,
    ToolNotFoundError,
    ToolPolicyError,
    ValidationError,
)
from app.database import Database, PersistenceError
from app.repositories.approval_repository import ApprovalRepository
from app.repositories.audit_repository import AuditRepository
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)
from app.tools.mock_tools import CalculatorTool
from app.tools.registry import ToolRegistry

BASE_TIME = datetime(2026, 6, 1, 12, 0, 0)


@pytest.fixture
async def database(tmp_path: Path) -> AsyncGenerator[Database, None]:
    """Create an initialized temporary database."""
    db = Database(tmp_path / "approval-service.db")
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


class FakeWriteTool(BaseTool):
    """Configurable approval-gated tool used to exercise service validation."""

    def __init__(
        self,
        name: str = "write_note",
        *,
        permission: Any = ToolPermission.WRITE,
        approval: Any = ToolApproval.HUMAN,
        schema_name: str | None = None,
        schema_permission: Any = None,
        schema_approval: Any = None,
        schema_arguments: dict[str, ToolArgumentSchema] | None = None,
        schema_error: Exception | None = None,
        schema_value: Any = None,
        name_error: Exception | None = None,
        permission_error: Exception | None = None,
        approval_error: Exception | None = None,
    ) -> None:
        self._name = name
        self._permission = permission
        self._approval = approval
        self._schema_name = schema_name
        self._schema_permission = schema_permission
        self._schema_approval = schema_approval
        self._schema_error = schema_error
        self._schema_value = schema_value
        self._schema_arguments = (
            schema_arguments
            if schema_arguments is not None
            else {
                "title": ToolArgumentSchema(
                    type="string",
                    description="Title",
                    required=True,
                ),
                "priority": ToolArgumentSchema(
                    type="string",
                    description="Priority",
                    default="normal",
                ),
            }
        )
        self._name_error = name_error
        self._permission_error = permission_error
        self._approval_error = approval_error
        self.validated_inputs: list[dict[str, Any]] = []
        self.executed_arguments: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        if self._name_error is not None:
            raise self._name_error
        return self._name

    @property
    def description(self) -> str:
        return "Write a note"

    @property
    def permission(self) -> ToolPermission:
        if self._permission_error is not None:
            raise self._permission_error
        return cast(ToolPermission, self._permission)

    @property
    def approval(self) -> ToolApproval:
        if self._approval_error is not None:
            raise self._approval_error
        return cast(ToolApproval, self._approval)

    def get_schema(self) -> ToolSchema:
        if self._schema_error is not None:
            raise self._schema_error
        if self._schema_value is not None:
            return cast(ToolSchema, self._schema_value)
        return ToolSchema(
            name=self._schema_name if self._schema_name is not None else self._name,
            description=self.description,
            arguments=self._schema_arguments,
            permission=(
                self._schema_permission if self._schema_permission is not None else self.permission
            ),
            approval=(
                self._schema_approval if self._schema_approval is not None else self.approval
            ),
        )

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.validated_inputs.append(arguments)
        return super().validate_arguments(arguments)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.executed_arguments.append(arguments)
        return ToolResult(success=True, data={"arguments": arguments})


def _registry(tool: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(tool)
    return registry


def _service(
    database: Database,
    tool: BaseTool | None = None,
) -> tuple[ApprovalService, ToolRegistry, ApprovalRepository, AuditRepository]:
    registry = _registry(tool if tool is not None else FakeWriteTool())
    approvals = ApprovalRepository(database)
    audits = AuditRepository(database)
    return ApprovalService(approvals, registry), registry, approvals, audits


async def _pending(
    service: ApprovalService,
    tool_name: str = "write_note",
    *,
    now: datetime | None = None,
    expires_at: datetime | None = None,
    actor: str | None = None,
    arguments: Mapping[str, Any] | None = None,
) -> ApprovalRequest:
    return await service.create(
        tool_name,
        arguments if arguments is not None else {"title": "Plan"},
        actor=actor,
        now=now if now is not None else BASE_TIME,
        expires_at=expires_at,
    )


class TestPermissionPolicy:
    """The conservative M1.1 permission policy is preserved."""

    @pytest.mark.parametrize(
        ("permission", "approval", "expected"),
        [
            (ToolPermission.READ, ToolApproval.NONE, False),
            (ToolPermission.READ, ToolApproval.HUMAN, True),
            (ToolPermission.READ, ToolApproval.AUTO, True),
            (ToolPermission.WRITE, ToolApproval.NONE, True),
            (ToolPermission.WRITE, ToolApproval.HUMAN, True),
            (ToolPermission.WRITE, ToolApproval.AUTO, True),
            (ToolPermission.ADMIN, ToolApproval.NONE, True),
            (ToolPermission.ADMIN, ToolApproval.HUMAN, True),
            (ToolPermission.ADMIN, ToolApproval.AUTO, True),
        ],
    )
    def test_only_read_none_auto_executes(
        self,
        permission: ToolPermission,
        approval: ToolApproval,
        expected: bool,
    ) -> None:
        assert requires_human_approval(permission, approval) is expected

    async def test_create_rejects_auto_executing_tool(self, database: Database) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        service = ApprovalService(ApprovalRepository(database), registry)

        with pytest.raises(ToolPolicyError, match="does not require human approval") as exc:
            await service.create("calculate", {"expression": "1 + 1"}, now=BASE_TIME)

        assert exc.value.tool_name == "calculate"
        assert exc.value.details["reason"] == "approval_not_required"
        assert await ApprovalRepository(database).list_pending() == []

    async def test_all_non_auto_combinations_can_request_approval(
        self,
        database: Database,
    ) -> None:
        approvals = ApprovalRepository(database)
        audits = AuditRepository(database)
        registry = ToolRegistry()
        combinations = [
            (ToolPermission.READ, ToolApproval.HUMAN),
            (ToolPermission.READ, ToolApproval.AUTO),
            (ToolPermission.WRITE, ToolApproval.NONE),
            (ToolPermission.WRITE, ToolApproval.HUMAN),
            (ToolPermission.WRITE, ToolApproval.AUTO),
            (ToolPermission.ADMIN, ToolApproval.NONE),
            (ToolPermission.ADMIN, ToolApproval.HUMAN),
            (ToolPermission.ADMIN, ToolApproval.AUTO),
        ]
        for index, (permission, approval) in enumerate(combinations):
            tool = FakeWriteTool(f"tool_{index}", permission=permission, approval=approval)
            registry.register(tool)
        service = ApprovalService(approvals, registry)

        for index, (permission, approval) in enumerate(combinations):
            created = await service.create(
                f"tool_{index}",
                {"title": f"Task {index}"},
                actor="requester",
                now=BASE_TIME + timedelta(seconds=index),
            )
            assert created.status == ApprovalStatus.PENDING
            events = await audits.get_events_by_approval_id(created.id)
            assert events[0].actor == "requester"
            assert events[0].details is not None
            assert events[0].details[PERMISSION_DETAIL_KEY] == permission.value
            assert events[0].details[APPROVAL_REQUIREMENT_DETAIL_KEY] == approval.value


class TestToolResolution:
    """Tool registry, schema, and metadata validation."""

    async def test_missing_tool_raises_tool_not_found(self, database: Database) -> None:
        service = ApprovalService(ApprovalRepository(database), ToolRegistry())
        with pytest.raises(ToolNotFoundError, match="missing_tool"):
            await service.create("missing_tool", {}, now=BASE_TIME)

    @pytest.mark.parametrize("tool_name", ["", "   ", "\t", cast(Any, 123)])
    async def test_blank_or_non_string_tool_name_is_rejected(
        self,
        database: Database,
        tool_name: str,
    ) -> None:
        service = ApprovalService(ApprovalRepository(database), ToolRegistry())
        with pytest.raises(ValidationError, match="tool_name"):
            await service.create(tool_name, {}, now=BASE_TIME)

    @pytest.mark.parametrize(
        "tool",
        [
            FakeWriteTool(schema_error=RuntimeError("schema exploded")),
            FakeWriteTool(permission_error=RuntimeError("permission exploded")),
            FakeWriteTool(approval_error=RuntimeError("approval exploded")),
        ],
    )
    async def test_broken_tool_definition_is_wrapped_safely(
        self,
        database: Database,
        tool: FakeWriteTool,
    ) -> None:
        registry = ToolRegistry()
        registry.register(tool)
        service = ApprovalService(ApprovalRepository(database), registry)

        with pytest.raises(ToolPolicyError, match="could not be validated") as exc:
            await service.create(tool._name, {"title": "Plan"}, now=BASE_TIME)

        assert exc.value.details["reason"] == "tool_definition_unavailable"
        assert "exploded" not in str(exc.value)

    async def test_tool_name_property_failure_is_wrapped_safely(
        self,
        database: Database,
    ) -> None:
        tool = FakeWriteTool()
        registry = _registry(tool)
        tool._name_error = RuntimeError("name exploded")
        service = ApprovalService(ApprovalRepository(database), registry)

        with pytest.raises(ToolPolicyError, match="could not be validated") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

        assert exc.value.details["reason"] == "tool_definition_unavailable"
        assert "exploded" not in str(exc.value)

    async def test_invalid_schema_object_is_rejected(self, database: Database) -> None:
        tool = FakeWriteTool(schema_value=object())
        service = ApprovalService(ApprovalRepository(database), _registry(tool))

        with pytest.raises(ToolPolicyError, match="schema metadata is invalid") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

        assert exc.value.details["reason"] == "invalid_schema"

    @pytest.mark.parametrize(
        "tool",
        [
            FakeWriteTool(permission="write"),
            FakeWriteTool(approval="human"),
        ],
    )
    async def test_invalid_permission_metadata_is_rejected(
        self,
        database: Database,
        tool: FakeWriteTool,
    ) -> None:
        service = ApprovalService(ApprovalRepository(database), _registry(tool))

        with pytest.raises(ToolPolicyError, match="permission metadata is invalid") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

        assert exc.value.details["reason"] == "invalid_metadata"

    @pytest.mark.parametrize(
        "tool",
        [
            FakeWriteTool(schema_name="other_tool"),
            FakeWriteTool(name="renamed", schema_name="write_note"),
        ],
    )
    async def test_name_mismatch_is_rejected(
        self,
        database: Database,
        tool: FakeWriteTool,
    ) -> None:
        registry = ToolRegistry()
        # Inject a mismatched registration without tripping duplicate checks.
        registry._tools["write_note"] = tool
        service = ApprovalService(ApprovalRepository(database), registry)

        with pytest.raises(ToolPolicyError, match="schema name does not match") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)
        assert exc.value.details["reason"] == "name_mismatch"

    @pytest.mark.parametrize(
        "tool",
        [
            FakeWriteTool(schema_permission=ToolPermission.READ),
            FakeWriteTool(schema_approval=ToolApproval.NONE),
        ],
    )
    async def test_schema_metadata_conflict_is_rejected(
        self,
        database: Database,
        tool: FakeWriteTool,
    ) -> None:
        service = ApprovalService(ApprovalRepository(database), _registry(tool))

        with pytest.raises(ToolPolicyError, match="schema permission metadata") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

        assert exc.value.details["reason"] == "metadata_mismatch"


class TestCreateValidation:
    """Creation, validation errors, metadata checks, and audit propagation."""

    async def test_create_persists_validated_arguments_and_audit(
        self,
        database: Database,
    ) -> None:
        tool = FakeWriteTool()
        service, _, approvals, audits = _service(database, tool)
        arguments = {"title": "Plan"}

        created = await service.create(
            "write_note",
            arguments,
            permission=ToolPermission.WRITE,
            approval_requirement=ToolApproval.HUMAN,
            actor="alice",
            expires_at=BASE_TIME + timedelta(hours=1),
            now=BASE_TIME,
            details={
                "source": "ui",
                "password": "hunter2",
                "permission": "admin",
                "approval_requirement": "none",
                "tool_name": "spoofed",
            },
        )

        assert created.status == ApprovalStatus.PENDING
        assert created.tool_name == "write_note"
        assert dict(created.arguments) == {"title": "Plan", "priority": "normal"}
        assert created.created_at == BASE_TIME
        assert created.updated_at == BASE_TIME
        assert created.expires_at == BASE_TIME + timedelta(hours=1)
        assert tool.validated_inputs[0] == {"title": "Plan"}
        loaded = await approvals.get_by_id(created.id)
        assert loaded is not None and dict(loaded.arguments) == dict(created.arguments)
        with pytest.raises(TypeError):
            loaded.arguments["title"] = "changed"  # type: ignore[index]

        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created"]
        event = events[0]
        assert event.actor == "alice"
        assert event.previous_status is None
        assert event.new_status == ApprovalStatus.PENDING
        assert event.details == {
            "tool_name": "write_note",
            "permission": "write",
            "approval_requirement": "human",
            "source": "ui",
            "password": "[REDACTED]",
        }

    async def test_create_accepts_string_permission_metadata(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            permission="write",
            approval_requirement="human",
            now=BASE_TIME,
        )
        assert created.status == ApprovalStatus.PENDING

    async def test_create_accepts_enum_permission_metadata(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            permission=ToolPermission.WRITE,
            approval_requirement=ToolApproval.HUMAN,
            now=BASE_TIME,
        )
        assert created.status == ApprovalStatus.PENDING

    async def test_create_persistence_failure_rolls_back_and_is_safe(
        self,
        database: Database,
    ) -> None:
        service, _, approvals, audits = _service(database)
        async with database.connection() as connection:
            await connection.execute(
                """
                CREATE TRIGGER fail_created_audit
                BEFORE INSERT ON audit_events
                WHEN NEW.event_type = 'created'
                BEGIN
                    SELECT RAISE(ABORT, 'simulated audit write failure');
                END
                """
            )

        with pytest.raises(PersistenceError) as exc:
            await service.create(
                "write_note",
                {"title": "Plan"},
                actor="requester",
                now=BASE_TIME,
            )

        assert "simulated audit write failure" not in str(exc.value)
        assert await approvals.list_pending(now=BASE_TIME, include_expired=True) == []
        assert await audits.get_events_by_approval_id("ffffffffffffffff") == []

    async def test_create_normalizes_aware_timestamps(self, database: Database) -> None:
        service, _, approvals, _ = _service(database)
        offset = timezone(timedelta(hours=-5))
        aware_now = datetime(2026, 6, 1, 7, 0, 0, tzinfo=offset)
        aware_expiry = aware_now + timedelta(hours=2)

        created = await service.create(
            "write_note",
            {"title": "Plan"},
            now=aware_now,
            expires_at=aware_expiry,
        )

        assert created.created_at == BASE_TIME
        assert created.expires_at == BASE_TIME + timedelta(hours=2)
        assert created.created_at.tzinfo is None
        assert created.expires_at is not None and created.expires_at.tzinfo is None
        loaded = await approvals.get_by_id(created.id)
        assert loaded is not None and loaded.expires_at == BASE_TIME + timedelta(hours=2)

    async def test_create_rejects_permission_metadata_mismatch(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ToolPolicyError, match="Submitted permission metadata") as exc:
            await service.create(
                "write_note",
                {"title": "Plan"},
                permission=ToolPermission.READ,
                now=BASE_TIME,
            )
        assert exc.value.details["reason"] == "permission_mismatch"

        with pytest.raises(ToolPolicyError, match="Submitted approval metadata") as exc:
            await service.create(
                "write_note",
                {"title": "Plan"},
                approval_requirement=ToolApproval.NONE,
                now=BASE_TIME,
            )
        assert exc.value.details["reason"] == "approval_mismatch"

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"permission": "root"}, "Invalid permission metadata"),
            ({"permission": 7}, "Invalid permission metadata"),
            ({"approval_requirement": "maybe"}, "Invalid approval requirement metadata"),
            ({"approval_requirement": 7}, "Invalid approval requirement metadata"),
        ],
    )
    async def test_create_rejects_invalid_supplied_metadata(
        self,
        database: Database,
        kwargs: dict[str, Any],
        message: str,
    ) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError, match=message):
            await service.create(
                "write_note",
                {"title": "Plan"},
                now=BASE_TIME,
                **kwargs,
            )

    @pytest.mark.parametrize(
        "arguments",
        [
            {"title": "Plan", "extra": "no"},
            {"title": 123},
            {},
            {"title": "Plan", "priority": []},
        ],
    )
    async def test_create_rejects_schema_invalid_arguments(
        self,
        database: Database,
        arguments: dict[str, Any],
    ) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError, match="Invalid arguments for tool 'write_note'"):
            await service.create("write_note", arguments, now=BASE_TIME)

    @pytest.mark.parametrize(
        "arguments",
        [
            ["title"],
            {"title": "Plan", "bad": {1, 2}},
            {"title": "Plan", "bad": float("nan")},
            {"title": object()},
            {1: "non-string key"},
        ],
    )
    async def test_create_rejects_non_json_arguments(
        self,
        database: Database,
        arguments: Any,
    ) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError):
            await service.create("write_note", arguments, now=BASE_TIME)

    async def test_create_accepts_none_arguments_when_optional(self, database: Database) -> None:
        tool = FakeWriteTool(
            schema_arguments={
                "title": ToolArgumentSchema(type="string", description="Title", default="Untitled")
            }
        )
        service, _, _, _ = _service(database, tool)
        created = await service.create("write_note", None, now=BASE_TIME)
        assert dict(created.arguments) == {"title": "Untitled"}

    async def test_create_rejects_non_mapping_details(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError, match="Audit details"):
            await service.create(
                "write_note",
                {"title": "Plan"},
                now=BASE_TIME,
                details=cast(Any, ["not", "mapping"]),
            )

    async def test_create_rejects_invalid_expiry(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError, match="expiry"):
            await service.create(
                "write_note",
                {"title": "Plan"},
                now=BASE_TIME,
                expires_at=cast(Any, "tomorrow"),
            )

        for expires_at in (BASE_TIME, BASE_TIME - timedelta(seconds=1)):
            with pytest.raises(ValidationError, match="could not be validated"):
                await service.create(
                    "write_note",
                    {"title": "Plan"},
                    now=BASE_TIME,
                    expires_at=expires_at,
                )

    async def test_create_rejects_invalid_now(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ValidationError, match="Timestamp"):
            await service.create(
                "write_note",
                {"title": "Plan"},
                now=cast(Any, "now"),
            )

    async def test_unexpected_validator_failures_are_safely_classified(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool = FakeWriteTool()
        service, _, _, _ = _service(database, tool)

        def explode(_arguments: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("validator exploded with secret=tok")

        monkeypatch.setattr(tool, "validate_arguments", explode)
        with pytest.raises(ToolPolicyError, match="validation failed unexpectedly") as exc:
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)
        assert exc.value.details["reason"] == "validation_failed"
        assert "tok" not in str(exc.value)

        monkeypatch.setattr(tool, "validate_arguments", lambda _arguments: ["not", "dict"])
        with pytest.raises(ValidationError, match="did not return validated argument mapping"):
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

        monkeypatch.setattr(
            tool,
            "validate_arguments",
            lambda _arguments: {"title": "Plan", "bad": object()},
        )
        with pytest.raises(ValidationError, match="not JSON-serializable"):
            await service.create("write_note", {"title": "Plan"}, now=BASE_TIME)

    async def test_normalize_now_rejects_invalid_values(self) -> None:
        assert normalize_now(None).tzinfo is None
        assert normalize_now(BASE_TIME) == BASE_TIME
        with pytest.raises(ValidationError, match="Timestamp"):
            normalize_now(cast(Any, object()))


class TestRevalidationHelpers:
    """Persisted argument revalidation enforces unchanged schema semantics."""

    async def test_revalidation_returns_validated_persisted_arguments(self) -> None:
        tool = FakeWriteTool()
        approval = ApprovalRequest(
            tool_name="write_note",
            arguments={"title": "Plan", "priority": "normal"},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        assert revalidate_persisted_arguments(tool, approval) == {
            "title": "Plan",
            "priority": "normal",
        }

    async def test_revalidation_rejects_invalid_persisted_arguments(self) -> None:
        tool = FakeWriteTool()
        invalid = ApprovalRequest(
            tool_name="write_note",
            arguments={"title": 5},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        with pytest.raises(ValidationError, match="Stored arguments are no longer valid"):
            revalidate_persisted_arguments(tool, invalid)

        corrupted = ApprovalRequest(
            tool_name="write_note",
            arguments={"title": "Plan"},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        object.__setattr__(corrupted, "arguments", ["not", "a", "mapping"])
        with pytest.raises(ValidationError, match="arguments must be a mapping"):
            revalidate_persisted_arguments(tool, corrupted)

    async def test_revalidation_detects_schema_default_changes(self) -> None:
        tool = FakeWriteTool()
        approval = ApprovalRequest(
            tool_name="write_note",
            arguments={"title": "Plan"},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )
        tool._schema_arguments["new_option"] = ToolArgumentSchema(
            type="string",
            description="Added later",
            default="added",
        )
        with pytest.raises(ValidationError, match="schema changed"):
            revalidate_persisted_arguments(tool, approval)

    async def test_revalidation_wraps_unexpected_validator_behaviors(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool = FakeWriteTool()
        approval = ApprovalRequest(
            tool_name="write_note",
            arguments={"title": "Plan"},
            created_at=BASE_TIME,
            updated_at=BASE_TIME,
        )

        def explode(_arguments: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("boom")

        monkeypatch.setattr(tool, "validate_arguments", explode)
        with pytest.raises(ToolPolicyError, match="revalidation failed unexpectedly") as exc:
            revalidate_persisted_arguments(tool, approval)
        assert exc.value.details["reason"] == "validation_failed"

        monkeypatch.setattr(tool, "validate_arguments", lambda _arguments: ["not", "dict"])
        with pytest.raises(ToolPolicyError, match="revalidation returned an invalid result") as exc:
            revalidate_persisted_arguments(tool, approval)
        assert exc.value.details["reason"] == "validation_result_invalid"

        monkeypatch.setattr(
            tool,
            "validate_arguments",
            lambda _arguments: {"title": "Plan", "bad": object()},
        )
        with pytest.raises(ValidationError, match="could not be revalidated safely"):
            revalidate_persisted_arguments(tool, approval)

    async def test_resolve_tool_definition_returns_verified_metadata(self) -> None:
        tool = FakeWriteTool()
        resolved, permission, approval = resolve_tool_definition(_registry(tool), "write_note")
        assert resolved is tool
        assert permission == ToolPermission.WRITE
        assert approval == ToolApproval.HUMAN


class TestPendingListing:
    """Deterministic pending listing with caller-driven expiry."""

    async def test_list_pending_expires_due_and_orders_deterministically(
        self,
        database: Database,
    ) -> None:
        service, _, _, audits = _service(database)
        first = await service.create(
            "write_note",
            {"title": "first"},
            now=BASE_TIME - timedelta(minutes=3),
        )
        second = await service.create(
            "write_note",
            {"title": "second"},
            now=BASE_TIME - timedelta(minutes=2),
            expires_at=BASE_TIME + timedelta(hours=1),
        )
        third = await service.create(
            "write_note",
            {"title": "third"},
            now=BASE_TIME - timedelta(minutes=1),
        )
        expired = await service.create(
            "write_note",
            {"title": "already-due"},
            now=BASE_TIME - timedelta(minutes=5),
            expires_at=BASE_TIME - timedelta(minutes=1),
        )

        pending = await service.list_pending(now=BASE_TIME, actor="sweeper")

        assert [item.id for item in pending] == [first.id, second.id, third.id]
        loaded = await ApprovalRepository(database).get_by_id(expired.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        events = await audits.get_events_by_approval_id(expired.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[1].actor == "sweeper"

        page = await service.list_pending(now=BASE_TIME, limit=1, offset=1)
        assert [item.id for item in page] == [second.id]

        with pytest.raises(ValueError, match="limit"):
            await service.list_pending(limit=0)
        with pytest.raises(ValueError, match="offset"):
            await service.list_pending(offset=-1)
        with pytest.raises(ValidationError, match="Timestamp"):
            await service.list_pending(now=cast(Any, "bad"))

    async def test_get_by_id_is_optional_while_operations_require_existing(
        self,
        database: Database,
    ) -> None:
        service, _, _, audits = _service(database)
        missing_id = "ffffffffffffffff"

        assert await service.get_by_id(missing_id) is None
        for operation in (service.approve, service.reject, service.expire):
            with pytest.raises(ApprovalNotFoundError):
                await operation(missing_id, now=BASE_TIME)
        assert await audits.get_events_by_approval_id(missing_id) == []

        created = await _pending(service)
        loaded = await service.get_by_id(created.id)
        assert loaded is not None and loaded.id == created.id


class TestApprovalDecisions:
    """Approve, reject, and expiry decisions with audit and expiry enforcement."""

    async def test_approve_transitions_and_propagates_actor_and_audit(
        self,
        database: Database,
    ) -> None:
        service, _, approvals, audits = _service(database)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            actor="requester",
            now=BASE_TIME,
            expires_at=BASE_TIME + timedelta(hours=1),
        )
        approval_time = BASE_TIME + timedelta(minutes=5)

        approved = await service.approve(
            created.id,
            actor="reviewer",
            now=approval_time,
            details={"reason": "looks good", "token": "secret-token"},
        )

        assert approved.status == ApprovalStatus.APPROVED
        assert approved.updated_at == approval_time
        loaded = await approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.APPROVED
        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "approved"]
        assert events[1].actor == "reviewer"
        assert events[1].previous_status == ApprovalStatus.PENDING
        assert events[1].new_status == ApprovalStatus.APPROVED
        assert events[1].details == {
            "tool_name": "write_note",
            "reason": "looks good",
            "token": "[REDACTED]",
        }

    async def test_reject_transitions_and_propagates_actor_and_audit(
        self,
        database: Database,
    ) -> None:
        service, _, approvals, audits = _service(database)
        created = await _pending(service)
        rejection_time = BASE_TIME + timedelta(minutes=2)

        rejected = await service.reject(
            created.id,
            actor="reviewer",
            now=rejection_time,
            details={"reason": "unsafe"},
        )

        assert rejected.status == ApprovalStatus.REJECTED
        assert rejected.updated_at == rejection_time
        loaded = await approvals.get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.REJECTED
        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "rejected"]
        assert events[1].actor == "reviewer"
        assert events[1].previous_status == ApprovalStatus.PENDING
        assert events[1].new_status == ApprovalStatus.REJECTED
        assert events[1].details == {"tool_name": "write_note", "reason": "unsafe"}

    async def test_approve_and_reject_missing_request(self, database: Database) -> None:
        service, _, _, _ = _service(database)
        with pytest.raises(ApprovalNotFoundError):
            await service.approve("ffffffffffffffff")
        with pytest.raises(ApprovalNotFoundError):
            await service.reject("ffffffffffffffff")

    @pytest.mark.parametrize("decision", ["approve", "reject"])
    async def test_due_request_is_expired_instead_of_decided(
        self,
        database: Database,
        decision: str,
    ) -> None:
        service, _, _, audits = _service(database)
        expiry = BASE_TIME + timedelta(minutes=1)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )
        operation = getattr(service, decision)

        with pytest.raises(ApprovalExpiredError, match="has expired") as exc:
            await operation(
                created.id,
                actor="reviewer",
                now=expiry,
                details={"reason": "late"},
            )

        assert exc.value.current_status == ApprovalStatus.EXPIRED.value
        assert await ApprovalRepository(database).get_by_id(created.id) is not None
        loaded = await ApprovalRepository(database).get_by_id(created.id)
        assert loaded is not None and loaded.status == ApprovalStatus.EXPIRED
        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[1].actor == "reviewer"
        assert events[1].details == {"tool_name": "write_note", "reason": "late"}

    @pytest.mark.parametrize("decision", ["approve", "reject"])
    async def test_already_expired_request_is_rejected(
        self,
        database: Database,
        decision: str,
    ) -> None:
        service, _, _, audits = _service(database)
        expiry = BASE_TIME + timedelta(minutes=1)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )
        await service.expire(created.id, now=expiry, actor="sweeper")
        operation = getattr(service, decision)

        with pytest.raises(ApprovalExpiredError, match="already expired") as exc:
            await operation(created.id, now=expiry + timedelta(minutes=1))

        assert exc.value.current_status == ApprovalStatus.EXPIRED.value
        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]

    async def test_decisions_reject_already_decided_and_terminal_states(
        self,
        database: Database,
    ) -> None:
        service, _, _, _ = _service(database)
        created = await _pending(service)
        await service.approve(created.id, now=BASE_TIME + timedelta(minutes=1))

        with pytest.raises(ConflictError, match="already approved"):
            await service.approve(created.id, now=BASE_TIME + timedelta(minutes=2))
        with pytest.raises(InvalidStateTransitionError):
            await service.reject(created.id, now=BASE_TIME + timedelta(minutes=2))

        rejected = await _pending(service)
        await service.reject(rejected.id, now=BASE_TIME + timedelta(minutes=1))
        with pytest.raises(ConflictError, match="already rejected"):
            await service.reject(rejected.id, now=BASE_TIME + timedelta(minutes=2))
        with pytest.raises(InvalidStateTransitionError):
            await service.approve(rejected.id, now=BASE_TIME + timedelta(minutes=2))

    async def test_expire_transitions_only_due_pending_requests(
        self,
        database: Database,
    ) -> None:
        service, _, approvals, audits = _service(database)
        expiry = BASE_TIME + timedelta(minutes=5)
        created = await service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )

        with pytest.raises(ConflictError, match="not yet expired"):
            await service.expire(created.id, now=expiry - timedelta(seconds=1))
        still_pending = await approvals.get_by_id(created.id)
        assert still_pending is not None and still_pending.status == ApprovalStatus.PENDING

        expired = await service.expire(
            created.id,
            actor="sweeper",
            now=expiry,
            details={"reason": "timeout", "api_key": "secret"},
        )
        assert expired.status == ApprovalStatus.EXPIRED
        assert expired.updated_at == expiry
        events = await audits.get_events_by_approval_id(created.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[1].actor == "sweeper"
        assert events[1].details == {
            "tool_name": "write_note",
            "reason": "timeout",
            "api_key": "[REDACTED]",
        }

        with pytest.raises(ApprovalExpiredError, match="already expired"):
            await service.expire(created.id, now=expiry + timedelta(minutes=1))
        with pytest.raises(ApprovalNotFoundError):
            await service.expire("ffffffffffffffff", now=expiry)

    async def test_expire_handles_approved_requests_and_rejects_terminal_states(
        self,
        database: Database,
    ) -> None:
        service, _, _, audits = _service(database)
        no_expiry = await _pending(service)
        with pytest.raises(ConflictError, match="not yet expired"):
            await service.expire(no_expiry.id, now=BASE_TIME + timedelta(days=1))

        expiry = BASE_TIME + timedelta(minutes=5)
        approved_due = await service.create(
            "write_note",
            {"title": "Plan"},
            now=BASE_TIME,
            expires_at=expiry,
        )
        await service.approve(
            approved_due.id, actor="reviewer", now=BASE_TIME + timedelta(minutes=1)
        )
        with pytest.raises(ConflictError, match="not yet expired"):
            await service.expire(approved_due.id, now=expiry - timedelta(seconds=1))
        still_approved = await service.get_by_id(approved_due.id)
        assert still_approved is not None and still_approved.status == ApprovalStatus.APPROVED

        expired = await service.expire(approved_due.id, actor="sweeper", now=expiry)
        assert expired.status == ApprovalStatus.EXPIRED
        events = await audits.get_events_by_approval_id(approved_due.id)
        assert [event.event_type for event in events] == ["created", "approved", "expired"]
        assert events[-1].previous_status == ApprovalStatus.APPROVED
        assert events[-1].new_status == ApprovalStatus.EXPIRED

        rejected = await _pending(service)
        await service.reject(rejected.id, now=BASE_TIME + timedelta(minutes=1))
        with pytest.raises(InvalidStateTransitionError):
            await service.expire(rejected.id, now=BASE_TIME + timedelta(days=1))

    async def test_expire_due_bulk_expires_only_due_pending_requests(
        self,
        database: Database,
    ) -> None:
        service, _, approvals, audits = _service(database)
        due = await service.create(
            "write_note",
            {"title": "due"},
            now=BASE_TIME,
            expires_at=BASE_TIME + timedelta(minutes=1),
        )
        future = await service.create(
            "write_note",
            {"title": "future"},
            now=BASE_TIME,
            expires_at=BASE_TIME + timedelta(minutes=5),
        )
        approved_due = await service.create(
            "write_note",
            {"title": "approved"},
            now=BASE_TIME,
            expires_at=BASE_TIME + timedelta(minutes=1),
        )
        await service.approve(approved_due.id, now=BASE_TIME)

        expired = await service.expire_due(now=BASE_TIME + timedelta(minutes=2), actor="sweeper")

        assert [item.id for item in expired] == [due.id]
        assert expired[0].status == ApprovalStatus.EXPIRED
        future_loaded = await approvals.get_by_id(future.id)
        assert future_loaded is not None and future_loaded.status == ApprovalStatus.PENDING
        approved_loaded = await approvals.get_by_id(approved_due.id)
        assert approved_loaded is not None and approved_loaded.status == ApprovalStatus.APPROVED
        events = await audits.get_events_by_approval_id(due.id)
        assert [event.event_type for event in events] == ["created", "expired"]
        assert events[1].actor == "sweeper"

        with pytest.raises(ValidationError, match="Timestamp"):
            await service.expire_due(now=cast(Any, "bad"))
        with pytest.raises(ValidationError, match="Timestamp"):
            await service.expire(approved_due.id, now=cast(Any, "bad"))
        with pytest.raises(ValidationError, match="Timestamp"):
            await service.approve(approved_due.id, now=cast(Any, "bad"))
        with pytest.raises(ValidationError, match="Timestamp"):
            await service.reject(approved_due.id, now=cast(Any, "bad"))
