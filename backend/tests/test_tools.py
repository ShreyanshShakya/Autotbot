"""Tests for tool registry and base tool interface."""

from typing import Any

import pytest

from app.core.exceptions import ToolNotFoundError, ToolRegistrationError
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
    truncate_tool_result_data,
)
from app.tools.registry import ToolRegistry, get_registry, set_registry


class SampleTool(BaseTool):
    """Sample tool for testing."""

    @property
    def name(self) -> str:
        return "sample_tool"

    @property
    def description(self) -> str:
        return "A sample tool for testing"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "input_text": ToolArgumentSchema(
                    type="string",
                    description="Input text to process",
                    required=True,
                ),
                "max_length": ToolArgumentSchema(
                    type="integer",
                    description="Maximum output length",
                    required=False,
                    default=100,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        input_text = arguments.get("input_text", "")
        max_length = arguments.get("max_length", 100)
        result = input_text[:max_length]
        return ToolResult(success=True, data={"output": result})


class WriteTool(BaseTool):
    """Sample write tool for testing permissions."""

    @property
    def name(self) -> str:
        return "write_tool"

    @property
    def description(self) -> str:
        return "A write tool"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.WRITE

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.HUMAN

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={},
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(success=True, data={"written": True})


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def setup_method(self) -> None:
        """Set up fresh registry for each test."""
        self.registry = ToolRegistry()

    def test_register_tool(self) -> None:
        """Test registering a valid tool."""
        tool = SampleTool()
        self.registry.register(tool)

        assert self.registry.has_tool("sample_tool")
        assert self.registry.get("sample_tool") is tool

    def test_register_duplicate_tool_raises(self) -> None:
        """Test duplicate registration raises error."""
        tool1 = SampleTool()
        tool2 = SampleTool()

        self.registry.register(tool1)
        with pytest.raises(ToolRegistrationError) as exc_info:
            self.registry.register(tool2)

        assert exc_info.value.tool_name == "sample_tool"
        assert "already registered" in str(exc_info.value)

    def test_get_unknown_tool_raises(self) -> None:
        """Test getting unknown tool raises error."""
        with pytest.raises(ToolNotFoundError) as exc_info:
            self.registry.get("unknown_tool")

        assert exc_info.value.tool_name == "unknown_tool"

    def test_list_tools(self) -> None:
        """Test listing registered tools."""
        assert self.registry.list_tools() == []

        self.registry.register(SampleTool())
        self.registry.register(WriteTool())

        tools = self.registry.list_tools()
        assert "sample_tool" in tools
        assert "write_tool" in tools
        assert len(tools) == 2
        assert tools == sorted(tools)  # Should be sorted

    def test_get_schema(self) -> None:
        """Test getting tool schema."""
        tool = SampleTool()
        self.registry.register(tool)

        schema = self.registry.get_schema("sample_tool")
        assert schema.name == "sample_tool"
        assert schema.description == "A sample tool for testing"
        assert "input_text" in schema.arguments
        assert "max_length" in schema.arguments
        assert schema.arguments["input_text"].required is True
        assert schema.arguments["max_length"].required is False
        assert schema.arguments["max_length"].default == 100

    def test_get_all_schemas(self) -> None:
        """Test getting all tool schemas."""
        self.registry.register(SampleTool())
        self.registry.register(WriteTool())

        schemas = self.registry.get_all_schemas()
        assert len(schemas) == 2
        names = {s.name for s in schemas}
        assert names == {"sample_tool", "write_tool"}

    def test_get_llm_functions(self) -> None:
        """Test getting LLM function definitions."""
        self.registry.register(SampleTool())

        functions = self.registry.get_llm_functions()
        assert len(functions) == 1

        func = functions[0]
        assert func["type"] == "function"
        assert func["function"]["name"] == "sample_tool"
        assert func["function"]["description"] == "A sample tool for testing"
        assert "input_text" in func["function"]["parameters"]["properties"]
        assert "max_length" in func["function"]["parameters"]["properties"]
        assert func["function"]["parameters"]["required"] == ["input_text"]
        assert func["function"]["parameters"]["additionalProperties"] is False

    def test_has_tool(self) -> None:
        """Test checking if tool exists."""
        assert self.registry.has_tool("sample_tool") is False

        self.registry.register(SampleTool())
        assert self.registry.has_tool("sample_tool") is True
        assert self.registry.has_tool("unknown") is False

    def test_unregister_tool(self) -> None:
        """Test unregistering a tool."""
        tool = SampleTool()
        self.registry.register(tool)
        assert self.registry.has_tool("sample_tool")

        self.registry.unregister("sample_tool")
        assert self.registry.has_tool("sample_tool") is False

    def test_unregister_unknown_tool_raises(self) -> None:
        """Test unregistering unknown tool raises error."""
        with pytest.raises(ToolNotFoundError):
            self.registry.unregister("unknown")

    def test_clear_registry(self) -> None:
        """Test clearing all tools."""
        self.registry.register(SampleTool())
        self.registry.register(WriteTool())
        assert len(self.registry.list_tools()) == 2

        self.registry.clear()
        assert len(self.registry.list_tools()) == 0

    def test_generation_tracks_successful_mutations_only(self) -> None:
        """Generation changes on every successful mutation and not on failures."""
        assert self.registry.generation == 0
        sample = SampleTool()
        self.registry.register(sample)
        assert self.registry.generation == 1
        assert self.registry.is_unchanged("sample_tool", sample, 1) is True
        assert self.registry.is_unchanged("sample_tool", sample, 0) is False

        with pytest.raises(ToolRegistrationError):
            self.registry.register(SampleTool())
        assert self.registry.generation == 1
        with pytest.raises(ToolNotFoundError):
            self.registry.unregister("unknown")
        assert self.registry.generation == 1

        write = WriteTool()
        self.registry.register(write)
        assert self.registry.generation == 2
        assert self.registry.is_unchanged("sample_tool", sample, 1) is False
        assert self.registry.is_unchanged("write_tool", write, 2) is True

        self.registry.unregister("sample_tool")
        assert self.registry.generation == 3
        assert self.registry.is_unchanged("sample_tool", sample, 1) is False

        self.registry.clear()
        assert self.registry.generation == 4
        assert self.registry.is_unchanged("write_tool", write, 2) is False


class TestGlobalRegistry:
    """Tests for global registry functions."""

    def setup_method(self) -> None:
        """Set up fresh global registry."""
        set_registry(ToolRegistry())

    def test_get_registry_returns_instance(self) -> None:
        """Test get_registry returns registry instance."""
        registry = get_registry()
        assert isinstance(registry, ToolRegistry)

    def test_get_registry_is_singleton(self) -> None:
        """Test get_registry returns same instance."""
        registry1 = get_registry()
        registry2 = get_registry()
        assert registry1 is registry2

    def test_set_registry(self) -> None:
        """Test set_registry replaces global instance."""
        original = get_registry()
        new_registry = ToolRegistry()
        set_registry(new_registry)
        assert get_registry() is new_registry
        assert get_registry() is not original


class TestBaseTool:
    """Tests for BaseTool abstract interface."""

    def test_validate_arguments_required(self) -> None:
        """Test validation of required arguments."""
        tool = SampleTool()

        # Valid arguments
        validated = tool.validate_arguments({"input_text": "hello"})
        assert validated["input_text"] == "hello"
        assert validated["max_length"] == 100  # default

        # Missing required argument
        with pytest.raises(ValueError) as exc_info:
            tool.validate_arguments({})
        assert "Required argument 'input_text' is missing" in str(exc_info.value)

    def test_validate_arguments_optional_with_default(self) -> None:
        """Test validation of optional arguments with defaults."""
        tool = SampleTool()

        validated = tool.validate_arguments({"input_text": "hello", "max_length": 50})
        assert validated["max_length"] == 50

    def test_to_llm_function(self) -> None:
        """Test conversion to LLM function format."""
        tool = SampleTool()
        func = tool.to_llm_function()

        assert func["type"] == "function"
        assert func["function"]["name"] == "sample_tool"
        assert "input_text" in func["function"]["parameters"]["properties"]
        assert func["function"]["parameters"]["properties"]["input_text"]["type"] == "string"
        assert func["function"]["parameters"]["required"] == ["input_text"]
        assert func["function"]["parameters"]["additionalProperties"] is False

    def test_permission_and_approval_defaults(self) -> None:
        """Test default permission and approval values."""
        tool = SampleTool()
        assert tool.permission == ToolPermission.READ
        assert tool.approval == ToolApproval.NONE

    def test_write_tool_permissions(self) -> None:
        """Test write tool has correct permissions."""
        tool = WriteTool()
        assert tool.permission == ToolPermission.WRITE
        assert tool.approval == ToolApproval.HUMAN


class TestToolSchema:
    """Tests for ToolSchema model."""

    def test_tool_schema_creation(self) -> None:
        """Test creating a tool schema."""
        schema = ToolSchema(
            name="test",
            description="Test tool",
            arguments={
                "arg1": ToolArgumentSchema(type="string", description="Arg 1", required=True),
            },
        )

        assert schema.name == "test"
        assert schema.permission == ToolPermission.READ
        assert schema.approval == ToolApproval.NONE

    def test_tool_schema_with_permissions(self) -> None:
        """Test tool schema with custom permissions."""
        schema = ToolSchema(
            name="test",
            description="Test tool",
            arguments={},
            permission=ToolPermission.ADMIN,
            approval=ToolApproval.AUTO,
        )

        assert schema.permission == ToolPermission.ADMIN
        assert schema.approval == ToolApproval.AUTO


class TestToolResultTruncation:
    """Tests for bounded serialization of tool results."""

    def test_oversized_error_is_truncated_without_wrapping_fitting_data(self) -> None:
        data = {"status": "ok", "count": 3}
        max_bytes = 128

        truncated_data, truncated_error, was_truncated = truncate_tool_result_data(
            data,
            max_bytes,
            success=False,
            error="provider detail " * 100,
        )

        response = {
            "success": False,
            "data": truncated_data,
            "error": truncated_error,
        }
        import json

        assert truncated_data == data
        assert truncated_error is not None
        assert len(truncated_error) < len("provider detail " * 100)
        assert was_truncated is True
        assert len(
            json.dumps(
                response,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ) <= max_bytes

    def test_fitting_error_and_data_are_returned_unchanged(self) -> None:
        data = {"status": "ok"}
        error = "brief error"

        truncated_data, truncated_error, was_truncated = truncate_tool_result_data(
            data,
            256,
            success=False,
            error=error,
        )

        assert truncated_data == data
        assert truncated_error == error
        assert was_truncated is False


class TestToolResult:
    """Tests for ToolResult model."""

    def test_success_result(self) -> None:
        """Test successful tool result."""
        result = ToolResult(success=True, data={"key": "value"})
        assert result.success is True
        assert result.data == {"key": "value"}
        assert result.error is None

    def test_error_result(self) -> None:
        """Test error tool result."""
        result = ToolResult(success=False, error="Something went wrong")
        assert result.success is False
        assert result.data is None
        assert result.error == "Something went wrong"
