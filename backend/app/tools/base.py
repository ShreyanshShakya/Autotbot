"""Abstract base interface for Autobot tools."""

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ToolPermission(StrEnum):
    """Permission levels for tool execution."""

    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


class ToolApproval(StrEnum):
    """Approval requirements for tool execution."""

    NONE = "none"
    HUMAN = "human"
    AUTO = "auto"


class ToolArgumentSchema(BaseModel):
    """Schema for a single tool argument."""

    type: str = Field(description="JSON Schema type")
    description: str = Field(description="Argument description")
    required: bool = Field(default=False, description="Whether argument is required")
    enum: list[Any] | None = Field(default=None, description="Allowed values")
    default: Any = Field(default=None, description="Default value")


class ToolSchema(BaseModel):
    """Complete schema for a tool."""

    name: str = Field(description="Tool name")
    description: str = Field(description="Tool description")
    arguments: dict[str, ToolArgumentSchema] = Field(
        default_factory=dict, description="Tool arguments"
    )
    permission: ToolPermission = Field(
        default=ToolPermission.READ, description="Required permission level"
    )
    approval: ToolApproval = Field(default=ToolApproval.NONE, description="Approval requirement")


class ToolResult(BaseModel):
    """Result of tool execution."""

    success: bool = Field(description="Whether execution succeeded")
    data: Any = Field(default=None, description="Result data")
    error: str | None = Field(default=None, description="Error message if failed")


class BaseTool(ABC):
    """Abstract base class for all Autobot tools.

    All tools must implement the schema and execute methods.
    The registry handles registration, lookup, and LLM schema generation.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable tool description."""
        ...

    @property
    def permission(self) -> ToolPermission:
        """Permission level required to execute this tool."""
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        """Approval requirement for this tool."""
        return ToolApproval.NONE

    @abstractmethod
    def get_schema(self) -> ToolSchema:
        """Get the complete tool schema for LLM function calling."""
        ...

    @abstractmethod
    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute the tool with validated arguments.

        Args:
            arguments: Validated tool arguments.

        Returns:
            ToolResult with success status, data, or error.
        """
        ...

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and coerce arguments against schema.

        Args:
            arguments: Raw arguments from LLM.

        Returns:
            Validated and coerced arguments.

        Raises:
            ValidationError: If arguments are invalid.
        """
        schema = self.get_schema()
        validated = {}

        for arg_name, arg_schema in schema.arguments.items():
            if arg_name in arguments:
                validated[arg_name] = arguments[arg_name]
            elif arg_schema.required:
                raise ValueError(f"Required argument '{arg_name}' is missing")
            elif arg_schema.default is not None:
                validated[arg_name] = arg_schema.default

        return validated

    def to_llm_function(self) -> dict[str, Any]:
        """Convert tool schema to OpenAI function calling format.

        Returns:
            Dictionary compatible with OpenAI function calling API.
        """
        schema = self.get_schema()
        properties = {}
        required = []

        for arg_name, arg_schema in schema.arguments.items():
            prop: dict[str, Any] = {
                "type": arg_schema.type,
                "description": arg_schema.description,
            }
            if arg_schema.enum is not None:
                prop["enum"] = arg_schema.enum
            if arg_schema.default is not None:
                prop["default"] = arg_schema.default

            properties[arg_name] = prop

            if arg_schema.required:
                required.append(arg_name)

        return {
            "type": "function",
            "function": {
                "name": schema.name,
                "description": schema.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }
