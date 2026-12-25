"""Abstract base interface for Autobot tools."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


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
    items: ToolArgumentSchema | None = Field(default=None, description="Schema for array elements")
    properties: dict[str, ToolArgumentSchema] | None = Field(
        default=None, description="Schemas for object properties"
    )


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
    """Result of tool execution.

    ``success=True`` reports a completed execution. ``success=False`` reports a
    failure, but by default that failure is ambiguous: callers must assume an
    external side effect may have occurred. A tool that can guarantee no side
    effect occurred must explicitly opt in with
    ``confirmed_no_side_effect=True``; only then may coordination persist
    terminal ``FAILED`` instead of requiring reconciliation.
    """

    success: bool = Field(description="Whether execution succeeded")
    data: Any = Field(default=None, description="Result data")
    error: str | None = Field(default=None, description="Error message if failed")
    confirmed_no_side_effect: bool = Field(
        default=False,
        description=(
            "Only valid when success is false. Set to true only when the tool "
            "guarantees that no external side effect occurred."
        ),
    )

    @model_validator(mode="after")
    def _validate_side_effect_confirmation(self) -> ToolResult:
        """Keep the no-side-effect confirmation scoped to failed results."""
        if self.confirmed_no_side_effect and self.success:
            raise ValueError("confirmed_no_side_effect is only valid when success is false")
        return self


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

    @property
    def supports_concurrent_execution(self) -> bool:
        """Whether independent calls may safely overlap on this tool instance.

        Opt in only when execution is read-only, reentrant, and independent
        across calls in the same LLM tool-call batch. Shared mutable state,
        request-scoped clients, and external side effects must remain opt-out.
        """
        return False

    @abstractmethod
    def get_schema(self) -> ToolSchema:
        """Get the complete tool schema for LLM function calling."""
        ...

    @abstractmethod
    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute the tool with validated arguments.

        Error reporting contract:

        - Return ``ToolResult(success=True, data=...)`` only after the action
          completed.
        - Return ``ToolResult(success=False, ...)`` when execution failed. This
          is ambiguous by default because external side effects may have
          occurred. Set ``confirmed_no_side_effect=True`` only when the tool can
          guarantee that no side effect happened or is in flight.
        - Raise :class:`app.core.exceptions.ConfirmedNoSideEffectError` only when
          the tool can guarantee a failure occurred before any side effect.
          Coordination persists that explicit outcome as terminal ``FAILED``.
        - Any generic :class:`app.core.exceptions.ToolError`, unexpected
          exception, timeout, connection/parsing error, unknown return value, or
          cancellation is treated as ambiguous and requires manual
          reconciliation with no automatic retry.

        Args:
            arguments: Validated, independent tool arguments.

        Returns:
            ToolResult with success status, data, error, and explicit
            no-side-effect confirmation when applicable.
        """
        ...

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate arguments against the tool's declared JSON-like schema."""
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")

        schema = self.get_schema()
        allowed_args = set(schema.arguments)
        unexpected = set(arguments) - allowed_args
        if unexpected:
            raise ValueError(f"Unexpected argument(s): {', '.join(sorted(unexpected))}")

        validated: dict[str, Any] = {}
        for arg_name, arg_schema in schema.arguments.items():
            if arg_name not in arguments:
                if arg_schema.required:
                    raise ValueError(f"Required argument '{arg_name}' is missing")
                if arg_schema.default is not None:
                    # Validate default value through _validate_type to enforce
                    # type/enum constraints
                    validated[arg_name] = self._validate_type(
                        arg_schema.default, arg_schema, arg_name
                    )
                continue

            value = self._validate_type(arguments[arg_name], arg_schema, arg_name)
            validated[arg_name] = value
        return validated

    def _validate_type(self, value: Any, arg_schema: ToolArgumentSchema, arg_name: str) -> Any:
        """Validate a value, including nested array/object schemas when declared."""
        expected = arg_schema.type
        supported = {"string", "integer", "number", "boolean", "array", "object"}
        if expected not in supported:
            raise ValueError(f"Unsupported schema type '{expected}' for '{arg_name}'")

        if value is None:
            if arg_schema.required:
                raise ValueError(f"Required argument '{arg_name}' cannot be null")
            # For optional None values, still validate enum constraints if present
            if arg_schema.enum is not None and None not in arg_schema.enum:
                raise ValueError(f"Argument '{arg_name}' must be one of {arg_schema.enum}")
            return None

        if expected == "string" and not isinstance(value, str):
            raise ValueError(f"Argument '{arg_name}' must be a string")
        if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"Argument '{arg_name}' must be an integer")
        if expected == "number":
            import math

            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"Argument '{arg_name}' must be a number")
            if not math.isfinite(value):
                raise ValueError(f"Argument '{arg_name}' must be finite")
        if expected == "boolean" and not isinstance(value, bool):
            raise ValueError(f"Argument '{arg_name}' must be a boolean")
        if expected == "array":
            if not isinstance(value, list):
                raise ValueError(f"Argument '{arg_name}' must be an array")
            item_schema = getattr(arg_schema, "items", None)
            if item_schema is not None:
                value = [self._validate_type(item, item_schema, f"{arg_name}[]") for item in value]
        if expected == "object":
            if not isinstance(value, dict):
                raise ValueError(f"Argument '{arg_name}' must be an object")
            properties = getattr(arg_schema, "properties", None)
            if properties is not None:
                extra = set(value) - set(properties)
                if extra:
                    raise ValueError(
                        f"Unexpected nested argument(s) for '{arg_name}': "
                        f"{', '.join(sorted(extra))}"
                    )
                nested: dict[str, Any] = {}
                for key, nested_schema in properties.items():
                    if key in value:
                        nested[key] = self._validate_type(
                            value[key], nested_schema, f"{arg_name}.{key}"
                        )
                    elif nested_schema.required:
                        raise ValueError(f"Required argument '{arg_name}.{key}' is missing")
                    elif nested_schema.default is not None:
                        # Validate nested default value through _validate_type to
                        # enforce type/enum constraints
                        nested[key] = self._validate_type(
                            nested_schema.default, nested_schema, f"{arg_name}.{key}"
                        )
                value = nested

        # Validate enum constraint after type validation for all levels
        if arg_schema.enum is not None and value not in arg_schema.enum:
            raise ValueError(f"Argument '{arg_name}' must be one of {arg_schema.enum}")

        return value

    @staticmethod
    def _argument_json_schema(arg_schema: ToolArgumentSchema) -> dict[str, Any]:
        """Render a declared argument schema recursively as JSON Schema."""
        result: dict[str, Any] = {
            "type": arg_schema.type,
            "description": arg_schema.description,
        }
        if arg_schema.enum is not None:
            result["enum"] = arg_schema.enum
        if arg_schema.default is not None:
            result["default"] = arg_schema.default
        if arg_schema.items is not None:
            result["items"] = BaseTool._argument_json_schema(arg_schema.items)
        if arg_schema.properties is not None:
            nested_properties = {
                key: BaseTool._argument_json_schema(value)
                for key, value in arg_schema.properties.items()
            }
            result["properties"] = nested_properties
            result["required"] = [
                key for key, value in arg_schema.properties.items() if value.required
            ]
            result["additionalProperties"] = False
        return result

    def to_llm_function(self) -> dict[str, Any]:
        """Convert the tool schema to OpenAI-compatible function calling format."""
        schema = self.get_schema()
        properties = {
            name: self._argument_json_schema(argument)
            for name, argument in schema.arguments.items()
        }
        required = [name for name, argument in schema.arguments.items() if argument.required]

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


def _json_serialized_bytes(value: Any) -> int:
    """Return the UTF-8 byte size of a value serialized with project conventions."""
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )


def _truncate_string_to_bytes(s: str, max_bytes: int) -> str:
    """Truncate a string at character boundary to fit within max UTF-8 bytes, appending '...'."""
    ellipsis = "..."
    ellipsis_bytes = len(ellipsis.encode("utf-8"))
    if max_bytes <= ellipsis_bytes:
        return ellipsis[:max_bytes]

    budget = max_bytes - ellipsis_bytes
    encoded = s.encode("utf-8")
    if len(encoded) <= budget:
        return s

    result_bytes = b""
    result_chars: list[str] = []
    for ch in s:
        ch_bytes = ch.encode("utf-8")
        if len(result_bytes) + len(ch_bytes) > budget:
            break
        result_bytes += ch_bytes
        result_chars.append(ch)

    return "".join(result_chars) + ellipsis


def _truncate_recursive(value: Any, max_bytes: int) -> Any:
    """Recursively truncate a value to fit within max_bytes when serialized."""
    if max_bytes <= 2:
        return None

    if isinstance(value, str):
        return _truncate_string_to_bytes(value, max_bytes)
    elif isinstance(value, bool):
        return value
    elif isinstance(value, (int, float)):
        return value
    elif value is None:
        return value
    elif isinstance(value, list):
        return _truncate_list(value, max_bytes)
    elif isinstance(value, dict):
        return _truncate_dict(value, max_bytes)
    else:
        return str(value)


def _truncate_list(items: list, max_bytes: int) -> list:
    """Truncate a list by element count to fit within max_bytes when serialized.

    No metadata objects are inserted into array elements, preserving element schema.
    """
    items_budget = max_bytes - 2  # Reserve "[]"
    if items_budget <= 0:
        return []

    result = []
    used = 0

    for i, item in enumerate(items):
        separator_bytes = 1 if i > 0 else 0
        item_bytes = _json_serialized_bytes(item)

        if used + separator_bytes + item_bytes > items_budget:
            break

        result.append(item)
        used += separator_bytes + item_bytes

    return result


def _truncate_dict(mapping: dict, max_bytes: int) -> dict:
    """Truncate a dict by key-value pair count to fit within max_bytes when serialized."""
    items_budget = max_bytes - 2  # Reserve "{}"
    if items_budget <= 0:
        return {}

    result = {}
    used = 0

    for key, val in mapping.items():
        key_bytes = _json_serialized_bytes(key)
        val_bytes = _json_serialized_bytes(val)
        separator_bytes = 1 if result else 0
        entry_bytes = key_bytes + 1 + val_bytes + separator_bytes  # +1 for colon

        if used + entry_bytes > items_budget:
            # If this is the first entry and its value is too large,
            # truncate the value to fit within the remaining budget.
            if not result:
                remaining = items_budget - key_bytes - 1  # -1 for colon
                if remaining > 0:
                    truncated_val = _truncate_recursive(val, remaining)
                    result[key] = truncated_val
            break

        result[key] = val
        used += entry_bytes

    return result


def truncate_tool_result_data(
    data: Any,
    max_bytes: int,
    *,
    success: bool = True,
    error: str | None = None,
) -> tuple[Any, str | None, bool]:
    """Truncate tool result data and/or error so the complete serialized tool response fits within max_bytes.

    The complete tool response is:
        {"success":<bool>,"data":<data>,"error":<str|null>}

    When truncation occurs, data is replaced with:
        {"truncated":true,"original_size_bytes":<int>,"data":<truncated>}

    The error string is truncated at character boundary with "..." appended.

    Args:
        data: The tool result data to potentially truncate.
        max_bytes: Maximum UTF-8 bytes for the complete serialized tool response.
        success: The success status of the tool result (for overhead calculation).
        error: The error message of the tool result (for overhead calculation).

    Returns:
        A tuple of (truncated_data, truncated_error, was_truncated).

    Raises:
        TypeError or ValueError: If data is not JSON-serializable. These are not caught
            here so that existing serialization-error recovery semantics apply.
    """
    # Verify data is JSON-serializable using project conventions.
    # This raises TypeError/ValueError for non-serializable data, which propagates
    # to the caller's existing error handling (not treated as an oversized result).
    json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

    original_bytes = _json_serialized_bytes(data)

    # Truncate oversized error string first.
    truncated_error = error
    error_was_truncated = False
    error_budget = 0  # Initialize for potential use in retry loop
    if error is not None:
        error_bytes = _json_serialized_bytes(error)
        # Compute response size with error truncated to nothing to see if error alone is the problem.
        response_with_empty_error = {
            "success": success,
            "data": data,
            "error": "",
        }
        base_overhead = _json_serialized_bytes(response_with_empty_error)
        # Account for error key and quoting: "error":"<value>"
        error_field_overhead = len('"error":') + 2  # key + quotes around value
        if base_overhead + error_field_overhead + error_bytes > max_bytes:
            # Error alone is too large; truncate it.
            error_budget = max_bytes - base_overhead - error_field_overhead
            if error_budget < 1:
                truncated_error = ""
                error_was_truncated = True
            else:
                truncated_error = _truncate_string_to_bytes(error, error_budget)
                error_was_truncated = True

    # Check if the complete response already fits (with possibly truncated error).
    response = {"success": success, "data": data, "error": truncated_error}
    if _json_serialized_bytes(response) <= max_bytes and not error_was_truncated:
        return data, None, False

    # Compute overhead for everything except the data value
    template = json.dumps(
        {"success": success, "data": "__PLACEHOLDER__", "error": truncated_error},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    overhead = len(template.encode("utf-8")) - len("__PLACEHOLDER__".encode("utf-8"))

    data_budget = max_bytes - overhead

    # Account for truncation metadata wrapper overhead
    # Wrapped data: {"truncated":true,"original_size_bytes":N,"data":<truncated>}
    original_size_str = str(original_bytes)
    metadata_template = json.dumps(
        {"truncated": True, "original_size_bytes": int(original_size_str), "data": "__DATA__"},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    metadata_overhead = len(metadata_template.encode("utf-8")) - len("__DATA__".encode("utf-8"))

    actual_data_budget = max(0, data_budget - metadata_overhead)

    if actual_data_budget < 1:
        # Even the metadata wrapper doesn't fit - use minimal fallback.
        # Truncate the error to fit within the remaining budget.
        remaining = max_bytes - len(
            json.dumps(
                {
                    "success": success,
                    "data": {"truncated": True, "error": "result_too_large"},
                    "error": "",
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        )
        truncated_error = (
            _truncate_string_to_bytes(error, remaining) if error is not None else None
        )
        return {"truncated": True, "error": "result_too_large"}, truncated_error, True

    truncated_data = _truncate_recursive(data, actual_data_budget)

    # Wrap with truncation metadata
    wrapped_data = {
        "truncated": True,
        "original_size_bytes": original_bytes,
        "data": truncated_data,
    }

    # Final verification that the complete response fits
    final_response = {"success": success, "data": wrapped_data, "error": truncated_error}
    if _json_serialized_bytes(final_response) > max_bytes:
        # Still too big - iteratively reduce both data and error budgets
        for _ in range(10):
            actual_data_budget = max(1, actual_data_budget // 2)
            truncated_data = _truncate_recursive(data, actual_data_budget)
            # Also reduce error budget to make room
            error_budget = max(1, error_budget // 2)
            truncated_error = _truncate_string_to_bytes(error, error_budget)
            wrapped_data = {
                "truncated": True,
                "original_size_bytes": original_bytes,
                "data": truncated_data,
            }
            final_response = {"success": success, "data": wrapped_data, "error": truncated_error}
            if _json_serialized_bytes(final_response) <= max_bytes:
                return wrapped_data, truncated_error, True
        # Fallback: minimal response with minimal error
        return {"truncated": True, "error": "result_too_large"}, "", True

    return wrapped_data, truncated_error, True
