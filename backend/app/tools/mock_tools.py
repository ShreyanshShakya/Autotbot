"""Mock tools for testing the agent orchestration."""

import math
import re
from typing import Any

from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)


class CalculatorTool(BaseTool):
    """Calculator tool for safe arithmetic evaluation."""

    @property
    def name(self) -> str:
        return "calculate"

    @property
    def description(self) -> str:
        return (
            "Perform safe arithmetic calculations. Supports basic operations: "
            "+, -, *, /, parentheses, and basic functions like sqrt, pow."
        )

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
                "expression": ToolArgumentSchema(
                    type="string",
                    description=(
                        "Mathematical expression to evaluate "
                        "(e.g., '2 + 3 * 4', 'sqrt(16)', 'pow(2, 3)')"
                    ),
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        expression = arguments.get("expression", "")

        if not expression or not expression.strip():
            return ToolResult(
                success=False,
                error="Expression cannot be empty",
            )

        try:
            result = self._safe_eval(expression.strip())
            return ToolResult(
                success=True,
                data={"result": result, "expression": expression},
            )
        except ValueError as e:
            return ToolResult(
                success=False,
                error=str(e),
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Calculation failed: {type(e).__name__}",
            )

    def _safe_eval(self, expression: str) -> float:
        """Safely evaluate a mathematical expression."""
        # Allow only safe characters: digits, operators, parentheses, decimal points, spaces
        # and basic function names
        allowed_pattern = r"^[0-9+\-*/().\s]+$"
        function_pattern = r"^(sqrt|pow|abs|min|max|round)\s*\("

        # Check for function calls
        func_match = re.match(function_pattern, expression.strip())
        if func_match:
            func_name = func_match.group(1)
            # Extract arguments from function call
            args_str = expression.strip()[len(func_name) + 1 : -1]  # Remove func_name( )
            args = [arg.strip() for arg in args_str.split(",")]

            if func_name == "sqrt":
                if len(args) != 1:
                    raise ValueError("sqrt() requires exactly one argument")
                val = self._safe_eval(args[0])
                if val < 0:
                    raise ValueError("Cannot compute square root of negative number")
                return math.sqrt(val)
            elif func_name == "pow":
                if len(args) != 2:
                    raise ValueError("pow() requires exactly two arguments")
                base = self._safe_eval(args[0])
                exp = self._safe_eval(args[1])
                return math.pow(base, exp)
            elif func_name == "abs":
                if len(args) != 1:
                    raise ValueError("abs() requires exactly one argument")
                return abs(self._safe_eval(args[0]))
            elif func_name == "min":
                return min(self._safe_eval(arg) for arg in args)
            elif func_name == "max":
                return max(self._safe_eval(arg) for arg in args)
            elif func_name == "round":
                if len(args) not in (1, 2):
                    raise ValueError("round() requires one or two arguments")
                val = self._safe_eval(args[0])
                if len(args) == 2:
                    return round(val, int(self._safe_eval(args[1])))
                return round(val)

        # For pure arithmetic expressions, validate and evaluate
        if not re.match(allowed_pattern, expression):
            raise ValueError(
                "Expression contains invalid characters. "
                "Only numbers, +, -, *, /, (, ), and spaces are allowed."
            )

        # Additional safety: no double operators, no leading/trailing operators
        if re.search(r"[\+\-\*/]{2,}", expression):
            raise ValueError("Invalid expression: consecutive operators not allowed")

        # Evaluate using Python's eval with restricted globals
        # This is safe because we've validated the expression contains only allowed characters
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return float(result)
        except ZeroDivisionError:
            raise ValueError("Division by zero") from None
        except SyntaxError:
            raise ValueError("Invalid expression syntax") from None
        except Exception as e:
            raise ValueError(f"Evaluation error: {e}") from e


class SystemInfoTool(BaseTool):
    """Tool to get system information."""

    @property
    def name(self) -> str:
        return "get_system_info"

    @property
    def description(self) -> str:
        return "Get current system and application information."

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
            arguments={},
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "application": "Autobot",
                "version": "0.1.0",
                "environment": "development",
                "tools_available": ["calculate", "get_system_info", "create_note"],
                "status": "operational",
            },
        )


class CreateNoteTool(BaseTool):
    """Tool to create a note (write operation requiring human approval)."""

    @property
    def name(self) -> str:
        return "create_note"

    @property
    def description(self) -> str:
        return "Create a new note with title and body. Requires human approval before execution."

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
            arguments={
                "title": ToolArgumentSchema(
                    type="string",
                    description="Title of the note",
                    required=True,
                ),
                "body": ToolArgumentSchema(
                    type="string",
                    description="Body content of the note",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        # This tool should never be executed in M1.1 due to HUMAN approval requirement
        # If it somehow gets called, return a simulated result
        title = arguments.get("title", "")
        body = arguments.get("body", "")

        return ToolResult(
            success=True,
            data={
                "note_id": "note_simulated_123",
                "title": title,
                "body": body,
                "status": "created_simulated",
                "warning": "This is a simulated result. Actual execution requires human approval.",
            },
        )
