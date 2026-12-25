"""Mock tools for testing the agent orchestration."""

import ast
import math
import operator
from collections.abc import Callable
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
    """Calculator tool for safe arithmetic evaluation using AST."""

    # Maximum expression length
    MAX_EXPRESSION_LENGTH = 500
    # Maximum exponent value to prevent excessive computation
    MAX_EXPONENT = 1000
    # Maximum result magnitude
    MAX_RESULT_MAGNITUDE = 1e308

    # Supported binary operators
    _BINARY_OPS: dict[type[ast.AST], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    # Supported unary operators
    _UNARY_OPS: dict[type[ast.AST], Callable[[float], float]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    # Supported functions with argument counts
    _FUNCTIONS: dict[str, tuple[int, Callable[..., float]]] = {
        "sqrt": (1, math.sqrt),
        "pow": (2, math.pow),
        "abs": (1, abs),
        "min": (2, min),  # min takes 2+ args, but we enforce at least 2
        "max": (2, max),  # max takes 2+ args, but we enforce at least 2
        "round": (1, round),  # round takes 1 or 2 args
    }

    @property
    def name(self) -> str:
        return "calculate"

    @property
    def description(self) -> str:
        return (
            "Perform safe arithmetic calculations. Supports basic operations: "
            "+, -, *, /, %, **, parentheses, and basic functions like "
            "sqrt, pow, abs, min, max, round."
        )

    @property
    def supports_concurrent_execution(self) -> bool:
        """This stateless local read can safely overlap with other calls."""
        return True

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
                        "(e.g., '2 + 3 * 4', 'sqrt(16)', 'pow(2, 3)', 'min(1, 2, 3)')"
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
        """Safely evaluate a mathematical expression using AST."""
        # Check expression length
        if len(expression) > self.MAX_EXPRESSION_LENGTH:
            raise ValueError(f"Expression too long (max {self.MAX_EXPRESSION_LENGTH} characters)")

        # Parse and bound AST complexity before evaluation.
        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            raise ValueError("Invalid expression syntax") from None

        if sum(1 for _ in ast.walk(tree)) > 128:
            raise ValueError("Expression is too complex")

        # Evaluate the AST. Every intermediate result is checked.
        result = self._eval_node(tree.body)

        # Validate result
        if not math.isfinite(result):
            raise ValueError("Result is not a finite number")

        if abs(result) > self.MAX_RESULT_MAGNITUDE:
            raise ValueError("Result magnitude too large")

        return float(result)

    def _eval_node(self, node: ast.AST) -> float:
        """Evaluate one node and enforce limits on every intermediate result."""
        result = self._eval_node_unchecked(node)
        if not math.isfinite(result):
            raise ValueError("Intermediate result is not a finite number")
        if abs(result) > self.MAX_RESULT_MAGNITUDE:
            raise ValueError("Intermediate result magnitude too large")
        return result

    def _eval_node_unchecked(self, node: ast.AST) -> float:
        """Recursively evaluate an AST node."""
        if isinstance(node, ast.Constant):
            # Numeric literals
            if isinstance(node.value, bool):
                raise ValueError("Boolean literals are not supported")
            if isinstance(node.value, int | float):
                return float(node.value)
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.BinOp):
            # Binary operations
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op_type: type[ast.AST] = type(node.op)
            if op_type not in self._BINARY_OPS:
                raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
            if op_type is ast.Div and right == 0:
                raise ValueError("Division by zero")
            if op_type is ast.Mod and right == 0:
                raise ValueError("Modulo by zero")
            if op_type is ast.Pow:
                # Prevent excessively large exponents
                if abs(right) > self.MAX_EXPONENT:
                    raise ValueError(f"Exponent too large (max {self.MAX_EXPONENT})")
                # Prevent negative exponents that could cause division by zero
                if right < 0 and left == 0:
                    raise ValueError("Zero cannot be raised to a negative power")
            return self._BINARY_OPS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            # Unary operations
            operand = self._eval_node(node.operand)
            op_type = type(node.op)
            if op_type not in self._UNARY_OPS:
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            return self._UNARY_OPS[op_type](operand)

        if isinstance(node, ast.Call):
            # Function calls
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls are supported")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            func_name = node.func.id
            if func_name not in self._FUNCTIONS:
                raise ValueError(f"Unsupported function: {func_name}")

            min_args, func = self._FUNCTIONS[func_name]
            if len(node.args) < min_args:
                raise ValueError(f"{func_name}() requires at least {min_args} argument(s)")
            if func_name in ("min", "max") and len(node.args) < 2:
                raise ValueError(f"{func_name}() requires at least 2 arguments")
            if func_name == "round" and len(node.args) > 2:
                raise ValueError("round() takes at most 2 arguments")

            args = [self._eval_node(arg) for arg in node.args]

            # Validate function-specific constraints
            if func_name == "sqrt":
                if args[0] < 0:
                    raise ValueError("Cannot compute square root of negative number")
            elif func_name == "pow":
                if abs(args[1]) > self.MAX_EXPONENT:
                    raise ValueError(f"Exponent too large (max {self.MAX_EXPONENT})")
                if args[0] == 0 and args[1] < 0:
                    raise ValueError("Zero cannot be raised to a negative power")
            elif func_name == "round" and len(args) == 2:
                # Ensure second argument is integer if provided
                precision = args[1]
                if not isinstance(precision, int):
                    # Check if it's a float that represents an integer
                    if isinstance(precision, float) and not precision.is_integer():
                        raise ValueError("round() precision must be an integer")
                    # Convert float that is an integer (e.g., 2.0) to int
                    precision = int(precision)
                rounded_args: tuple[float, int] = (args[0], precision)

            try:
                if func_name == "round" and len(args) == 2:
                    return func(*rounded_args)
                return func(*args)
            except Exception as e:
                raise ValueError(f"Function {func_name} evaluation failed: {e}") from e

        if isinstance(node, ast.Expression):
            # Top-level expression wrapper
            return self._eval_node(node.body)

        # Reject all other node types
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")


class SystemInfoTool(BaseTool):
    """Tool to get system information."""

    @property
    def name(self) -> str:
        return "get_system_info"

    @property
    def description(self) -> str:
        return "Get current system and application information."

    @property
    def supports_concurrent_execution(self) -> bool:
        """This stateless local read can safely overlap with other calls."""
        return True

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
