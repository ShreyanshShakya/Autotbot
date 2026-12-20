"""Tool registry for managing Autobot tools."""

from collections.abc import Callable
from typing import Any

from app.core.exceptions import ToolNotFoundError, ToolRegistrationError
from app.tools.base import BaseTool, ToolSchema


class ToolRegistry:
    """Registry for managing tool registration and lookup.

    Provides centralized tool management with validation, duplicate
    prevention, and LLM schema generation. Every successful mutation increments
    a monotonic :attr:`generation` counter so callers can detect that the
    registry changed between validation and use. Registry methods are
    synchronous and never perform I/O, leaving coordination free to call them
    without holding a database transaction.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._generation = 0

    @property
    def generation(self) -> int:
        """Monotonic version incremented on every successful registry mutation."""
        return self._generation

    def is_unchanged(self, name: str, tool: BaseTool, generation: int) -> bool:
        """Return whether ``name`` still maps to ``tool`` at ``generation``."""
        return self._generation == generation and self._tools.get(name) is tool

    def register(self, tool: BaseTool) -> None:
        """Register a tool in the registry.

        Args:
            tool: Tool instance to register.

        Raises:
            ToolRegistrationError: If tool name already exists.
        """
        if tool.name in self._tools:
            raise ToolRegistrationError(
                tool_name=tool.name,
                reason=f"Tool '{tool.name}' is already registered",
            )
        self._tools[tool.name] = tool
        self._generation += 1

    def register_factory(self, factory: Callable[[], BaseTool]) -> None:
        """Register a tool using a factory function.

        Args:
            factory: Callable that returns a BaseTool instance.

        Raises:
            ToolRegistrationError: If tool name already exists.
        """
        tool = factory()
        self.register(tool)

    def get(self, name: str) -> BaseTool:
        """Get a registered tool by name.

        Args:
            name: Tool name.

        Returns:
            Registered tool instance.

        Raises:
            ToolNotFoundError: If tool is not registered.
        """
        if name not in self._tools:
            raise ToolNotFoundError(name)
        return self._tools[name]

    def list_tools(self) -> list[str]:
        """List all registered tool names.

        Returns:
            Sorted list of tool names.
        """
        return sorted(self._tools.keys())

    def get_schema(self, name: str) -> ToolSchema:
        """Get the schema for a registered tool.

        Args:
            name: Tool name.

        Returns:
            Tool schema.

        Raises:
            ToolNotFoundError: If tool is not registered.
        """
        return self.get(name).get_schema()

    def get_all_schemas(self) -> list[ToolSchema]:
        """Get schemas for all registered tools.

        Returns:
            List of tool schemas.
        """
        return [tool.get_schema() for tool in self._tools.values()]

    def get_llm_functions(self) -> list[dict[str, Any]]:
        """Get all tools in OpenAI function calling format.

        Returns:
            List of function definitions for LLM.
        """
        return [tool.to_llm_function() for tool in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        """Check if a tool is registered.

        Args:
            name: Tool name.

        Returns:
            True if tool exists, False otherwise.
        """
        return name in self._tools

    def unregister(self, name: str) -> None:
        """Unregister a tool.

        Args:
            name: Tool name to remove.

        Raises:
            ToolNotFoundError: If tool is not registered.
        """
        if name not in self._tools:
            raise ToolNotFoundError(name)
        del self._tools[name]
        self._generation += 1

    def clear(self) -> None:
        """Remove all registered tools and invalidate prior snapshots."""
        self._tools.clear()
        self._generation += 1


# Global registry instance
_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    """Get the global tool registry instance."""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


def set_registry(registry: ToolRegistry) -> None:
    """Set the global tool registry instance (primarily for testing)."""
    global _registry
    _registry = registry
