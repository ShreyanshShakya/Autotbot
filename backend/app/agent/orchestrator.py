"""Agent orchestrator for coordinating LLM and tool execution."""

from typing import Any

from app.agent.llm_client import LLMClient, LLMMessage, LLMResponse
from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.tools.registry import get_registry


class AgentOrchestrator:
    """Orchestrates agent execution loop.

    Coordinates:
    - User instructions
    - LLM requests
    - Tool selection
    - Tool execution
    - Execution iteration limits

    This is a placeholder for the full implementation in M1.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._llm_client = LLMClient(self._settings)
        self._registry = get_registry()

    @property
    def max_iterations(self) -> int:
        """Maximum execution iterations."""
        return self._settings.max_agent_iterations

    def is_ready(self) -> bool:
        """Check if orchestrator is ready for execution."""
        return self._llm_client.is_configured()

    async def execute(
        self,
        instruction: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an agent task from a natural language instruction.

        This is a stub implementation. Full implementation in M1.

        Args:
            instruction: Natural language instruction from user.
            context: Optional execution context.

        Returns:
            Execution result.

        Raises:
            AgentError: If execution fails.
            ConfigurationError: If LLM not configured.
        """
        if not self.is_ready():
            raise ConfigurationError(
                "Agent not ready: OpenRouter credentials not configured. "
                "Set OPENROUTER_API_KEY to enable agent execution."
            )

        # Placeholder for M1 implementation
        # The full implementation will:
        # 1. Build conversation with system prompt and user instruction
        # 2. Loop up to max_iterations:
        #    a. Send messages to LLM with tool definitions
        #    b. Parse LLM response for tool calls
        #    c. Execute approved tools
        #    d. Append tool results to conversation
        #    e. Check for completion
        # 3. Return final result

        raise NotImplementedError(
            "Agent orchestration not yet implemented. "
            "This will be implemented in Milestone 1 (M1)."
        )

    async def execute_iteration(
        self,
        messages: list[LLMMessage],
    ) -> LLMResponse:
        """Execute a single agent iteration.

        Args:
            messages: Current conversation messages.

        Returns:
            LLM response.
        """
        return await self._llm_client.chat_completion_with_tools(messages)


def get_orchestrator(settings: Settings | None = None) -> AgentOrchestrator:
    """Get an agent orchestrator instance."""
    return AgentOrchestrator(settings)
