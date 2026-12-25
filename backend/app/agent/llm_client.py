"""LLM client for OpenRouter integration."""

from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.http_client import make_async_client
from app.core.exceptions import ConfigurationError, LLMError
from app.tools.registry import get_registry


class LLMMessage(BaseModel):
    """Message in a conversation."""

    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Response from LLM."""

    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] | None = None


class LLMClient:
    """Client for communicating with OpenRouter LLM API.

    Handles conversation management, tool definition injection,
    and structured response parsing.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: AsyncOpenAI | None = None
        self._http_client: httpx.AsyncClient | None = None

    @property
    def client(self) -> AsyncOpenAI:
        """Get or create the OpenAI client."""
        if self._client is None:
            if not self._settings.has_openrouter_credentials:
                raise ConfigurationError(
                    "OpenRouter API key not configured. Set OPENROUTER_API_KEY in environment."
                )
            self._client = AsyncOpenAI(
                api_key=self._settings.openrouter_api_key,
                base_url=self._settings.openrouter_base_url,
                http_client=self._get_http_client(),
                max_retries=0,
            )
        return self._client

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = make_async_client(
                timeout=float(self._settings.llm_request_timeout_seconds)
            )
        return self._http_client

    async def close(self) -> None:
        """Close the explicitly supplied httpx client (OpenAI does not own it)."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        self._client = None

    def is_configured(self) -> bool:
        """Check if client is configured with credentials."""
        return self._settings.has_openrouter_credentials

    async def chat_completion(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
    ) -> LLMResponse:
        """Send a chat completion request to the LLM.

        Args:
            messages: Conversation messages.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.
            tools: Tool definitions for function calling.
            tool_choice: Tool selection strategy.

        Returns:
            Parsed LLM response.

        Raises:
            LLMError: If API request fails.
            ConfigurationError: If credentials not configured.
        """
        if not self.is_configured():
            raise ConfigurationError("LLM client not configured with API credentials")

        try:
            # Convert messages to OpenAI format
            openai_messages: list[dict[str, Any]] = []
            for msg in messages:
                openai_msg: dict[str, Any] = {"role": msg.role}
                if msg.content is not None:
                    openai_msg["content"] = msg.content
                if msg.tool_calls is not None:
                    openai_msg["tool_calls"] = msg.tool_calls
                if msg.tool_call_id is not None:
                    openai_msg["tool_call_id"] = msg.tool_call_id
                if msg.name is not None:
                    openai_msg["name"] = msg.name
                openai_messages.append(openai_msg)

            # Prepare request parameters
            params: dict[str, Any] = {
                "model": self._settings.openrouter_model,
                "messages": openai_messages,
                "temperature": (
                    temperature if temperature is not None else self._settings.agent_temperature
                ),
            }

            if max_tokens is not None:
                params["max_tokens"] = max_tokens

            if tools:
                params["tools"] = tools
                params["tool_choice"] = tool_choice

            # Make API call
            response = await self.client.chat.completions.create(**params)

            # Parse response
            choice = response.choices[0]
            message = choice.message

            tool_calls = None
            if message.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]

            return LLMResponse(
                content=message.content,
                tool_calls=tool_calls,
                finish_reason=choice.finish_reason,
                model=response.model,
                usage=(
                    {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                    if response.usage
                    else None
                ),
            )

        except Exception as e:
            raise LLMError(f"LLM request failed: {e}") from e

    async def chat_completion_with_tools(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion with all registered tools.

        Args:
            messages: Conversation messages.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.

        Returns:
            Parsed LLM response with potential tool calls.
        """
        registry = get_registry()
        tools = registry.get_llm_functions()
        return await self.chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools if tools else None,
            tool_choice="auto" if tools else None,
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Get an LLM client instance."""
    return LLMClient(settings)
