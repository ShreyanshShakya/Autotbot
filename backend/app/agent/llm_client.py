"""LLM client for OpenRouter integration."""

import asyncio
import logging
import time
from typing import Any
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.agent.trace_context import execution_trace_id
from app.core.http_client import make_async_client
from app.core.exceptions import ConfigurationError, LLMError
from app.tools.registry import get_registry

logger = logging.getLogger(__name__)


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

            # LLM requests are stateless from Autobot's perspective. Retry only
            # transport failures and explicitly transient HTTP statuses; never
            # retry authentication, validation, or other permanent API errors.
            response = None
            max_retries = self._settings.llm_retry_attempts
            request_id = uuid4().hex
            for attempt in range(max_retries + 1):
                attempt_started = time.perf_counter()
                outcome = "cancelled"
                status_code = None
                backoff_seconds = 0.0
                try:
                    response = await self.client.chat.completions.create(**params)
                    outcome = "success"
                    break
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    if attempt >= max_retries or not self._is_retryable_error(exc):
                        outcome = "failed"
                        status_text = f", HTTP {status_code}" if status_code is not None else ""
                        raise LLMError(
                            f"LLM request failed ({type(exc).__name__}{status_text})"
                        ) from exc

                    outcome = "retrying"
                    delay = min(
                        self._settings.llm_retry_backoff_seconds * (2 ** attempt),
                        2.0,
                    )
                    backoff_seconds = delay
                    logger.warning(
                        "Retryable LLM request failure (%s); retry %d/%d in %.2fs",
                        type(exc).__name__,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                finally:
                    logger.info(
                        "LLM request attempt completed",
                        extra={
                            "request_id": request_id,
                            "execution_id": execution_trace_id.get(),
                            "operation": "chat_completion",
                            "attempt": attempt + 1,
                            "outcome": outcome,
                            "duration_ms": round(
                                max(
                                    0.0,
                                    time.perf_counter() - attempt_started - backoff_seconds,
                                ) * 1000,
                                2,
                            ),
                            "backoff_ms": round(backoff_seconds * 1000, 2),
                            "http_status": status_code,
                        },
                    )

            if response is None:
                raise LLMError("LLM request failed without a response")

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

        except LLMError:
            raise
        except Exception as e:
            # Provider exception messages can contain request/response details.
            # Keep public errors bounded and avoid leaking those payloads.
            raise LLMError(f"LLM request failed ({type(e).__name__})") from e

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        """Return true only for transient transport or HTTP failures."""
        if isinstance(exc, APIConnectionError):
            return True
        if isinstance(exc, APIStatusError):
            status_code = exc.status_code
            return status_code in {408, 409, 429} or status_code >= 500
        return False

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
