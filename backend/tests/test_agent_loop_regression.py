"""Regression tests for agent tool-loop exhaustion ("latest email" case).

The model used to burn all iterations fetching messages one by one because
search_emails returned only IDs, and the loop ended on an unanswered tool
result. These tests pin: metadata-enriched search, duplicate-call guard,
and final-iteration synthesis.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent.llm_client import LLMClient, LLMResponse
from app.agent.models import ExecutionStatus
from app.agent.orchestrator import AgentOrchestrator
from app.core.config import Settings
from app.integrations.google.gmail.tools import SearchEmailsTool
from app.tools.mock_tools import CalculatorTool
from app.tools.registry import ToolRegistry


def _tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _orchestrator(mock_llm: AsyncMock, max_iterations: int) -> AgentOrchestrator:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    return AgentOrchestrator(
        llm_client=mock_llm,
        registry=registry,
        settings=Settings(openrouter_api_key="test-key", max_agent_iterations=5),
        max_iterations=max_iterations,
    )


def _mock_llm() -> AsyncMock:
    client = AsyncMock(spec=LLMClient)
    client.is_configured.return_value = True
    client.chat_completion = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_final_iteration_forces_synthesis() -> None:
    """Last iteration must answer from gathered results, not call tools."""
    mock_llm = _mock_llm()
    mock_llm.chat_completion.side_effect = [
        LLMResponse(
            content=None,
            tool_calls=[_tool_call("c1", "calculate", '{"expression": "1 + 1"}')],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="The answer is 2.", tool_calls=None, finish_reason="stop"),
    ]
    result = await _orchestrator(mock_llm, max_iterations=2).execute("1+1?")
    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_response == "The answer is 2."
    second_call = mock_llm.chat_completion.call_args_list[1]
    assert second_call.kwargs["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_duplicate_identical_call_not_reexecuted() -> None:
    """Repeating an identical read call is skipped with guidance to answer."""
    mock_llm = _mock_llm()
    mock_llm.chat_completion.side_effect = [
        LLMResponse(
            content=None,
            tool_calls=[_tool_call("c1", "calculate", '{"expression": "1 + 1"}')],
            finish_reason="tool_calls",
        ),
        LLMResponse(
            content=None,
            tool_calls=[_tool_call("c2", "calculate", '{"expression": "1 + 1"}')],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="The answer is 2.", tool_calls=None, finish_reason="stop"),
    ]
    result = await _orchestrator(mock_llm, max_iterations=5).execute("1+1?")
    assert result.status == ExecutionStatus.COMPLETED
    successes = [e for e in result.tool_executions if e.success]
    duplicates = [e for e in result.tool_executions if e.error == "Duplicate tool call skipped"]
    assert len(successes) == 1
    assert len(duplicates) == 1


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code = 200
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


@pytest.mark.asyncio
async def test_search_emails_returns_metadata() -> None:
    """One search call identifies the latest email (sender/subject/snippet)."""
    list_payload = {
        "messages": [{"id": "m1", "threadId": "t1"}],
        "resultSizeEstimate": 1,
    }
    metadata_payload = {
        "snippet": "Your invoice is ready",
        "payload": {
            "headers": [
                {"name": "From", "value": "sender@example.com"},
                {"name": "Subject", "value": "Invoice #123"},
                {"name": "Date", "value": "Thu, 24 Dec 2026 10:00:00 +0530"},
            ]
        },
    }
    fake_client = MagicMock()
    fake_client.get = AsyncMock(
        side_effect=[_FakeResponse(list_payload), _FakeResponse(metadata_payload)]
    )
    fake_client.close = AsyncMock()

    tool = SearchEmailsTool(Settings(), MagicMock(), "user-1")
    with patch(
        "app.integrations.google.gmail.tools.GoogleApiClient",
        return_value=fake_client,
    ):
        result = await tool.execute({"query": "in:inbox", "max_results": 1})

    assert result.success is True
    assert result.data is not None
    message = result.data["messages"][0]
    assert message["sender"] == "sender@example.com"
    assert message["subject"] == "Invoice #123"
    assert message["snippet"] == "Your invoice is ready"
    # Metadata request must ask for headers only, not the full body.
    metadata_call = fake_client.get.call_args_list[1]
    assert metadata_call.kwargs["params"]["format"] == "metadata"


@pytest.mark.asyncio
async def test_search_emails_defaults_to_inbox() -> None:
    """Missing query defaults to inbox instead of erroring into a retry loop."""
    fake_client = MagicMock()
    fake_client.get = AsyncMock(return_value=_FakeResponse({"messages": []}))
    fake_client.close = AsyncMock()

    tool = SearchEmailsTool(Settings(), MagicMock(), "user-1")
    with patch(
        "app.integrations.google.gmail.tools.GoogleApiClient",
        return_value=fake_client,
    ):
        result = await tool.execute({})

    assert result.success is True
    assert fake_client.get.call_args.kwargs["params"]["q"] == "in:inbox"
