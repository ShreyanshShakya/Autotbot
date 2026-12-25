"""Tests for bounded transient LLM request retries."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError

from app.agent.llm_client import LLMClient
from app.agent.trace_context import execution_trace_id
from app.core.config import Settings
from app.core.exceptions import LLMError


def _status_error(status_code: int) -> APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return APIStatusError(
        f"provider response {status_code} with private payload",
        response=response,
        body={"private": "provider payload"},
    )


def _success_response() -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Recovered response", tool_calls=None),
                finish_reason="stop",
            )
        ],
        model="test-model",
        usage=None,
    )


class _FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def create(self, **_kwargs: object) -> object:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _client(outcomes: list[object], *, retries: int = 1) -> tuple[LLMClient, _FakeCompletions]:
    settings = Settings(
        openrouter_api_key="test-key",
        openrouter_model="test-model",
        llm_retry_attempts=retries,
        llm_retry_backoff_seconds=0.25,
    )
    client = LLMClient(settings)
    completions = _FakeCompletions(outcomes)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return client, completions


@pytest.mark.asyncio
async def test_transient_server_error_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("app.agent.llm_client.asyncio.sleep", sleep)
    client, completions = _client([_status_error(503), _success_response()], retries=1)

    result = await client.chat_completion(messages=[])

    assert result.content == "Recovered response"
    assert completions.calls == 2
    sleep.assert_awaited_once_with(0.25)


@pytest.mark.asyncio
async def test_request_attempt_logs_safe_latency_metadata(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("app.agent.llm_client.asyncio.sleep", sleep)
    client, completions = _client([_status_error(503), _success_response()], retries=1)

    trace_token = execution_trace_id.set("trace-test-id")
    try:
        with caplog.at_level("INFO", logger="app.agent.llm_client"):
            result = await client.chat_completion(messages=[])
    finally:
        execution_trace_id.reset(trace_token)

    records = [
        record for record in caplog.records
        if record.message == "LLM request attempt completed"
    ]
    assert result.content == "Recovered response"
    assert len(records) == 2
    assert [record.outcome for record in records] == ["retrying", "success"]
    assert all(record.operation == "chat_completion" for record in records)
    assert all(record.duration_ms >= 0 for record in records)
    assert all(record.request_id for record in records)
    assert all(record.execution_id == "trace-test-id" for record in records)
    assert all(not hasattr(record, "prompt") for record in records)
    assert completions.calls == 2


@pytest.mark.asyncio
async def test_connection_failure_retries_only_up_to_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("app.agent.llm_client.asyncio.sleep", sleep)
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    failures = [
        APIConnectionError(message="sensitive connection details", request=request)
        for _ in range(3)
    ]
    client, completions = _client(failures, retries=2)

    with pytest.raises(LLMError) as exc_info:
        await client.chat_completion(messages=[])

    assert completions.calls == 3
    assert sleep.await_count == 2
    assert "APIConnectionError" in str(exc_info.value)
    assert "sensitive connection details" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_permanent_http_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("app.agent.llm_client.asyncio.sleep", sleep)
    client, completions = _client([_status_error(401), _success_response()], retries=2)

    with pytest.raises(LLMError, match="HTTP 401"):
        await client.chat_completion(messages=[])

    assert completions.calls == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_is_propagated_without_retry() -> None:
    client, completions = _client([asyncio.CancelledError(), _success_response()], retries=2)

    with pytest.raises(asyncio.CancelledError):
        await client.chat_completion(messages=[])

    assert completions.calls == 1


def test_llm_retry_configuration_has_safe_bounds() -> None:
    assert Settings().llm_retry_attempts == 1
    assert Settings().llm_retry_backoff_seconds == 0.25

    with pytest.raises(ValueError):
        Settings(llm_retry_attempts=-1)
    with pytest.raises(ValueError):
        Settings(llm_retry_attempts=4)
    with pytest.raises(ValueError):
        Settings(llm_retry_backoff_seconds=0.01)
    with pytest.raises(ValueError):
        Settings(llm_retry_backoff_seconds=2.1)
