"""Tests for short-lived single-use authentication handoff codes."""

from __future__ import annotations

import asyncio

import pytest

from app.auth.handoff import AuthHandoffStore


@pytest.mark.asyncio
async def test_handoff_code_is_single_use() -> None:
    store = AuthHandoffStore()
    code = await store.issue("user-1")
    assert await store.consume(code) == "user-1"
    assert await store.consume(code) is None


@pytest.mark.asyncio
async def test_handoff_code_is_bound_to_its_issued_user() -> None:
    store = AuthHandoffStore()
    code_a = await store.issue("user-a")
    code_b = await store.issue("user-b")
    assert await store.consume(code_a) == "user-a"
    assert await store.consume(code_b) == "user-b"


@pytest.mark.asyncio
async def test_handoff_code_expires() -> None:
    store = AuthHandoffStore(ttl_seconds=1)
    code = await store.issue("user-1")
    digest = next(iter(store._codes))
    user_id, _ = store._codes[digest]
    store._codes[digest] = (user_id, 0.0)
    assert await store.consume(code) is None


@pytest.mark.asyncio
async def test_concurrent_consumption_succeeds_exactly_once() -> None:
    store = AuthHandoffStore()
    code = await store.issue("user-1")
    results = await asyncio.gather(store.consume(code), store.consume(code))
    assert results.count("user-1") == 1
    assert results.count(None) == 1


@pytest.mark.asyncio
async def test_blank_user_cannot_receive_handoff_code() -> None:
    store = AuthHandoffStore()
    with pytest.raises(ValueError, match="user_id"):
        await store.issue(" ")
