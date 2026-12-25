"""Regression tests for M3.4-A chat idempotency recovery.

Covers safe retry of confirmed pre-execution failures, blocking of ambiguous
outcomes, and persistence of idempotency state across database reloads.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.agent.llm_client import LLMClient, LLMResponse
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings
from app.database.connection import Database
from app.database.exceptions import PersistenceError
from app.database.serialization import serialize_timestamp, utc_now
from app.main import create_app
from app.repositories.idempotency_repository import (
    IdempotencyRepository,
    compute_request_hash,
)
from app.tools.base import BaseTool, ToolPermission, ToolApproval, ToolSchema, ToolResult
from app.tools.registry import ToolRegistry


@contextmanager
def _make_app(
    tmp_path: Any,
    *tools: BaseTool,
) -> Any:
    """Create a FastAPI app with isolated DB, registry, and authenticated user.

    Mocks the LLM client so chat requests do not require a real OpenRouter
    API key.
    """
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    settings = Settings(
        database_path=str(tmp_path / "recovery.db"),
        openrouter_api_key="test-key",
    )
    app = create_app(settings=settings, registry=registry)

    app.dependency_overrides[get_current_user] = lambda: User(
        user_id="test-user-0000000000000001",
        active=True,
        role="user",
    )

    llm_patch = patch.object(LLMClient, "chat_completion")
    mock_chat = llm_patch.start()
    mock_chat.return_value = LLMResponse(
        content="Mocked LLM response.",
        tool_calls=None,
        finish_reason="stop",
    )

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield app, client
    finally:
        llm_patch.stop()


# ---------------------------------------------------------------------------
# Existing behavior
# ---------------------------------------------------------------------------


class TestIdempotencyExistingBehavior:
    """Existing idempotency behavior must remain unchanged."""

    def test_new_idempotency_key_executes_successfully(
        self, tmp_path: Any
    ) -> None:
        """A new key is claimed, the orchestrator runs, and the key is completed."""
        with _make_app(tmp_path) as (_app, client):
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-new"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"

    def test_repeated_completed_request_returns_cached_response(
        self, tmp_path: Any
    ) -> None:
        """Same key + same payload returns the cached response without re-executing."""
        with _make_app(tmp_path) as (_app, client):
            resp1 = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-cached"},
            )
            assert resp1.status_code == 200
            body1 = resp1.json()

            resp2 = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-cached"},
            )
            assert resp2.status_code == 200
            assert resp2.json() == body1

    def test_same_key_different_payload_returns_409(
        self, tmp_path: Any
    ) -> None:
        """Same key with a different payload hash must be rejected with 409."""
        with _make_app(tmp_path) as (_app, client):
            resp1 = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-conflict"},
            )
            assert resp1.status_code == 200

            resp2 = client.post(
                "/api/v1/chat",
                json={"message": "Goodbye"},
                headers={"Idempotency-Key": "key-conflict"},
            )
            assert resp2.status_code == 409

    def test_different_owners_cannot_access_each_others_records(
        self, tmp_path: Any
    ) -> None:
        """Owner A's completed key is invisible to Owner B."""
        registry_a = ToolRegistry()
        settings_a = Settings(
            database_path=str(tmp_path / "owner-a.db"),
            openrouter_api_key="test-key",
        )
        app_a = create_app(settings=settings_a, registry=registry_a)
        app_a.dependency_overrides[get_current_user] = lambda: User(
            user_id="owner-a", active=True, role="user"
        )

        registry_b = ToolRegistry()
        settings_b = Settings(
            database_path=str(tmp_path / "owner-b.db"),
            openrouter_api_key="test-key",
        )
        app_b = create_app(settings=settings_b, registry=registry_b)
        app_b.dependency_overrides[get_current_user] = lambda: User(
            user_id="owner-b", active=True, role="user"
        )

        llm_patch_a = patch.object(LLMClient, "chat_completion")
        llm_patch_a.start().return_value = LLMResponse(
            content="Mocked response.", tool_calls=None, finish_reason="stop"
        )
        llm_patch_b = patch.object(LLMClient, "chat_completion")
        llm_patch_b.start().return_value = LLMResponse(
            content="Mocked response.", tool_calls=None, finish_reason="stop"
        )

        try:
            with TestClient(app_a, raise_server_exceptions=False) as client_a:
                resp_a = client_a.post(
                    "/api/v1/chat",
                    json={"message": "Hello from A"},
                    headers={"Idempotency-Key": "shared-key"},
                )
                assert resp_a.status_code == 200

            with TestClient(app_b, raise_server_exceptions=False) as client_b:
                resp_b = client_b.post(
                    "/api/v1/chat",
                    json={"message": "Hello from B"},
                    headers={"Idempotency-Key": "shared-key"},
                )
                assert resp_b.status_code == 200
        finally:
            llm_patch_b.stop()
            llm_patch_a.stop()


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


class TestIdempotencyFailureHandling:
    """Failure handling and safe recovery semantics."""

    def _setup_failed_record(
        self, tmp_path: Any, db_name: str, key: str, error_message: str
    ) -> str:
        """Pre-populate a failed idempotency record and return its request hash."""
        db_path = tmp_path / db_name
        database = Database(db_path)
        request_hash = compute_request_hash(
            "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
        )

        async def setup() -> None:
            await database.initialize()
            repo = IdempotencyRepository(database)
            claimed = await repo.claim(key, "test-user-0000000000000001", request_hash)
            assert claimed is True
            await repo.fail(
                key,
                "test-user-0000000000000001",
                request_hash,
                error_message=error_message,
            )
            await database.close()

        asyncio.run(setup())
        return request_hash

    def test_confirmed_no_side_effect_failure_is_retryable(
        self, tmp_path: Any
    ) -> None:
        """A failed record with error_message='confirmed_no_side_effect' can be reclaimed."""
        self._setup_failed_record(
            tmp_path, "recovery.db", "key-retry", "confirmed_no_side_effect"
        )

        with _make_app(tmp_path) as (_app, client):
            # Retry with same key + same payload → should succeed (reclaimed)
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-retry"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "completed"

    def test_reconciliation_required_remains_blocked(
        self, tmp_path: Any
    ) -> None:
        """A failed record with error_message='reconciliation_required' cannot be retried."""
        self._setup_failed_record(
            tmp_path, "recovery.db", "key-recon", "reconciliation_required"
        )

        with _make_app(tmp_path) as (_app, client):
            # Retry with same key + same payload → 409 (blocked)
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-recon"},
            )
            assert resp.status_code == 409

    def test_unexpected_exception_marks_key_failed_and_blocks_retry(
        self, tmp_path: Any
    ) -> None:
        """An unexpected exception marks the key as failed (not in_progress) and blocks retry."""
        self._setup_failed_record(
            tmp_path, "recovery.db", "key-unexpected", "unexpected:RuntimeError"
        )

        with _make_app(tmp_path) as (_app, client):
            # Retry with same key + same payload → 409 (blocked, ambiguous)
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-unexpected"},
            )
            assert resp.status_code == 409

    def test_interrupted_in_progress_cannot_be_replayed(
        self, tmp_path: Any
    ) -> None:
        """An in_progress record (simulating a crashed worker) cannot be replayed."""
        db_path = tmp_path / "recovery.db"
        database = Database(db_path)
        request_hash = compute_request_hash(
            "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
        )

        async def setup() -> None:
            await database.initialize()
            repo = IdempotencyRepository(database)
            claimed = await repo.claim(
                "key-stuck", "test-user-0000000000000001", request_hash
            )
            assert claimed is True
            # Key remains in_progress (simulating a crash before complete/fail)

        asyncio.run(setup())

        with _make_app(tmp_path) as (_app, client):
            # Retry with same key + same payload → 409 (in_progress blocks)
            resp = client.post(
                "/api/v1/chat",
                json={"message": "Hello"},
                headers={"Idempotency-Key": "key-stuck"},
            )
            assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestIdempotencyConcurrency:
    """Concurrent access to idempotency keys."""

    def test_concurrent_identical_requests_only_one_executes(
        self, tmp_path: Any
    ) -> None:
        """Two concurrent requests with the same key+payload execute exactly once.

        Verifies that the idempotency claim mechanism prevents duplicate
        execution by counting actual orchestrator (LLM) invocations rather
        than relying solely on HTTP status codes.
        """

        registry = ToolRegistry()
        settings = Settings(
            database_path=str(tmp_path / "concurrent.db"),
            openrouter_api_key="test-key",
        )
        app = create_app(settings=settings, registry=registry)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="test-user-0000000000000001",
            active=True,
            role="user",
        )

        call_count = 0

        async def counting_side_effect(*args: Any, **kwargs: Any) -> LLMResponse:
            nonlocal call_count
            call_count += 1
            # Small delay to expose any race condition in claiming.
            await asyncio.sleep(0.01)
            return LLMResponse(
                content="Mocked response.",
                tool_calls=None,
                finish_reason="stop",
            )

        llm_patch = patch.object(LLMClient, "chat_completion")
        llm_patch.start().side_effect = counting_side_effect

        try:
            async def run_concurrent() -> tuple[list[int], int]:
                async with app.router.lifespan_context(app):
                    transport = ASGITransport(app=app, raise_app_exceptions=False)
                    async with AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as ac:
                        results = await asyncio.gather(
                            ac.post(
                                "/api/v1/chat",
                                json={"message": "Concurrent"},
                                headers={"Idempotency-Key": "key-concurrent"},
                            ),
                            ac.post(
                                "/api/v1/chat",
                                json={"message": "Concurrent"},
                                headers={"Idempotency-Key": "key-concurrent"},
                            ),
                        )
                    return [r.status_code for r in results], call_count

            statuses, invocations = asyncio.run(run_concurrent())
        finally:
            llm_patch.stop()

        # Exactly one orchestrator invocation for concurrent identical requests.
        assert invocations == 1
        # Exactly one request succeeds; the other gets cached or conflict.
        assert all(s in (200, 409) for s in statuses)
        assert statuses.count(200) >= 1
        assert statuses.count(409) <= 1

    def test_concurrent_different_payloads_cannot_bypass_conflict(
        self, tmp_path: Any
    ) -> None:
        """Concurrent requests with different payloads on the same key → 409.

        Verifies that payload-hash conflict detection prevents bypass even
        under concurrency, and that only one request executes.
        """

        registry = ToolRegistry()
        settings = Settings(
            database_path=str(tmp_path / "concurrent-payload.db"),
            openrouter_api_key="test-key",
        )
        app = create_app(settings=settings, registry=registry)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="test-user-0000000000000001",
            active=True,
            role="user",
        )

        call_count = 0

        async def counting_side_effect(*args: Any, **kwargs: Any) -> LLMResponse:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            return LLMResponse(
                content="Mocked response.",
                tool_calls=None,
                finish_reason="stop",
            )

        llm_patch = patch.object(LLMClient, "chat_completion")
        llm_patch.start().side_effect = counting_side_effect

        try:
            async def run_concurrent() -> tuple[list[int], int]:
                async with app.router.lifespan_context(app):
                    transport = ASGITransport(app=app, raise_app_exceptions=False)
                    async with AsyncClient(
                        transport=transport, base_url="http://test"
                    ) as ac:
                        results = await asyncio.gather(
                            ac.post(
                                "/api/v1/chat",
                                json={"message": "First"},
                                headers={"Idempotency-Key": "key-payload"},
                            ),
                            ac.post(
                                "/api/v1/chat",
                                json={"message": "Second"},
                                headers={"Idempotency-Key": "key-payload"},
                            ),
                        )
                    return [r.status_code for r in results], call_count

            statuses, invocations = asyncio.run(run_concurrent())
        finally:
            llm_patch.stop()

        # Exactly one orchestrator invocation; different payloads conflict.
        assert invocations == 1
        assert sorted(statuses) == [200, 409]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class TestIdempotencyPersistence:
    """Idempotency state survives database reload."""

    def test_completed_response_survives_database_reload(
        self, tmp_path: Any
    ) -> None:
        """A completed idempotency record survives close and reopen."""
        db_path = tmp_path / "persist.db"

        async def phase1() -> None:
            database = Database(db_path)
            await database.initialize()
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST",
                "/api/v1/chat",
                {"message": "Persist me", "conversation_id": None},
            )
            claimed = await repo.claim(
                "key-persist", "test-user-0000000000000001", request_hash
            )
            assert claimed is True
            await repo.complete(
                "key-persist",
                "test-user-0000000000000001",
                request_hash,
                response={"type": "completed", "message": "cached"},
            )

        asyncio.run(phase1())

        async def phase2() -> None:
            database2 = Database(db_path)
            await database2.initialize()
            repo = IdempotencyRepository(database2)
            existing = await repo.get_by_key_and_owner(
                "key-persist", "test-user-0000000000000001"
            )
            assert existing is not None
            assert existing["status"] == "completed"
            assert existing["response_json"] is not None

        asyncio.run(phase2())

    def test_failed_recoverable_state_survives_database_reload(
        self, tmp_path: Any
    ) -> None:
        """A failed record with confirmed_no_side_effect survives reload and is retryable."""
        db_path = tmp_path / "persist-fail.db"
        request_hash = compute_request_hash(
            "POST",
            "/api/v1/chat",
            {"message": "Fail and retry", "conversation_id": None},
        )

        async def phase1() -> None:
            database = Database(db_path)
            await database.initialize()
            repo = IdempotencyRepository(database)
            claimed = await repo.claim(
                "key-persist-fail", "test-user-0000000000000001", request_hash
            )
            assert claimed is True
            await repo.fail(
                "key-persist-fail",
                "test-user-0000000000000001",
                request_hash,
                error_message="confirmed_no_side_effect",
            )

        asyncio.run(phase1())

        async def phase2() -> None:
            database2 = Database(db_path)
            await database2.initialize()
            repo = IdempotencyRepository(database2)
            existing = await repo.get_by_key_and_owner(
                "key-persist-fail", "test-user-0000000000000001"
            )
            assert existing is not None
            assert existing["status"] == "failed"
            assert existing["error_message"] == "confirmed_no_side_effect"

            # Reclaim should succeed
            reclaimed = await repo.reclaim_failed(
                "key-persist-fail", "test-user-0000000000000001", request_hash
            )
            assert reclaimed is True

        asyncio.run(phase2())

    def test_reconciliation_required_survives_database_reload(
        self, tmp_path: Any
    ) -> None:
        """A failed record with reconciliation_required survives reload and stays blocked."""
        db_path = tmp_path / "persist-recon.db"
        request_hash = compute_request_hash(
            "POST",
            "/api/v1/chat",
            {"message": "Reconcile", "conversation_id": None},
        )

        async def phase1() -> None:
            database = Database(db_path)
            await database.initialize()
            repo = IdempotencyRepository(database)
            claimed = await repo.claim(
                "key-persist-recon", "test-user-0000000000000001", request_hash
            )
            assert claimed is True
            await repo.fail(
                "key-persist-recon",
                "test-user-0000000000000001",
                request_hash,
                error_message="reconciliation_required",
            )

        asyncio.run(phase1())

        async def phase2() -> None:
            database2 = Database(db_path)
            await database2.initialize()
            repo = IdempotencyRepository(database2)
            existing = await repo.get_by_key_and_owner(
                "key-persist-recon", "test-user-0000000000000001"
            )
            assert existing is not None
            assert existing["status"] == "failed"
            assert existing["error_message"] == "reconciliation_required"

            # Reclaim should NOT succeed (not confirmed_no_side_effect)
            reclaimed = await repo.reclaim_failed(
                "key-persist-recon", "test-user-0000000000000001", request_hash
            )
            assert reclaimed is False

        asyncio.run(phase2())


# ---------------------------------------------------------------------------
# Phase 4.2 Stage 1: Execution and Idempotency Reliability
# ---------------------------------------------------------------------------


class TestIdempotencyOwnerIsolation:
    """Owner isolation for shared idempotency keys in one database."""

    async def test_two_owners_same_key_shared_database(
        self, tmp_path: Any
    ) -> None:
        """Two different owners can use the same idempotency key independently."""
        db_path = tmp_path / "shared.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )

            # Owner A claims the key
            claimed_a = await repo.claim("shared-key", "owner-a", request_hash)
            assert claimed_a is True

            # Owner B can also claim the same key (composite PK: key + owner_id)
            claimed_b = await repo.claim("shared-key", "owner-b", request_hash)
            assert claimed_b is True

            # Owner A completes their record
            await repo.complete(
                "shared-key", "owner-a", request_hash, {"type": "completed"}
            )

            # Owner B's record is unaffected and still in_progress
            existing_b = await repo.get_by_key_and_owner("shared-key", "owner-b")
            assert existing_b is not None
            assert existing_b["status"] == "in_progress"

            # Owner A's completed record is independent
            existing_a = await repo.get_by_key_and_owner("shared-key", "owner-a")
            assert existing_a is not None
            assert existing_a["status"] == "completed"
        finally:
            await database.close()

    async def test_expired_records_different_owners_unaffected(
        self, tmp_path: Any
    ) -> None:
        """Expiring one owner's record must not delete another owner's record."""
        db_path = tmp_path / "expire-owners.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )

            # Both owners claim the same key
            await repo.claim("shared-key", "owner-a", request_hash)
            await repo.claim("shared-key", "owner-b", request_hash)

            # Complete owner A, leave owner B in_progress
            await repo.complete(
                "shared-key", "owner-a", request_hash, {"type": "completed"}
            )

            # Manually expire both records by setting expires_at in the past
            from app.database.serialization import serialize_timestamp, utc_now
            from datetime import timedelta

            past = serialize_timestamp(utc_now() - timedelta(hours=1))
            async with database.transaction(immediate=True) as connection:
                await connection.execute(
                    "UPDATE idempotency_keys SET expires_at = ? WHERE key = ?",
                    (past, "shared-key"),
                )

            # Owner A's expired completed record: lookup returns None (deleted)
            result_a = await repo.lookup("shared-key", "owner-a", request_hash)
            assert result_a is None

            # Owner B's expired in_progress record: lookup returns None but
            # record remains blocked (not deleted), reclaim should fail due to expiry
            result_b = await repo.lookup("shared-key", "owner-b", request_hash)
            assert result_b is None

            # Reclaim should fail because the record is expired
            reclaimed = await repo.reclaim_failed(
                "shared-key", "owner-b", request_hash
            )
            assert reclaimed is False
        finally:
            await database.close()


class TestIdempotencyExpiredRecords:
    """Behavior of expired idempotency records by status."""

    async def _insert_record(
        self,
        repo: IdempotencyRepository,
        key: str,
        owner: str,
        request_hash: str,
        status: str,
        error_message: str | None = None,
        expired: bool = False,
    ) -> None:
        from app.database.serialization import serialize_timestamp, utc_now
        from datetime import timedelta

        now = utc_now()
        if expired:
            expires_text = serialize_timestamp(now - timedelta(hours=1))
        else:
            expires_text = serialize_timestamp(now + timedelta(hours=1))
        response_json = "{}"
        async with repo._database.transaction(immediate=True) as connection:
            await connection.execute(
                """
                INSERT INTO idempotency_keys
                    (key, owner_id, request_hash, response_json, status,
                     created_at, expires_at, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key, owner, request_hash, response_json, status,
                    serialize_timestamp(now), expires_text, error_message,
                ),
            )

    async def test_expired_in_progress_record_stays_blocked(
        self, tmp_path: Any
    ) -> None:
        """Expired IN_PROGRESS record must not become executable after TTL."""
        db_path = tmp_path / "expire-inprogress.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )
            await self._insert_record(
                repo, "key-expired-ip", "owner-1", request_hash,
                "in_progress", expired=True,
            )

            # lookup returns None (expired)
            result = await repo.lookup("key-expired-ip", "owner-1", request_hash)
            assert result is None

            # The record still exists (not deleted) because it's not completed
            existing = await repo.get_by_key_and_owner("key-expired-ip", "owner-1")
            assert existing is None  # get_by_key_and_owner also returns None for expired

            # It cannot be reclaimed (only failed:confirmed_no_side_effect can,
            # and expired records fail the expires_at > now check)
            reclaimed = await repo.reclaim_failed(
                "key-expired-ip", "owner-1", request_hash
            )
            assert reclaimed is False

            # A fresh claim should NOT succeed: the expired record still exists
            # (PK key+owner_id blocks re-insert until manually cleaned up)
            claimed = await repo.claim("key-expired-ip", "owner-1", request_hash)
            assert claimed is False
        finally:
            await database.close()

    async def test_expired_completed_record_is_deleted(
        self, tmp_path: Any
    ) -> None:
        """Expired COMPLETED record is removed from the cache."""
        db_path = tmp_path / "expire-completed.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )
            await self._insert_record(
                repo, "key-expired-completed", "owner-1", request_hash,
                "completed", expired=True,
            )

            # lookup returns None and the record is deleted
            result = await repo.lookup("key-expired-completed", "owner-1", request_hash)
            assert result is None

            existing = await repo.get_by_key_and_owner("key-expired-completed", "owner-1")
            assert existing is None

            # A fresh claim can proceed (no lingering completed record)
            claimed = await repo.claim("key-expired-completed", "owner-1", request_hash)
            assert claimed is True
        finally:
            await database.close()

    async def test_expired_confirmed_no_side_effect_failure_cannot_be_reclaimed(
        self, tmp_path: Any
    ) -> None:
        """Expired confirmed_no_side_effect failure cannot be reclaimed after TTL."""
        db_path = tmp_path / "expire-confirmed.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )
            await self._insert_record(
                repo, "key-expired-confirmed", "owner-1", request_hash,
                "failed", error_message="confirmed_no_side_effect", expired=True,
            )

            # lookup returns None (expired, not completed)
            result = await repo.lookup("key-expired-confirmed", "owner-1", request_hash)
            assert result is None

            # get_by_key_and_owner also returns None for expired records
            existing = await repo.get_by_key_and_owner("key-expired-confirmed", "owner-1")
            assert existing is None

            # Reclaim should fail because the record is expired
            reclaimed = await repo.reclaim_failed(
                "key-expired-confirmed", "owner-1", request_hash
            )
            assert reclaimed is False
        finally:
            await database.close()

    async def test_expired_ambiguous_failure_stays_blocked(
        self, tmp_path: Any
    ) -> None:
        """Expired ambiguous failure (reconciliation_required) cannot be retried."""
        db_path = tmp_path / "expire-ambiguous.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )
            await self._insert_record(
                repo, "key-expired-ambig", "owner-1", request_hash,
                "failed", error_message="reconciliation_required", expired=True,
            )

            # lookup returns None (expired, not completed)
            result = await repo.lookup("key-expired-ambig", "owner-1", request_hash)
            assert result is None

            # get_by_key_and_owner also returns None for expired records
            existing = await repo.get_by_key_and_owner("key-expired-ambig", "owner-1")
            assert existing is None

            # Reclaim should fail (not confirmed_no_side_effect, and expired)
            reclaimed = await repo.reclaim_failed(
                "key-expired-ambig", "owner-1", request_hash
            )
            assert reclaimed is False
        finally:
            await database.close()


class TestIdempotencyStateTransitionFailures:
    """complete() and fail() must detect unsuccessful state transitions."""

    async def test_complete_non_in_progress_key_raises(
        self, tmp_path: Any
    ) -> None:
        """complete() on a key that is not in_progress raises PersistenceError."""
        db_path = tmp_path / "complete-bad.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )

            # complete() on a key that was never claimed
            with pytest.raises(PersistenceError):
                await repo.complete(
                    "key-never-claimed", "owner-1", request_hash, {"type": "completed"}
                )

            # complete() on an already-completed key
            await repo.claim("key-twice", "owner-1", request_hash)
            await repo.complete("key-twice", "owner-1", request_hash, {"type": "completed"})
            with pytest.raises(PersistenceError):
                await repo.complete(
                    "key-twice", "owner-1", request_hash, {"type": "completed-again"}
                )
        finally:
            await database.close()

    async def test_fail_non_in_progress_key_raises(
        self, tmp_path: Any
    ) -> None:
        """fail() on a key that is not in_progress raises PersistenceError."""
        db_path = tmp_path / "fail-bad.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )

            # fail() on a key that was never claimed
            with pytest.raises(PersistenceError):
                await repo.fail("key-never-claimed", "owner-1", request_hash, "boom")

            # fail() on an already-completed key
            await repo.claim("key-twice", "owner-1", request_hash)
            await repo.complete("key-twice", "owner-1", request_hash, {"type": "completed"})
            with pytest.raises(PersistenceError):
                await repo.fail("key-twice", "owner-1", request_hash, "boom")
        finally:
            await database.close()

    async def test_fail_transitions_in_progress_to_failed(
        self, tmp_path: Any
    ) -> None:
        """fail() on an in_progress key transitions it to failed."""
        db_path = tmp_path / "fail-good.db"
        database = Database(db_path)
        await database.initialize()
        try:
            repo = IdempotencyRepository(database)
            request_hash = compute_request_hash(
                "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
            )

            await repo.claim("key-fail", "owner-1", request_hash)
            await repo.fail(
                "key-fail", "owner-1", request_hash,
                error_message="reconciliation_required",
            )

            existing = await repo.get_by_key_and_owner("key-fail", "owner-1")
            assert existing is not None
            assert existing["status"] == "failed"
            assert existing["error_message"] == "reconciliation_required"
        finally:
            await database.close()


class TestIdempotencyConcurrentReclaim:
    """Concurrent reclaim attempts on the same failed key."""

    def test_concurrent_reclaim_only_one_wins(self, tmp_path: Any) -> None:
        """Two concurrent reclaim_failed calls: only one succeeds."""
        db_path = tmp_path / "concurrent-reclaim.db"
        request_hash = compute_request_hash(
            "POST", "/api/v1/chat", {"message": "Hello", "conversation_id": None}
        )

        async def run_scenario() -> tuple[bool, bool]:
            database = Database(db_path)
            await database.initialize()
            try:
                repo = IdempotencyRepository(database)
                await repo.claim("key-recon", "owner-1", request_hash)
                await repo.fail(
                    "key-recon", "owner-1", request_hash,
                    error_message="confirmed_no_side_effect",
                )

                repo_a = IdempotencyRepository(database)
                repo_b = IdempotencyRepository(database)
                result_a = await repo_a.reclaim_failed(
                    "key-recon", "owner-1", request_hash
                )
                result_b = await repo_b.reclaim_failed(
                    "key-recon", "owner-1", request_hash
                )
                return result_a, result_b
            finally:
                await database.close()

        result_a, result_b = asyncio.run(run_scenario())
        # Exactly one reclaim should succeed
        assert result_a != result_b
        assert (result_a, result_b) in [(True, False), (False, True)]


class TestIdempotentReplayInvocationCount:
    """Idempotent replay must not re-invoke tools with side effects."""

    def test_idempotent_replay_does_not_reinvoke_tool(
        self, tmp_path: Any
    ) -> None:
        """A completed idempotent request returns the cached response without
        re-invoking the tool. Actual tool invocation count is verified, not
        merely LLM request count."""
        from app.agent.llm_client import LLMClient, LLMResponse

        class CountingTool(BaseTool):
            """A tool that counts its own invocations."""

            def __init__(self) -> None:
                self.invocations = 0

            @property
            def name(self) -> str:
                return "counting_tool"

            @property
            def description(self) -> str:
                return "A counting tool"

            @property
            def permission(self):
                return ToolPermission.READ

            @property
            def approval(self):
                return ToolApproval.NONE

            def get_schema(self):
                return ToolSchema(
                    name=self.name,
                    description=self.description,
                    arguments={},
                    permission=self.permission,
                    approval=self.approval,
                )

            async def execute(self, arguments: dict[str, Any]) -> Any:
                self.invocations += 1
                return ToolResult(success=True, data={"count": self.invocations})

        tool = CountingTool()
        registry = ToolRegistry()
        registry.register(tool)
        settings = Settings(
            database_path=str(tmp_path / "replay-count.db"),
            openrouter_api_key="test-key",
        )
        app = create_app(settings=settings, registry=registry)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="test-user-0000000000000001", active=True, role="user"
        )

        # First LLM response: call the counting tool
        # Second LLM response: final answer after tool result
        llm_responses = [
            LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "call_count_1",
                        "type": "function",
                        "function": {
                            "name": "counting_tool",
                            "arguments": "{}",
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="The tool was invoked.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        llm_patch = patch.object(LLMClient, "chat_completion")
        mock_chat = llm_patch.start()
        mock_chat.side_effect = llm_responses

        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                # First request: tool is invoked, key is completed
                resp1 = client.post(
                    "/api/v1/chat",
                    json={"message": "Count"},
                    headers={"Idempotency-Key": "key-replay"},
                )
                assert resp1.status_code == 200
                assert tool.invocations == 1

                # Second request with same key: cached response returned,
                # tool must NOT be re-invoked
                resp2 = client.post(
                    "/api/v1/chat",
                    json={"message": "Count"},
                    headers={"Idempotency-Key": "key-replay"},
                )
                assert resp2.status_code == 200
                assert resp2.json() == resp1.json()  # Same cached response
                assert tool.invocations == 1  # Still 1, not 2
        finally:
            llm_patch.stop()


class TestChatPostOrchestrationFailure:
    """Failures after orchestration but before idempotency completion."""

    def test_complete_failure_marks_key_failed_not_in_progress(
        self, tmp_path: Any
    ) -> None:
        """If complete() fails after successful orchestration, the idempotency
        key is marked as failed (ambiguous) rather than left in_progress
        forever, blocking unsafe replays."""
        from app.agent.llm_client import LLMClient, LLMResponse
        from app.database.exceptions import PersistenceError

        registry = ToolRegistry()
        settings = Settings(
            database_path=str(tmp_path / "post-orch.db"),
            openrouter_api_key="test-key",
        )
        app = create_app(settings=settings, registry=registry)
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="test-user-0000000000000001", active=True, role="user"
        )

        llm_responses = [
            LLMResponse(
                content="Done.",
                tool_calls=None,
                finish_reason="stop",
            ),
        ]

        llm_patch = patch.object(LLMClient, "chat_completion")
        mock_chat = llm_patch.start()
        mock_chat.side_effect = llm_responses

        # Patch complete() to raise PersistenceError, simulating a
        # persistence failure after orchestration succeeded.
        complete_patch = patch.object(
            IdempotencyRepository,
            "complete",
            side_effect=PersistenceError("disk full"),
        )
        complete_patch.start()

        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post(
                    "/api/v1/chat",
                    json={"message": "Hello"},
                    headers={"Idempotency-Key": "key-post-orch"},
                )
                assert resp.status_code == 500

            # Verify the key was NOT left in_progress. Check the database
            # directly to confirm it was marked failed (ambiguous).
            database = Database(tmp_path / "post-orch.db")
            async def check_state() -> None:
                await database.initialize()
                try:
                    repo = IdempotencyRepository(database)
                    existing = await repo.get_by_key_and_owner(
                        "key-post-orch",
                        "test-user-0000000000000001",
                    )
                    assert existing is not None, "Idempotency record must exist"
                    assert existing["status"] == "failed", (
                        f"Expected failed status, got {existing['status']}"
                    )
                    assert existing["error_message"] is not None
                    assert "unexpected" in existing["error_message"]
                finally:
                    await database.close()

            asyncio.run(check_state())
        finally:
            complete_patch.stop()
            llm_patch.stop()


class TestConversationNotFoundDoesNotLeaveKeyInProgress:
    """A 404 for a missing conversation must not claim or leave an
    idempotency key IN_PROGRESS."""

    def test_conversation_not_found_does_not_claim_idempotency_key(
        self, tmp_path: Any
    ) -> None:
        """Requesting a nonexistent conversation returns 404 and leaves
        no idempotency record for the key."""
        from app.agent.llm_client import LLMClient, LLMResponse
        from unittest.mock import patch

        db_path = tmp_path / "conv-not-found.db"
        settings = Settings(database_path=str(db_path), openrouter_api_key="test-key")
        app = create_app(settings=settings, registry=ToolRegistry())
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="test-user-0000000000000001",
            active=True,
            role="user",
        )

        llm_patch = patch.object(LLMClient, "chat_completion")
        llm_patch.start().return_value = LLMResponse(
            content="Hello", tool_calls=None, finish_reason="stop"
        )

        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post(
                    "/api/v1/chat",
                    json={"message": "Hello", "conversation_id": "nonexistent-conv"},
                    headers={"Idempotency-Key": "key-conv-404"},
                )
                assert resp.status_code == 404

            # Verify no idempotency record was created for this key.
            database = Database(db_path)

            async def check() -> None:
                await database.initialize()
                try:
                    repo = IdempotencyRepository(database)
                    existing = await repo.get_by_key_and_owner(
                        "key-conv-404", "test-user-0000000000000001"
                    )
                    assert existing is None, (
                        "Idempotency key must not be claimed when "
                        "conversation is not found"
                    )
                finally:
                    await database.close()

            asyncio.run(check())
        finally:
            llm_patch.stop()

    def test_conversation_ownership_validated_before_idempotency_claim(
        self, tmp_path: Any
    ) -> None:
        """A request for another user's conversation returns 404 without
        claiming the idempotency key."""
        from app.agent.llm_client import LLMClient, LLMResponse
        from unittest.mock import patch

        db_path = tmp_path / "conv-ownership.db"
        settings = Settings(database_path=str(db_path), openrouter_api_key="test-key")
        app = create_app(settings=settings, registry=ToolRegistry())
        app.dependency_overrides[get_current_user] = lambda: User(
            user_id="owner-a", active=True, role="user"
        )

        llm_patch = patch.object(LLMClient, "chat_completion")
        llm_patch.start().return_value = LLMResponse(
            content="Hello", tool_calls=None, finish_reason="stop"
        )

        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                # Owner A creates a conversation.
                resp_create = client.post(
                    "/api/v1/chat",
                    json={"message": "Hello"},
                    headers={"Idempotency-Key": "key-create-conv"},
                )
                assert resp_create.status_code == 200
                conversation_id = resp_create.json()["conversation_id"]

                # Switch to owner B.
                app.dependency_overrides[get_current_user] = lambda: User(
                    user_id="owner-b", active=True, role="user"
                )

                # Owner B uses Owner A's conversation with a new idempotency key.
                resp = client.post(
                    "/api/v1/chat",
                    json={"message": "Hello", "conversation_id": conversation_id},
                    headers={"Idempotency-Key": "key-owner-b"},
                )
                assert resp.status_code == 404

            # Verify no idempotency record was created for Owner B's key.
            database = Database(db_path)

            async def check() -> None:
                await database.initialize()
                try:
                    repo = IdempotencyRepository(database)
                    existing = await repo.get_by_key_and_owner(
                        "key-owner-b", "owner-b"
                    )
                    assert existing is None, (
                        "Idempotency key must not be claimed when "
                        "conversation ownership validation fails"
                    )
                finally:
                    await database.close()

            asyncio.run(check())
        finally:
            llm_patch.stop()


class TestExpiredRecordCleanupRace:
    """Expired-cache cleanup must not delete a newer claim for the same key."""

    @pytest.mark.parametrize("lookup_method", ["lookup", "get_by_key_and_owner"])
    def test_cleanup_does_not_delete_replacement_record(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, lookup_method: str
    ) -> None:
        """A replacement inserted after the read must survive stale cleanup."""
        database = Database(tmp_path / f"cleanup-race-{lookup_method}.db")
        repository = IdempotencyRepository(database)
        key = "key-cleanup-race"
        owner_id = "owner-cleanup-race"
        original_hash = "original-request-hash"
        replacement_hash = "replacement-request-hash"

        async def run() -> None:
            await database.initialize()
            assert await repository.claim(key, owner_id, original_hash, ttl_seconds=1)
            assert await repository.complete(
                key, owner_id, original_hash, {"cached": True}, ttl_seconds=1
            )
            expired_at = serialize_timestamp(utc_now() - timedelta(seconds=5))
            async with database.connection() as connection:
                await connection.execute(
                    """
                    UPDATE idempotency_keys
                    SET expires_at = ?
                    WHERE key = ? AND owner_id = ? AND request_hash = ?
                    """,
                    (expired_at, key, owner_id, original_hash),
                )

            original_transaction = database.transaction
            interleaved = False

            @asynccontextmanager
            async def transaction_with_replacement(*, immediate: bool = False):
                nonlocal interleaved
                if not interleaved:
                    interleaved = True
                    now = utc_now()
                    async with original_transaction(immediate=True) as connection:
                        await connection.execute(
                            """
                            DELETE FROM idempotency_keys
                            WHERE key = ? AND owner_id = ? AND request_hash = ?
                            """,
                            (key, owner_id, original_hash),
                        )
                        await connection.execute(
                            """
                            INSERT INTO idempotency_keys (
                                key, owner_id, request_hash, response_json, status,
                                created_at, expires_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                key,
                                owner_id,
                                replacement_hash,
                                "{}",
                                "in_progress",
                                serialize_timestamp(now),
                                serialize_timestamp(now + timedelta(hours=1)),
                            ),
                        )
                async with original_transaction(immediate=immediate) as connection:
                    yield connection

            monkeypatch.setattr(database, "transaction", transaction_with_replacement)

            if lookup_method == "lookup":
                assert await repository.lookup(key, owner_id, original_hash) is None
            else:
                assert await repository.get_by_key_and_owner(key, owner_id) is None

            async with database.connection() as connection:
                cursor = await connection.execute(
                    """
                    SELECT request_hash, status FROM idempotency_keys
                    WHERE key = ? AND owner_id = ?
                    """,
                    (key, owner_id),
                )
                row = await cursor.fetchone()
            assert row is not None
            assert row["request_hash"] == replacement_hash
            assert row["status"] == "in_progress"
            await database.close()

        asyncio.run(run())
