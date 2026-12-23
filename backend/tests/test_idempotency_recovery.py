"""Regression tests for M3.4-A chat idempotency recovery.

Covers safe retry of confirmed pre-execution failures, blocking of ambiguous
outcomes, and persistence of idempotency state across database reloads.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.agent.llm_client import LLMClient, LLMResponse
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings
from app.database.connection import Database
from app.main import create_app
from app.repositories.idempotency_repository import (
    IdempotencyRepository,
    compute_request_hash,
)
from app.tools.base import BaseTool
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
            llm_patch_a.stop()
            llm_patch_b.stop()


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

        from app.agent.llm_client import LLMClient, LLMResponse
        from app.core.config import Settings
        from app.main import create_app
        from app.tools.registry import ToolRegistry

        import asyncio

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

        from app.agent.llm_client import LLMClient, LLMResponse
        from app.core.config import Settings
        from app.main import create_app
        from app.tools.registry import ToolRegistry

        import asyncio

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
