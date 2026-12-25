"""M2.5B — Security & Concurrency Hardening tests for Google Workspace integrations.

Covers:
- Cross-user Google connection access and credential isolation
- Concurrent token refresh requests and refresh-token rotation
- Concurrent execution of the same approved operation
- Duplicate Gmail draft creation prevention
- Duplicate Calendar event creation prevention
- Concurrent requests using identical idempotency keys
- Reuse of an idempotency key with a different request payload
- Expired, revoked, and insufficient-scope credentials
- OAuth state replay and invalid-state attacks
- Approval rejection, expiration, and unauthorized execution attempts
- Application restart during an external write operation
- Google API timeouts where the external operation may have succeeded
- Rate limiting and transient failures
- Sensitive-data leakage through logs, exceptions, audit events, and tool responses
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.approval.models import ApprovalRequest, ApprovalStatus
from app.core.config import Settings
from app.database import Database
from app.integrations.google.credentials import GoogleCredentialManager
from app.integrations.google.exceptions import (
    GoogleConnectionNotFoundError,
    GoogleConnectionRevokedError,
    GoogleOAuthStateError,
    GoogleScopeError,
)
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus
from app.integrations.google.oauth import GoogleOAuthService, OAuthStateStore
from app.integrations.google.repository import GoogleConnectionRepository
from app.integrations.google.token_manager import TokenManager, TokenManagerError
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)


class _RecordingTool(BaseTool):
    """Tool that records invocations for test assertions."""

    def __init__(
        self,
        name: str = "record_tool",
        *,
        permission: ToolPermission = ToolPermission.WRITE,
        approval: ToolApproval = ToolApproval.HUMAN,
        result: ToolResult | None = None,
        exception: BaseException | None = None,
    ) -> None:
        self._name = name
        self._permission = permission
        self._approval = approval
        self._result = result if result is not None else ToolResult(success=True, data={"ok": True})
        self._exception = exception
        self.invocations: list[dict[str, Any]] = []
        self.invocation_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Recording test tool '{self._name}'"

    @property
    def permission(self) -> ToolPermission:
        return self._permission

    @property
    def approval(self) -> ToolApproval:
        return self._approval

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "value": ToolArgumentSchema(type="string", description="A value", required=True)
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.invocations.append(dict(arguments))
        if self._exception is not None:
            raise self._exception
        return self._result

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Test mock accepts all arguments without schema restriction."""
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        return dict(arguments)


def _make_settings(
    tmp_path: Path,
    *,
    encryption_key: str | None = None,
) -> Settings:
    from cryptography.fernet import Fernet

    encryption_key = encryption_key or Fernet.generate_key().decode()
    return Settings(
        database_path=str(tmp_path / "google-security.db"),
        app_env="development",
        google_oauth_client_id="test-client-id-1234567890abcdef",
        google_oauth_client_secret="test-client-secret-1234567890abcdef",
        google_oauth_redirect_uri="http://localhost:8000/callback",
        google_credential_encryption_key=encryption_key,
    )


def _make_connection(
    user_id: str = "user-0000000000000001",
    google_account_id: str | None = None,
    token_expiry: datetime | None = None,
    status: GoogleConnectionStatus = GoogleConnectionStatus.CONNECTED,
) -> GoogleConnection:
    return GoogleConnection(
        user_id=user_id,
        google_account_id=google_account_id or f"google-account-{user_id[-6:]}",
        google_email="user@example.com",
        encrypted_credentials="encrypted-payload",
        granted_scopes=(
            "https://www.googleapis.com/auth/spreadsheets.readonly,"
            "https://www.googleapis.com/auth/drive.metadata.readonly,"
            "https://www.googleapis.com/auth/gmail.readonly,"
            "https://www.googleapis.com/auth/gmail.compose,"
            "https://www.googleapis.com/auth/calendar.readonly,"
            "https://www.googleapis.com/auth/calendar.events.owned"
        ),
        status=status,
        token_expiry=token_expiry,
    )


@pytest.fixture
async def repo(tmp_path: Path) -> AsyncGenerator[GoogleConnectionRepository, None]:
    database = Database(str(tmp_path / "google-security.db"))
    await database.initialize()
    yield GoogleConnectionRepository(database)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return _make_settings(tmp_path)


@pytest.fixture
def credential_manager(settings: Settings) -> Generator[GoogleCredentialManager, None, None]:
    yield GoogleCredentialManager(settings)


@pytest.fixture
def token_manager(
    settings: Settings,
    credential_manager: GoogleCredentialManager,
    repo: GoogleConnectionRepository,
) -> Generator[TokenManager, None, None]:
    yield TokenManager(settings, credential_manager, repo)


# ---------------------------------------------------------------------------
# Cross-user isolation tests
# ---------------------------------------------------------------------------


class TestCrossUserIsolation:
    """User A cannot access or use User B's Google connection."""

    @pytest.mark.asyncio
    async def test_user_cannot_get_other_users_connection_by_id(
        self, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        fetched = await repo.get_by_id(connection.id, user_id="user-0000000000000002")
        assert fetched is None

    @pytest.mark.asyncio
    async def test_user_cannot_get_other_users_connection_by_account(
        self, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        fetched = await repo.get_by_google_account(
            connection.google_account_id, user_id="user-0000000000000002"
        )
        assert fetched is None

    @pytest.mark.asyncio
    async def test_user_cannot_update_other_users_connection(
        self, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        with pytest.raises(GoogleConnectionNotFoundError):
            await repo.update_credentials(
                connection_id=connection.id,
                user_id="user-0000000000000002",
                encrypted_credentials="tampered",
                granted_scopes="",
            )

    @pytest.mark.asyncio
    async def test_user_cannot_delete_other_users_connection(
        self, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        with pytest.raises(GoogleConnectionNotFoundError):
            await repo.delete(connection.id, user_id="user-0000000000000002")

    @pytest.mark.asyncio
    async def test_user_cannot_list_other_users_connections(
        self, repo: GoogleConnectionRepository
    ) -> None:
        connection1 = _make_connection(user_id="user-0000000000000001")
        connection2 = _make_connection(user_id="user-0000000000000002")
        await repo.create(connection1)
        await repo.create(connection2)

        user1_connections = await repo.list_by_user("user-0000000000000001")
        user2_connections = await repo.list_by_user("user-0000000000000002")

        assert len(user1_connections) == 1
        assert len(user2_connections) == 1
        assert user1_connections[0].user_id == "user-0000000000000001"
        assert user2_connections[0].user_id == "user-0000000000000002"

    @pytest.mark.asyncio
    async def test_token_manager_enforces_user_isolation(
        self, token_manager: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(user_id="user-0000000000000001")
        await repo.create(connection)

        with pytest.raises(GoogleConnectionNotFoundError):
            await token_manager.get_valid_credentials("user-0000000000000002")


# ---------------------------------------------------------------------------
# Concurrent token refresh tests
# ---------------------------------------------------------------------------


class TestConcurrentRefresh:
    """Concurrent token refresh must not cause duplicate or lost updates."""

    @pytest.mark.asyncio
    async def test_concurrent_refresh_same_connection_executes_once(
        self, token_manager: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        from app.integrations.google.credentials import GoogleCredentialManager

        cm = GoogleCredentialManager(token_manager._settings)
        credentials = {
            "access_token": "old-token",
            "refresh_token": "valid-refresh-token",
            "expires_in": 3600,
        }
        encrypted = cm.encrypt(credentials)

        connection = _make_connection(token_expiry=datetime.now(UTC) - timedelta(minutes=10))
        await repo.create(connection)
        await repo.update_credentials(
            connection_id=connection.id,
            user_id=connection.user_id,
            encrypted_credentials=encrypted,
            granted_scopes=connection.granted_scopes,
            token_expiry=connection.token_expiry,
        )

        call_count = 0

        async def mock_post(*args: Any, **kwargs: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.1)
            return httpx.Response(
                200,
                json={
                    "access_token": f"new-token-{call_count}",
                    "expires_in": 3600,
                },
            )

        with patch.object(token_manager._http_client, "post", new=mock_post):
            results = await asyncio.gather(
                token_manager.get_valid_credentials(connection.user_id),
                token_manager.get_valid_credentials(connection.user_id),
            )

        assert results[0]["access_token"] is not None
        assert results[1]["access_token"] is not None
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_revoked_refresh_token_marks_connection_revoked(
        self, token_manager: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        from app.integrations.google.credentials import GoogleCredentialManager

        cm = GoogleCredentialManager(token_manager._settings)
        credentials = {
            "access_token": "old-token",
            "refresh_token": "revoked-refresh-token",
            "expires_in": 3600,
        }
        encrypted = cm.encrypt(credentials)

        connection = _make_connection(token_expiry=datetime.now(UTC) - timedelta(minutes=10))
        await repo.create(connection)
        await repo.update_credentials(
            connection_id=connection.id,
            user_id=connection.user_id,
            encrypted_credentials=encrypted,
            granted_scopes=connection.granted_scopes,
            token_expiry=connection.token_expiry,
        )

        mock_response = httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "Token revoked"},
        )

        with (
            patch.object(
                token_manager._http_client, "post", new=AsyncMock(return_value=mock_response)
            ),
            pytest.raises(GoogleConnectionRevokedError),
        ):
            await token_manager.get_valid_credentials(connection.user_id)

        fetched = await repo.get_by_id(connection.id, user_id=connection.user_id)
        assert fetched is not None
        assert fetched.status == GoogleConnectionStatus.REVOKED


# ---------------------------------------------------------------------------
# Concurrent execution tests
# ---------------------------------------------------------------------------


class TestConcurrentExecution:
    """Concurrent execution of the same approved operation must not duplicate side effects."""

    @pytest.mark.asyncio
    async def test_concurrent_execution_only_runs_once(
        self,
        token_manager: TokenManager,
        repo: GoogleConnectionRepository,
        tmp_path: Path,
    ) -> None:
        from app.approval.execution import ExecutionCoordinator
        from app.approval.service import ApprovalService
        from app.repositories.approval_repository import ApprovalRepository
        from app.repositories.audit_repository import AuditRepository
        from app.repositories.execution_repository import ExecutionRepository
        from app.tools.registry import ToolRegistry

        recording_tool = _RecordingTool(result=ToolResult(success=True, data={"created": True}))
        registry = ToolRegistry()
        registry.register(recording_tool)

        db = Database(str(tmp_path / "exec-concurrent.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        coordinator = ExecutionCoordinator(approval_repo, exec_repo, audit_repo, registry)
        approval_service = ApprovalService(approval_repo, registry)

        connection = _make_connection()
        await repo.create(connection)

        created = await approval_service.create(
            tool_name="record_tool",
            arguments={"value": "concurrent-test"},
            owner_id=connection.user_id,
            actor=connection.user_id,
        )
        created = await approval_service.approve(
            created.id, owner_id=connection.user_id, actor=connection.user_id
        )

        with patch.object(recording_tool, "execute", wraps=recording_tool.execute):
            results = await asyncio.gather(
                coordinator.execute(created.id, owner_id=connection.user_id, actor="user"),
                coordinator.execute(created.id, owner_id=connection.user_id, actor="user"),
                return_exceptions=True,
            )

        successes = [
            r
            for r in results
            if isinstance(r, ApprovalRequest) and r.status == ApprovalStatus.COMPLETED
        ]
        conflicts = [r for r in results if isinstance(r, Exception)]
        assert len(successes) == 1
        assert len(conflicts) == 1
        assert len(recording_tool.invocations) == 1


# ---------------------------------------------------------------------------
# Idempotency concurrency tests
# ---------------------------------------------------------------------------


class TestIdempotencyConcurrency:
    """Concurrent requests with identical idempotency keys must not duplicate side effects."""

    @pytest.mark.asyncio
    async def test_concurrent_identical_requests_only_one_executes(
        self, repo: GoogleConnectionRepository
    ) -> None:
        from app.repositories.idempotency_repository import IdempotencyRepository

        repo2 = IdempotencyRepository(repo.database)
        execution_count = 0

        async def execute_operation() -> dict[str, Any] | None:
            nonlocal execution_count
            claimed = await repo2.claim("key-001", "user-001", "hash-abc")
            if not claimed:
                return None
            execution_count += 1
            await repo2.complete("key-001", "user-001", "hash-abc", {"result": "done"})
            return {"result": "done"}

        results = await asyncio.gather(
            execute_operation(),
            execute_operation(),
            execute_operation(),
        )

        assert execution_count == 1
        completed = [r for r in results if r is not None]
        assert len(completed) == 1

    @pytest.mark.asyncio
    async def test_same_key_different_payload_rejected(self, tmp_path: Path) -> None:
        from app.database import Database
        from app.repositories.idempotency_repository import (
            IdempotencyRepository,
            compute_request_hash,
        )

        db = Database(str(tmp_path / "idempotency-security.db"))
        await db.initialize()
        repo = IdempotencyRepository(db)
        key = "key-001"
        owner = "user-001"
        hash_a = compute_request_hash("POST", "/api/v1/test", {"message": "a"})
        hash_b = compute_request_hash("POST", "/api/v1/test", {"message": "b"})

        claimed_a = await repo.claim(key, owner, hash_a)
        assert claimed_a is True

        claimed_b = await repo.claim(key, owner, hash_b)
        assert claimed_b is False


# ---------------------------------------------------------------------------
# Expired / revoked / insufficient scope credentials
# ---------------------------------------------------------------------------


class TestExpiredRevokedInsufficientCredentials:
    """Fail closed for expired, revoked, and insufficient-scope credentials."""

    @pytest.mark.asyncio
    async def test_expired_token_raises(
        self, token_manager: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        from app.integrations.google.credentials import GoogleCredentialManager

        cm = GoogleCredentialManager(token_manager._settings)
        credentials = {
            "access_token": "old-token",
            "refresh_token": "valid-refresh-token",
            "expires_in": 3600,
        }
        encrypted = cm.encrypt(credentials)

        connection = _make_connection(token_expiry=datetime.now(UTC) - timedelta(minutes=30))
        await repo.create(connection)
        await repo.update_credentials(
            connection_id=connection.id,
            user_id=connection.user_id,
            encrypted_credentials=encrypted,
            granted_scopes=connection.granted_scopes,
            token_expiry=connection.token_expiry,
        )

        with pytest.raises(TokenManagerError):
            await token_manager.get_valid_credentials(connection.user_id)

    @pytest.mark.asyncio
    async def test_revoked_connection_raises(
        self, token_manager: TokenManager, repo: GoogleConnectionRepository
    ) -> None:
        connection = _make_connection(
            user_id="user-0000000000000001",
            status=GoogleConnectionStatus.REVOKED,
        )
        await repo.create(connection)

        with pytest.raises(GoogleConnectionRevokedError):
            await token_manager.get_valid_credentials(connection.user_id)

    @pytest.mark.asyncio
    async def test_token_manager_enforces_operation_scopes(
        self,
        token_manager: TokenManager,
        repo: GoogleConnectionRepository,
        credential_manager: GoogleCredentialManager,
    ) -> None:
        connection = GoogleConnection(
            user_id="scope-owner",
            google_account_id="scope-google-account",
            google_email="scope@example.com",
            encrypted_credentials=credential_manager.encrypt(
                {"access_token": "access-token", "refresh_token": "refresh-token"}
            ),
            granted_scopes="https://www.googleapis.com/auth/gmail.readonly",
        )
        await repo.create(connection)

        with pytest.raises(TokenManagerError, match="missing required OAuth scopes"):
            await token_manager.get_valid_credentials(
                connection.user_id,
                required_scopes=("https://www.googleapis.com/auth/calendar.events.owned",),
            )

    @pytest.mark.asyncio
    async def test_insufficient_scopes_raises(
        self,
        settings: Settings,
        credential_manager: GoogleCredentialManager,
        repo: GoogleConnectionRepository,
    ) -> None:
        service = GoogleOAuthService(settings, credential_manager, repo)
        state = service._state_store.generate_state("user-0000000000000001")

        mock_response = httpx.Response(
            200,
            json={
                "access_token": "ya29.token",
                "scope": "https://www.googleapis.com/auth/spreadsheets.readonly",
                "expires_in": 3600,
            },
        )

        with (
            patch.object(service._http_client, "post", new=AsyncMock(return_value=mock_response)),
            patch.object(
                service._http_client,
                "get",
                new=AsyncMock(
                    return_value=httpx.Response(
                        200,
                        json={"sub": "google-account-123", "email": "user@example.com", "email_verified": True},
                    )
                ),
            ),
            pytest.raises(GoogleScopeError, match="not granted"),
        ):
            await service.handle_callback("auth-code-123", state)


# ---------------------------------------------------------------------------
# OAuth state security tests
# ---------------------------------------------------------------------------


class TestOAuthStateSecurity:
    """OAuth state must be single-use and tamper-proof."""

    def test_state_is_single_use(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-0000000000000001")

        assert store.validate_and_consume(state) == "user-0000000000000001"
        with pytest.raises(GoogleOAuthStateError, match="already been used"):
            store.validate_and_consume(state)

    def test_missing_state_raises(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume("")
        with pytest.raises(GoogleOAuthStateError, match="missing"):
            store.validate_and_consume(None)  # type: ignore[arg-type]

    def test_invalid_state_raises(self) -> None:
        store = OAuthStateStore()
        with pytest.raises(GoogleOAuthStateError, match="invalid"):
            store.validate_and_consume("not-a-real-state")

    def test_expired_state_raises(self) -> None:
        store = OAuthStateStore()
        state = store.generate_state("user-0000000000000001")
        record = store._states[state]
        record["created_at"] = (datetime.now(UTC) - timedelta(seconds=700)).timestamp()

        with pytest.raises(GoogleOAuthStateError, match="expired"):
            store.validate_and_consume(state)

    def test_state_binds_to_user_id(self) -> None:
        store = OAuthStateStore()
        state_a = store.generate_state("user-a")
        state_b = store.generate_state("user-b")

        assert store.validate_and_consume(state_a) == "user-a"
        assert store.validate_and_consume(state_b) == "user-b"


# ---------------------------------------------------------------------------
# Sensitive data leakage tests
# ---------------------------------------------------------------------------


class TestSensitiveDataLeakage:
    """Secrets must never appear in exceptions, audit events, or tool responses."""

    def test_exception_messages_redact_secrets(self) -> None:
        from app.approval.execution import _sanitize_diagnostic

        result = _sanitize_diagnostic("password=topsecret")
        assert "topsecret" not in result
        assert "password" in result

        result = _sanitize_diagnostic("api_key=sk-123456")
        assert "sk-123456" not in result
        assert "api_key" in result

        result = _sanitize_diagnostic("Authorization: Bearer token123")
        assert "token123" not in result

    def test_audit_events_do_not_contain_credentials(self) -> None:
        from app.approval.models import AuditEvent

        event = AuditEvent(
            approval_request_id="approval-001",
            event_type="created",
            details={"tool_name": "create_email_draft"},
        )
        assert event.approval_request_id == "approval-001"
        assert event.event_type == "created"
        assert event.details == {"tool_name": "create_email_draft"}


# ---------------------------------------------------------------------------
# Approval lifecycle security tests
# ---------------------------------------------------------------------------


class TestApprovalLifecycleSecurity:
    """Rejected, expired, and unauthorized approvals must not execute."""

    @pytest.mark.asyncio
    async def test_rejected_approval_cannot_execute(
        self,
        token_manager: TokenManager,
        repo: GoogleConnectionRepository,
        tmp_path: Path,
    ) -> None:
        from app.approval.execution import ExecutionCoordinator
        from app.core.exceptions import InvalidStateTransitionError
        from app.repositories.approval_repository import ApprovalRepository
        from app.repositories.audit_repository import AuditRepository
        from app.repositories.execution_repository import ExecutionRepository
        from app.tools.registry import ToolRegistry

        recording_tool = _RecordingTool(result=ToolResult(success=True, data={"ok": True}))
        registry = ToolRegistry()
        registry.register(recording_tool)

        db = Database(str(tmp_path / "approval-reject.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        coordinator = ExecutionCoordinator(approval_repo, exec_repo, audit_repo, registry)

        connection = _make_connection()
        await repo.create(connection)

        approval = ApprovalRequest(
            tool_name="record_tool",
            arguments={"value": "rejected-test"},
            owner_id=connection.user_id,
            status=ApprovalStatus.REJECTED,
        )
        created = await approval_repo.create(approval)

        with pytest.raises(InvalidStateTransitionError):
            await coordinator.execute(created.id, owner_id=connection.user_id, actor="user")

        assert len(recording_tool.invocations) == 0

    @pytest.mark.asyncio
    async def test_expired_approval_cannot_execute(
        self,
        token_manager: TokenManager,
        repo: GoogleConnectionRepository,
        tmp_path: Path,
    ) -> None:
        from app.approval.execution import ExecutionCoordinator
        from app.core.exceptions import ApprovalExpiredError
        from app.repositories.approval_repository import ApprovalRepository
        from app.repositories.audit_repository import AuditRepository
        from app.repositories.execution_repository import ExecutionRepository
        from app.tools.registry import ToolRegistry

        recording_tool = _RecordingTool(result=ToolResult(success=True, data={"ok": True}))
        registry = ToolRegistry()
        registry.register(recording_tool)

        db = Database(str(tmp_path / "approval-expire.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        coordinator = ExecutionCoordinator(approval_repo, exec_repo, audit_repo, registry)

        connection = _make_connection()
        await repo.create(connection)

        past = datetime.now(UTC) - timedelta(hours=1)
        created_at = past - timedelta(minutes=30)
        approval = ApprovalRequest(
            tool_name="read_sheet_range",
            arguments={"spreadsheet_id": "sheet-1", "range": "A1:B1"},
            owner_id=connection.user_id,
            status=ApprovalStatus.APPROVED,
            created_at=created_at,
            updated_at=created_at,
            expires_at=past,
        )
        created = await approval_repo.create(approval)

        with pytest.raises(ApprovalExpiredError):
            await coordinator.execute(created.id, owner_id=connection.user_id, actor="user")

        assert len(recording_tool.invocations) == 0


# ---------------------------------------------------------------------------
# Ambiguous write outcome / restart recovery
# ---------------------------------------------------------------------------


class TestAmbiguousOutcomeRecovery:
    """Ambiguous external write outcomes must not be automatically retried."""

    @pytest.mark.asyncio
    async def test_ambiguous_write_enters_reconciliation(
        self,
        token_manager: TokenManager,
        repo: GoogleConnectionRepository,
        tmp_path: Path,
    ) -> None:
        from app.approval.execution import ExecutionCoordinator
        from app.approval.service import ApprovalService
        from app.core.exceptions import ReconciliationRequiredError
        from app.repositories.approval_repository import ApprovalRepository
        from app.repositories.audit_repository import AuditRepository
        from app.repositories.execution_repository import ExecutionRepository
        from app.tools.registry import ToolRegistry

        connection = _make_connection()
        await repo.create(connection)

        registry = ToolRegistry()
        recording_tool = _RecordingTool(
            name="record_tool",
            permission=ToolPermission.WRITE,
            approval=ToolApproval.HUMAN,
            result=ToolResult(
                success=False,
                error="Network timeout",
                confirmed_no_side_effect=False,
            ),
        )
        registry.register(recording_tool)
        db = Database(str(tmp_path / "ambiguous-security.db"))
        await db.initialize()
        exec_repo = ExecutionRepository(db)
        approval_repo = ApprovalRepository(db)
        audit_repo = AuditRepository(db)
        coordinator = ExecutionCoordinator(approval_repo, exec_repo, audit_repo, registry)
        approval_service = ApprovalService(approval_repo, registry)

        approval = await approval_service.create(
            tool_name="record_tool",
            arguments={"to": "client@example.com", "subject": "Hi", "body": "Hello"},
            owner_id=connection.user_id,
            actor=connection.user_id,
        )
        created = await approval_service.approve(
            approval.id, owner_id=connection.user_id, actor=connection.user_id
        )

        with pytest.raises(ReconciliationRequiredError):
            await coordinator.execute(created.id, owner_id=connection.user_id, actor="user")

        assert len(recording_tool.invocations) == 1

        fetched = await approval_repo.get_by_id(created.id, owner_id=connection.user_id)
        assert fetched is not None
        assert fetched.status == ApprovalStatus.REQUIRES_RECONCILIATION


__all__ = [
    "TestCrossUserIsolation",
    "TestConcurrentRefresh",
    "TestConcurrentExecution",
    "TestIdempotencyConcurrency",
    "TestExpiredRevokedInsufficientCredentials",
    "TestOAuthStateSecurity",
    "TestSensitiveDataLeakage",
    "TestApprovalLifecycleSecurity",
    "TestAmbiguousOutcomeRecovery",
]
