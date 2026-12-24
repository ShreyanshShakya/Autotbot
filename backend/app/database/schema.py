"""Versioned SQLite schema initialization and migration."""

from __future__ import annotations

from dataclasses import dataclass

import aiosqlite

from app.database.connection import Database
from app.database.exceptions import DatabaseError, DatabaseInitializationError
from app.database.serialization import serialize_timestamp, utc_now
from app.database.transaction import transaction

SCHEMA_VERSION = 12

_CREATE_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""

_LEGACY_UNASSIGNED_OWNER = "__legacy_unassigned__"

_ADD_OWNER_ID_COLUMN = (
    "ALTER TABLE approval_requests ADD COLUMN owner_id TEXT "
    f"DEFAULT '{_LEGACY_UNASSIGNED_OWNER}'"
)

_CREATE_OWNER_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_approval_requests_owner " "ON approval_requests (owner_id)"
)

_ADD_CONVERSATION_ID_COLUMN = "ALTER TABLE approval_requests ADD COLUMN conversation_id TEXT"

_ADD_BATCH_ID_COLUMN = "ALTER TABLE approval_requests ADD COLUMN batch_id TEXT"

_CREATE_BATCH_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_approval_requests_batch " "ON approval_requests (batch_id)"
)

_CREATE_GOOGLE_CONNECTIONS_TABLE = """\
CREATE TABLE IF NOT EXISTS google_connections (
    connection_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    google_account_id TEXT NOT NULL,
    google_email TEXT NOT NULL,
    encrypted_credentials TEXT NOT NULL,
    granted_scopes TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'connected',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    token_expiry TEXT,
    last_refreshed_at TEXT,
    CHECK (length(trim(user_id)) > 0),
    CHECK (length(trim(google_account_id)) > 0),
    CHECK (length(trim(google_email)) > 0),
    CHECK (length(trim(encrypted_credentials)) > 0 OR status = 'revoked'),
    CHECK (length(trim(granted_scopes)) > 0 OR status = 'revoked'),
    CHECK (status IN ('connected', 'expired', 'revoked', 'error'))
)
"""

_CREATE_GOOGLE_CONNECTIONS_USER_INDEX = """\
CREATE INDEX IF NOT EXISTS idx_google_connections_user
ON google_connections (user_id)
"""

_CREATE_GOOGLE_CONNECTIONS_ACCOUNT_INDEX = """\
CREATE UNIQUE INDEX IF NOT EXISTS idx_google_connections_account
ON google_connections (google_account_id)
WHERE status != 'revoked'
"""


_CREATE_GOOGLE_OAUTH_STATES_TABLE = """\\
CREATE TABLE IF NOT EXISTS google_oauth_states (
    state_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    code_verifier TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    CHECK (length(trim(state_hash)) = 64),
    CHECK (length(trim(user_id)) > 0),
    CHECK (length(trim(code_verifier)) > 0),
    CHECK (expires_at > created_at),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
)
"""

_CREATE_GOOGLE_OAUTH_STATES_EXPIRY_INDEX = """\\
CREATE INDEX IF NOT EXISTS idx_google_oauth_states_expires_at
ON google_oauth_states (expires_at)
"""

_IDEMPOTENCY_STATUS_COLUMN = (
    "ALTER TABLE idempotency_keys ADD COLUMN status TEXT " "NOT NULL DEFAULT 'completed'"
)

# Migration 8: Change idempotency_keys PRIMARY KEY from key to (key, owner_id)
# so that different users can use the same idempotency key.
_IDEMPOTENCY_KEYS_NEW_TABLE = """\
CREATE TABLE IF NOT EXISTS idempotency_keys_new (
    key TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    PRIMARY KEY (key, owner_id),
    CHECK (length(trim(key)) > 0),
    CHECK (length(trim(owner_id)) > 0),
    CHECK (length(trim(request_hash)) > 0)
)"""

_MIGRATE_IDEMPOTENCY_KEYS_DATA = (
    "INSERT INTO idempotency_keys_new SELECT * FROM idempotency_keys"
)

_DROP_OLD_IDEMPOTENCY_KEYS = "DROP TABLE idempotency_keys"

_RENAME_IDEMPOTENCY_KEYS_NEW = "ALTER TABLE idempotency_keys_new RENAME TO idempotency_keys"

_RECREATE_IDEMPOTENCY_STATUS_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_idempotency_keys_status ON idempotency_keys (status)"
)

_RECREATE_IDEMPOTENCY_EXPIRES_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_idempotency_keys_expires_at ON idempotency_keys (expires_at)"
)

_IDEMPOTENCY_STATUS_INDEX = """\
CREATE INDEX IF NOT EXISTS idx_idempotency_keys_status
ON idempotency_keys (status)
"""

# Migration 9: Add error_message column to idempotency_keys so that failed
# records can be classified as safely retryable (confirmed no side effects)
# versus ambiguous (reconciliation required) without schema recreation.
_IDEMPOTENCY_ERROR_MESSAGE_COLUMN = (
    "ALTER TABLE idempotency_keys ADD COLUMN error_message TEXT"
)

_CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    google_sub TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    role TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL,
    CHECK (length(trim(user_id)) > 0),
    CHECK (length(trim(google_sub)) > 0),
    CHECK (length(trim(email)) > 0)
)
"""

_CREATE_USER_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS user_sessions (
    jti TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    CHECK (length(trim(jti)) > 0),
    CHECK (length(trim(user_id)) > 0),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE NO ACTION
)
"""

_CREATE_USER_SESSIONS_USER_INDEX = """
CREATE INDEX IF NOT EXISTS idx_user_sessions_user
ON user_sessions (user_id)
"""

_CREATE_USER_SESSIONS_EXPIRES_INDEX = """
CREATE INDEX IF NOT EXISTS idx_user_sessions_expires_at
ON user_sessions (expires_at)
"""

_CREATE_CONVERSATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]',
    deferred_calls_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    CHECK (length(trim(owner_id)) > 0),
    CHECK (json_valid(messages_json) AND json_type(messages_json) = 'array'),
    CHECK (status IN ('active', 'completed', 'archived'))
)
"""

_CREATE_CONVERSATIONS_OWNER_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_conversations_owner " "ON conversations (owner_id)"
)

_CREATE_APPROVALS_CONVERSATION_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_approval_requests_conversation "
    "ON approval_requests (conversation_id)"
)

_CREATE_IDEMPOTENCY_KEYS_TABLE = """
CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    CHECK (length(trim(key)) > 0),
    CHECK (length(trim(owner_id)) > 0),
    CHECK (length(trim(request_hash)) > 0)
)
"""

_CREATE_IDEMPOTENCY_EXPIRY_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_idempotency_keys_expires_at " "ON idempotency_keys (expires_at)"
)

_APPROVAL_STATUSES = (
    "'pending', 'approved', 'executing', 'completed', "
    "'failed', 'rejected', 'expired', 'requires_reconciliation'"
)
_EXECUTION_STATUSES = (
    "'pending', 'executing', 'completed', 'failed', "
    "'rejected', 'expired', 'requires_reconciliation'"
)
_AUDIT_EVENT_TYPES = (
    "'created', 'approved', 'rejected', 'expired', "
    "'execution_claimed', 'completed', 'failed', 'reconciliation_required'"
)

_INITIAL_SCHEMA = (
    f"""
    CREATE TABLE IF NOT EXISTS approval_requests (
        approval_id TEXT PRIMARY KEY,
        tool_name TEXT NOT NULL,
        arguments_json TEXT NOT NULL,
        approval_status TEXT NOT NULL,
        execution_status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        expires_at TEXT,
        executed_at TEXT,
        execution_result_json TEXT,
        execution_error TEXT,
        reconciliation_notes TEXT,
        CHECK (length(approval_id) = 16 AND approval_id NOT GLOB '*[^0-9a-f]*'),
        CHECK (length(trim(tool_name)) > 0),
        CHECK (json_valid(arguments_json) AND json_type(arguments_json) = 'object'),
        CHECK (approval_status IN ({_APPROVAL_STATUSES})),
        CHECK (execution_status IN ({_EXECUTION_STATUSES})),
        CHECK (
            (approval_status IN ('pending', 'approved') AND execution_status = 'pending')
            OR (approval_status = 'executing' AND execution_status = 'executing')
            OR (approval_status = 'completed' AND execution_status = 'completed')
            OR (approval_status = 'failed' AND execution_status = 'failed')
            OR (approval_status = 'rejected' AND execution_status = 'rejected')
            OR (approval_status = 'expired' AND execution_status = 'expired')
            OR (
                approval_status = 'requires_reconciliation'
                AND execution_status = 'requires_reconciliation'
            )
        ),
        CHECK (updated_at >= created_at),
        CHECK (expires_at IS NULL OR expires_at > created_at),
        CHECK (executed_at IS NULL OR executed_at >= created_at),
        CHECK (
            execution_result_json IS NULL
            OR (json_valid(execution_result_json) AND approval_status = 'completed')
        ),
        CHECK (
            execution_error IS NULL
            OR (
                length(trim(execution_error)) > 0
                AND approval_status IN ('failed', 'requires_reconciliation')
            )
        ),
        CHECK (approval_status != 'failed' OR execution_error IS NOT NULL),
        CHECK (
            reconciliation_notes IS NULL
            OR approval_status = 'requires_reconciliation'
        ),
        CHECK (
            executed_at IS NULL
            OR approval_status IN ('executing', 'completed', 'failed', 'requires_reconciliation')
        ),
        CHECK (
            approval_status NOT IN ('completed', 'failed', 'requires_reconciliation')
            OR executed_at IS NOT NULL
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_approval_requests_status_created
    ON approval_requests (approval_status, created_at, approval_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_approval_requests_pending_expiry
    ON approval_requests (expires_at)
    WHERE approval_status = 'pending' AND expires_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_records (
        approval_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        result_json TEXT,
        error TEXT,
        reconciliation_notes TEXT,
        FOREIGN KEY (approval_id)
            REFERENCES approval_requests (approval_id) ON DELETE RESTRICT,
        CHECK (status IN ('executing', 'completed', 'failed', 'requires_reconciliation')),
        CHECK (completed_at IS NULL OR completed_at >= started_at),
        CHECK (result_json IS NULL OR (json_valid(result_json) AND status = 'completed')),
        CHECK (
            error IS NULL
            OR (length(trim(error)) > 0 AND status IN ('failed', 'requires_reconciliation'))
        ),
        CHECK (status != 'failed' OR error IS NOT NULL),
        CHECK (reconciliation_notes IS NULL OR status = 'requires_reconciliation'),
        CHECK (
            (status = 'executing' AND completed_at IS NULL)
            OR (status != 'executing' AND completed_at IS NOT NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_records_status_started
    ON execution_records (status, started_at)
    """,
    f"""
    CREATE TABLE IF NOT EXISTS audit_events (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        approval_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        created_at TEXT NOT NULL,
        actor TEXT,
        previous_status TEXT,
        new_status TEXT,
        details_json TEXT,
        FOREIGN KEY (approval_id)
            REFERENCES approval_requests (approval_id) ON DELETE RESTRICT,
        CHECK (length(event_id) = 16 AND event_id NOT GLOB '*[^0-9a-f]*'),
        CHECK (event_type IN ({_AUDIT_EVENT_TYPES})),
        CHECK (previous_status IS NULL OR previous_status IN ({_APPROVAL_STATUSES})),
        CHECK (new_status IS NULL OR new_status IN ({_APPROVAL_STATUSES})),
        CHECK (
            details_json IS NULL
            OR (json_valid(details_json) AND json_type(details_json) = 'object')
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_approval_order
    ON audit_events (approval_id, created_at, sequence)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_update
    BEFORE UPDATE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is append-only');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_delete
    BEFORE DELETE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is append-only');
    END
    """,
)


@dataclass(frozen=True)
class Migration:
    """A single versioned schema migration."""

    version: int
    name: str
    statements: tuple[str, ...]


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="initial approval persistence schema",
        statements=_INITIAL_SCHEMA,
    ),
    Migration(
        version=2,
        name="add owner_id to approval requests",
        statements=(_ADD_OWNER_ID_COLUMN, _CREATE_OWNER_INDEX),
    ),
    Migration(
        version=3,
        name="add conversations table and conversation_id to approvals",
        statements=(
            _ADD_CONVERSATION_ID_COLUMN,
            _CREATE_CONVERSATIONS_TABLE,
            _CREATE_CONVERSATIONS_OWNER_INDEX,
            _CREATE_APPROVALS_CONVERSATION_INDEX,
        ),
    ),
    Migration(
        version=4,
        name="add idempotency keys table",
        statements=(
            _CREATE_IDEMPOTENCY_KEYS_TABLE,
            _CREATE_IDEMPOTENCY_EXPIRY_INDEX,
        ),
    ),
    Migration(
        version=5,
        name="add batch_id to approval requests for deferred batch correlation",
        statements=(
            _ADD_BATCH_ID_COLUMN,
            _CREATE_BATCH_INDEX,
        ),
    ),
    Migration(
        version=6,
        name="add google_connections table for Google Workspace OAuth",
        statements=(
            _CREATE_GOOGLE_CONNECTIONS_TABLE,
            _CREATE_GOOGLE_CONNECTIONS_USER_INDEX,
            _CREATE_GOOGLE_CONNECTIONS_ACCOUNT_INDEX,
        ),
    ),
    Migration(
        version=7,
        name="add status column to idempotency keys for in-progress tracking",
        statements=(
            _IDEMPOTENCY_STATUS_COLUMN,
            _IDEMPOTENCY_STATUS_INDEX,
        ),
    ),
    Migration(
        version=8,
        name="change idempotency_keys primary key to (key, owner_id)",
        statements=(
            _IDEMPOTENCY_KEYS_NEW_TABLE,
            _MIGRATE_IDEMPOTENCY_KEYS_DATA,
            _DROP_OLD_IDEMPOTENCY_KEYS,
            _RENAME_IDEMPOTENCY_KEYS_NEW,
            _RECREATE_IDEMPOTENCY_STATUS_INDEX,
            _RECREATE_IDEMPOTENCY_EXPIRES_INDEX,
        ),
    ),
    Migration(
        version=9,
        name="add error_message column to idempotency keys for failure classification",
        statements=(_IDEMPOTENCY_ERROR_MESSAGE_COLUMN,),
    ),
    Migration(
        version=10,
        name="add users table for Google OIDC identity provisioning",
        statements=(_CREATE_USERS_TABLE,),
    ),
    Migration(
        version=11,
        name="add user_sessions table for persistent server-side sessions",
        statements=(
            _CREATE_USER_SESSIONS_TABLE,
            _CREATE_USER_SESSIONS_USER_INDEX,
            _CREATE_USER_SESSIONS_EXPIRES_INDEX,
        ),
    ),
    Migration(
        version=12,
        name="add persistent Google OAuth state and PKCE storage",
        statements=(
            _CREATE_GOOGLE_OAUTH_STATES_TABLE,
            _CREATE_GOOGLE_OAUTH_STATES_EXPIRY_INDEX,
        ),
    ),
)


async def get_schema_version(database: Database) -> int:
    """Return the highest applied schema migration version."""
    async with database.connection() as connection:
        try:
            cursor = await connection.execute(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
            )
            row = await cursor.fetchone()
        except Exception as exc:
            raise DatabaseInitializationError("Failed to read schema version") from exc
    return int(row[0]) if row is not None else 0


async def initialize_schema(database: Database) -> None:
    """Apply pending migrations idempotently without destructive recreation."""
    async with database.connection() as connection:
        try:
            await connection.execute(_CREATE_MIGRATIONS_TABLE)
        except Exception as exc:
            raise DatabaseInitializationError("Failed to initialize schema metadata") from exc

        try:
            cursor = await connection.execute(
                "SELECT version FROM schema_migrations ORDER BY version"
            )
            rows = await cursor.fetchall()
        except Exception as exc:
            raise DatabaseInitializationError("Failed to read applied schema migrations") from exc

        applied = {int(row[0]) for row in rows}
        known_versions = {migration.version for migration in MIGRATIONS}
        unsupported = sorted(version for version in applied if version > max(known_versions))
        if unsupported:
            raise DatabaseInitializationError(
                "Database schema is newer than this application supports"
            )

        for migration in sorted(MIGRATIONS, key=lambda item: item.version):
            if migration.version in applied:
                continue
            await _apply_migration(connection, migration)


async def _apply_migration(connection: aiosqlite.Connection, migration: Migration) -> None:
    try:
        async with transaction(connection, immediate=True):
            for statement in migration.statements:
                await connection.execute(statement)
            await connection.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (
                    migration.version,
                    migration.name,
                    serialize_timestamp(utc_now()),
                ),
            )
    except DatabaseError:
        raise
    except Exception as exc:
        raise DatabaseInitializationError(
            f"Failed to apply schema migration {migration.version}"
        ) from exc
