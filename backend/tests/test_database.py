"""Tests for the asynchronous SQLite database foundation."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import aiosqlite
import pytest

from app.core.config import Settings
from app.database import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseInitializationError,
    SerializationError,
    get_schema_version,
    transaction,
)
from app.database.serialization import (
    deserialize_json,
    deserialize_timestamp,
    normalize_utc,
    serialize_json,
    serialize_timestamp,
    utc_now,
)


class TestDatabaseConfiguration:
    """Configuration defaults and environment overrides."""

    def test_default_database_settings(self) -> None:
        """Database settings have sensible development defaults."""
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings()

        assert settings.database_path == "data/autobot.db"
        assert settings.database_busy_timeout_ms == 5000

    def test_database_settings_environment_override(self) -> None:
        """Database settings can be configured through environment variables."""
        env_vars = {
            "DATABASE_PATH": "tmp/test-approval.db",
            "DATABASE_BUSY_TIMEOUT_MS": "2500",
        }
        with patch.dict(os.environ, env_vars, clear=True):
            settings = Settings()

        assert settings.database_path == "tmp/test-approval.db"
        assert settings.database_busy_timeout_ms == 2500

    def test_invalid_database_configuration_rejected(self) -> None:
        """Empty paths and negative busy timeouts are rejected."""
        with pytest.raises(DatabaseConfigurationError):
            Database("")
        with pytest.raises(DatabaseConfigurationError):
            Database("  ")
        with pytest.raises(DatabaseConfigurationError):
            Database(":memory:", busy_timeout_ms=-1)


class TestDatabaseConnections:
    """Connection lifecycle, PRAGMA configuration, and cleanup."""

    async def test_file_connection_pragmas_and_row_factory(self, tmp_path: Path) -> None:
        """File connections enable WAL, foreign keys, busy timeout, and named rows."""
        database = Database(tmp_path / "autobot.db", busy_timeout_ms=4321)
        await database.initialize()

        async with database.connection() as connection:
            assert connection.row_factory is aiosqlite.Row
            foreign_keys = await (await connection.execute("PRAGMA foreign_keys")).fetchone()
            busy_timeout = await (await connection.execute("PRAGMA busy_timeout")).fetchone()
            journal_mode = await (await connection.execute("PRAGMA journal_mode")).fetchone()
            synchronous = await (await connection.execute("PRAGMA synchronous")).fetchone()
            row = await (await connection.execute("SELECT 42 AS answer")).fetchone()

            assert foreign_keys is not None and foreign_keys[0] == 1
            assert busy_timeout is not None and busy_timeout[0] == 4321
            assert journal_mode is not None and journal_mode[0].lower() == "wal"
            assert synchronous is not None and synchronous[0] == 1
            assert row is not None and row["answer"] == 42
            assert isinstance(row, aiosqlite.Row)

        with pytest.raises(ValueError):
            await connection.execute("SELECT 1")

        async with database.connection() as reopened:
            assert reopened is not connection
            row = await (await reopened.execute("SELECT 1")).fetchone()
            assert row is not None and row[0] == 1

    async def test_memory_connection_pragmas(self) -> None:
        """In-memory databases keep memory journal mode while enforcing foreign keys."""
        database = Database(":memory:", busy_timeout_ms=2500)
        await database.initialize()

        async with database.connection() as connection:
            foreign_keys = await (await connection.execute("PRAGMA foreign_keys")).fetchone()
            journal_mode = await (await connection.execute("PRAGMA journal_mode")).fetchone()
            busy_timeout = await (await connection.execute("PRAGMA busy_timeout")).fetchone()

            assert foreign_keys is not None and foreign_keys[0] == 1
            assert journal_mode is not None and journal_mode[0].lower() == "memory"
            assert busy_timeout is not None and busy_timeout[0] == 2500
            assert connection.row_factory is aiosqlite.Row

        await database.close()
        await database.close()

    async def test_memory_database_persists_while_open(self) -> None:
        """Data written through one memory connection scope remains visible."""
        async with Database(":memory:") as database:
            async with database.transaction(immediate=True) as connection:
                await connection.execute("CREATE TABLE memory_probe (value TEXT NOT NULL)")
                await connection.execute("INSERT INTO memory_probe (value) VALUES (?)", ("kept",))

            async with database.connection() as connection:
                row = await (await connection.execute("SELECT value FROM memory_probe")).fetchone()
                assert row is not None and row["value"] == "kept"

    async def test_initialization_failure_for_invalid_directory(self, tmp_path: Path) -> None:
        """Parent path failures surface as sanitized initialization errors."""
        not_a_directory = tmp_path / "file"
        not_a_directory.write_text("occupied", encoding="utf-8")
        database = Database(not_a_directory / "autobot.db")

        with pytest.raises(DatabaseInitializationError):
            await database.initialize()

        assert database.initialized is False

    async def test_async_context_manager_lifecycle(self, tmp_path: Path) -> None:
        """The async context manager opens and closes the database."""
        database = Database(tmp_path / "context.db")

        async with database as opened:
            assert opened is database
            assert opened.initialized is True
            async with opened.connection() as connection:
                row = await (await connection.execute("SELECT 1")).fetchone()
                assert row is not None and row[0] == 1

        assert database.initialized is False

    async def test_connection_closed_after_context_exception(self, tmp_path: Path) -> None:
        """Connections are closed even when user code raises inside the scope."""
        database = Database(tmp_path / "cleanup.db")
        await database.initialize()
        leaked: aiosqlite.Connection | None = None

        with pytest.raises(RuntimeError):
            async with database.connection() as connection:
                leaked = connection
                await connection.execute("SELECT 1")
                raise RuntimeError("boom")

        assert leaked is not None
        with pytest.raises(ValueError):
            await leaked.execute("SELECT 1")

        async with database.connection() as fresh:
            row = await (await fresh.execute("SELECT 1")).fetchone()
            assert row is not None and row[0] == 1


class TestSchemaInitialization:
    """Schema creation, versioning, and idempotence."""

    async def test_initialization_creates_expected_objects(self, tmp_path: Path) -> None:
        """Initialization creates all persistence tables, indexes, and triggers."""
        database = Database(tmp_path / "schema.db")
        await database.initialize()

        async with database.connection() as connection:
            cursor = await connection.execute(
                "SELECT name, type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            )
            objects = {(row["name"], row["type"]) for row in await cursor.fetchall()}

        expected_tables = {
            "schema_migrations",
            "approval_requests",
            "execution_records",
            "audit_events",
        }
        assert {(name, "table") for name in expected_tables} <= objects
        assert ("idx_approval_requests_status_created", "index") in objects
        assert ("idx_approval_requests_pending_expiry", "index") in objects
        assert ("idx_execution_records_status_started", "index") in objects
        assert ("idx_audit_events_approval_order", "index") in objects
        assert ("trg_audit_events_no_update", "trigger") in objects
        assert ("trg_audit_events_no_delete", "trigger") in objects
        assert await get_schema_version(database) == SCHEMA_VERSION

    async def test_repeated_initialization_is_idempotent(self, tmp_path: Path) -> None:
        """Repeated initialization preserves data and migration history."""
        database = Database(tmp_path / "idempotent.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute("CREATE TABLE custom_probe (value TEXT NOT NULL)")
            await connection.execute("INSERT INTO custom_probe (value) VALUES (?)", ("kept",))

        await database.initialize()
        await database.initialize()

        async with database.connection() as connection:
            migrations = list(
                await (
                    await connection.execute("SELECT version, name FROM schema_migrations")
                ).fetchall()
            )
            probe = await (await connection.execute("SELECT value FROM custom_probe")).fetchone()
            tables = await (
                await connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'approval_requests'"
                )
            ).fetchone()

        assert len(migrations) == 1
        assert migrations[0]["version"] == SCHEMA_VERSION
        assert probe is not None and probe["value"] == "kept"
        assert tables is not None

    async def test_empty_memory_database_initialization(self) -> None:
        """In-memory schema initialization is idempotent and records the version."""
        async with Database(":memory:") as database:
            await database.initialize()
            assert await get_schema_version(database) == SCHEMA_VERSION

    async def test_future_schema_version_rejected(self, tmp_path: Path) -> None:
        """A database newer than the supported schema is rejected safely."""
        database = Database(tmp_path / "future.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (SCHEMA_VERSION + 1, "future", "2026-01-01T00:00:00.000000"),
            )

        with pytest.raises(DatabaseInitializationError):
            await database.initialize()

    async def test_foreign_key_enforcement_at_schema_level(self, tmp_path: Path) -> None:
        """Schema foreign keys reject orphan child rows through real SQLite checks."""
        database = Database(tmp_path / "foreign_keys.db")
        await database.initialize()

        async with database.connection() as connection:
            with pytest.raises(aiosqlite.IntegrityError):
                await connection.execute(
                    "INSERT INTO execution_records (approval_id, status, started_at) "
                    "VALUES (?, ?, ?)",
                    (
                        "ffffffffffffffff",
                        "executing",
                        "2026-01-01T00:00:00.000000",
                    ),
                )
            with pytest.raises(aiosqlite.IntegrityError):
                await connection.execute(
                    "INSERT INTO approval_requests ("
                    "approval_id, tool_name, arguments_json, approval_status, "
                    "execution_status, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        "0123456789abcdef",
                        "tool",
                        "[]",
                        "pending",
                        "pending",
                        "2026-01-01T00:00:00.000000",
                        "2026-01-01T00:00:00.000000",
                    ),
                )


class TestTransactions:
    """Commit, rollback, nesting, and cleanup behavior."""

    async def test_transaction_commits_on_success(self, tmp_path: Path) -> None:
        """Successful transactions persist their writes."""
        database = Database(tmp_path / "commit.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute("CREATE TABLE tx_items (value TEXT NOT NULL)")

        async with database.transaction(immediate=True) as connection:
            await connection.execute("INSERT INTO tx_items (value) VALUES (?)", ("committed",))

        async with database.connection() as connection:
            rows = await (await connection.execute("SELECT value FROM tx_items")).fetchall()
        assert [row["value"] for row in rows] == ["committed"]

    async def test_transaction_rolls_back_on_exception(self, tmp_path: Path) -> None:
        """Exceptions roll back writes and leave the database usable."""
        database = Database(tmp_path / "rollback.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute("CREATE TABLE tx_items (value TEXT NOT NULL)")

        with pytest.raises(RuntimeError):
            async with database.transaction(immediate=True) as connection:
                await connection.execute(
                    "INSERT INTO tx_items (value) VALUES (?)", ("rolled-back",)
                )
                raise RuntimeError("abort")

        async with database.transaction() as connection:
            await connection.execute("INSERT INTO tx_items (value) VALUES (?)", ("after",))

        async with database.connection() as connection:
            rows = await (await connection.execute("SELECT value FROM tx_items")).fetchall()
        assert [row["value"] for row in rows] == ["after"]

    async def test_nested_transaction_uses_savepoints(self, tmp_path: Path) -> None:
        """Nested scopes roll back inner work independently through savepoints."""
        database = Database(tmp_path / "nested.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute("CREATE TABLE tx_items (value TEXT NOT NULL)")

        async with database.transaction(immediate=True) as connection:
            await connection.execute("INSERT INTO tx_items (value) VALUES (?)", ("outer",))
            with pytest.raises(ValueError):
                async with transaction(connection):
                    await connection.execute(
                        "INSERT INTO tx_items (value) VALUES (?)", ("inner-rolled-back",)
                    )
                    raise ValueError("inner abort")
            async with transaction(connection):
                await connection.execute(
                    "INSERT INTO tx_items (value) VALUES (?)", ("inner-committed",)
                )

        async with database.connection() as connection:
            rows = await (
                await connection.execute("SELECT value FROM tx_items ORDER BY rowid")
            ).fetchall()
        assert [row["value"] for row in rows] == ["outer", "inner-committed"]

    async def test_database_transaction_nests_via_active_connection(self, tmp_path: Path) -> None:
        """Database transaction scopes nest safely within the same task."""
        database = Database(tmp_path / "nested-db.db")
        await database.initialize()
        async with database.connection() as connection:
            await connection.execute("CREATE TABLE tx_items (value TEXT NOT NULL)")

        async with (
            database.transaction(immediate=True),
            database.transaction(immediate=True) as connection,
        ):
            await connection.execute("INSERT INTO tx_items (value) VALUES (?)", ("nested",))

        async with database.connection() as connection:
            rows = await (await connection.execute("SELECT value FROM tx_items")).fetchall()
        assert [row["value"] for row in rows] == ["nested"]


class TestSerializationHelpers:
    """Timestamp and JSON helper validation."""

    def test_timestamp_round_trip_and_normalization(self) -> None:
        """Timestamps serialize as fixed-width naive UTC text."""
        naive = datetime(2026, 1, 2, 3, 4, 5, 123456)
        assert serialize_timestamp(naive) == "2026-01-02T03:04:05.123456"
        assert deserialize_timestamp("2026-01-02T03:04:05.123456") == naive

        offset = timezone(timedelta(hours=5, minutes=30))
        aware = datetime(2026, 1, 2, 8, 34, 5, 123456, tzinfo=offset)
        assert normalize_utc(aware) == datetime(2026, 1, 2, 3, 4, 5, 123456)
        serialized = serialize_timestamp(aware)
        assert serialized == "2026-01-02T03:04:05.123456"
        assert deserialize_timestamp(serialized) == naive
        assert deserialize_timestamp(None) is None
        assert utc_now().tzinfo is None

        with pytest.raises(SerializationError):
            deserialize_timestamp("not-a-timestamp")

    def test_json_round_trip_and_rejection(self) -> None:
        """Only strict JSON values can be persisted."""
        payload = {"nested": [1, 2, {"flag": True}], "text": "hello"}
        encoded = serialize_json(payload)
        assert encoded == '{"nested":[1,2,{"flag":true}],"text":"hello"}'
        assert deserialize_json(encoded) == payload
        assert deserialize_json(None) is None

        for invalid in ({"value": float("nan")}, {"value": object()}, {"when": datetime.now(UTC)}):
            with pytest.raises(SerializationError):
                serialize_json(invalid)
        with pytest.raises(SerializationError):
            deserialize_json("{not-json")
        with pytest.raises(SerializationError):
            deserialize_json('{"value": NaN}')
