"""Asynchronous SQLite connection lifecycle management."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from types import TracebackType

import aiosqlite

from app.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseInitializationError,
)
from app.database.transaction import transaction as transaction_scope

DEFAULT_BUSY_TIMEOUT_MS = 5000
DEFAULT_MEMORY_PATH = ":memory:"


class Database:
    """Manage asynchronous SQLite connections for file or in-memory databases.

    File databases open a dedicated connection per operation context and close
    it reliably afterwards, allowing independent tasks to contend through real
    SQLite locking. File connections enable WAL mode, foreign keys, a busy
    timeout, and ``synchronous=NORMAL``.

    In-memory databases share one persistent connection protected by an
    ``asyncio.Lock`` so schema and data survive across operations. SQLite
    reports ``journal_mode=memory`` for in-memory databases; WAL is therefore
    only enabled for file-based databases. Nested connection/transaction
    scopes in the same task reuse the active connection via a context variable.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_MEMORY_PATH,
        *,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        raw_path = str(path).strip()
        if not raw_path:
            raise DatabaseConfigurationError("Database path must not be empty")
        if busy_timeout_ms < 0:
            raise DatabaseConfigurationError("busy_timeout_ms must not be negative")

        self.path = raw_path
        self.is_memory = raw_path == DEFAULT_MEMORY_PATH
        self.busy_timeout_ms = busy_timeout_ms
        self._memory_connection: aiosqlite.Connection | None = None
        self._memory_lock = asyncio.Lock()
        self._active_connection: ContextVar[aiosqlite.Connection | None] = ContextVar(
            f"autobot_db_connection_{id(self)}",
            default=None,
        )
        self._initialized = False

    @property
    def initialized(self) -> bool:
        """Whether schema initialization has completed successfully."""
        return self._initialized

    async def initialize(self) -> None:
        """Create the database file directory and apply pending schema migrations."""
        if not self.is_memory:
            try:
                Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise DatabaseInitializationError("Unable to prepare database directory") from exc

        from app.database.schema import initialize_schema

        try:
            await initialize_schema(self)
        except DatabaseError:
            raise
        except Exception as exc:
            raise DatabaseInitializationError("Failed to initialize database") from exc
        self._initialized = True

    async def close(self) -> None:
        """Close the persistent in-memory connection if one is open."""
        if self._memory_connection is not None:
            async with self._memory_lock:
                connection = self._memory_connection
                self._memory_connection = None
                if connection is not None:
                    await connection.close()
        self._initialized = False

    async def __aenter__(self) -> Database:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def _configure_connection(self, connection: aiosqlite.Connection) -> None:
        try:
            connection.row_factory = aiosqlite.Row
            await connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            await connection.execute("PRAGMA foreign_keys = ON")
            if not self.is_memory:
                await connection.execute("PRAGMA journal_mode = WAL")
            await connection.execute("PRAGMA synchronous = NORMAL")
        except Exception as exc:
            raise DatabaseConnectionError("Failed to configure database connection") from exc

    async def _open_connection(self) -> aiosqlite.Connection:
        try:
            connection = await aiosqlite.connect(self.path, isolation_level=None)
        except Exception as exc:
            raise DatabaseConnectionError("Failed to open database connection") from exc

        try:
            await self._configure_connection(connection)
        except Exception:
            await connection.close()
            raise
        return connection

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a configured connection and guarantee cleanup."""
        active = self._active_connection.get()
        if active is not None:
            yield active
            return

        if self.is_memory:
            async with self._memory_lock:
                if self._memory_connection is None:
                    self._memory_connection = await self._open_connection()
                connection = self._memory_connection
                token = self._active_connection.set(connection)
                try:
                    yield connection
                finally:
                    self._active_connection.reset(token)
            return

        connection = await self._open_connection()
        token = self._active_connection.set(connection)
        try:
            yield connection
        finally:
            self._active_connection.reset(token)
            await connection.close()

    @asynccontextmanager
    async def transaction(self, *, immediate: bool = False) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a connection inside a transaction, nesting via savepoints."""
        async with (
            self.connection() as connection,
            transaction_scope(connection, immediate=immediate) as tx_connection,
        ):
            yield tx_connection
