"""Explicit asynchronous transaction and savepoint management."""

from __future__ import annotations

import itertools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import aiosqlite

from app.database.exceptions import TransactionError

_SAVEPOINT_COUNTER = itertools.count(1)


@asynccontextmanager
async def transaction(
    connection: aiosqlite.Connection,
    *,
    immediate: bool = False,
) -> AsyncIterator[aiosqlite.Connection]:
    """Run a transaction or a nested savepoint on an explicit connection.

    Top-level transactions commit on success and roll back on any exception.
    Nested calls reuse the existing transaction through a uniquely named
    SQLite savepoint. Write-claim operations should request ``immediate=True``
    so SQLite acquires the write lock before any read-modify-write sequence.
    """
    if connection.in_transaction:
        savepoint = f"autobot_sp_{next(_SAVEPOINT_COUNTER)}"
        try:
            await connection.execute(f"SAVEPOINT {savepoint}")
        except Exception as exc:
            raise TransactionError("Failed to create transaction savepoint") from exc

        try:
            yield connection
        except BaseException:
            try:
                await connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                await connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            except Exception as rollback_exc:
                raise TransactionError(
                    "Failed to roll back transaction savepoint"
                ) from rollback_exc
            raise
        else:
            try:
                await connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            except Exception as exc:
                raise TransactionError("Failed to release transaction savepoint") from exc
        return

    begin_statement = "BEGIN IMMEDIATE" if immediate else "BEGIN"
    try:
        await connection.execute(begin_statement)
    except Exception as exc:
        raise TransactionError("Failed to begin database transaction") from exc

    try:
        yield connection
    except BaseException:
        try:
            await connection.rollback()
        except Exception as rollback_exc:
            raise TransactionError("Failed to roll back database transaction") from rollback_exc
        raise
    else:
        try:
            await connection.commit()
        except Exception as exc:
            with suppress(Exception):
                await connection.rollback()
            raise TransactionError("Failed to commit database transaction") from exc
