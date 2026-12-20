"""Shared repository infrastructure."""

from __future__ import annotations

from app.database.connection import Database


class BaseRepository:
    """Base class for repositories bound to a database connection manager."""

    def __init__(self, database: Database) -> None:
        self._database = database

    @property
    def database(self) -> Database:
        """Return the database manager used by this repository."""
        return self._database
