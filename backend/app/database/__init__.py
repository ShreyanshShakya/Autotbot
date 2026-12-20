"""Asynchronous SQLite database foundation."""

from app.database.connection import Database
from app.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseInitializationError,
    DuplicateRecordError,
    ExecutionRecordNotFoundError,
    PersistenceError,
    SerializationError,
    TransactionError,
)
from app.database.schema import SCHEMA_VERSION, get_schema_version, initialize_schema
from app.database.transaction import transaction

__all__ = [
    "Database",
    "DatabaseConfigurationError",
    "DatabaseConnectionError",
    "DatabaseError",
    "DatabaseInitializationError",
    "DuplicateRecordError",
    "ExecutionRecordNotFoundError",
    "PersistenceError",
    "SCHEMA_VERSION",
    "SerializationError",
    "TransactionError",
    "get_schema_version",
    "initialize_schema",
    "transaction",
]
