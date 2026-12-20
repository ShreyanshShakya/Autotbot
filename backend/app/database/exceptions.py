"""Persistence-layer exceptions with safe, domain-facing messages."""

from app.core.exceptions import ApprovalError, AutobotError


class PersistenceError(AutobotError):
    """Base exception for persistence and database failures."""

    pass


class DatabaseError(PersistenceError):
    """Base exception for database infrastructure failures."""

    pass


class DatabaseConfigurationError(DatabaseError):
    """Raised when database configuration is invalid."""

    pass


class DatabaseConnectionError(DatabaseError):
    """Raised when a database connection cannot be opened or configured."""

    pass


class DatabaseInitializationError(DatabaseError):
    """Raised when database schema initialization or migration fails."""

    pass


class TransactionError(DatabaseError):
    """Raised when transaction control fails."""

    pass


class SerializationError(PersistenceError):
    """Raised when persisted data is not safely JSON-serializable."""

    pass


class DuplicateRecordError(PersistenceError):
    """Raised when a record with the same unique identifier already exists."""

    def __init__(self, record_type: str, record_id: str) -> None:
        super().__init__(
            f"{record_type} '{record_id}' already exists",
            {"record_type": record_type, "record_id": record_id},
        )
        self.record_type = record_type
        self.record_id = record_id


class ExecutionRecordNotFoundError(ApprovalError):
    """Raised when execution data does not exist for an approval request."""

    def __init__(self, approval_id: str) -> None:
        super().__init__(
            f"Execution record for approval request '{approval_id}' not found",
            {"approval_id": approval_id},
        )
        self.approval_id = approval_id
