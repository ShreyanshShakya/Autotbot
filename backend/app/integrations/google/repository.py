"""Persistent Google connection repository with user-scoped access."""

import sqlite3
from datetime import datetime

from app.database.connection import Database
from app.database.serialization import deserialize_timestamp, serialize_timestamp, utc_now
from app.integrations.google.exceptions import GoogleConnectionNotFoundError
from app.integrations.google.models import GoogleConnection, GoogleConnectionStatus


class GoogleConnectionRepository:
    """Persist and manage Google account connections with user isolation.

    All queries are scoped by ``user_id`` so that an Autobot user can only
    access their own Google connections.
    """

    def __init__(self, database: Database) -> None:
        self._database = database

    @property
    def database(self) -> Database:
        """Return the database manager used by this repository."""
        return self._database

    async def create(
        self,
        connection: GoogleConnection,
    ) -> GoogleConnection:
        """Insert a new Google connection.

        Raises:
            ValueError: If a connection already exists for this Google account.
        """
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection_obj:
            try:
                await connection_obj.execute(
                    """
                    INSERT INTO google_connections (
                        connection_id, user_id, google_account_id, google_email,
                        encrypted_credentials, granted_scopes, status,
                        created_at, updated_at, token_expiry, last_refreshed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        connection.id,
                        connection.user_id,
                        connection.google_account_id,
                        connection.google_email,
                        connection.encrypted_credentials,
                        connection.granted_scopes,
                        connection.status.value,
                        serialize_timestamp(connection.created_at),
                        now_text,
                        serialize_timestamp(connection.token_expiry)
                        if connection.token_expiry is not None
                        else None,
                        serialize_timestamp(connection.last_refreshed_at)
                        if connection.last_refreshed_at is not None
                        else None,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                message = str(exc).lower()
                if "unique" in message or "primary key" in message:
                    raise ValueError(
                        f"Google connection already exists for account "
                        f"'{connection.google_account_id}'"
                    ) from exc
                raise

        return connection

    async def upsert_after_oauth_consent(
        self,
        connection: GoogleConnection,
        *,
        transfer_from_user_ids: frozenset[str] = frozenset(),
    ) -> GoogleConnection:
        """Insert or update the active connection for a Google account.

        Call only after completed OAuth consent. Same-owner reconnect
        updates in place. Cross-user transfer is forbidden by default and
        permitted only when the existing owner is explicitly listed in
        ``transfer_from_user_ids`` (stale development/test owners named by
        operator policy); otherwise ``ValueError`` is raised and the
        existing row is untouched. Lookup and write run in one immediate
        transaction, so concurrent callbacks cannot race the partial
        unique index (``status != 'revoked'``); revoked rows are left
        untouched and do not block a new active row. Consent is not a
        token refresh, so ``last_refreshed_at`` is preserved, never set.
        """
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection_obj:
            cursor = await connection_obj.execute(
                """
                SELECT connection_id, user_id, google_account_id, google_email,
                       encrypted_credentials, granted_scopes, status,
                       created_at, updated_at, token_expiry, last_refreshed_at
                FROM google_connections
                WHERE google_account_id = ? AND status != 'revoked'
                ORDER BY created_at ASC, connection_id ASC
                LIMIT 1
                """,
                (connection.google_account_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                await connection_obj.execute(
                    """
                    INSERT INTO google_connections (
                        connection_id, user_id, google_account_id, google_email,
                        encrypted_credentials, granted_scopes, status,
                        created_at, updated_at, token_expiry, last_refreshed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        connection.id,
                        connection.user_id,
                        connection.google_account_id,
                        connection.google_email,
                        connection.encrypted_credentials,
                        connection.granted_scopes,
                        connection.status.value,
                        serialize_timestamp(connection.created_at),
                        now_text,
                        serialize_timestamp(connection.token_expiry)
                        if connection.token_expiry is not None
                        else None,
                        None,
                    ),
                )
                return connection.model_copy(
                    update={"updated_at": now, "last_refreshed_at": None}
                )

            existing = self._row_to_connection(row)
            if (
                existing.user_id != connection.user_id
                and existing.user_id not in transfer_from_user_ids
            ):
                raise ValueError(
                    "Google connection is owned by another user and "
                    "cross-user transfer is not authorized"
                )
            await connection_obj.execute(
                """
                UPDATE google_connections
                SET user_id = ?, google_email = ?, encrypted_credentials = ?,
                    granted_scopes = ?, status = ?, updated_at = ?,
                    token_expiry = ?, last_refreshed_at = ?
                WHERE connection_id = ?
                """,
                (
                    connection.user_id,
                    connection.google_email,
                    connection.encrypted_credentials,
                    connection.granted_scopes,
                    connection.status.value,
                    now_text,
                    serialize_timestamp(connection.token_expiry)
                    if connection.token_expiry is not None
                    else None,
                    serialize_timestamp(existing.last_refreshed_at)
                    if existing.last_refreshed_at is not None
                    else None,
                    existing.id,
                ),
            )
            return GoogleConnection(
                id=existing.id,
                user_id=connection.user_id,
                google_account_id=connection.google_account_id,
                google_email=connection.google_email,
                encrypted_credentials=connection.encrypted_credentials,
                granted_scopes=connection.granted_scopes,
                status=connection.status,
                created_at=existing.created_at,
                updated_at=now,
                token_expiry=connection.token_expiry,
                last_refreshed_at=existing.last_refreshed_at,
            )

    async def get_by_id(
        self,
        connection_id: str,
        user_id: str | None = None,
    ) -> GoogleConnection | None:
        """Return a Google connection by ID, optionally enforcing ownership.

        When ``user_id`` is provided, only connections owned by that user
        are returned, enforcing user isolation.
        """
        async with self._database.connection() as connection_obj:
            if user_id is not None:
                cursor = await connection_obj.execute(
                    """
                    SELECT connection_id, user_id, google_account_id, google_email,
                           encrypted_credentials, granted_scopes, status,
                           created_at, updated_at, token_expiry, last_refreshed_at
                    FROM google_connections
                    WHERE connection_id = ? AND user_id = ?
                    """,
                    (connection_id, user_id),
                )
            else:
                cursor = await connection_obj.execute(
                    """
                    SELECT connection_id, user_id, google_account_id, google_email,
                           encrypted_credentials, granted_scopes, status,
                           created_at, updated_at, token_expiry, last_refreshed_at
                    FROM google_connections
                    WHERE connection_id = ?
                    """,
                    (connection_id,),
                )
            row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_connection(row)

    async def get_by_google_account(
        self,
        google_account_id: str,
        user_id: str | None = None,
    ) -> GoogleConnection | None:
        """Return a Google connection by Google account ID, optionally by user."""
        async with self._database.connection() as connection_obj:
            if user_id is not None:
                cursor = await connection_obj.execute(
                    """
                    SELECT connection_id, user_id, google_account_id, google_email,
                           encrypted_credentials, granted_scopes, status,
                           created_at, updated_at, token_expiry, last_refreshed_at
                    FROM google_connections
                    WHERE google_account_id = ? AND user_id = ?
                    """,
                    (google_account_id, user_id),
                )
            else:
                cursor = await connection_obj.execute(
                    """
                    SELECT connection_id, user_id, google_account_id, google_email,
                           encrypted_credentials, granted_scopes, status,
                           created_at, updated_at, token_expiry, last_refreshed_at
                    FROM google_connections
                    WHERE google_account_id = ?
                    """,
                    (google_account_id,),
                )
            row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_connection(row)

    async def list_by_user(
        self,
        user_id: str,
        *,
        include_revoked: bool = False,
    ) -> list[GoogleConnection]:
        """List a user's connections, excluding revoked records by default.

        Set include_revoked for lifecycle/error handling paths that must
        distinguish a revoked connection from a user who never connected.
        """
        async with self._database.connection() as connection_obj:
            query = """
                SELECT connection_id, user_id, google_account_id, google_email,
                       encrypted_credentials, granted_scopes, status,
                       created_at, updated_at, token_expiry, last_refreshed_at
                FROM google_connections
                WHERE user_id = ?
            """
            if not include_revoked:
                query += " AND status != 'revoked'"
            query += " ORDER BY created_at ASC, connection_id ASC"
            cursor = await connection_obj.execute(query, (user_id,))
            rows = await cursor.fetchall()
        return [self._row_to_connection(row) for row in rows]

    async def update_credentials(
        self,
        connection_id: str,
        user_id: str,
        encrypted_credentials: str,
        granted_scopes: str,
        token_expiry: datetime | None = None,
        status: GoogleConnectionStatus = GoogleConnectionStatus.CONNECTED,
    ) -> GoogleConnection:
        """Atomically update credentials and scopes for a connection.

        Enforces ownership by ``user_id``. Raises
        ``GoogleConnectionNotFoundError`` if the connection does not exist
        or is not owned by the user.
        """
        now = utc_now()
        now_text = serialize_timestamp(now)

        async with self._database.transaction(immediate=True) as connection_obj:
            cursor = await connection_obj.execute(
                """
                SELECT connection_id, user_id, google_account_id, google_email,
                       encrypted_credentials, granted_scopes, status,
                       created_at, updated_at, token_expiry, last_refreshed_at
                FROM google_connections
                WHERE connection_id = ? AND user_id = ?
                """,
                (connection_id, user_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise GoogleConnectionNotFoundError(connection_id)

            current = self._row_to_connection(row)

            cursor = await connection_obj.execute(
                """
                UPDATE google_connections
                SET encrypted_credentials = ?, granted_scopes = ?,
                    status = ?, updated_at = ?, token_expiry = ?,
                    last_refreshed_at = ?
                WHERE connection_id = ? AND user_id = ?
                """,
                (
                    encrypted_credentials,
                    granted_scopes,
                    status.value,
                    now_text,
                    serialize_timestamp(token_expiry) if token_expiry is not None else None,
                    serialize_timestamp(now),
                    connection_id,
                    user_id,
                ),
            )
            if cursor.rowcount != 1:
                raise GoogleConnectionNotFoundError(connection_id)

        return GoogleConnection(
            id=current.id,
            user_id=current.user_id,
            google_account_id=current.google_account_id,
            google_email=current.google_email,
            encrypted_credentials=encrypted_credentials,
            granted_scopes=granted_scopes,
            status=status,
            created_at=current.created_at,
            updated_at=now,
            token_expiry=token_expiry,
            last_refreshed_at=now,
        )

    async def mark_revoked(
        self,
        connection_id: str,
        user_id: str,
    ) -> GoogleConnection:
        """Mark a connection as revoked. Enforces ownership by ``user_id``."""
        return await self.update_credentials(
            connection_id=connection_id,
            user_id=user_id,
            encrypted_credentials="",
            granted_scopes="",
            status=GoogleConnectionStatus.REVOKED,
        )

    async def delete(
        self,
        connection_id: str,
        user_id: str,
    ) -> None:
        """Delete a connection. Enforces ownership by ``user_id``.

        Raises:
            GoogleConnectionNotFoundError: If the connection does not exist
                or is not owned by the user.
        """
        async with self._database.transaction(immediate=True) as connection_obj:
            cursor = await connection_obj.execute(
                """
                DELETE FROM google_connections
                WHERE connection_id = ? AND user_id = ?
                """,
                (connection_id, user_id),
            )
            if cursor.rowcount != 1:
                raise GoogleConnectionNotFoundError(connection_id)

    @staticmethod
    def _row_to_connection(row: sqlite3.Row) -> GoogleConnection:
        """Reconstruct a GoogleConnection from a persisted row."""
        created_at = deserialize_timestamp(row["created_at"])
        updated_at = deserialize_timestamp(row["updated_at"])
        if created_at is None or updated_at is None:
            raise ValueError("Stored connection timestamps are missing")
        return GoogleConnection(
            id=row["connection_id"],
            user_id=row["user_id"],
            google_account_id=row["google_account_id"],
            google_email=row["google_email"],
            encrypted_credentials=row["encrypted_credentials"],
            granted_scopes=row["granted_scopes"],
            status=GoogleConnectionStatus(row["status"]),
            created_at=created_at,
            updated_at=updated_at,
            token_expiry=deserialize_timestamp(row["token_expiry"]),
            last_refreshed_at=deserialize_timestamp(row["last_refreshed_at"]),
        )


__all__ = ["GoogleConnectionRepository"]
