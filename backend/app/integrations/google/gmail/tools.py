"""Google Gmail integration tools for Autobot.

Provides read-only tools for searching and retrieving Gmail messages,
plus an approval-gated tool for creating email drafts. All tools
execute using the authenticated user's Google credentials.
"""

from __future__ import annotations

import base64
from typing import Any

from app.integrations.google.client import GoogleApiClient
from app.integrations.google.token_manager import TokenManager
from app.tools.base import (
    BaseTool,
    ToolApproval,
    ToolArgumentSchema,
    ToolPermission,
    ToolResult,
    ToolSchema,
)


class SearchEmailsTool(BaseTool):
    """Search Gmail messages using Gmail's search query syntax.

    Returns message metadata (ID, thread ID, sender, subject, date,
    snippet) for messages matching the search query.
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "search_emails"

    @property
    def description(self) -> str:
        return "Search Gmail messages using Gmail's search query syntax"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "query": ToolArgumentSchema(
                    type="string",
                    description="Gmail search query (e.g., 'from:example.com is:unread')",
                    required=True,
                ),
                "max_results": ToolArgumentSchema(
                    type="integer",
                    description="Maximum number of messages to return",
                    required=False,
                    default=10,
                ),
                "page_token": ToolArgumentSchema(
                    type="string",
                    description="Page token for paginated results",
                    required=False,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Search Gmail messages using the Gmail API."""
        query = arguments.get("query")
        if not query or not isinstance(query, str):
            return ToolResult(
                success=False,
                error="query is required and must be a string",
            )

        try:
            max_results = int(arguments.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10

        page_token = arguments.get("page_token")

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/gmail.readonly",),
        )
        try:
            response = await client.get(
                "/gmail/v1/users/me/messages",
                params={
                    "q": query,
                    "maxResults": min(max_results, 500),
                    "pageToken": page_token,
                },
            )
        finally:
            await client.close()

        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Gmail API error: {response.status_code}",
            )

        data = response.json()
        messages = data.get("messages", [])
        results = [
            {
                "message_id": m.get("id"),
                "thread_id": m.get("threadId"),
            }
            for m in messages
        ]

        return ToolResult(
            success=True,
            data={
                "query": query,
                "messages": results,
                "count": len(results),
                "next_page_token": data.get("nextPageToken"),
                "result_size_estimate": data.get("resultSizeEstimate"),
            },
        )


class GetEmailTool(BaseTool):
    """Retrieve a specific Gmail message by ID.

    Returns the message content including sender, recipients, subject,
    timestamp, and body (plain text where available).
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "get_email"

    @property
    def description(self) -> str:
        return "Retrieve a specific Gmail message by ID"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.NONE

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "message_id": ToolArgumentSchema(
                    type="string",
                    description="The ID of the Gmail message to retrieve",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Retrieve a Gmail message using the Gmail API."""
        message_id = arguments.get("message_id")
        if not message_id or not isinstance(message_id, str):
            return ToolResult(
                success=False,
                error="message_id is required and must be a string",
            )

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/gmail.readonly",),
        )
        try:
            response = await client.get(
                f"/gmail/v1/users/me/messages/{message_id}",
                params={
                    "format": "full",
                },
            )
        finally:
            await client.close()

        if response.status_code == 404:
            return ToolResult(
                success=False,
                error=f"Message '{message_id}' not found or not accessible",
            )
        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Gmail API error: {response.status_code}",
            )

        data = response.json()
        payload = data.get("payload", {})
        headers = payload.get("headers", [])

        # Extract headers
        header_map = {}
        for h in headers:
            name = h.get("name", "").lower()
            value = h.get("value", "")
            header_map[name] = value

        # Extract body
        body_text = ""
        body_html = ""
        parts = payload.get("parts", [])
        if not parts:
            # Single-part message
            body_data = payload.get("body", {}).get("data", "")
            if body_data:
                import base64

                try:
                    body_text = base64.urlsafe_b64decode(body_data).decode(
                        "utf-8", errors="replace"
                    )
                except Exception:
                    body_text = ""
        else:
            # Multipart message - find text/plain and text/html parts
            for part in parts:
                mime_type = part.get("mimeType", "")
                part_body = part.get("body", {})
                part_data = part_body.get("data", "")
                if not part_data:
                    continue
                import base64

                try:
                    decoded = base64.urlsafe_b64decode(part_data).decode("utf-8", errors="replace")
                except Exception:
                    continue
                if mime_type == "text/plain":
                    body_text = decoded
                elif mime_type == "text/html":
                    body_html = decoded

        return ToolResult(
            success=True,
            data={
                "message_id": data.get("id"),
                "thread_id": data.get("threadId"),
                "sender": header_map.get("from"),
                "recipients": header_map.get("to"),
                "cc": header_map.get("cc"),
                "subject": header_map.get("subject"),
                "date": header_map.get("date"),
                "body_text": body_text,
                "body_html": body_html,
                "snippet": data.get("snippet"),
                "labels": data.get("labelIds", []),
            },
        )


class CreateEmailDraftTool(BaseTool):
    """Create a Gmail draft message.

    Requires human approval before execution. The draft is created in
    Gmail but NOT sent. The LLM provides recipient, subject, and body;
    these are presented to the user for review during the approval step.
    """

    def __init__(
        self,
        settings: Any,
        token_manager: TokenManager,
        user_id: str,
    ) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id
        self._client: GoogleApiClient | None = None

    @property
    def name(self) -> str:
        return "create_email_draft"

    @property
    def description(self) -> str:
        return "Create a Gmail draft message (requires human approval before execution)"

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.WRITE

    @property
    def approval(self) -> ToolApproval:
        return ToolApproval.HUMAN

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            arguments={
                "to": ToolArgumentSchema(
                    type="string",
                    description="Recipient email address",
                    required=True,
                ),
                "cc": ToolArgumentSchema(
                    type="string",
                    description="CC recipient email address",
                    required=False,
                ),
                "bcc": ToolArgumentSchema(
                    type="string",
                    description="BCC recipient email address",
                    required=False,
                ),
                "subject": ToolArgumentSchema(
                    type="string",
                    description="Email subject line",
                    required=True,
                ),
                "body": ToolArgumentSchema(
                    type="string",
                    description="Email body text",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Create a Gmail draft using the Gmail API.

        Called by ExecutionCoordinator after approval. The draft is
        created but NOT sent.
        """
        to = arguments.get("to")
        if not to or not isinstance(to, str):
            return ToolResult(
                success=False,
                error="to is required and must be a string",
            )

        subject = arguments.get("subject")
        if not subject or not isinstance(subject, str):
            return ToolResult(
                success=False,
                error="subject is required and must be a string",
            )

        body = arguments.get("body")
        if body is None or not isinstance(body, str):
            return ToolResult(
                success=False,
                error="body is required and must be a string",
            )

        cc = arguments.get("cc")
        bcc = arguments.get("bcc")

        # Build MIME message
        mime_message = f"To: {to}\r\n"
        if cc:
            mime_message += f"Cc: {cc}\r\n"
        if bcc:
            mime_message += f"Bcc: {bcc}\r\n"
        mime_message += f"Subject: {subject}\r\n"
        mime_message += "\r\n"
        mime_message += body

        # Base64url encode
        raw = base64.urlsafe_b64encode(mime_message.encode("utf-8")).decode("utf-8")

        client = GoogleApiClient(
            self._settings,
            self._token_manager,
            self._user_id,
            required_scopes=("https://www.googleapis.com/auth/gmail.compose",),
        )
        try:
            response = await client.post(
                "/gmail/v1/users/me/drafts",
                json={
                    "message": {
                        "raw": raw,
                    },
                },
            )
        finally:
            await client.close()

        if response.status_code != 200:
            return ToolResult(
                success=False,
                error=f"Gmail API error: {response.status_code}",
            )

        data = response.json()
        return ToolResult(
            success=True,
            data={
                "draft_id": data.get("id"),
                "message_id": data.get("message", {}).get("id"),
                "thread_id": data.get("message", {}).get("threadId"),
            },
        )


__all__ = [
    "SearchEmailsTool",
    "GetEmailTool",
    "CreateEmailDraftTool",
]
