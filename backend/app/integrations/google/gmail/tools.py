"""Google Gmail integration tools for Autobot.

Provides read-only tools for searching and retrieving Gmail messages,
plus an approval-gated tool for creating email drafts. All tools
execute using the authenticated user's Google credentials.
"""

from __future__ import annotations

import asyncio
import base64
from email.message import EmailMessage
from email.policy import SMTP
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



def _decode_base64url(value: str) -> str:
    """Decode Gmail's unpadded base64url body representation."""
    try:
        padded = value + ("=" * (-len(value) % 4))
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")
    except (ValueError, UnicodeError):
        return ""


def _extract_message_content(payload: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    """Recursively extract text bodies and attachment metadata from MIME parts."""
    text_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[dict[str, Any]] = []

    def visit(part: dict[str, Any]) -> None:
        mime_type = str(part.get("mimeType", ""))
        filename = str(part.get("filename", "") or "")
        body = part.get("body") or {}
        if filename:
            attachments.append({
                "filename": filename,
                "mime_type": mime_type or None,
                "size": body.get("size"),
                "attachment_id": body.get("attachmentId"),
            })
        encoded = body.get("data")
        if encoded and mime_type in ("text/plain", "text/html"):
            decoded = _decode_base64url(str(encoded))
            if decoded:
                (text_parts if mime_type == "text/plain" else html_parts).append(decoded)
        for child in part.get("parts") or []:
            if isinstance(child, dict):
                visit(child)

    visit(payload)
    return "\n".join(text_parts), "\n".join(html_parts), attachments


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
        return (
            "Search Gmail messages and return sender, subject, date and snippet "
            "for each match. Results are newest first and are usually enough to "
            "identify the latest email; use get_email only when the full body is "
            "needed. For 'latest email' use max_results=1."
        )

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
                    description=(
                        "Gmail search query (e.g., 'from:example.com is:unread'). "
                        "Use 'in:inbox' for the latest inbox email."
                    ),
                    required=False,
                    default="in:inbox",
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
        query = arguments.get("query") or "in:inbox"
        if not isinstance(query, str):
            return ToolResult(
                success=False,
                error="query must be a string",
            )

        try:
            max_results = int(arguments.get("max_results", 10))
        except (TypeError, ValueError):
            max_results = 10
        max_results = max(1, min(max_results, 500))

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
                    "maxResults": max_results,
                    "pageToken": page_token,
                },
            )
            if response.status_code != 200:
                return ToolResult(
                    success=False,
                    error=f"Gmail API error: {response.status_code}",
                )

            data = response.json()
            messages = data.get("messages", [])
            # Enrich with metadata so one search call is enough to answer
            # "latest email" style requests. Without sender/subject/snippet
            # the model must fetch messages one by one and can exhaust the
            # agent iteration budget before answering. Cap enrichment to
            # bound API calls; remaining entries keep their IDs.
            results = await asyncio.gather(
                *(
                    self._fetch_metadata(client, m)
                    if index < 10
                    else self._id_only(m)
                    for index, m in enumerate(messages)
                )
            )
        finally:
            await client.close()

        return ToolResult(
            success=True,
            data={
                "query": query,
                "messages": list(results),
                "count": len(results),
                "next_page_token": data.get("nextPageToken"),
                "result_size_estimate": data.get("resultSizeEstimate"),
            },
        )

    @staticmethod
    async def _id_only(message: dict[str, Any]) -> dict[str, Any]:
        return {
            "message_id": message.get("id"),
            "thread_id": message.get("threadId"),
        }

    @staticmethod
    async def _fetch_metadata(
        client: GoogleApiClient, message: dict[str, Any]
    ) -> dict[str, Any]:
        """Fetch sender/subject/date/snippet for one search result.

        Metadata failures degrade to the ID-only entry rather than failing
        the whole search.
        """
        entry: dict[str, Any] = {
            "message_id": message.get("id"),
            "thread_id": message.get("threadId"),
        }
        message_id = message.get("id")
        if not message_id:
            return entry
        try:
            response = await client.get(
                f"/gmail/v1/users/me/messages/{message_id}",
                params={
                    "format": "metadata",
                    "metadataHeaders": ["From", "Subject", "Date"],
                },
            )
        except Exception:
            return entry
        if response.status_code != 200:
            return entry
        data = response.json()
        headers = (data.get("payload") or {}).get("headers", [])
        header_map = {
            str(h.get("name", "")).lower(): h.get("value")
            for h in headers
            if isinstance(h, dict)
        }
        entry.update(
            {
                "sender": header_map.get("from"),
                "subject": header_map.get("subject"),
                "date": header_map.get("date"),
                "snippet": data.get("snippet"),
            }
        )
        return entry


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

        body_text, body_html, attachments = _extract_message_content(payload)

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
                "attachments": attachments,
                "snippet": data.get("snippet"),
                "labels": data.get("labelIds", []),
            },
        )



class GetEmailThreadTool(BaseTool):
    """Retrieve all messages in a Gmail thread."""

    def __init__(self, settings: Any, token_manager: TokenManager, user_id: str) -> None:
        self._settings = settings
        self._token_manager = token_manager
        self._user_id = user_id

    @property
    def name(self) -> str:
        return "get_email_thread"

    @property
    def description(self) -> str:
        return "Retrieve all messages and bodies in a Gmail conversation thread"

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
                "thread_id": ToolArgumentSchema(
                    type="string",
                    description="Gmail thread ID returned by search_emails",
                    required=True,
                ),
            },
            permission=self.permission,
            approval=self.approval,
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        thread_id = arguments.get("thread_id")
        if not isinstance(thread_id, str) or not thread_id.strip():
            return ToolResult(success=False, error="thread_id is required", confirmed_no_side_effect=True)

        from urllib.parse import quote

        client = GoogleApiClient(
            self._settings, self._token_manager, self._user_id,
            required_scopes=("https://www.googleapis.com/auth/gmail.readonly",),
        )
        try:
            response = await client.get(
                f"/gmail/v1/users/me/threads/{quote(thread_id, safe='')}",
                params={"format": "full"},
            )
        finally:
            await client.close()
        if response.status_code == 404:
            return ToolResult(success=False, error="Gmail thread not found or not accessible", confirmed_no_side_effect=True)
        if response.status_code != 200:
            return ToolResult(success=False, error=f"Gmail API error: {response.status_code}")

        data = response.json()
        messages: list[dict[str, Any]] = []
        for message in data.get("messages", []):
            payload = message.get("payload", {})
            header_map = {
                str(item.get("name", "")).lower(): item.get("value", "")
                for item in payload.get("headers", [])
            }
            body_text, body_html, attachments = _extract_message_content(payload)
            messages.append({
                "message_id": message.get("id"),
                "sender": header_map.get("from"),
                "recipients": header_map.get("to"),
                "cc": header_map.get("cc"),
                "subject": header_map.get("subject"),
                "date": header_map.get("date"),
                "body_text": body_text,
                "body_html": body_html,
                "attachments": attachments,
                "snippet": message.get("snippet"),
            })
        return ToolResult(
            success=True,
            data={
                "thread_id": data.get("id", thread_id),
                "message_count": len(messages),
                "messages": messages,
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

        # Use the standard library MIME builder so headers are encoded safely.
        # In particular, reject CR/LF header injection before any API request.
        message = EmailMessage(policy=SMTP)
        try:
            message["To"] = to
            if cc:
                message["Cc"] = cc
            if bcc:
                message["Bcc"] = bcc
            message["Subject"] = subject
            message.set_content(body)
        except (TypeError, ValueError):
            return ToolResult(
                success=False,
                error="Email headers contain invalid values",
                confirmed_no_side_effect=True,
            )

        # Gmail accepts unpadded base64url-encoded RFC 2822 message bytes.
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii").rstrip("=")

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
    "GetEmailThreadTool",
    "CreateEmailDraftTool",
]
