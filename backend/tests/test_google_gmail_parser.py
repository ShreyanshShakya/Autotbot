"""Gmail MIME parsing tests."""

from __future__ import annotations

import base64

from app.integrations.google.gmail.tools import _decode_base64url, _extract_message_content


def _encode(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def test_decode_base64url_accepts_missing_padding() -> None:
    encoded = _encode("Autobot ✓")
    assert "=" not in encoded
    assert _decode_base64url(encoded) == "Autobot ✓"


def test_extract_message_content_recurses_nested_mime_parts_and_attachments() -> None:
    payload = {
        "mimeType": "multipart/mixed",
        "parts": [
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": _encode("Plain body")}},
                    {"mimeType": "text/html", "body": {"data": _encode("<p>HTML body</p>")}},
                ],
            },
            {
                "mimeType": "application/pdf",
                "filename": "invoice.pdf",
                "body": {"attachmentId": "attachment-1", "size": 2048},
            },
        ],
    }

    text_body, html_body, attachments = _extract_message_content(payload)

    assert text_body == "Plain body"
    assert html_body == "<p>HTML body</p>"
    assert attachments == [
        {
            "filename": "invoice.pdf",
            "mime_type": "application/pdf",
            "size": 2048,
            "attachment_id": "attachment-1",
        }
    ]


def test_extract_message_content_handles_single_part_payload() -> None:
    payload = {"mimeType": "text/plain", "body": {"data": _encode("Single part")}}
    assert _extract_message_content(payload) == ("Single part", "", [])
