"""httpx client construction resilient to bracketed-IPv6 NO_PROXY entries.

httpx 0.28 raises InvalidURL parsing ``[::1]`` in NO_PROXY when
``trust_env=True``. Dropping trust_env entirely would also lose the
environment proxy and SSL_CERT_FILE CA bundle, breaking egress in
proxied/corporate networks. Instead, sanitize NO_PROXY (strip brackets
around IPv6 literals, which httpx accepts unbracketed) only for the
duration of client construction, preserving proxy/CA behaviour.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx


def _sanitize_no_proxy(value: str) -> str:
    parts = []
    for part in value.split(","):
        part = part.strip()
        if part.startswith("[") and "]" in part:
            host, _, rest = part[1:].partition("]")
            part = host + rest
        if part:
            parts.append(part)
    return ",".join(parts)


@contextmanager
def _sanitized_proxy_env() -> Iterator[None]:
    saved: dict[str, str | None] = {}
    for key in ("NO_PROXY", "no_proxy"):
        if key in os.environ:
            saved[key] = os.environ[key]
            os.environ[key] = _sanitize_no_proxy(os.environ[key])
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def make_async_client(**kwargs: Any) -> httpx.AsyncClient:
    with _sanitized_proxy_env():
        return httpx.AsyncClient(**kwargs)
