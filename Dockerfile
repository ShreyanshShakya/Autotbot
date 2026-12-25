# Autobot - Secure AI Workspace Agent
# Multi-stage build for a small, non-root production image.

FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install the project as the "app" package (setuptools discovers backend/app).
COPY pyproject.toml README.md ./
COPY backend/ ./backend/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --system autobot \
    && useradd --system --gid autobot --home-dir /app autobot

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# The installed package exposes app.main; do not rely on the source-tree
# namespace path (backend.app.main) inside the runtime image.
RUN mkdir -p /app/data && chown -R autobot:autobot /app

USER autobot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://127.0.0.1:8000/api/v1/health', timeout=5); r.raise_for_status()"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
