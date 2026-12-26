# Autobot Frontend — Streamlit

> **Milestone note:** M3.3 is the historical milestone in which the Streamlit frontend
> foundation was delivered. The feature list below records that milestone and later
> frontend additions; it is not a complete summary of the current backend/API surface.
> See the [root README](../README.md) for the current product overview and
> [API reference](../docs/api.md) for current backend endpoints.

This directory contains the Streamlit frontend foundation for the
[Autobot](..) Secure AI Workspace Agent.

## Architecture

The frontend is a separate, independently runnable Streamlit application
that communicates exclusively with the existing FastAPI backend through
HTTP REST APIs.

```text
frontend/
├── streamlit_app.py          # Main entry point
├── requirements.txt          # Frontend-only dependencies
├── .env.example              # Environment variable template
├── README.md                 # This file
├── pages/
│   └── 1_System_Status.py    # System status page
├── services/
│   ├── __init__.py
│   └── api_client.py         # Reusable HTTP API client
├── state.py                  # Session-state management
├── utils/
│   ├── __init__.py
│   └── config.py             # Configuration from environment variables
└── tests/
    ├── __init__.py
    ├── test_api_client.py    # Frontend tests (mocks HTTP)
    └── test_google_service.py # Google connection API tests (mocked HTTP)
```

## Dependencies

Frontend dependencies are listed in `requirements.txt` and are **separate**
from backend dependencies (`pyproject.toml`).

Core:
- `streamlit` — UI framework
- `httpx` — HTTP client for backend API calls
- `python-dotenv` — Load environment variables from `.env`

Test:
- `pytest` — Test runner
- `pytest-asyncio` — Async test support
- `responses` — HTTP mocking for tests

## Environment Configuration

Copy `.env.example` to `.env` and adjust as needed:

```bash
cp frontend/.env.example frontend/.env
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `AUTOBOT_API_BASE_URL` | `http://localhost:8000` | Base URL of the FastAPI backend |
| `AUTOBOT_REQUEST_TIMEOUT_SECONDS` | `10` | Request timeout in seconds |
| `AUTOBOT_HEALTH_CHECK_INTERVAL_SECONDS` | `30` | Health check interval (informational) |

No secrets are stored in this directory.

## Installation

From the repository root:

```bash
# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install backend dependencies (for development/testing)
pip install -e ".[dev]"

# Install frontend dependencies
pip install -r frontend/requirements.txt
```

## Running the Frontend

```bash
# From the repository root
streamlit run frontend/streamlit_app.py
```

The Streamlit app will be available at `http://localhost:8501` by default.

## Running the Backend

The frontend requires the FastAPI backend to be running:

```bash
# From the repository root
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Or using the main module directly
python -m backend.app.main
```

The backend health endpoint is at `http://localhost:8000/api/v1/health`.

## Running Frontend Tests

```bash
# From the repository root
python -m pytest frontend/tests/ -v
```

No real backend, Google OAuth connection, or OpenRouter API key is required
for frontend tests — all HTTP calls are mocked.

## Backend Connectivity Verification

To verify end-to-end connectivity:

1. Start the backend: `uvicorn backend.app.main:app --reload`
2. Start the frontend: `streamlit run frontend/streamlit_app.py`
3. Open `http://localhost:8501`
4. The System Status page should report "Backend reachable"

## Production Security

### HTTPS Requirement

- **Local development**: HTTP (e.g., `http://localhost:8000`) is acceptable for local development and testing.
- **Non-local production deployments**: **Must use HTTPS**. The frontend transmits JWT Bearer tokens in the `Authorization` header on every API request. Transmitting tokens over unencrypted HTTP exposes them to interception.
- **Secret protection**: `AUTOBOT_API_BASE_URL`, JWT signing secrets (`AUTH_SECRET_KEY`), and Google credential encryption keys (`GOOGLE_CREDENTIAL_ENCRYPTION_KEY`) must never be transmitted over unencrypted connections.

### Production Deployment Checklist

- Use `https://` for `AUTOBOT_API_BASE_URL` in production.
- Ensure `AUTH_SECRET_KEY` is set to a strong, random value (minimum 32 characters).
- Ensure `GOOGLE_CREDENTIAL_ENCRYPTION_KEY` is set to a valid Fernet key.
- Never commit `.env` files containing real secrets to version control.

## Scope

The current frontend milestone (M3.3) includes:

- ✅ Streamlit application shell and backend connectivity
- ✅ Development login UI and backend-validated JWT session handling
- ✅ Chat submission and persisted conversation-history retrieval
- ✅ Retry-stable idempotency keys for a pending logical chat submission
- ✅ Pending approval review, approve/reject actions, and approved-action execution
- ✅ Execution outcome and reconciliation-state display
- ✅ Frontend service and UI regression tests

Delivered Google Workspace frontend capabilities:

- ✅ Google OIDC sign-in entry point and one-time callback handoff exchange
- ✅ Backend session revocation on explicit logout
- ✅ Google Workspace consent URL creation through an authenticated backend request
- ✅ Connected-account listing and disconnect controls
- ✅ Frontend service tests for authorization URL validation, listing, and disconnect
- ❌ Durable browser-refresh session restoration (requires a browser credential strategy)

Google Workspace sign-in is separate from Autobot sign-in. The frontend asks the
backend for a short-lived authorization URL; the backend persists a one-time
state value and encrypted PKCE verifier, then redirects the user to Google.
The callback consumes the state exactly once and stores encrypted OAuth
credentials against the authenticated Autobot user. Access tokens are held in
the encrypted credential payload and refreshed by the backend; the frontend
never receives Google access or refresh tokens.

Gmail search/retrieval and Calendar/Sheets reads are read operations. Gmail
draft creation and Calendar event creation require explicit approval through
the existing approval panel. Gmail sending is not supported.
