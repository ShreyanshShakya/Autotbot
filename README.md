# Autobot — Secure AI Workspace Agent

## Project Overview

Autobot is a secure, tool-using AI agent designed to automate workspace operations through natural-language instructions. It acts as an intelligent intermediary between users and their workspace applications (Google Sheets, Gmail, Google Calendar), executing authorized actions after explicit human approval.

## Problem Statement

Modern knowledge workers spend significant time on repetitive workspace operations:
- Reading and analyzing spreadsheet data
- Drafting emails
- Managing calendar events

These tasks require context switching between applications and manual data manipulation. An AI agent that can understand natural language instructions, select appropriate tools, and execute authorized actions can dramatically reduce this friction.

## Key Capabilities

| Capability | Description | Status |
|------------|-------------|--------|
| **Natural Language Understanding** | Parse user instructions into actionable plans | ✅ M1.1 Implemented |
| **Google Sheets Integration** | Spreadsheet listing, metadata retrieval, range reading, and data search | ✅ M2 Implemented |
| **Gmail Integration** | Email search, retrieval, and draft creation | ✅ M2 Implemented |
| **Google Calendar Integration** | Event listing, retrieval, and creation | ✅ M2 Implemented |
| **Tool-Calling Architecture** | Extensible tool system with permissions | ✅ Implemented |
| **Agent Orchestration Loop** | Multi-step tool calling with iteration limits | ✅ M1.1 Implemented |
| **Permission Enforcement** | READ/WRITE/ADMIN classification with approval gates | ✅ M1.1 Implemented |
| **Human Approval Gates** | Explicit authorization for write operations | ✅ M1.2A–C Implemented |
| **Audit Logging** | Track all agent actions for compliance | ✅ M1.2B–C Implemented |
| **Secure Credential Management** | Environment-based secrets, encrypted Google credentials at rest | ✅ Implemented |
| **Idempotency Protection** | Atomic claim-before-execution with IN_PROGRESS state | ✅ M2 Implemented |

## Technology Stack

| Component | Technology | Version |
|-----------|------------|---------|
| Language | Python | 3.12+ |
| Backend Framework | FastAPI | 0.115+ |
| LLM Provider | OpenRouter | - |
| LLM Client | OpenAI Python SDK | 1.58+ |
| Configuration | Pydantic Settings | 2.10+ |
| Data Validation | Pydantic | 2.10+ |
| HTTP Client | httpx | 0.28+ |
| Testing | pytest | 8.3+ |
| Linting/Formatting | Ruff | 0.8+ |
| Type Checking | Mypy | 1.13+ |
| Containerization | Docker | - |

## System Architecture

flowchart TB

    U["User"] --> UI["Streamlit Frontend"]

    UI --> API["FastAPI Backend"]

    API --> AUTH["Authentication & Session Management"]
    API --> AGENT["AI Agent / Orchestration"]

    AGENT --> LLM["OpenRouter LLM"]
    LLM --> AGENT

    AGENT --> TR["Tool Registry"]

    TR --> CALC["Calculation Tools"]
    TR --> GMAIL["Gmail Tools"]
    TR --> CAL["Google Calendar Tools"]
    TR --> SHEETS["Google Sheets Tools"]
    TR --> DRIVE["Google Drive Tools"]

    GMAIL --> APPROVAL["Human Approval Gate"]
    CAL --> APPROVAL
    SHEETS --> APPROVAL
    DRIVE --> APPROVAL

    APPROVAL --> EXEC["Validated Tool Execution"]

    AUTH --> DB[("SQLite Database")]
    EXEC --> GOOGLE["Google Workspace APIs"]
    EXEC --> DB

    style APPROVAL fill:#fff2cc,stroke:#d6a400,color:#333
    style LLM fill:#d9ead3,stroke:#38761d,color:#333
    style API fill:#cfe2f3,stroke:#0b5394,color:#333


## Architecture Overview

```text
User
  |
  v
FastAPI Backend
  |
  v
Authentication (JWT bearer token)
  |
  v
Per-Request Tool Registry
  |
  +----------------------+
  |                      |
  v                      v
Agent Orchestrator    Approval Service
  |                      |
  v                      v
Execution Coordinator
  |
  v
Tool Execution
  |
  +----------------------+
  |          |           |
  v          v           v
 Sheets     Gmail      Calendar
```

### Request Flow

1. **Authentication**: Every API request is authenticated via a JWT bearer token resolved by `get_current_user`.
2. **Per-request tool registry**: For each authenticated request, `get_tool_registry` builds a new `ToolRegistry` containing the shared mock tools plus Google Workspace tools instantiated with the authenticated user's ID.
3. **Agent Orchestrator**: Receives the per-request registry. The LLM proposes tool calls; the orchestrator validates them against the registry.
4. **Approval Service / Execution Coordination**: Read-only tools (READ + NONE) execute automatically. Write tools (WRITE + HUMAN) require human approval before execution via `ApprovalService` and `ExecutionCoordinator`.
5. **Tool Execution**: Google Workspace tools use the authenticated user's credentials to access the user's own Google data only. User A cannot access User B's credentials or data.

### Core Principles

1. **LLM Proposes, Application Disposes** — The LLM suggests actions; the application validates, authorizes, and executes them.
2. **Explicit Approval** — Write operations require human approval before execution.
3. **Least Privilege** — Tools declare minimum required permissions.
4. **Credential Isolation** — API keys never exposed to LLM or logged.
5. **User Scoping** — Every Google tool is instantiated with the authenticated user's ID, ensuring user A cannot access user B's credentials or data.
6. **Extensible Tools** — New integrations added via standardized tool interface.

## Google Workspace Capabilities

### Google Sheets

| Tool | Name | Permission | Approval | Scope |
|------|------|------------|----------|-------|
| List spreadsheets | `list_spreadsheets` | READ | NONE | `spreadsheets.readonly` + `drive.metadata.readonly` |
| Get spreadsheet metadata | `get_spreadsheet_metadata` | READ | NONE | `spreadsheets.readonly` + `drive.metadata.readonly` |
| Read sheet range | `read_sheet_range` | READ | NONE | `spreadsheets.readonly` + `drive.metadata.readonly` |
| Search sheet data | `search_sheet_data` | READ | NONE | `spreadsheets.readonly` + `drive.metadata.readonly` |

### Gmail

| Tool | Name | Permission | Approval | Scope |
|------|------|------------|----------|-------|
| Search emails | `search_emails` | READ | NONE | `gmail.readonly` |
| Get email | `get_email` | READ | NONE | `gmail.readonly` |
| Create email draft | `create_email_draft` | WRITE | HUMAN | `gmail.compose` |

**Autobot does not expose a Gmail send operation.** Google’s `gmail.compose` scope also permits sending at the API level; Google does not provide a draft-only scope. Autobot currently uses this scope only for `users.drafts.create`.

### Google Calendar

| Tool | Name | Permission | Approval | Scope |
|------|------|------------|----------|-------|
| List calendar events | `list_calendar_events` | READ | NONE | `calendar.readonly` |
| Get calendar event | `get_calendar_event` | READ | NONE | `calendar.readonly` |
| Create calendar event | `create_calendar_event` | WRITE | HUMAN | `calendar.events.owned` |

**Calendar event creation requires human approval.** Events are not created automatically without explicit approval.

## Permission Model

| Operation | Permission | Approval |
|-----------|------------|----------|
| Read-only tools (Sheets, Gmail search/get, Calendar list/get) | READ | NONE |
| Gmail draft creation | WRITE | HUMAN |
| Calendar event creation | WRITE | HUMAN |

Read-only tools execute automatically without approval. Write operations require explicit human approval before execution through the `ApprovalService` and `ExecutionCoordinator`.

## Security

- **Authenticated user ownership**: Every Google tool is instantiated with the authenticated user's ID (`user_id`).
- **Per-request tool registry**: A new `ToolRegistry` is built for each authenticated request, preventing cross-request tool state leakage.
- **Encrypted Google credentials**: OAuth credentials are encrypted at rest using Fernet symmetric encryption before persistence to SQLite.
- **OAuth state validation**: OAuth state tokens are cryptographically secure, single-use, and expire after 10 minutes. State validation occurs before authorization code exchange.
- **Token refresh**: Expired access tokens are refreshed using the refresh token. Refresh operations are serialized per connection using `asyncio.Lock`.
- **Idempotency**: Requests can use an `Idempotency-Key` header for safe retries. Keys are claimed atomically before execution (`IN_PROGRESS` state) to prevent concurrent duplicate execution.
- **Ambiguous execution reconciliation**: If a tool execution outcome is uncertain (e.g., network failure after the external call), the request enters `REQUIRES_RECONCILIATION` and is not automatically retried.

## Deployment Status

**M2 supports single-process deployment only.**

### Known limitations

**OAuth state storage**

OAuth state is stored in memory (`OAuthStateStore`). Consequences:
- State is not shared between workers or application instances.
- State is lost on application restart.
- If the OAuth callback is routed to a different worker than the authorization initiation, the callback will fail with an invalid state error.

**Token refresh synchronization**

Token refresh locks are process-local (`asyncio.Lock` per connection). Consequences:
- Multiple workers do not share refresh locks.
- Concurrent refreshes for the same connection across workers may race.

For multi-worker deployment, future infrastructure work will need shared OAuth state storage and distributed token-refresh coordination. Do not deploy multiple workers without addressing these limitations.

## Repository Structure

```
Autobot/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI application entry point
│   │   │
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes/
│   │   │       ├── __init__.py
│   │   │       ├── google.py       # Google OAuth routes (M2)
│   │   │       └── health.py       # Health check endpoint
│   │   │
│   │   ├── agent/
│   │   │   ├── __init__.py
│   │   │   ├── orchestrator.py     # Agent execution loop (M1.1)
│   │   │   ├── llm_client.py       # OpenRouter integration
│   │   │   ├── models.py           # Execution result models
│   │   │   └── system_prompt.py    # System prompt definition
│   │   │
│   │   ├── approval/
│   │   │   ├── __init__.py
│   │   │   ├── deferred_service.py # Deferred execution service (M1.2/M2)
│   │   │   ├── execution.py        # Execution coordinator (M1.2)
│   │   │   ├── models.py           # Approval domain models (M1.2)
│   │   │   └── service.py          # Approval service (M1.2)
│   │   │
│   │   ├── auth/
│   │   │   ├── __init__.py
│   │   │   ├── dependency.py       # Authentication dependency (JWT bearer)
│   │   │   └── models.py           # User model and token helpers
│   │   │
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── config.py           # Pydantic Settings configuration
│   │   │   └── exceptions.py       # Custom exception hierarchy
│   │   │
│   │   ├── database/
│   │   │   ├── __init__.py
│   │   │   ├── connection.py       # SQLite connection management
│   │   │   ├── exceptions.py
│   │   │   ├── schema.py           # Versioned schema (v1-v12, auth + Workspace OAuth)
│   │   │   ├── serialization.py
│   │   │   └── transaction.py
│   │   │
│   │   ├── integrations/
│   │   │   ├── __init__.py
│   │   │   ├── google/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── client.py       # Google API HTTP client (M2)
│   │   │   │   ├── credentials.py  # Fernet encryption (M2)
│   │   │   │   ├── exceptions.py   # Google integration exceptions (M2)
│   │   │   │   ├── models.py       # GoogleConnection model (M2)
│   │   │   │   ├── oauth.py        # OAuth 2.0 flow (M2)
│   │   │   │   ├── repository.py   # GoogleConnectionRepository (M2)
│   │   │   │   ├── state_repository.py # Persistent OAuth state + encrypted PKCE verifier
│   │   │   │   ├── token_manager.py # Token refresh lifecycle (M2)
│   │   │   │   ├── calendar/
│   │   │   │   │   ├── __init__.py
│   │   │   │   │   └── tools.py    # Calendar tools (M2)
│   │   │   │   ├── gmail/
│   │   │   │   │   ├── __init__.py
│   │   │   │   │   └── tools.py    # Gmail tools (M2)
│   │   │   │   └── sheets/
│   │   │   │       ├── __init__.py
│   │   │   │       └── tools.py    # Sheets tools (M2)
│   │   │   │
│   │   │   └── (future integrations)
│   │   │
│   │   ├── repositories/
│   │   │   ├── __init__.py
│   │   │   ├── approval_repository.py
│   │   │   ├── audit_repository.py
│   │   │   ├── conversation_repository.py
│   │   │   ├── execution_repository.py
│   │   │   └── idempotency_repository.py  # Claim/complete pattern (M2)
│   │   │
│   │   └── tools/
│   │       ├── __init__.py
│   │       ├── base.py             # Abstract tool interface
│   │       ├── registry.py         # Tool registration & lookup
│   │       └── mock_tools.py       # Mock tools for testing (M1.1)
│   │   │
│   │   └── tests/ (see backend/tests/)
│   │
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py             # Pytest fixtures
│       ├── test_config.py
│       ├── test_health.py
│       ├── test_tools.py
│       ├── test_orchestrator.py
│       ├── test_google_credentials.py
│       ├── test_google_dependency_chain.py   # F-01 registry identity verification
│       ├── test_google_m25_e2e.py
│       ├── test_google_oauth.py
│       ├── test_google_security_concurrency.py
│       ├── test_google_token_manager.py
│       ├── test_security_regression.py
│       └── ... (other M1 test modules)
│
├── docs/
│   └── architecture.md             # Detailed architecture docs
│
├── .env.example                    # Environment variable template
├── .gitignore
├── .python-version
├── pyproject.toml                  # Project configuration
├── README.md
└── Dockerfile
```

## Installation

### Prerequisites

- Python 3.12+
- pip (or uv for faster installs)

### Local Development Setup

```bash
# Clone repository
git clone <repository-url>
cd Autobot

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Copy environment template
cp .env.example .env

# Edit .env with your configuration
# Required for Google OAuth: GOOGLE_OAUTH_CLIENT_ID, GOOGLE_OAUTH_CLIENT_SECRET,
# GOOGLE_OAUTH_REDIRECT_URI, GOOGLE_CREDENTIAL_ENCRYPTION_KEY
# Required for agent functionality: OPENROUTER_API_KEY
# Required for production: AUTH_SECRET_KEY (must be replaced from default)
```

### Using uv (Recommended)

```bash
# Install uv if not available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment and install
uv venv
uv pip install -e ".[dev]"
```

## Environment Configuration

| Variable | Required? | Purpose | Safe example / Default |
|----------|-----------|---------|----------------------|
| `APP_NAME` | No | Application name | `Autobot` |
| `APP_ENV` | No | Environment (`development`, `staging`, `production`) | `development` |
| `DEBUG` | No | Enable debug mode | `true` |
| `API_HOST` | No | API server host | `0.0.0.0` |
| `API_PORT` | No | API server port | `8000` |
| `OPENROUTER_API_KEY` | For agent | OpenRouter LLM API key | *(empty — agent disabled without it)* |
| `OPENROUTER_MODEL` | No | Model identifier | `anthropic/claude-3.5-sonnet` |
| `OPENROUTER_BASE_URL` | No | OpenRouter API base URL | `https://openrouter.ai/api/v1` |
| `MAX_AGENT_ITERATIONS` | No | Max agent loop iterations | `5` |
| `AGENT_TEMPERATURE` | No | LLM temperature | `0.2` |
| `DATABASE_PATH` | No | SQLite database file path | `data/autobot.db` |
| `DATABASE_BUSY_TIMEOUT_MS` | No | SQLite busy timeout (ms) | `5000` |
| `AUTH_SECRET_KEY` | For production | JWT signing key (min 32 chars) | `dev-insecure-secret-change-me` (dev only) |
| `GOOGLE_OAUTH_CLIENT_ID` | For Google OAuth | Google OAuth 2.0 client ID | *(empty — Google services disabled)* |
| `GOOGLE_OAUTH_CLIENT_SECRET` | For Google OAuth | Google OAuth 2.0 client secret | *(empty)* |
| `GOOGLE_OAUTH_REDIRECT_URI` | For Google OAuth | OAuth redirect URI | *(empty)* |
| `GOOGLE_CREDENTIAL_ENCRYPTION_KEY` | For Google OAuth | Fernet key for credential encryption | *(empty — Google services disabled)* |
| `GOOGLE_API_TIMEOUT_SECONDS` | No | Google API request timeout | `30` |

**Google OAuth is disabled unless** `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `GOOGLE_OAUTH_REDIRECT_URI`, and `GOOGLE_CREDENTIAL_ENCRYPTION_KEY` are all configured. Without these, the application starts but Google Workspace integrations are unavailable.

**Note:** The application starts without `OPENROUTER_API_KEY` for health checks and development. Agent functionality requires valid credentials.

## Generating Production Secrets

### AUTH_SECRET_KEY

Used to sign JWT access tokens. Must be at least 32 characters and must not be a placeholder value in production.

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### GOOGLE_CREDENTIAL_ENCRYPTION_KEY

Used to encrypt Google OAuth credentials at rest with Fernet symmetric encryption. Must be a valid URL-safe Base64-encoded 32-byte key.

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

**Important:**
- Do not substitute the JWT signing secret (`AUTH_SECRET_KEY`) for the encryption key.
- Do not commit generated keys to version control.
- Do not print production keys in logs.
- Losing the encryption key makes previously encrypted Google credentials unrecoverable.
- Key rotation requires an explicit credential re-encryption strategy.

## Google Cloud Console Setup

To activate Google Workspace integrations, complete the following manual setup:

### Step 1: Create a Google Cloud project

Create or select a Google Cloud project in the [Google Cloud Console](https://console.cloud.google.com/).

### Step 2: Enable APIs

Enable the following APIs in your project:
- Google Sheets API
- Google Drive API
- Gmail API
- Google Calendar API

### Step 3: Configure OAuth consent screen

Configure the OAuth consent screen with:
- Application name
- Support email
- Developer contact information
- Requested scopes (listed below)

The app has not completed Google's verification process. In testing mode, add test users who can authorize the application.

### Step 4: Create OAuth credentials

Create OAuth 2.0 Client ID credentials:
- Application type: **Web application**
- Authorized redirect URI: `http://localhost:8000/api/v1/integrations/google/callback` (development)
- Record the **Client ID** and **Client Secret**

### Step 5: Configure environment variables

Map the Google Cloud credentials to environment variables:

| Variable | Value from Google Cloud Console |
|----------|--------------------------------|
| `GOOGLE_OAUTH_CLIENT_ID` | OAuth 2.0 Client ID |
| `GOOGLE_OAUTH_CLIENT_SECRET` | OAuth 2.0 Client Secret |
| `GOOGLE_OAUTH_REDIRECT_URI` | `http://localhost:8000/api/v1/integrations/google/callback` (dev) |
| `GOOGLE_CREDENTIAL_ENCRYPTION_KEY` | Fernet key (see Secret Generation above) |

### Step 6: Requested scopes

The application requests the following scopes (comma-separated in `GOOGLE_OAUTH_SCOPES`):

| Integration | Scope |
|-------------|-------|
| Sheets | `https://www.googleapis.com/auth/spreadsheets.readonly` |
| Drive listing | `https://www.googleapis.com/auth/drive.metadata.readonly` |
| Gmail read | `https://www.googleapis.com/auth/gmail.readonly` |
| Gmail draft creation | `https://www.googleapis.com/auth/gmail.compose` |
| Calendar read | `https://www.googleapis.com/auth/calendar.readonly` |
| Calendar event creation | `https://www.googleapis.com/auth/calendar.events.owned` |

**No Gmail send scope is requested.** Gmail draft creation does not send email. Calendar event creation requires human approval before execution.

## Running the Backend

### Development Mode

```bash
# From project root
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Or using the main module directly
python -m backend.app.main
```

### Production Mode

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
# Build image
docker build -t autobot .

# Run container
docker run -p 8000:8000 --env-file .env autobot
```

The API will be available at:
- **API**: http://localhost:8000
- **Health Check**: http://localhost:8000/api/v1/health
- **OpenAPI Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Running Tests

```bash
# Run all tests with verbose output
pytest -v

# Run with coverage
pytest --cov=app --cov-report=term-missing

# Run specific test module
pytest backend/tests/test_config.py -v
pytest backend/tests/test_health.py -v
pytest backend/tests/test_tools.py -v
```

## Linting and Formatting

```bash
# Check linting
ruff check .

# Check formatting
ruff format --check .

# Auto-fix linting issues
ruff check . --fix

# Auto-format code
ruff format .

# Type checking
mypy backend/app
```

## Current Implementation Status

| Component | Status | Notes |
|-----------|--------|-------|
| Project Structure | ✅ Complete | All directories and modules created |
| Configuration (Pydantic Settings) | ✅ Complete | Environment-based, validated, typed |
| FastAPI Application | ✅ Complete | Entry point, lifespan, routing |
| Health Endpoint | ✅ Complete | `GET /api/v1/health` returns `{"status": "ok", "service": "autobot"}` |
| Tool Base Interface | ✅ Complete | Abstract `BaseTool` with schema, permissions, approval |
| Tool Registry | ✅ Complete | Registration, lookup, LLM function generation |
| LLM Client | ✅ Complete | OpenRouter integration with function calling |
| Agent Orchestrator | ✅ M1.1 Complete | Full execution loop, conversation management, iteration limits |
| System Prompt | ✅ M1.1 Complete | Security-focused prompt with tool calling protocol |
| Permission Enforcement | ✅ M1.1 Complete | READ/WRITE/ADMIN + NONE/HUMAN/AUTO with conservative policy |
| Mock Tools | ✅ M1.1 Complete | Calculator, System Info, Create Note (simulated) |
| Approval Engine | ✅ M1.2A–C Complete | Domain models, SQLite persistence, `ApprovalService`, `ExecutionCoordinator` |
| Audit Logging | ✅ M1.2B–C Complete | Append-only audit events with redaction and actor propagation |
| Google Sheets Integration | ✅ M2 Complete | 4 read tools, user-scoped |
| Gmail Integration | ✅ M2 Complete | Search, retrieval, draft creation (approval-gated) |
| Google Calendar Integration | ✅ M2 Complete | Event retrieval, creation (approval-gated) |
| OAuth 2.0 Authorization Code Flow | ✅ M2 Complete | State validation, code exchange, scope validation, encrypted persistence |
| Token Refresh | ✅ M2 Complete | Concurrent-safe within single process |
| Idempotency | ✅ M2 Complete | Claim-before-execute with IN_PROGRESS state |
| Unit Tests | ✅ Complete | 640 tests passing |
| Linting (Ruff) | ✅ Passing | Zero errors |
| Type Checking (Mypy) | ✅ Passing | Strict mode |
| Docker Build | ✅ Complete | Multi-stage, non-root user |
| Documentation | ✅ Complete | README + architecture.md |

## Deployment Limitations

**Single-process deployment only.** The following limitations apply:

1. **OAuth state is in-memory** — Not shared between workers or instances. Lost on restart.
2. **Token refresh locking is process-local** — `asyncio.Lock` is not shared across processes.

Multi-worker deployment requires distributed OAuth state storage and distributed token-refresh coordination. These are planned for a future phase (M4: Production hardening).

## Future Milestones

- **M3**: Streamlit frontend and user management
- **M4**: Production hardening (monitoring, scaling, multi-tenancy, distributed OAuth state, distributed token refresh)

## License

This project is part of the UrSpayce AI Labs Tool-Using Agent for Workspace Operations assignment.
