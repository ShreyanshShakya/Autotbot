# Autobot — Secure AI Workspace Agent

[![CI](https://github.com/ShreyanshShakya/Autotbot/actions/workflows/backend-ci.yml/badge.svg?branch=master)](https://github.com/ShreyanshShakya/Autotbot/actions/workflows/backend-ci.yml)

> **Live deployment:** [Open Autobot](https://autobot-demo.indiasouthcentral.cloudapp.azure.com)

Autobot is a tool-using AI workspace assistant. Users interact through a Streamlit
frontend; a FastAPI backend authenticates requests, plans tool calls with an LLM,
enforces permissions and approval requirements, and connects to Google Workspace.

The application is designed around a strict boundary: **the model proposes actions;
the application validates and authorizes them before execution.**

## Capabilities

| Area | Current capability |
|---|---|
| Agent | Natural-language requests, iterative tool calling, bounded execution |
| Workspace | Google Sheets reads, Gmail search/retrieval and draft creation, Calendar reads and event creation |
| Approvals | Human approval for write operations, with execution coordination |
| Identity | Google OIDC sign-in, persistent user/session records, logout and session revocation |
| Workspace OAuth | Separate Google consent flow, persistent OAuth state, PKCE, encrypted credentials and token refresh |
| Security | User-scoped connections, scope checks, encrypted secrets at rest, audit records |
| Reliability | Idempotent chat submissions and reconciliation for ambiguous tool outcomes |
| Frontend | Streamlit chat, conversation history, approval workflows, Google connection management |

Autobot does **not** expose a Gmail send operation. Gmail draft creation uses
Google's `gmail.compose` scope (Google does not offer a draft-only scope), but
the application invokes the draft-creation endpoint only and requires approval.

## System architecture

```mermaid
flowchart TB
    USER["User"] --> UI["Streamlit frontend"]
    UI -->|HTTPS / REST + Autobot session| API["FastAPI API"]
    API --> AUTH["OIDC identity and session services"]
    API --> CHAT["Chat and agent orchestration"]
    CHAT <--> LLM["OpenRouter / OpenAI-compatible API"]
    CHAT --> REG["Per-request tool registry"]
    REG --> APPROVAL["Approval service"]
    APPROVAL --> EXEC["Execution coordinator"]
    EXEC --> TOOLS["Google Workspace tools"]
    TOOLS --> GAPI["Gmail · Calendar · Sheets APIs"]
    API --> DB[("SQLite persistence")]
    AUTH --> DB
    APPROVAL --> DB
    TOOLS --> DB
    OAUTH["Google Workspace OAuth"] --> DB
    OAUTH --> TOKENS["Token manager"]
    TOKENS --> GAPI
```

### Request and execution flow

1. The user signs in through Google OIDC. The backend validates the identity and
   maintains application sessions; this identity flow is separate from Workspace
   consent.
2. The Streamlit frontend sends authenticated requests to FastAPI.
3. The chat service loads the user's conversation and builds a user-scoped tool
   registry. The LLM can propose tool calls but cannot invoke external APIs itself.
4. The backend validates tool names and arguments against registered schemas and
   permission policy.
5. Read operations can execute directly. Write operations enter the approval
   workflow and require an explicit user decision.
6. The execution coordinator revalidates the approved operation, claims it for
   execution, invokes the tool, and records the outcome. Ambiguous outcomes are
   marked for reconciliation rather than blindly retried.

## Google Workspace integrations

Workspace consent is distinct from Google OIDC sign-in. An authenticated
Autobot user initiates consent; the backend persists a single-use OAuth state
digest and encrypted PKCE verifier, validates the callback, checks granted
scopes, and stores Fernet-encrypted credentials against that Autobot user.

| Service | Read operations | Write operations | Approval |
|---|---|---|---|
| Sheets | List spreadsheets, retrieve metadata, read ranges, search sheet data | None | Read-only |
| Gmail | Search and retrieve messages | Create draft | Human approval |
| Calendar | List and retrieve events | Create event | Human approval |

The TokenManager enforces the scopes required by each tool and refreshes access
tokens server-side. Google access and refresh tokens are not sent to the frontend.

## Security and reliability principles

- **Application-controlled execution:** model output is treated as an untrusted
  proposal and is validated by backend code.
- **User isolation:** Google connections and tools are scoped to the authenticated
  Autobot user.
- **Least privilege:** each tool declares its required Google scopes.
- **Approval before writes:** Gmail draft creation and Calendar event creation
  require explicit approval.
- **Credential protection:** Google OAuth credentials are encrypted at rest with
  a dedicated Fernet key. JWT signing and credential-encryption keys are separate.
- **Persistent OAuth state:** state digests and encrypted PKCE verifiers are stored
  in SQLite and consumed once.
- **Idempotency and reconciliation:** repeated submissions are protected by
  idempotency keys; uncertain external outcomes require reconciliation.
- **Auditability:** execution and approval activity is recorded for traceability.

## Technology stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12+, FastAPI, Pydantic Settings |
| Frontend | Streamlit |
| Agent / LLM | OpenAI-compatible Python SDK, OpenRouter |
| Persistence | SQLite via aiosqlite |
| Google integration | Google OAuth 2.0, OIDC, Gmail, Calendar, Sheets APIs |
| Security | JWT, PKCE, Fernet |
| Tests and quality | pytest, pytest-asyncio, pytest-cov, Ruff, mypy |
| Deployment | Docker backend image, HTTPS reverse proxy |

## Repository layout

```text
backend/
  app/
    api/                 FastAPI routes, dependencies and error handling
    agent/               LLM client and orchestration
    approval/            Approval policy and execution coordination
    auth/                OIDC, sessions and authentication
    core/                Settings and shared exceptions
    database/            SQLite connection, schema and migrations
    integrations/google/ OAuth, credentials, token manager and Workspace tools
    repositories/         Persistence repositories
    tools/                Tool interfaces and registry
  tests/                 Backend tests
frontend/
  pages/                 Streamlit pages
  services/              Backend API clients
  tests/                 Frontend tests
docs/
  api.md
  architecture.md
  approval-engine.md
  threat-model.md
.github/
  workflows/              GitHub Actions
Dockerfile
pyproject.toml
README.md
```

## Local development

### Requirements

- Python 3.12+
- pip
- Docker (optional, for containerized execution)

### Install

```bash
git clone https://github.com/ShreyanshShakya/Autotbot.git
cd Autotbot

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pip install -r frontend/requirements.txt
```

### Configure

Copy the templates and configure values in local, untracked environment files:

```bash
cp .env.example .env
cp frontend/.env.example frontend/.env
```

Important backend settings include:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Enables LLM-backed agent requests |
| `OPENROUTER_MODEL` | Model identifier supported by the configured provider |
| `AUTH_SECRET_KEY` | Application JWT signing secret; use a strong production value |
| `GOOGLE_OAUTH_CLIENT_ID` / `GOOGLE_OAUTH_CLIENT_SECRET` | Workspace OAuth client |
| `GOOGLE_OAUTH_REDIRECT_URI` | Workspace OAuth callback URL |
| `GOOGLE_OIDC_CLIENT_ID` / `GOOGLE_OIDC_CLIENT_SECRET` | Google sign-in client |
| `GOOGLE_OIDC_REDIRECT_URI` | OIDC callback URL |
| `GOOGLE_CREDENTIAL_ENCRYPTION_KEY` | Fernet key for encrypting Workspace credentials |
| `DATABASE_PATH` | SQLite database path (default: `data/autobot.db`) |

Use the variable names and defaults in [`.env.example`](.env.example) as the
configuration reference. The frontend's API URL and timeout settings are
documented in [`frontend/README.md`](frontend/README.md).

**Never commit real environment files, OAuth client secrets, JWT secrets,
Fernet keys, database files, or production credentials.** The credential
encryption key is essential to decrypt already-persisted Google credentials;
losing or rotating it without a migration strategy makes those credentials
unusable.

### Run the backend

After installing the project in editable mode:

```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The API health endpoint is `http://127.0.0.1:8000/api/v1/health`.

### Run the frontend

In a second terminal:

```bash
streamlit run frontend/streamlit_app.py
```

The frontend listens on Streamlit's default local port unless configured
otherwise. Set its backend base URL to the FastAPI service.

## Docker

The repository currently includes a backend Dockerfile; it does not include a
frontend Dockerfile or a checked-in Compose deployment file. Run the Streamlit
frontend separately as described above, or provide your own deployment manifest.

Build the backend image from the repository root:

```bash
docker build -t autobot:latest .
```

Run it with an environment file that is kept outside version control:

```bash
docker run --env-file .env -p 8000:8000 autobot:latest
```

The image installs the backend as the `app` Python package and starts
`uvicorn app.main:app` as a non-root user. The health check targets
`/api/v1/health`. Persist the configured SQLite data directory using a
durable volume in deployments; do not rely on a container's writable layer
for production data.

Production deployments must use HTTPS at the public boundary and preserve
the database and encryption/signing secrets across restarts and releases.
Do not run multiple backend workers until the process-local token-refresh
coordination has been replaced with distributed coordination. OAuth state is
persisted in SQLite, but token-refresh locks are process-local.

## Tests and quality checks

Run the test suites from the repository root:

```bash
pytest backend/tests
pytest frontend/tests
```

Optional quality checks:

```bash
ruff check backend frontend
ruff format --check backend frontend
mypy backend/app
```

GitHub Actions runs backend and frontend test suites for the configured branch
and pull-request events. Check the Actions run for the authoritative result
for a given commit; a green test run should not be inferred from documentation.

## Documentation

- [Threat model and attack model](docs/threat-model.md) — assets, trust boundaries, abuse cases, controls, and residual risks
- [Detailed architecture](docs/architecture.md)
- [API reference](docs/api.md)
- [Approval and execution model](docs/approval-engine.md)
- [Frontend setup and scope](frontend/README.md)

## Current operational constraints

- The current persistence layer is SQLite; production storage must be durable
  and backed up.
- Token-refresh synchronization uses process-local locks. Keep the backend
  single-process until distributed coordination is implemented.
- OAuth state is persisted, but in-flight authorization is still subject to
  application/database availability.
- Google API access depends on configured OAuth credentials, enabled Google
  APIs, consent-screen configuration and granted scopes.
- LLM-backed chat requires a valid provider key and a supported model.

## License and project context

Autobot is released under the [MIT License](LICENSE). See the `LICENSE` file for the full terms.

This project was developed as part of the UrSpayce AI Labs Tool-Using Agent
for Workspace Operations assignment.
