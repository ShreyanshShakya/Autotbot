# Autobot — Secure AI Workspace Agent

## Project Overview

Autobot is a secure, tool-using AI agent designed to automate workspace operations through natural-language instructions. It acts as an intelligent intermediary between users and their workspace applications (Google Sheets, Gmail, Google Calendar), executing authorized actions after explicit human approval.

## Problem Statement

Modern knowledge workers spend significant time on repetitive workspace operations:
- Reading and analyzing spreadsheet data
- Drafting and sending emails
- Managing calendar events

These tasks require context switching between applications and manual data manipulation. An AI agent that can understand natural language instructions, select appropriate tools, and execute authorized actions can dramatically reduce this friction.

## Key Capabilities

| Capability | Description | Status |
|------------|-------------|--------|
| **Natural Language Understanding** | Parse user instructions into actionable plans | ✅ M1.1 Implemented |
| **Google Sheets Integration** | Read spreadsheet data, query ranges | 🔄 Planned (M2) |
| **Gmail Integration** | Create email drafts, send with approval | 🔄 Planned (M2) |
| **Google Calendar Integration** | Create events, check availability | 🔄 Planned (M2) |
| **Tool-Calling Architecture** | Extensible tool system with permissions | ✅ Implemented |
| **Agent Orchestration Loop** | Multi-step tool calling with iteration limits | ✅ M1.1 Implemented |
| **Permission Enforcement** | READ/WRITE/ADMIN classification with approval gates | ✅ M1.1 Implemented |
| **Human Approval Gates** | Explicit authorization for write operations | ✅ M1.2A–C Implemented (service/coordinator; API/orchestrator wiring M1.2D) |
| **Audit Logging** | Track all agent actions for compliance | ✅ M1.2B–C Implemented |
| **Secure Credential Management** | Environment-based secrets, no hardcoding | ✅ Implemented |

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

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Autobot Agent                          │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  Orchestrator │──│  LLM Client  │──│  Tool Registry   │  │
│  │  (M1)        │  │  (OpenRouter) │  │  (Base + Tools)  │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
│         │                │                   │              │
│         ▼                ▼                   ▼              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              Security & Approval Layer               │  │
│  │  • Permission classification (READ/WRITE/ADMIN)      │  │
│  │  • Approval requirements (NONE/HUMAN/AUTO)           │  │
│  │  • Credential isolation                              │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
    ┌───────────┐       ┌───────────┐       ┌───────────┐
    │Google     │       │Gmail      │       │Google     │
    │Sheets     │       │API        │       │Calendar   │
    │API        │       │           │       │API        │
    └───────────┘       └───────────┘       └───────────┘
```

### Core Principles

1. **LLM Proposes, Application Disposes** — The LLM suggests actions; the application validates, authorizes, and executes them.
2. **Explicit Approval** — Write operations require human approval before execution.
3. **Least Privilege** — Tools declare minimum required permissions.
4. **Credential Isolation** — API keys never exposed to LLM or logged.
5. **Extensible Tools** — New integrations added via standardized tool interface.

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
│   │   │       └── health.py       # Health check endpoint
│   │   │
│   │   ├── agent/
│   │   │   ├── __init__.py
│   │   │   ├── orchestrator.py     # Agent execution loop (M1.1)
│   │   │   ├── llm_client.py       # OpenRouter integration
│   │   │   ├── models.py           # Execution result models
│   │   │   └── system_prompt.py    # System prompt definition
│   │   │
│   │   ├── tools/
│   │   │   ├── __init__.py
│   │   │   ├── base.py             # Abstract tool interface
│   │   │   ├── registry.py         # Tool registration & lookup
│   │   │   └── mock_tools.py       # Mock tools for testing (M1.1)
│   │   │
│   │   └── core/
│   │       ├── __init__.py
│   │       ├── config.py           # Pydantic Settings configuration
│   │       └── exceptions.py       # Custom exception hierarchy
│   │
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py             # Pytest fixtures
│       ├── test_config.py          # Configuration tests
│       ├── test_health.py          # Health endpoint tests
│       ├── test_tools.py           # Tool registry tests
│       └── test_orchestrator.py    # Agent orchestration tests (M1.1)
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
# Required: OPENROUTER_API_KEY (get from https://openrouter.ai/)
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

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `APP_NAME` | Application name | No | `Autobot` |
| `APP_ENV` | Environment (development/staging/production) | No | `development` |
| `DEBUG` | Enable debug mode | No | `true` |
| `API_HOST` | API server host | No | `0.0.0.0` |
| `API_PORT` | API server port | No | `8000` |
| `OPENROUTER_API_KEY` | OpenRouter API key | For agent | - |
| `OPENROUTER_MODEL` | Model identifier | No | `anthropic/claude-3.5-sonnet` |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | No | `https://openrouter.ai/api/v1` |
| `MAX_AGENT_ITERATIONS` | Max agent loop iterations | No | `5` |
| `AGENT_TEMPERATURE` | LLM temperature | No | `0.2` |

**Note:** The application starts without `OPENROUTER_API_KEY` for health checks and development. Agent functionality requires valid credentials.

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
| Approval Engine | ✅ M1.2A–C Complete | Domain models, SQLite persistence, `ApprovalService`, `ExecutionCoordinator`; API/orchestrator wiring in M1.2D |
| Audit Logging | ✅ M1.2B–C Complete | Append-only audit events with redaction and actor propagation |
| Google Sheets Integration | 🔄 Planned | M2 |
| Gmail Integration | 🔄 Planned | M2 |
| Google Calendar Integration | 🔄 Planned | M2 |
| Unit Tests | ✅ Complete | 70 tests passing (config, health, tools, orchestrator) |
| Linting (Ruff) | ✅ Passing | Zero errors |
| Type Checking (Mypy) | ✅ Passing | Strict mode |
| Docker Build | ✅ Complete | Multi-stage, non-root user |
| Documentation | ✅ Complete | README + architecture.md |

## Next Steps (Milestone 1.2D)

1. Expose approval lifecycle operations through API routes
2. Wire the agent orchestrator to `ApprovalService` and `ExecutionCoordinator`
3. Add persistent conversation storage and operator-facing reconciliation flows
4. Implement rate limiting and cost tracking

Approval engine design details are in [`docs/approval-engine.md`](docs/approval-engine.md).

## Future Milestones

- **M2**: Google Workspace integrations (Sheets, Gmail, Calendar)
- **M3**: Streamlit frontend and user management
- **M4**: Production hardening (monitoring, scaling, multi-tenancy)

## License

This project is part of the UrSpayce AI Labs Tool-Using Agent for Workspace Operations assignment.