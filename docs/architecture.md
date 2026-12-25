# Autobot Architecture Documentation

> **Implementation status (2026-12-26):** This document contains an earlier milestone-oriented architecture view. Some boxes and labels below (including future client types and M1/M2 milestone labels) are historical or conceptual, not a complete description of the current deployed feature set. For the current supported capabilities and security boundaries, start with the [repository README](../README.md), [API reference](api.md), and [threat model](threat-model.md). The current system includes Google OIDC sessions, separate Google Workspace OAuth, chat orchestration, user-scoped Workspace tools, and approval-coordinated write operations.

## High-Level Architecture

Autobot follows a modular, layered architecture that separates concerns between API, agent orchestration, LLM integration, tool management, and external service integrations.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           CLIENT LAYER                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │
│  │   Streamlit │  │   REST API  │  │   Webhooks  │  │   CLI       │   │
│  │   Frontend  │  │   Clients   │  │   (Future)  │  │   (Future)  │   │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘   │
└─────────┼────────────────┼────────────────┼────────────────┼──────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           API LAYER (FastAPI)                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Routes: /api/v1/health | /api/v1/approvals | /api/v1/agent | /api/v1/tools │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Middleware: Error Handling (implemented) | CORS, Logging (Future) │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────┬──────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         AGENT ORCHESTRATION LAYER                       │
│  ┌──────────────────────┐  ┌──────────────────────────────────────┐   │
│  │   AgentOrchestrator  │  │         Approval Engine (M1)         │   │
│  │   (M1 Implementation)│  │  • Permission validation             │   │
│  │  • Conversation mgmt │  │  • Human approval workflows          │   │
│  │  • Iteration control │  │  • Audit logging                     │   │
│  │  • Tool execution    │  │  • Rate limiting                     │   │
│  └──────────┬───────────┘  └──────────────────────────────────────┘   │
└─────────────┼─────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         LLM INTEGRATION LAYER                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                      LLMClient                                  │   │
│  │  • OpenRouter API communication                                 │   │
│  │  • Function calling / tool definitions                          │   │
│  │  • Conversation formatting                                      │   │
│  │  • Response parsing                                             │   │
│  │  • Retry logic & error handling                                 │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────┬──────────────────────────────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
┌─────────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   TOOL REGISTRY     │ │  CONFIGURATION  │ │   EXCEPTIONS    │
│  (tools/registry.py)│ │  (core/config.py)│ │(core/exceptions)│
│  • Registration     │ │  • Settings     │ │  • Hierarchy    │
│  • Lookup           │ │  • Validation   │ │  • Context      │
│  • LLM schemas      │ │  • Injection    │ │  • Serialization│
└─────────────────────┘ └─────────────────┘ └─────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         TOOL IMPLEMENTATION LAYER                       │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐        │
│  │ Google Sheets   │  │ Gmail Tool      │  │ Google Calendar │        │
│  │ Tool (M2)       │  │ (M2)            │  │ Tool (M2)       │        │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘        │
│           │                    │                    │                 │
│           ▼                    ▼                    ▼                 │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │                    EXTERNAL API CLIENTS                         │  │
│  │  • Google Sheets API v4    • Gmail API       • Calendar API    │  │
│  │  • OAuth 2.0 / Service Acct  • OAuth 2.0       • OAuth 2.0     │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

## Module Responsibilities

### `app/main.py` — Application Entry Point
- FastAPI application factory (`create_app`) with optional injected settings and tool registry
- Lifespan management: initializes one shared SQLite database, repositories, `ApprovalService`, and `ExecutionCoordinator` on `app.state` at startup and closes the database on shutdown
- Centralized exception handler registration and router registration
- Uvicorn entry point

### `app/core/config.py` — Configuration Management
- Pydantic Settings for type-safe configuration
- Environment variable loading with `.env` support
- Validation of critical settings
- Injectable settings for testing

### `app/core/exceptions.py` — Exception Hierarchy
- `AutobotError` base class with structured details
- Domain-specific exceptions: `ConfigurationError`, `ToolError` (with narrow `ConfirmedNoSideEffectError` subclass for guaranteed no-side-effect failures), `AgentError`, `LLMError`, `ValidationError`, `ApprovalError`
- Approval exceptions: `ConflictError`, `ApprovalExpiredError`, `ToolPolicyError`, `InvalidStateTransitionError`, `ApprovalNotFoundError`, `ExecutionError`, `ReconciliationRequiredError`
- Tool-specific exceptions: `ToolNotFoundError`, `ToolRegistrationError`

### `app/api/routes/health.py` — Health Endpoint
- `GET /api/v1/health` — Service health check
- Returns service status and name
- Public health endpoint; protected API routes require JWT bearer authentication

### `app/api/` — Approval HTTP API (M1.2D)
- `dependencies.py` — FastAPI dependencies returning the lifespan-owned `ApprovalService` and `ExecutionCoordinator` from `app.state`; tests can override them with `app.dependency_overrides`
- `schemas.py` — Strict Pydantic v2 request/response schemas (`extra="forbid"`, finite JSON validation, bounded fields), `ErrorCode` enum, and the stable `ErrorResponse` envelope; transport schemas stay separate from domain/persistence models and never accept trusted permission metadata
- `routes/approvals.py` — `POST /api/v1/approvals`, `GET /api/v1/approvals/pending`, `GET /api/v1/approvals/{approval_id}`, and `POST .../{approve,reject,execute}`; routes call only `ApprovalService` or `ExecutionCoordinator`, never tools or repositories directly
- `errors.py` — Centralized exception handlers mapping domain, validation, HTTP, persistence, and unexpected errors to structured responses with stable machine-readable codes, sanitized messages/details, and no stack traces or SQL/internal text
- **Status: ✅ Implemented in M1.2D**
- JWT authentication, chat orchestration, and Google OAuth/Workspace backend routes were added in later milestones; the Streamlit approval UI is delivered in M3.3. The browser-facing Google connection UI remains pending; see [`docs/api.md`](api.md).

### `app/agent/llm_client.py` — LLM Integration
- `LLMClient` — AsyncOpenAI wrapper for OpenRouter
- `LLMMessage` / `LLMResponse` — Structured conversation types
- Function calling support with tool definitions
- Credential validation and error handling

### `app/agent/orchestrator.py` — Agent Orchestration (M1.1)
- `AgentOrchestrator` — Coordinates execution loop
- Conversation management
- Iteration limiting
- Tool execution delegation
- Permission enforcement and approval gating
- **Status: ✅ Implemented in M1.1**

### `app/tools/base.py` — Tool Interface
- `BaseTool` — Abstract base class for all tools
- `ToolSchema` / `ToolArgumentSchema` — Structured tool definitions
- `ToolPermission` — READ/WRITE/ADMIN classification
- `ToolApproval` — NONE/HUMAN/AUTO approval requirements
- `ToolResult` — Standardized execution results; failed results are ambiguous unless `confirmed_no_side_effect=True`
- `to_llm_function()` — OpenAI function calling format conversion

### `app/tools/registry.py` — Tool Registry
- `ToolRegistry` — Centralized tool management
- Registration with duplicate prevention
- Lookup by name with meaningful errors
- Monotonic `generation` plus `is_unchanged(name, tool, generation)` for mutation detection
- Schema and LLM function generation
- Global registry singleton with test override

### `app/tools/mock_tools.py` — Mock Tools (M1.1)
- `CalculatorTool` — Safe arithmetic evaluation (READ, NONE approval)
- `SystemInfoTool` — Application information retrieval (READ, NONE approval)
- `CreateNoteTool` — Note creation simulation (WRITE, HUMAN approval)
- Used for testing and demonstration of agent orchestration

### `app/approval/` — Approval Engine (M1.2A–M1.2D)
- `models.py` — Approval request/status models, state machine including `APPROVED -> EXPIRED`, audit event model (M1.2A)
- `repositories/` — SQLite approval, audit, and execution persistence, including atomic due expiry with same-transaction audit (M1.2B)
- `service.py` — `ApprovalService` validation, lifecycle, listing, and expiry; optional `get_by_id()` returns `None` while operations requiring an existing request raise `ApprovalNotFoundError` (M1.2C)
- `execution.py` — `ExecutionCoordinator` revalidation, persisted expiry, registry-snapshot checks, atomic claim, execution, confirmed/ambiguous outcomes (M1.2C)
- `app/api/` — HTTP API foundation over the service and coordinator with strict schemas, shared lifespan resources, six approval/execution routes, and centralized structured errors (M1.2D)
- **Status: Backend API, JWT authentication, and chat/orchestrator integration are implemented; Streamlit approval UI is delivered in M3.3. Google Workspace frontend connection UX remains pending.**
- The HTTP retrieval route maps a `None` `get_by_id()` lookup and `ApprovalNotFoundError` from mutation/execution operations to HTTP 404 without changing the optional lookup contract.
- See [`docs/approval-engine.md`](approval-engine.md) for lifecycle, transaction boundaries, failure/reconciliation semantics, and limitations, and [`docs/api.md`](api.md) for the HTTP contract.

## Agent Execution Flow (M1.1 Implemented)

```
User Instruction
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. BUILD CONVERSATION                                       │
│    • System prompt (capabilities, constraints, safety)      │
│    • User instruction + context                             │
│    • Tool definitions from registry                         │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. LLM REQUEST (with tools)                                 │
│    • Send to OpenRouter via LLMClient                       │
│    • Include all registered tool definitions                │
│    • tool_choice="auto"                                     │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. PARSE RESPONSE                                           │
│    • If tool_calls: proceed to step 4                       │
│    If final answer: return to user                          │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. VALIDATE TOOL CALLS                                      │
│    • Check tool exists in registry                          │
│    • Validate arguments against schema                      │
│    • Check permission level                                 │
│    • Determine approval requirement                         │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. APPROVAL GATE (if required)                              │
│    • READ tools: auto-approve                               │
│    • WRITE tools: request human approval                    │
│    • ADMIN tools: require elevated approval                 │
│    • Log approval decision                                  │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. EXECUTE TOOL                                             │
│    • Call tool.execute(validated_arguments)                 │
│    • Handle success/error                                   │
│    • Capture result                                         │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. UPDATE CONVERSATION                                      │
│    • Append tool result as tool message                     │
│    • Increment iteration counter                            │
│    • Check max_iterations                                   │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 8. LOOP OR COMPLETE                                         │
│    • If iterations < max: return to step 2                  │
│    • If complete: format final response                     │
│    • If max reached: return partial result + warning        │
└─────────────────────────────────────────────────────────────┘
```

## Tool Registry Responsibilities

The `ToolRegistry` is the central authority for tool management:

| Responsibility | Implementation |
|----------------|----------------|
| **Registration** | `register(tool)` / `register_factory(fn)` with duplicate prevention |
| **Lookup** | `get(name)` → `BaseTool` or `ToolNotFoundError` |
| **Discovery** | `list_tools()` → sorted names, `has_tool(name)` → bool |
| **Schema Access** | `get_schema(name)` → `ToolSchema`, `get_all_schemas()` → list |
| **LLM Integration** | `get_llm_functions()` → OpenAI function calling format |
| **Lifecycle** | `unregister(name)`, `clear()` for testing; each successful mutation increments `generation` |
| **Mutation Detection** | `generation` property and `is_unchanged(name, tool, generation)` guard against removal/replacement between validation and use |
| **Global Access** | `get_registry()` singleton, `set_registry()` for test injection |

**Security Guarantees:**
- Registry never executes arbitrary functions
- All tools must inherit `BaseTool` with explicit schemas
- Permissions and approval requirements declared at registration
- No dynamic code evaluation or `eval()`/`exec()`
- Approval execution rechecks registry generation/identity and tool metadata/schema after claim before invocation; no database transaction is held during tool access or execution

## Security Boundaries

### Credential Management
```
┌────────────────────────────────────────────────────────────┐
│                    SECRET BOUNDARIES                       │
├────────────────────────────────────────────────────────────┤
│  .env file (gitignored)                                    │
│       │                                                    │
│       ▼                                                    │
│  Pydantic Settings (validated, typed)                     │
│       │                                                    │
│       ├──► API Server (host, port, debug)                 │
│       ├──► LLM Client (OpenRouter key, model, base URL)   │
│       └──► Agent Config (iterations, temperature)         │
│                                                            │
│  NEVER exposed to:                                         │
│  • LLM prompts or responses                               │
│  • Logs or error messages                                 │
│  • API responses                                          │
│  • Tool execution contexts                                │
└────────────────────────────────────────────────────────────┘
```

### Permission Model

| Permission | Description | Example Tools | Approval |
|------------|-------------|---------------|----------|
| `READ` | Read-only operations, no side effects | Sheets read, Calendar list | `NONE` (auto) |
| `WRITE` | State-changing operations | Gmail draft, Calendar create | `HUMAN` (required) |
| `ADMIN` | Destructive or privileged operations | Delete, bulk operations | `HUMAN` (elevated) |

### Execution Boundaries

1. **LLM cannot execute code** — Only proposes structured tool calls
2. **Application validates all inputs** — Schema validation before execution
3. **Application controls execution** — Orchestrator calls `tool.execute()`
4. **Credentials isolated** — Tools receive only necessary auth tokens
5. **Audit trail** — All tool executions logged with user, tool, args, result
6. **Approval boundary** — Approval and execution routes call only `ApprovalService` and `ExecutionCoordinator`; the coordinator revalidates registry/arguments and atomically claims an approved request before invoking a tool outside any database transaction

## Google Workspace Integrations (M2 / Phase 2–3)

The Workspace OAuth connection is separate from Google OIDC used to sign in to
Autobot. A signed-in Autobot user starts consent through an authenticated API
request. The backend creates a random state value, stores only its SHA-256
digest, encrypts the short-lived PKCE verifier, and sends an S256 challenge to
Google. State is single-use, expires after ten minutes, and is stored in SQLite
so callback validation works across backend workers sharing the database.

After the callback, the backend exchanges the authorization code with the
server-held PKCE verifier, validates granted scopes, identifies the Google
account, encrypts OAuth credentials with the dedicated Fernet key, and stores
the connection under the authenticated Autobot user. Access tokens are
refreshed server-side. A disconnect first revokes the local connection and
then best-effort calls Google's token revocation endpoint.

### Implemented Workspace tools

| Service | Read operations | Write operations | Approval |
|---|---|---|---|
| Google Sheets | List spreadsheets, metadata, read ranges, search sheet data | None | Read-only |
| Gmail | Search and retrieve messages | Create draft | Human approval for draft |
| Google Calendar | List and retrieve events | Create event | Human approval for event |

Autobot does not expose a Gmail send operation. Google's `gmail.compose` scope
also permits sending at the API level; Google does not provide a draft-only
scope, so Autobot uses the narrower compose scope only for `users.drafts.create`.
Draft creation and Calendar event creation execute only after the existing
approval workflow explicitly approves the operation.

### OAuth scope enforcement

Every Google API tool declares the scopes it needs. The TokenManager checks
those scopes against the persisted connection before returning credentials.
The configured default grants:
- `spreadsheets.readonly` for Sheets data access
- `drive.metadata.readonly` for listing spreadsheet metadata
- `gmail.readonly` for message search and retrieval
- `gmail.compose` for draft creation
- `calendar.readonly` for event reads
- `calendar.events.owned` for event creation on calendars the user owns

### Integration architecture

```text
Streamlit (Autobot JWT)
       |
       | authenticated /authorize request
       v
FastAPI Google OAuth routes
       |
       +-- persistent state + encrypted PKCE verifier
       |
       +-- Google authorization-code exchange
       |
       +-- Fernet-encrypted credentials in google_connections
       |
       v
TokenManager -- refresh + per-tool scope enforcement
       |
       +--> Gmail API tools
       +--> Calendar API tools
       +--> Sheets / Drive API tools
```

## Implementation Status

| Layer | Module | Status |
|-------|--------|--------|
| API | `main.py`, `health.py` | ✅ Implemented |
| Config | `config.py` | ✅ Implemented |
| Exceptions | `exceptions.py` | ✅ Implemented |
| LLM Client | `llm_client.py` | ✅ Implemented |
| Orchestrator | `orchestrator.py` | ✅ M1.1 Implemented |
| Models | `models.py` | ✅ M1.1 Implemented |
| System Prompt | `system_prompt.py` | ✅ M1.1 Implemented |
| Tool Base | `base.py` | ✅ Implemented |
| Tool Registry | `registry.py` | ✅ Implemented |
| Mock Tools | `mock_tools.py` | ✅ M1.1 Implemented |
| Google Workspace integration | `integrations/google/` and `api/routes/google.py` | ✅ Backend OAuth/integration layer (M2) |
| Auth Manager | `auth/` | ✅ JWT authentication (M2) |
| Approval Engine | `approval/models.py`, `approval/service.py`, `approval/execution.py` | ✅ M1.2A–C Implemented |
| Approval HTTP API | `api/dependencies.py`, `api/schemas.py`, `api/errors.py`, `api/routes/approvals.py` | ✅ M1.2D Implemented |
| Audit Logging | `repositories/audit_repository.py`, `approval/execution.py` | ✅ M1.2B–C Implemented |

---

**Historical baseline:** This document originated during M1.2D. Later implementation status is summarized below; individual module descriptions above retain their original milestone labels where useful.

- ✅ Foundation: Configuration, API, tool infrastructure, LLM client
- ✅ M1.1: Agent orchestration loop, conversation management, permission enforcement, mock tools
- ✅ M1.2A: Approval domain models and state machine
- ✅ M1.2B: SQLite persistence, approval/audit/execution repositories
- ✅ M1.2C: Approval application service and safe execution coordination (see `docs/approval-engine.md`)
- ✅ M1.2D: Approval HTTP API foundation, strict schemas, shared lifespan resources, and centralized error handling (see `docs/api.md`)
- 🔄 Deferred: background workers, production identity/login, browser-facing Google connection UX, production hardening, and multi-tenancy

The backend now integrates the orchestrator with approval-gated execution, JWT authentication, and Google Workspace services. The Streamlit frontend provides chat and approval workflows; the browser-facing Google OAuth connection experience and production identity flow remain deferred.

## Later Milestone Status (M2–M3.3)

- JWT bearer authentication and user-scoped authorization protect API routes.
- Chat routes persist owner-scoped conversations and support idempotent submissions.
- Google OAuth routes and Workspace backend tools are present; browser-facing
  Streamlit connection/status UX is not yet complete.
- The Streamlit frontend provides development login, chat, pending approvals,
  approve/reject, approved-action execution, and execution/reconciliation results.
- The frontend consumes backend conversation history and keeps retry idempotency
  keys in session state for an unresolved logical submission.

See docs/api.md and frontend/README.md for current API and frontend scope.
