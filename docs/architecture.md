# Autobot Architecture

This document describes the current repository architecture. For the product
overview and supported capabilities, see the [root README](../README.md). For
the HTTP contract, see the [API reference](api.md); for security assumptions,
abuse cases, and residual risks, see the [threat model](threat-model.md).

## System overview

Autobot is a tool-using workspace assistant with a Streamlit frontend and a
FastAPI backend. The model proposes tool calls; backend code validates the
proposal, applies user-scoped authorization and tool policy, and controls
execution. The model does not receive Google credentials or direct authority
to call Google APIs.

```mermaid
flowchart TB
    USER[User] --> UI[Streamlit frontend]
    UI -->|HTTPS REST + Autobot session| API[FastAPI application]

    subgraph Identity["Application identity"]
        OIDC[Google OIDC]
        SESSION[Session and user services]
    end
    API --> OIDC
    OIDC --> SESSION
    SESSION --> DB[(SQLite database)]

    subgraph Agent["Chat and agent execution"]
        CHAT[Chat service]
        ORCH[Agent orchestrator]
        LLM[OpenRouter / OpenAI-compatible provider]
        REG[User-scoped tool registry]
        CHAT --> ORCH
        ORCH <--> LLM
        ORCH --> REG
    end
    API --> CHAT

    subgraph Writes["Approval-controlled writes"]
        APPROVAL[Approval service]
        COORD[Execution coordinator]
        REG --> APPROVAL
        APPROVAL --> COORD
    end

    subgraph Google["Google Workspace access"]
        OAUTH[Workspace OAuth routes]
        TOKEN[Token manager]
        TOOLS[Gmail, Calendar and Sheets tools]
        GAPI[Google APIs]
        OAUTH --> TOKEN
        TOKEN --> TOOLS
        TOOLS --> GAPI
    end
    API --> OAUTH
    COORD --> TOOLS

    CHAT --> DB
    APPROVAL --> DB
    COORD --> DB
    OAUTH --> DB
```

The diagram is a logical view: it groups related services and data flows and
does not imply that each box is a separately deployed process. The frontend
and backend are independently runnable applications; the backend uses SQLite
for persistence.

## Main components

| Component | Responsibility |
|---|---|
| Streamlit frontend | Sign-in entry point, chat UI, conversation history, Workspace connection controls, approval review and execution-result display |
| FastAPI application | HTTP routing, authentication dependencies, request validation, service lifecycle and error responses |
| OIDC and session services | Validate Google sign-in, resolve the Autobot user, issue and revoke application sessions |
| Chat service and orchestrator | Load the caller's conversation, construct the available tool context, call the configured LLM and manage bounded tool-call iterations |
| LLM client | Communicate with the configured OpenAI-compatible provider; return assistant responses and proposed structured tool calls |
| Tool registry | Expose the tools available to the current request/user and their schemas and policy metadata |
| Approval service | Create and manage approval requests and their lifecycle |
| Execution coordinator | Revalidate approved requests, claim execution, invoke the selected tool and persist the outcome |
| Google OAuth and TokenManager | Manage Workspace consent, encrypted credentials, token refresh and per-tool scope checks |
| SQLite and repositories | Persist users, sessions, conversations, OAuth state/connections, approvals, idempotency and audit data |

The backend application owns shared database and approval/execution service
resources through its FastAPI lifespan. Routes obtain those resources through
dependencies rather than opening independent service instances per request.
See [the API reference](api.md) for the documented lifecycle and endpoints.

## Authentication and Google authorization

Autobot uses two separate Google authorization flows for different purposes.

### Google OIDC — signing in to Autobot

1. The frontend starts the OIDC authorization flow.
2. The backend creates and validates the login-flow state and nonce and binds
   the browser flow using a per-flow cookie.
3. Google redirects to the backend callback. The backend validates the ID token
   and the flow binding, then resolves or provisions the Autobot user.
4. The callback issues a short-lived, one-time handoff code.
5. The frontend exchanges that code for an Autobot bearer session. The backend
   persists the session so logout/revocation can invalidate it.

The frontend keeps the bearer token in its server-side Streamlit session state.
Durable browser-refresh restoration is not currently provided.

### Google Workspace OAuth — accessing user data

Workspace consent is initiated by an authenticated Autobot user and is
independent of OIDC sign-in.

1. The backend creates a random OAuth state value, persists its digest and an
   encrypted PKCE verifier, and returns or redirects to Google's consent URL.
2. Google redirects to the Workspace OAuth callback.
3. The backend consumes and validates the state, exchanges the authorization
   code using the server-held PKCE verifier, and checks the granted scopes.
4. The backend encrypts the resulting credentials with the dedicated Fernet
   key and stores the connection against the authenticated Autobot user.
5. The TokenManager refreshes access tokens server-side and checks the scopes
   required by each tool before returning credentials to that tool.

Google access and refresh tokens are not sent to the frontend. The JWT signing
secret and Workspace credential-encryption key serve separate purposes.

## Chat and tool-execution flow

1. The user submits a request through the authenticated frontend.
2. The backend loads the user's conversation and constructs the tools available
   to that user, based on their Workspace connection and granted scopes.
3. The orchestrator sends the conversation and tool definitions to the
   configured LLM provider. The provider may return a final response or
   structured tool-call proposals.
4. Backend code validates each proposed tool name and arguments against the
   registered tool schema and application-controlled policy. Model output is
   treated as untrusted input.
5. Read operations follow their declared read policy. State-changing operations
   enter the approval workflow and require an explicit human decision.
6. For an approved operation, the execution coordinator revalidates the
   persisted request and current tool definition, checks expiry and policy,
   and atomically claims the operation before invoking the tool.
7. The result is persisted and returned to the conversation. A confirmed
   no-side-effect failure can be recorded as failed; an uncertain external
   outcome is marked for reconciliation rather than automatically retried.

The approval database transaction is not held open while an external tool is
running. Idempotency keys protect chat submission retries; they do not make
third-party API side effects exactly-once.

## Workspace tool capabilities

| Service | Read operations | Write operations | Write policy |
|---|---|---|---|
| Google Sheets | List spreadsheets, retrieve metadata, read ranges and search sheet data | None currently exposed | Read-only |
| Gmail | Search and retrieve messages | Create draft | Human approval |
| Google Calendar | List and retrieve events | Create event | Human approval |

Autobot does not expose a Gmail-send tool. Google's `gmail.compose` scope is
broader than draft creation, because Google does not provide a draft-only
scope; the application uses the draft-creation operation and does not expose
message sending.

Each tool declares its required Google scopes. The TokenManager checks those
requirements against the persisted connection before supplying credentials.
The available tools therefore depend on the user's connection and granted
scopes.

## Persistence and security boundaries

SQLite stores application records, including user/session data, conversations,
Workspace OAuth state and connections, approvals, idempotency records and
audit events. Workspace credentials are encrypted at rest with a dedicated
Fernet key. The database, its backups, signing/encryption keys and production
environment configuration are sensitive assets.

The key trust boundaries are:

- **Frontend to backend:** authenticated REST traffic carries an Autobot
  bearer token. Non-local deployments must use HTTPS.
- **Backend to LLM provider:** prompts, conversation context, tool schemas and
  potentially retrieved Workspace content leave the application boundary.
  Treat the provider as an external data processor and retrieved content as
  untrusted.
- **Backend to Google:** OAuth codes and tokens are handled server-side; tools
  access Google APIs using the user's granted scopes.
- **Approval to execution:** model proposals do not authorize writes. Backend
  policy and an explicit approval decision are required before a write tool
  can execute.

See [the threat model](threat-model.md) for residual risks and operational
security requirements.

## Deployment constraints

- The repository contains a backend Dockerfile. The Streamlit frontend is run
  separately; this repository does not currently include a frontend Dockerfile
  or a checked-in Compose deployment manifest.
- Persist the configured SQLite data directory on durable storage in deployed
  environments.
- Keep the backend single-worker/single-process while OIDC handoff-code storage
  and token-refresh coordination rely on process-local state/locks. Persisting
  Workspace OAuth state in SQLite does not remove those other constraints.
- Use HTTPS at the public boundary and preserve the database and signing/
  encryption secrets across restarts and releases.
- Google API access depends on valid OAuth client configuration, enabled APIs,
  consent-screen configuration and granted scopes. LLM-backed chat depends on
  a valid provider key and supported model.

## Related documentation

- [README — product overview and setup](../README.md)
- [HTTP API reference](api.md)
- [Approval and execution model](approval-engine.md)
- [Threat model](threat-model.md)
- [Frontend setup and scope](../frontend/README.md)
