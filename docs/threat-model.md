# Autobot Threat Model and Attack Model

**Status:** Initial repository-level threat model  
**Scope baseline:** `master` at PR #6 merge commit `8bf64cd1b7860bf131749c1e523e67eb09e0ec3f`  
**Last reviewed:** 2026-12-26

This document describes the intended security boundaries, assets, attacker goals, abuse cases, existing controls, and residual risks for the current Autobot implementation. It is a design-level assessment based on the repository and its documentation; it is **not** a penetration-test report, formal security audit, or guarantee that every control is correctly deployed.

## 1. System in scope

Autobot is a Streamlit client and FastAPI service that uses an LLM to propose tool calls and can access a user's Google Workspace after a separate OAuth consent flow.

In-scope components:

- Streamlit frontend and its server-side session state.
- FastAPI routes, authentication/session services, chat orchestration, tool registry, approval workflow, and execution coordinator.
- SQLite persistence for users, sessions, conversations, OAuth state, connections, approvals, idempotency, and audit records.
- OpenRouter or another configured OpenAI-compatible LLM provider.
- Google OIDC for Autobot sign-in and Google OAuth 2.0 for Workspace access.
- Google Gmail, Calendar, and Sheets APIs.
- CI workflow and Docker image build configuration in this repository.

Out of scope: Google and LLM provider internal security, cloud account/IAM configuration, reverse-proxy and host hardening, DNS/TLS certificate operations, and the security of a user's endpoint. These remain deployment and third-party responsibilities.

## 2. Security objectives and assets

| Asset | Security objective | Impact if compromised |
|---|---|---|
| Autobot JWT signing secret | Confidentiality and integrity | Forged application tokens |
| Google credential-encryption key | Confidentiality and availability | Workspace tokens exposed or stored credentials rendered unrecoverable |
| Google access/refresh tokens | Confidentiality and scoped use | Unauthorized access to connected Workspace data/actions |
| OIDC state, nonce, per-flow cookie, handoff code | Integrity, binding, single use | Login CSRF, account mix-up, or session issuance attacks |
| Application sessions and user identities | Integrity and revocation | Account takeover or persistent unauthorized access |
| Conversations and retrieved Workspace content | Confidentiality and tenant isolation | Cross-user disclosure or sensitive data leakage to a provider |
| Approval requests and tool arguments | Integrity and authorization | Unauthorized or altered external side effects |
| Audit and idempotency records | Integrity and availability | Loss of traceability or unsafe duplicate processing |
| SQLite database and backups | Confidentiality, integrity, availability | Broad compromise of application state and metadata |
| CI credentials and published images | Integrity and provenance | Malicious code or compromised releases |

## 3. Trust boundaries and data flows

1. **User browser → Streamlit:** user input, OIDC redirects/callback handoff, and authenticated UI state cross the browser boundary.
2. **Streamlit → FastAPI:** authenticated REST calls carry an Autobot bearer token. Non-local deployments must use HTTPS; plaintext HTTP can expose bearer credentials.
3. **FastAPI ↔ Google OIDC:** authorization redirects and ID-token validation establish the Autobot identity. This is separate from Workspace consent.
4. **FastAPI ↔ Google OAuth / APIs:** Workspace authorization codes and tokens are handled server-side; persisted credentials are Fernet-encrypted. Tool calls access Gmail, Calendar, or Sheets under the granted scopes.
5. **FastAPI ↔ LLM provider:** prompts, conversation context, tool schemas, and potentially user-provided or retrieved content are sent to the configured model provider. Treat this provider as an external data processor.
6. **FastAPI ↔ SQLite:** identity, session, conversation, OAuth, approval, idempotency, and audit state are persisted. The database file and backups are sensitive.
7. **Repository → GitHub Actions → Docker image:** source and dependencies are built by CI. The resulting image is a production trust artifact.

## 4. Attacker model

The design considers:

- An unauthenticated internet user probing public routes.
- An authenticated user attempting to access another user's records or Google connection.
- A malicious user crafting prompts, tool arguments, or approval requests.
- Malicious or compromised content inside email, calendar events, spreadsheets, or other retrieved data.
- A compromised or untrusted LLM response/provider attempting to induce unauthorized actions or disclose context.
- An attacker who obtains a bearer token, OAuth token, application secret, database file, or deployment credential.
- A malicious dependency, compromised CI action, or unauthorized change to the default branch.

Assume attackers can send arbitrary HTTP requests and untrusted text, replay captured requests, race concurrent requests, and exploit operational misconfiguration. Do not assume LLM output or external content is trustworthy.

## 5. Attack model: abuse cases, controls, and residual risk

| ID | Attack path / attacker goal | Existing design controls documented in the repository | Residual risk / verification needed |
|---|---|---|---|
| A-01 | Forge or confuse a Google sign-in flow; replay a callback or handoff | OIDC state and nonce validation, per-flow HttpOnly browser binding, issuer/audience/signature/expiry and verified-email checks; one-time handoff exchange; persistent session records and logout revocation | Validate Google client configuration, cookie attributes and reverse-proxy behavior in the deployed environment. The handoff store is in-process, so the documented deployment constraint is one backend worker. |
| A-02 | Steal or replay an Autobot bearer token | HTTPS is required outside local development; token is kept in Streamlit server-side session state; server-side session lookup/revocation is documented | A stolen live token may be usable until expiry or revocation. Protect the browser, Streamlit host, logs, and TLS termination. Durable browser-refresh restoration is not implemented. |
| A-03 | Use an object identifier to read or modify another user's data | User identity is passed into protected routes and user-scoped repositories/conversation and Google-connection flows are described; security regression tests exist | Tenant isolation must be maintained in every new endpoint, repository query, approval lookup, and tool. Continue testing cross-user IDs and connection selection. |
| A-04 | Prompt-inject the agent through user text or retrieved Workspace content | LLM output is treated as a proposal; tool names and arguments are validated against registered tools/schemas; tool permission and approval metadata are application-controlled | Prompt injection can still influence proposed actions or cause sensitive context to be sent to the LLM provider. Treat retrieved content as untrusted data, minimize model context, and require clear human review for writes. |
| A-05 | Cause an unauthorized Gmail or Calendar write | Write tools are classified for human approval; approval metadata and arguments are revalidated; execution is atomically claimed; audit events are recorded; ambiguous outcomes are not blindly retried | Human approval is not a substitute for reviewing the exact recipient/content/event details. Google `gmail.compose` is broader than a draft-only permission even though the application documents no Gmail-send tool. Keep granted scopes and tool exposure under review. |
| A-06 | Race approval execution, alter tool metadata, or replay a request | Execution coordinator re-resolves the tool, checks registry generation/identity and policy metadata, revalidates persisted arguments, enforces expiry, and claims execution transactionally; idempotency protects chat retries | External APIs can succeed while the response is lost. Such outcomes require reconciliation; they cannot always be made exactly-once across SQLite and Google APIs. |
| A-07 | Steal Workspace credentials from storage | Dedicated Fernet encryption key for stored credentials; JWT signing and credential-encryption keys are separate; tokens remain server-side; token manager enforces scopes and refreshes server-side | A compromised running backend or exposed encryption key can decrypt credentials. Protect runtime environment, host access, database backups, and key backups; define a rotation/recovery procedure. |
| A-08 | Exfiltrate private data through logs, errors, or diagnostics | OAuth callback handling documents that authorization codes, state values, and tokens must not be logged; execution diagnostics sanitize common secret patterns and are length-bounded; API errors are sanitized | Logging safety must be checked across all routes, dependencies, reverse proxies, and provider SDKs. Avoid logging prompts, email bodies, tokens, cookies, or raw provider responses. |
| A-09 | Exhaust resources or degrade service with expensive requests | Agent iterations, tool concurrency, request timeouts, result sizes, conversation sizes, and LLM retries have configured bounds | No application-level rate-limiting control was established by this repository review. Public exposure may need gateway limits, per-user quotas, request-size limits, and monitoring. SQLite is a single-node persistence choice. |
| A-10 | Exploit deployment or CI supply chain | CI checks out source, runs backend/frontend tests, and builds a Docker image; backend Dockerfile uses a non-root runtime user; secrets and local data are excluded by repository ignore rules | Ruff is explicitly non-blocking in the workflow; dependency ranges are not a fully pinned lock; action references use major-version tags. Add dependency/security scanning, pin actions by SHA, and protect release provenance before treating CI as a security gate. |
| A-11 | Tamper with persistent records or destroy availability | SQLite transactions protect lifecycle transitions; database persistence is explicitly required for deployment | Host/database compromise bypasses application controls. Restrict filesystem access, use protected backups, test restoration, and monitor disk/backup health. |
| A-12 | Abuse a public endpoint or discover service details | Health endpoint is intentionally public; protected application routes are documented as JWT-authenticated | Keep public responses minimal and apply edge-level abuse protection. Do not expose interactive API documentation publicly unless intended by deployment policy. |

## 6. Security invariants

The following invariants should remain true as the project evolves:

1. The LLM never receives direct authority to call Google APIs; backend code resolves and validates every tool invocation.
2. The authenticated Autobot user is the authority for conversation, approval, and Workspace-connection ownership checks.
3. Read-only operations and write operations remain explicitly classified; a write must not become auto-executable through model output or caller-supplied metadata.
4. Approval execution revalidates the current tool definition and arguments immediately before the side effect.
5. An ambiguous external outcome is not automatically retried; it is recorded for reconciliation.
6. Google access and refresh tokens are never returned to the frontend.
7. OIDC and Workspace OAuth remain separate flows with independent client configuration and purpose.
8. Secrets, databases, backups, and production environment files are never committed to the repository.
9. Production frontend-to-backend traffic uses HTTPS.
10. Until in-process coordination is replaced, the backend remains single-worker; do not scale horizontally based only on SQLite persistence.

## 7. Operational security checklist

Before production release:

- [ ] Use HTTPS for the public frontend and API; verify redirects and forwarded-host handling.
- [ ] Set unique, high-entropy JWT and Fernet keys; store them in a protected secret store and back them up securely.
- [ ] Keep the Google OIDC and Workspace OAuth clients/redirect URIs separate and exact.
- [ ] Review granted Google scopes; do not infer draft-only authority from the absence of a Gmail-send UI.
- [ ] Keep the SQLite database on durable storage with restricted permissions and tested backups.
- [ ] Run one backend worker while handoff and token-refresh coordination are process-local.
- [ ] Restrict container, host, CI, and repository write access.
- [ ] Verify logs do not contain bearer tokens, OAuth codes/state, cookies, secrets, or sensitive message content.
- [ ] Run authentication, tenant-isolation, approval-race, idempotency, and OAuth regression tests before releases.
- [ ] Review CI results and image/source revision provenance for each release.

## 8. Known limitations and review boundaries

- This threat model is based on repository inspection and documented behavior at the scope baseline above. It does not independently prove that all controls are effective in production.
- The LLM provider may process user prompts and context; configure provider retention/data controls appropriate to the data handled.
- Human approval reduces unintended writes but cannot prevent a user from approving a malicious or incorrect action.
- The current design documents in-process handoff and token-refresh coordination. Multi-worker or multi-instance deployment requires shared atomic coordination.
- SQLite and application-level audit records do not protect against a privileged host or database attacker.
- A green CI workflow is not a penetration test or a complete supply-chain security assessment.

## 9. Change management

Revisit this document whenever authentication/session handling, OAuth scopes, tool permissions, approval semantics, LLM data flows, persistence, deployment topology, or CI/release workflows change. Update the scope baseline and distinguish implemented controls from planned controls.
