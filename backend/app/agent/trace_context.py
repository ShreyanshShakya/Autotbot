"""Request-scoped correlation context for agent telemetry."""

from contextvars import ContextVar

execution_trace_id: ContextVar[str | None] = ContextVar(
    "execution_trace_id",
    default=None,
)
