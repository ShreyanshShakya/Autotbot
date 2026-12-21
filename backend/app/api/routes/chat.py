"""Chat API routes for authenticated agent conversations."""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Path, status

from app.agent.models import PendingAction
from app.agent.orchestrator import AgentOrchestrator
from app.api.dependencies import (
    get_agent_orchestrator,
    get_approval_service,
    get_conversation_repository,
    get_execution_coordinator,
    get_idempotency_repository,
    get_tool_registry,
)
from app.api.schemas import ErrorResponse
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings, get_settings
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.idempotency_repository import (
    IdempotencyRepository,
    compute_request_hash,
)
from app.tools.base import ToolApproval, ToolPermission
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post(
    "",
    status_code=status.HTTP_200_OK,
    summary="Send a chat message",
    description=(
        "Send a natural-language message to the agent. The orchestrator "
        "processes the message, executing automatic tools directly and "
        "persisting approval requests for approval-required actions. "
        "Supply an Idempotency-Key header to safely retry requests."
    ),
    responses={
        200: {"description": "Chat response (completed, approval_required, etc.)"},
        401: {
            "model": ErrorResponse,
            "description": "Authentication required",
        },
        403: {
            "model": ErrorResponse,
            "description": "Not authorized to access this conversation",
        },
        409: {
            "model": ErrorResponse,
            "description": "Conversation conflict or idempotency key mismatch",
        },
        422: {"description": "Request validation failed"},
        500: {
            "model": ErrorResponse,
            "description": "Unexpected internal error",
        },
    },
)
async def chat(
    *,
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    approval_service: Annotated[ApprovalService, Depends(get_approval_service)],
    execution_coordinator: Annotated[ExecutionCoordinator, Depends(get_execution_coordinator)],
    conversation_repository: Annotated[
        ConversationRepository, Depends(get_conversation_repository)
    ],
    idempotency_repository: Annotated[IdempotencyRepository, Depends(get_idempotency_repository)],
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
    tool_registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
    body: Annotated[dict[str, Any], Body(embed=False)],
    idempotency_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """Handle chat request with full error handling."""
    try:
        return await _chat_handler(
            current_user=current_user,
            settings=settings,
            approval_service=approval_service,
            execution_coordinator=execution_coordinator,
            conversation_repository=conversation_repository,
            idempotency_repository=idempotency_repository,
            orchestrator=orchestrator,
            tool_registry=tool_registry,
            body=body,
            idempotency_key=idempotency_key,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error in chat endpoint: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


async def _chat_handler(
    *,
    current_user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    approval_service: Annotated[ApprovalService, Depends(get_approval_service)],
    execution_coordinator: Annotated[ExecutionCoordinator, Depends(get_execution_coordinator)],
    conversation_repository: Annotated[
        ConversationRepository, Depends(get_conversation_repository)
    ],
    idempotency_repository: Annotated[IdempotencyRepository, Depends(get_idempotency_repository)],
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
    tool_registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
    body: Annotated[dict[str, Any], Body(embed=False)],
    idempotency_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    message = body.get("message")
    if not isinstance(message, str) or not message.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="message is required and must be a non-empty string",
        )

    conversation_id = body.get("conversation_id")

    # Idempotency: check if this exact request was already processed.
    if idempotency_key is not None:
        request_hash = compute_request_hash(
            "POST", "/api/v1/chat", {"message": message, "conversation_id": conversation_id}
        )
        cached = await idempotency_repository.lookup(
            idempotency_key, current_user.user_id, request_hash
        )
        if cached is not None:
            return cached

    # Load or create conversation.
    if conversation_id is not None:
        conversation = await conversation_repository.get_conversation(
            conversation_id, owner_id=current_user.user_id
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found or not owned by you",
            )
    else:
        conversation = await conversation_repository.create_conversation(
            owner_id=current_user.user_id
        )
        conversation_id = conversation.conversation_id

    # Append user message to conversation.
    conversation = await conversation_repository.append_message(
        conversation_id=conversation_id,
        owner_id=current_user.user_id,
        role="user",
        content=message,
        expected_version=conversation.version,
    )

    # Auto-execute deferred READ + NONE calls from previous interrupted batches.
    # These are safe to execute without approval since they require no human gate.
    if conversation.deferred_calls:
        remaining_deferred: list[PendingAction] = []
        for deferred_call in conversation.deferred_calls:
            tool_call_name = deferred_call.tool_name
            tool = tool_registry.get(tool_call_name)
            if tool is None:
                # Tool no longer registered; keep as deferred for retry later.
                remaining_deferred.append(deferred_call)
                continue
            if tool.permission == ToolPermission.READ and tool.approval == ToolApproval.NONE:
                try:
                    tool_result = await tool.execute(deferred_call.arguments)
                    # Append successful tool result as a tool message.
                    conversation = await conversation_repository.append_message(
                        conversation_id=conversation_id,
                        owner_id=current_user.user_id,
                        role="tool",
                        tool_call_id=deferred_call.approval_id or deferred_call.tool_name,
                        content=json.dumps(
                            {
                                "success": tool_result.success,
                                "data": tool_result.data,
                                "error": tool_result.error,
                                "tool_name": deferred_call.tool_name,
                                "deferred_executed": True,
                            }
                        ),
                        expected_version=conversation.version,
                    )
                except Exception:
                    logger.exception(f"Deferred execution failed for '{deferred_call.tool_name}'")
                    # Keep as deferred for retry on next request.
                    remaining_deferred.append(deferred_call)
            else:
                # Not a READ + NONE tool; keep deferred.
                remaining_deferred.append(deferred_call)

        conversation.deferred_calls = remaining_deferred
        conversation = await conversation_repository.update_status(
            conversation_id=conversation_id,
            owner_id=current_user.user_id,
            status=conversation.status,
            expected_version=conversation.version,
        )

    # Build conversation history for the orchestrator.
    conversation_history = [
        {
            "role": m.role,
            "content": m.content,
            "tool_calls": m.tool_calls,
            "tool_call_id": m.tool_call_id,
        }
        for m in conversation.messages
    ]

    # Invoke the orchestrator.
    result = await orchestrator.execute(
        user_message=message,
        conversation_history=conversation_history,
        owner_id=current_user.user_id,
    )

    # Persist orchestrator output to conversation.
    # Append assistant message.
    assistant_content = result.final_response
    conversation = await conversation_repository.append_message(
        conversation_id=conversation_id,
        owner_id=current_user.user_id,
        role="assistant",
        content=assistant_content,
        expected_version=conversation.version,
    )

    # Determine response type.
    if result.status == "pending_approval":
        response_type = "approval_required"
    elif result.status == "max_iterations_reached":
        response_type = "max_iterations_reached"
    elif result.status == "error":
        response_type = "failed"
    else:
        response_type = "completed"

    response_body: dict[str, Any] = {
        "type": response_type,
        "conversation_id": conversation_id,
        "conversation_version": conversation.version,
        "message": assistant_content,
        "status": result.status,
        "iterations": result.iterations,
    }

    if result.pending_actions:
        response_body["pending_approvals"] = [
            {
                "approval_id": pa.approval_id,
                "tool_name": pa.tool_name,
                "arguments": pa.arguments,
                "permission": pa.permission,
                "approval_requirement": pa.approval_requirement,
                "reason": pa.reason,
            }
            for pa in result.pending_actions
        ]

    if result.tool_executions:
        response_body["tool_executions"] = [
            {
                "tool_name": te.tool_name,
                "arguments": te.arguments,
                "success": te.success,
                "result_data": te.result_data,
                "error": te.error,
            }
            for te in result.tool_executions
        ]

    if result.error:
        response_body["error"] = result.error

    # Cache response for idempotency.
    if idempotency_key is not None:
        await idempotency_repository.store(
            key=idempotency_key,
            owner_id=current_user.user_id,
            request_hash=request_hash,
            response=response_body,
        )

    return response_body


@router.get(
    "/{conversation_id}",
    status_code=status.HTTP_200_OK,
    summary="Get conversation state",
    description="Return the current state of a conversation owned by the caller.",
    responses={
        200: {"description": "Conversation state"},
        401: {
            "model": ErrorResponse,
            "description": "Authentication required",
        },
        403: {
            "model": ErrorResponse,
            "description": "Not authorized to access this conversation",
        },
        404: {
            "model": ErrorResponse,
            "description": "Conversation not found",
        },
        500: {
            "model": ErrorResponse,
            "description": "Unexpected internal error",
        },
    },
)
async def get_conversation(
    *,
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_repository: Annotated[
        ConversationRepository, Depends(get_conversation_repository)
    ],
    conversation_id: Annotated[str, Path()],
) -> dict[str, Any]:
    """Get conversation state by ID."""
    conversation = await conversation_repository.get_conversation(
        conversation_id, owner_id=current_user.user_id
    )
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found or not owned by you",
        )

    return {
        "conversation_id": conversation.conversation_id,
        "owner_id": conversation.owner_id,
        "status": conversation.status.value,
        "version": conversation.version,
        "created_at": conversation.created_at.isoformat(),
        "updated_at": conversation.updated_at.isoformat(),
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "tool_calls": m.tool_calls,
                "tool_call_id": m.tool_call_id,
                "created_at": m.created_at.isoformat(),
            }
            for m in conversation.messages
        ],
    }


__all__ = ["router"]
