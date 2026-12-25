"""Chat API routes for authenticated agent conversations."""

from __future__ import annotations

import json
import logging
import traceback
from typing import Annotated, Any, cast
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Path, status

from app.agent.models import AgentResult
from app.agent.orchestrator import AgentOrchestrator
from app.api.dependencies import (
    get_agent_orchestrator,
    get_approval_service,
    get_conversation_repository,
    get_deferred_execution_service,
    get_execution_coordinator,
    get_idempotency_repository,
)
from app.api.schemas import ErrorResponse
from app.approval.deferred_service import DeferredExecutionService
from app.approval.execution import ExecutionCoordinator
from app.approval.service import ApprovalService
from app.auth.dependency import get_current_user
from app.auth.models import User
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConfirmedNoSideEffectError,
    ReconciliationRequiredError,
)
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.idempotency_repository import (
    IdempotencyRepository,
    compute_request_hash,
)
from app.database.exceptions import PersistenceError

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
    deferred_execution_service: Annotated[
        DeferredExecutionService, Depends(get_deferred_execution_service)
    ],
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
            deferred_execution_service=deferred_execution_service,
            body=body,
            idempotency_key=idempotency_key,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Unhandled error in chat endpoint (exception_type=%s)\n"
            "Traceback (most recent call last):\n%s",
            type(exc).__name__,
            "".join(traceback.format_tb(exc.__traceback__)),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat request could not be completed",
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
    deferred_execution_service: Annotated[
        DeferredExecutionService, Depends(get_deferred_execution_service)
    ],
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
    conversation = None

    # Validate conversation existence and ownership BEFORE claiming the
    # idempotency key when a conversation_id is supplied. This is a
    # pre-execution check: if the conversation does not exist or is not
    # owned by the caller, no external side effects have occurred and no
    # idempotency key should be claimed. Performing this validation first
    # ensures a 404 cannot leave a key stuck IN_PROGRESS.
    #
    # When no conversation_id is supplied, creation is deferred until after
    # the idempotency key is claimed, so that the request hash (which uses
    # the body's conversation_id, possibly None) stays stable across retries
    # and a failed conversation creation can transition the key to FAILED.
    if conversation_id is not None:
        conversation = await conversation_repository.get_conversation(
            conversation_id, owner_id=current_user.user_id
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found or not owned by you",
            )

    # Idempotency: check if this exact request was already processed.
    key_claimed = False
    is_retry = False
    if idempotency_key is not None:
        request_hash = compute_request_hash(
            "POST", "/api/v1/chat", {"message": message, "conversation_id": conversation_id}
        )

        # Check if any record exists for this key (regardless of request_hash).
        # Same key with a different payload must be rejected with 409.
        existing = await idempotency_repository.get_by_key_and_owner(
            idempotency_key, current_user.user_id
        )
        if existing is not None:
            existing_hash = existing.get("request_hash")
            existing_status = existing.get("status")
            existing_error_message = existing.get("error_message")
            existing_response = existing.get("response_json")
            if existing_hash == request_hash and existing_status == "completed":
                # Same key + same payload + completed → replay cached response.
                assert (
                    existing_response is not None
                ), "Completed idempotency record must have a response payload"
                return cast(dict[str, Any], existing_response)
            if (
                existing_hash == request_hash
                and existing_status == "failed"
                and existing_error_message == "confirmed_no_side_effect"
            ):
                # Same key + same payload + confirmed no-side-effect failure
                # → reclaim for safe retry. The previous attempt is known to
                # have produced no side effects.
                reclaimed = await idempotency_repository.reclaim_failed(
                    idempotency_key, current_user.user_id, request_hash
                )
                if reclaimed:
                    # Key is now IN_PROGRESS and owned by this caller.
                    # Skip the claim() below and proceed to execute.
                    key_claimed = True
                    is_retry = True
                else:
                    # Another worker reclaimed it first; re-check for a
                    # completed cached response.
                    existing = await idempotency_repository.get_by_key_and_owner(
                        idempotency_key, current_user.user_id
                    )
                    if (
                        existing
                        and existing.get("request_hash") == request_hash
                        and existing.get("status") == "completed"
                    ):
                        existing_response = existing.get("response_json")
                        assert (
                            existing_response is not None
                        ), "Completed idempotency record must have a response payload"
                        return cast(dict[str, Any], existing_response)
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Request already in progress",
                    )
            # Same key + different payload, ambiguous failure, or in progress → HTTP 409.
            if not key_claimed:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency key already in use with different payload or in progress",
                )

        if not key_claimed:
            # Atomically claim the key before executing the orchestrator.
            # This prevents concurrent duplicate execution of the same key.
            claimed = await idempotency_repository.claim(
                idempotency_key, current_user.user_id, request_hash
            )
            if not claimed:
                # Another request won the claim between our check and claim.
                # Re-check to see if we can return a cached response.
                existing = await idempotency_repository.get_by_key_and_owner(
                    idempotency_key, current_user.user_id
                )
                if (
                    existing
                    and existing.get("request_hash") == request_hash
                    and existing.get("status") == "completed"
                ):
                    existing_response = existing.get("response_json")
                    assert (
                        existing_response is not None
                    ), "Completed idempotency record must have a response payload"
                    return cast(dict[str, Any], existing_response)
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Request already in progress",
                )
            key_claimed = True

    try:
        # Create a conversation if none was supplied. This happens after the
        # idempotency key has been claimed so that a creation failure can
        # transition the key to FAILED instead of leaving it IN_PROGRESS.
        if conversation is None:
            conversation = await conversation_repository.create_conversation(
                owner_id=current_user.user_id
            )
            conversation_id = conversation.conversation_id

        # Append user message to conversation. On a retry (reclaimed after a
        # confirmed-no-side-effect failure), the user message was already
        # appended in the first attempt, so skip re-appending it to avoid
        # duplicate conversation messages.
        if is_retry and conversation.messages:
            last = conversation.messages[-1]
            if last.role == "user" and last.content == message:
                pass  # User message already present from the first attempt.
            else:
                conversation = await conversation_repository.append_message(
                    conversation_id=conversation_id,
                    owner_id=current_user.user_id,
                    role="user",
                    content=message,
                    expected_version=conversation.version,
                )
        else:
            conversation = await conversation_repository.append_message(
                conversation_id=conversation_id,
                owner_id=current_user.user_id,
                role="user",
                content=message,
                expected_version=conversation.version,
            )

        # Resume eligible deferred READ + NONE calls from previous batches.
        # Deferred calls execute only after their associated approval batch
        # reaches terminal success (all approved + completed). Fail closed.
        deferred_execution_results: list[dict[str, Any]] = []
        if conversation.deferred_calls:
            (
                _,
                deferred_execution_results,
            ) = await deferred_execution_service.resume_eligible_deferred_calls(
                conversation_id=conversation_id,
                owner_id=current_user.user_id,
            )

        # Append tool result messages for successfully executed deferred calls.
        for exec_result in deferred_execution_results:
            conversation = await conversation_repository.append_message(
                conversation_id=conversation_id,
                owner_id=current_user.user_id,
                role="tool",
                tool_call_id=exec_result["tool_call_id"],
                content=json.dumps(
                    {
                        "success": exec_result["success"],
                        "data": exec_result["data"],
                        "error": exec_result["error"],
                        "tool_name": exec_result["tool_name"],
                        "deferred_executed": exec_result["deferred_executed"],
                    }
                ),
                expected_version=conversation.version,
            )

        # Generate a batch ID for correlating deferred calls with approvals
        # from this request's LLM tool-call batch.
        batch_id = uuid4().hex[:16]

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

        # Invoke the orchestrator with the batch ID for deferred-call correlation.
        result: AgentResult = await orchestrator.execute(
            user_message=message,
            conversation_history=conversation_history,
            owner_id=current_user.user_id,
            batch_id=batch_id,
        )
    except ReconciliationRequiredError:
        # Ambiguous external write: mark idempotency key as failed with a
        # reconciliation-required error message. The key remains blocked from
        # replay until manual reconciliation; it is NOT safely retryable.
        if idempotency_key is not None:
            await idempotency_repository.fail(
                idempotency_key, current_user.user_id, request_hash,
                error_message="reconciliation_required",
            )
        raise
    except ConfirmedNoSideEffectError:
        # Confirmed pre-execution failure: no side effects occurred, so the
        # key can be reclaimed for safe retry on a subsequent request.
        if idempotency_key is not None:
            await idempotency_repository.fail(
                idempotency_key, current_user.user_id, request_hash,
                error_message="confirmed_no_side_effect",
            )
        raise
    except HTTPException:
        # Authentication, validation, and conflict errors raised before or
        # during orchestration must not poison the idempotency key. Re-raise
        # without marking the key as failed.
        raise
    except Exception as exc:
        # Unexpected exception after the key was claimed: mark as failed with
        # the exception type as the error message. This prevents the record
        # from remaining permanently in_progress. The outcome is ambiguous
        # (side effects may or may not have occurred), so the record remains
        # blocked from replay.
        if idempotency_key is not None:
            await idempotency_repository.fail(
                idempotency_key, current_user.user_id, request_hash,
                error_message=f"unexpected:{type(exc).__name__}",
            )
        raise

    try:
        # Persist newly generated deferred calls from the orchestrator.
        if result.deferred_calls:
            conversation = await conversation_repository.update_deferred_calls(
                conversation_id=conversation_id,
                owner_id=current_user.user_id,
                deferred_calls=result.deferred_calls,
                expected_version=conversation.version,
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

        # Mark idempotency key as completed with the response.
        if idempotency_key is not None:
            await idempotency_repository.complete(
                key=idempotency_key,
                owner_id=current_user.user_id,
                request_hash=request_hash,
                response=response_body,
            )
    except Exception as exc:
        # Post-orchestration persistence failure: the orchestrator succeeded
        # and external side effects may have occurred (deferred calls,
        # conversation messages). Mark the key as ambiguous so it is NOT
        # silently retried. Leave the conversation as-is; partial state is
        # safer than duplicating side effects on retry.
        if idempotency_key is not None:
            try:
                await idempotency_repository.fail(
                    idempotency_key,
                    current_user.user_id,
                    request_hash,
                    error_message=f"unexpected:{type(exc).__name__}",
                )
            except PersistenceError:
                # Key may no longer be in_progress; leave as-is.
                pass
        raise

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
