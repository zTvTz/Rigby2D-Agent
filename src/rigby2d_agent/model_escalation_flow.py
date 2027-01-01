from __future__ import annotations

import json
from dataclasses import replace

from .llm_client import LLMMessage, LLMRequest, LLMResponse
from .model_escalation import (
    MODEL_ESCALATION_TOOL_NAME,
    ModelEscalationRequest,
    model_escalation_tool_spec,
)


class ModelEscalationProtocolError(RuntimeError):
    """Raised when a model violates the internal escalation protocol."""


async def complete_with_model_escalation(
    llm_client,
    request: LLMRequest,
    *,
    session=None,
    phase: str,
    task_id: str | None = None,
    max_truncation_retries: int = 0,
    truncation_recovery_instruction: str | None = None,
) -> LLMResponse:
    """Complete a request with optional escalation and bounded truncation recovery."""
    if not isinstance(request, LLMRequest):
        raise TypeError("request must be an LLMRequest")

    if (
        isinstance(max_truncation_retries, bool)
        or not isinstance(max_truncation_retries, int)
        or max_truncation_retries < 0
    ):
        raise ValueError("max_truncation_retries must be a non-negative integer")

    if max_truncation_retries > 0 and (
        not isinstance(truncation_recovery_instruction, str)
        or not truncation_recovery_instruction.strip()
    ):
        raise ValueError(
            "truncation_recovery_instruction must be a non-empty string "
            "when truncation recovery is enabled"
        )

    request = replace(request, phase=phase, task_id=task_id)
    messages = list(request.messages)
    escalation_attempted = False
    recovery_attempts = 0

    while True:
        if session is None:
            current = replace(request, messages=tuple(messages))
            response = await llm_client.complete(current)
        else:
            tools = (
                ()
                if (
                    escalation_attempted
                    or session.escalated
                    or request.response_format is not None
                )
                else (model_escalation_tool_spec(),)
            )
            current = LLMRequest(
                messages=tuple(messages),
                tools=tools,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                response_format=request.response_format,
                phase=request.phase,
                task_id=request.task_id,
            )
            response = await session.complete(current)

        if not isinstance(response, LLMResponse):
            return response

        # Never accept control calls or partial structured output from a
        # response that the provider reports as truncated.
        if response.finish_reason == "length":
            if recovery_attempts >= max_truncation_retries:
                raise ModelEscalationProtocolError(
                    "Model response remained truncated after "
                    f"{recovery_attempts} recovery attempts"
                )

            recovery_attempts += 1
            messages.append(
                LLMMessage(
                    role="user",
                    content=truncation_recovery_instruction,
                )
            )
            continue

        if session is None:
            return response

        calls = response.message.tool_calls
        if not calls:
            return response

        if (
            len(calls) != 1
            or calls[0].name != MODEL_ESCALATION_TOOL_NAME
        ):
            raise ModelEscalationProtocolError(
                "Only one isolated model-escalation control call is allowed"
            )

        if escalation_attempted:
            raise ModelEscalationProtocolError(
                "Only one escalation request is allowed per phase request"
            )

        call = calls[0]
        escalation = ModelEscalationRequest.from_tool_call(call)
        accepted = session.request_escalation(
            escalation,
            phase=phase,
            task_id=task_id,
        )

        messages.append(response.message)
        messages.append(
            LLMMessage(
                role="tool",
                tool_call_id=call.id,
                content=json.dumps(
                    {
                        "status": "accepted" if accepted else "rejected",
                        "continue": True,
                    },
                    separators=(",", ":"),
                ),
            )
        )
        escalation_attempted = True
