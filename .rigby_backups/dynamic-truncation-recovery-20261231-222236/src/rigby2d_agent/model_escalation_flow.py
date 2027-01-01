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
) -> LLMResponse:
    """Complete a request with an optional task-scoped escalation session.

    Without a session this delegates to the original client unchanged.
    With a session, only the internal escalation control tool is exposed.
    The original message history is preserved across the model switch.
    """
    if not isinstance(request, LLMRequest):
        raise TypeError("request must be an LLMRequest")
    request = replace(request, phase=phase, task_id=task_id)

    if session is None:
        return await llm_client.complete(request)

    messages = list(request.messages)
    escalation_attempted = False

    while True:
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

        if response.finish_reason == "length":
            raise ModelEscalationProtocolError(
                "Model-escalation response was truncated; "
                "no control call may be accepted"
            )

        calls = response.message.tool_calls
        if not calls:
            return response

        # Fail closed: never accept an escalation mixed with any other call.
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
