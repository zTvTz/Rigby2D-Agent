import asyncio
import json

import pytest

from rigby2d_agent.llm_client import (
    LLMMessage, LLMRequest, LLMResponse, ToolCall
)
from rigby2d_agent.model_escalation import MODEL_ESCALATION_TOOL_NAME
from rigby2d_agent.model_escalation_flow import (
    ModelEscalationProtocolError,
    complete_with_model_escalation,
)


def escalation_call(name=MODEL_ESCALATION_TOOL_NAME):
    return ToolCall(
        id="escalate-1",
        name=name,
        arguments={
            "reason": "reasoning_limit",
            "unresolved_problem": "Cannot resolve the constraint conflict.",
            "attempted_approaches": ["Checked dependency order."],
            "remaining_objective": "Produce a valid plan.",
            "context_summary": "The current task context.",
        },
    )


class FakeSession:
    def __init__(self, responses, accepted=True):
        self.responses = list(responses)
        self.accepted = accepted
        self.escalated = False
        self.requests = []
        self.escalation_args = []

    async def complete(self, request):
        self.requests.append(request)
        return self.responses.pop(0)

    def request_escalation(self, request, *, phase, task_id=None):
        self.escalation_args.append((request, phase, task_id))
        if self.accepted:
            self.escalated = True
        return self.accepted


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return self.response


def response(content=None, calls=(), finish_reason=None):
    return LLMResponse(
        message=LLMMessage(
            role="assistant",
            content=content,
            tool_calls=tuple(calls),
        ),
        finish_reason=finish_reason,
    )


def request():
    return LLMRequest(
        messages=(
            LLMMessage(role="system", content="system"),
            LLMMessage(role="user", content="original context"),
        ),
        temperature=0.1,
        max_output_tokens=100,
    )


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return self.responses.pop(0)


def test_truncated_response_recovers_without_session_and_preserves_context():
    client = SequenceClient([
        response('{"partial":', finish_reason="length"),
        response('{"ok":true}'),
    ])

    actual = asyncio.run(
        complete_with_model_escalation(
            client,
            request(),
            phase="planning",
            max_truncation_retries=2,
            truncation_recovery_instruction="Regenerate the complete JSON.",
        )
    )

    assert actual.message.content == '{"ok":true}'
    assert len(client.requests) == 2
    assert client.requests[1].messages[:2] == request().messages
    assert client.requests[1].messages[2].role == "user"
    assert client.requests[1].messages[2].content == (
        "Regenerate the complete JSON."
    )


def test_truncation_recovery_stops_after_configured_limit():
    client = SequenceClient([
        response("partial-1", finish_reason="length"),
        response("partial-2", finish_reason="length"),
        response("partial-3", finish_reason="length"),
        response('{"must_not_be_requested":true}'),
    ])

    with pytest.raises(ModelEscalationProtocolError, match="truncated"):
        asyncio.run(
            complete_with_model_escalation(
                client,
                request(),
                phase="planning",
                max_truncation_retries=2,
                truncation_recovery_instruction="Regenerate the complete JSON.",
            )
        )

    assert len(client.requests) == 3


def test_truncation_recovery_keeps_existing_escalation_state():
    session = FakeSession([
        response(calls=(escalation_call(),)),
        response("partial", finish_reason="length"),
        response('{"ok":true}'),
    ])

    actual = asyncio.run(
        complete_with_model_escalation(
            object(),
            request(),
            session=session,
            phase="planning",
            task_id="task-1",
            max_truncation_retries=2,
            truncation_recovery_instruction="Regenerate the complete JSON.",
        )
    )

    assert actual.message.content == '{"ok":true}'
    assert len(session.requests) == 3
    assert len(session.escalation_args) == 1
    assert session.requests[1].tools == ()
    assert session.requests[2].tools == ()
    assert session.requests[2].messages[-1].content == (
        "Regenerate the complete JSON."
    )


def test_truncation_recovery_requires_instruction():
    with pytest.raises(ValueError, match="instruction"):
        asyncio.run(
            complete_with_model_escalation(
                FakeClient(response("partial", finish_reason="length")),
                request(),
                phase="planning",
                max_truncation_retries=1,
            )
        )


def test_truncation_retry_count_rejects_boolean():
    with pytest.raises(ValueError, match="non-negative integer"):
        asyncio.run(
            complete_with_model_escalation(
                FakeClient(response('{"ok":true}')),
                request(),
                phase="planning",
                max_truncation_retries=True,
            )
        )


def test_without_session_preserves_original_client_path():
    expected = response('{"ok":true}')
    client = FakeClient(expected)
    actual = asyncio.run(
        complete_with_model_escalation(
            client, request(), phase="planning"
        )
    )
    assert actual is expected
    assert len(client.requests) == 1
    assert client.requests[0].tools == ()


def test_truncated_escalation_control_call_is_rejected():
    session = FakeSession([
        response(
            calls=(escalation_call(),),
            finish_reason="length",
        )
    ])

    with pytest.raises(
        ModelEscalationProtocolError,
        match="truncated",
    ):
        asyncio.run(
            complete_with_model_escalation(
                object(), request(), session=session,
                phase="planning", task_id="task-truncated",
            )
        )

    assert session.escalation_args == []
    assert len(session.requests) == 1


def test_accepted_escalation_preserves_context_and_continues():
    session = FakeSession([
        response(calls=(escalation_call(),)),
        response('{"ok":true}'),
    ])
    actual = asyncio.run(
        complete_with_model_escalation(
            object(), request(), session=session,
            phase="planning", task_id="task-1",
        )
    )
    assert actual.message.content == '{"ok":true}'
    assert len(session.requests) == 2
    assert len(session.requests[0].tools) == 1
    assert session.requests[1].tools == ()
    assert session.requests[1].messages[0].content == "system"
    assert session.requests[1].messages[1].content == "original context"
    assert session.requests[1].messages[2].tool_calls[0].id == "escalate-1"
    assert session.requests[1].messages[3].role == "tool"
    assert session.escalation_args[0][1:] == ("planning", "task-1")


def test_rejected_escalation_continues_without_reoffering_control():
    session = FakeSession([
        response(calls=(escalation_call(),)),
        response('{"ok":true}'),
    ], accepted=False)
    actual = asyncio.run(
        complete_with_model_escalation(
            object(), request(), session=session, phase="task_understanding"
        )
    )
    assert actual.message.content == '{"ok":true}'
    assert session.requests[1].tools == ()


def test_mixed_tool_call_batch_is_rejected_before_escalation():
    session = FakeSession([
        response(calls=(
            escalation_call(),
            ToolCall(
                id="ordinary-1",
                name="inspect_project",
                arguments={"path": "project"},
            ),
        ))
    ])
    with pytest.raises(ModelEscalationProtocolError, match="isolated"):
        asyncio.run(
            complete_with_model_escalation(
                object(), request(), session=session, phase="planning"
            )
        )
    assert session.escalation_args == []


def test_non_escalation_tool_call_is_rejected():
    session = FakeSession([
        response(calls=(escalation_call("inspect_project"),))
    ])
    with pytest.raises(ModelEscalationProtocolError, match="isolated"):
        asyncio.run(
            complete_with_model_escalation(
                object(), request(), session=session, phase="planning"
            )
        )
    assert session.escalation_args == []
