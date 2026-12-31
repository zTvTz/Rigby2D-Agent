import pytest

from rigby2d_agent.llm_client import LLMMessage, LLMResponse, ToolCall
from rigby2d_agent.model_escalation import MODEL_ESCALATION_TOOL_NAME
from rigby2d_agent.tool_execution_loop import ToolExecutionError, ToolExecutionLoop


READ_ONLY = {"readOnlyHint": True, "destructiveHint": False}


def retrieval():
    return {
        "selected": [{
            "name": "inspect_project",
            "description": "Inspect project.",
            "annotations": READ_ONLY,
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        }]
    }


def tool_call(call_id="call-1"):
    return ToolCall(
        id=call_id,
        name="inspect_project",
        arguments={"path": "Character.psd"},
    )


def escalation_call():
    return ToolCall(
        id="escalate-1",
        name=MODEL_ESCALATION_TOOL_NAME,
        arguments={
            "reason": "reasoning_limit",
            "unresolved_problem": "Cannot resolve the current constraint.",
            "attempted_approaches": ["Checked the dependency order."],
            "remaining_objective": "Complete the task.",
            "context_summary": "Existing task and tool context.",
        },
    )


def assistant_tool(*calls):
    return LLMResponse(
        message=LLMMessage(role="assistant", tool_calls=tuple(calls)),
        finish_reason="tool_calls",
    )


def assistant_final(content="Completed"):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content),
        finish_reason="stop",
    )


class FakeSession:
    def __init__(self, responses, accepted=True):
        self.responses = list(responses)
        self.accepted = accepted
        self.escalated = False
        self.requests = []
        self.escalation_events = []

    async def complete(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected model request")
        return self.responses.pop(0)

    def request_escalation(
        self, request, *, phase, task_id=None, before_accept=None
    ):
        self.escalation_events.append((request, phase, task_id))
        if self.accepted:
            if before_accept is not None:
                before_accept(request, phase)
            self.escalated = True
        return self.accepted


class FakeLLM:
    async def complete(self, request):
        raise AssertionError("Session should handle model completion")


class FakeMCP:
    def __init__(self):
        self.calls = []

    def get_tool(self, name):
        return {
            "name": name,
            "inputSchema": retrieval()["selected"][0]["inputSchema"],
            "annotations": READ_ONLY,
        }

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return {
            "tool": name,
            "isError": False,
            "content": [],
            "structuredContent": {"ok": True},
        }


@pytest.mark.asyncio
async def test_accepted_escalation_continues_without_counting_as_mcp():
    session = FakeSession([
        assistant_tool(escalation_call()),
        assistant_final("Cloud continuation completed."),
    ])
    mcp = FakeMCP()
    loop = ToolExecutionLoop(
        FakeLLM(), mcp, retrieval(),
        escalation_session=session, task_id="task-42",
    )

    result = await loop.run("Inspect project.", "Expert.")

    assert result.status == "model_completed"
    assert result.rounds == 2
    assert result.tool_calls == 0
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 0
    assert mcp.calls == []
    assert session.escalated is True
    assert session.escalation_events[0][1:] == ("execution", "task-42")
    assert MODEL_ESCALATION_TOOL_NAME in [
        item.name for item in session.requests[0].tools
    ]
    assert MODEL_ESCALATION_TOOL_NAME not in [
        item.name for item in session.requests[1].tools
    ]
    assert session.requests[1].messages[0].content == "Expert."
    assert session.requests[1].messages[2].tool_calls[0].id == "escalate-1"
    assert session.requests[1].messages[3].role == "tool"


@pytest.mark.asyncio
async def test_rejected_escalation_does_not_offer_control_again():
    session = FakeSession([
        assistant_tool(escalation_call()),
        assistant_final("Local continuation completed."),
    ], accepted=False)
    loop = ToolExecutionLoop(
        FakeLLM(), FakeMCP(), retrieval(),
        escalation_session=session,
    )

    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert session.escalated is False
    assert MODEL_ESCALATION_TOOL_NAME in [
        item.name for item in session.requests[0].tools
    ]
    assert MODEL_ESCALATION_TOOL_NAME not in [
        item.name for item in session.requests[1].tools
    ]


@pytest.mark.asyncio
async def test_mixed_escalation_and_mcp_batch_is_rejected_before_side_effects():
    session = FakeSession([
        assistant_tool(escalation_call(), tool_call()),
    ])
    mcp = FakeMCP()
    loop = ToolExecutionLoop(
        FakeLLM(), mcp, retrieval(),
        escalation_session=session,
    )

    with pytest.raises(ToolExecutionError, match="only call"):
        await loop.run("Inspect.", "Expert.")

    assert mcp.calls == []
    assert session.escalation_events == []


@pytest.mark.asyncio
async def test_normal_mcp_execution_still_works_with_session():
    session = FakeSession([
        assistant_tool(tool_call()),
        assistant_final("Inspection completed."),
    ])
    mcp = FakeMCP()
    loop = ToolExecutionLoop(
        FakeLLM(), mcp, retrieval(),
        escalation_session=session,
    )

    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert len(mcp.calls) == 1
    assert session.escalation_events == []
    assert len(session.requests[1].messages) == 4
    assert session.requests[1].messages[-1].role == "tool"


@pytest.mark.asyncio
async def test_escalation_persistence_callback_runs_before_acceptance():
    session = FakeSession([
        assistant_tool(escalation_call()),
        assistant_final("Cloud continuation completed."),
    ])
    callback_observations = []

    def persist_before_accept(request, phase):
        callback_observations.append(
            (phase, session.escalated, request.reason)
        )

    loop = ToolExecutionLoop(
        FakeLLM(), FakeMCP(), retrieval(),
        escalation_session=session,
        task_id="task-persist-order",
        escalation_before_accept=persist_before_accept,
    )

    result = await loop.run("Inspect project.", "Expert.")

    assert result.status == "model_completed"
    assert callback_observations == [
        ("execution", False, "reasoning_limit")
    ]
    assert session.escalated is True
    assert len(session.requests) == 2


@pytest.mark.asyncio
async def test_escalation_persistence_failure_prevents_acceptance():
    session = FakeSession([
        assistant_tool(escalation_call()),
        assistant_final("This response must not be requested."),
    ])

    def fail_persistence(request, phase):
        raise OSError("persistence unavailable")

    loop = ToolExecutionLoop(
        FakeLLM(), FakeMCP(), retrieval(),
        escalation_session=session,
        task_id="task-persist-failure",
        escalation_before_accept=fail_persistence,
    )

    with pytest.raises(ToolExecutionError, match="persistence unavailable"):
        await loop.run("Inspect project.", "Expert.")

    assert session.escalated is False
    assert len(session.requests) == 1
    assert len(session.escalation_events) == 1
