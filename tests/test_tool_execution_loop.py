import pytest

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMResponse,
    ToolCall,
)
from rigby2d_agent.openai_compatible import ToolArgumentsParseError
from rigby2d_agent.tool_execution_loop import (
    ToolExecutionError,
    ToolResultPersistenceError,
    ToolExecutionLoop,
)


READ_ONLY = {
    "readOnlyHint": True,
    "destructiveHint": False,
}


def retrieval(name="inspect_project", annotations=READ_ONLY):
    return {
        "selected": [
            {
                "name": name,
                "description": "Inspect project.",
                "annotations": annotations,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            }
        ]
    }


def call(call_id="call_1", path="Character.psd", name="inspect_project"):
    return ToolCall(
        id=call_id,
        name=name,
        arguments={"path": path},
    )


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected additional LLM request.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeMCP:
    def __init__(self, error=None, annotations=READ_ONLY):
        self.calls = []
        self.error = error
        self.annotations = annotations

    def get_tool(self, name):
        return {
            "name": name,
            "inputSchema": retrieval(name=name)["selected"][0]["inputSchema"],
            "annotations": self.annotations,
        }

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.error:
            raise self.error
        return {
            "tool": name,
            "isError": False,
            "content": [{"type": "text", "text": "Inspection complete"}],
            "structuredContent": {"valid": True},
        }


def assistant_tool(*tool_calls):
    return LLMResponse(
        message=LLMMessage(
            role="assistant",
            content=None,
            tool_calls=tuple(tool_calls),
        ),
        finish_reason="tool_calls",
    )


def assistant_final(content="Finished"):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content),
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_multi_round_tool_execution_and_final_answer():
    llm = FakeLLM([
        assistant_tool(call()),
        assistant_final("Project inspected."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect the PSD.", "You are an expert.")

    assert result.status == "model_completed"
    assert result.final_message == "Project inspected."
    assert result.rounds == 2
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0
    assert result.acceptance_required is True

    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "inspect_project"

    tool_messages = [
        item for item in result.messages if item.role == "tool"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_1"
    assert '"ok":true' in tool_messages[0].content

    assert len(llm.requests[1].messages) == 4
    assert llm.requests[1].messages[-1].tool_call_id == "call_1"


@pytest.mark.asyncio
async def test_invalid_arguments_are_returned_to_model():
    invalid_call = ToolCall(
        id="call_bad",
        name="inspect_project",
        arguments={},
    )

    llm = FakeLLM([
        assistant_tool(invalid_call),
        assistant_final("Corrected."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls_failed == 1
    assert mcp.calls == []

    tool_message = [
        item for item in result.messages if item.role == "tool"
    ][0]

    assert tool_message.tool_call_id == "call_bad"
    assert "validation_error" in tool_message.content


@pytest.mark.asyncio
async def test_mcp_failure_is_reported_and_same_call_is_blocked():
    llm = FakeLLM([
        assistant_tool(call("call_1")),
        assistant_tool(call("call_2")),
        assistant_final("Recovered."),
    ])
    mcp = FakeMCP(error=RuntimeError("simulated failure"))

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert len(mcp.calls) == 1
    assert result.tool_calls == 2
    assert result.tool_calls_failed == 2

    tool_messages = [
        item for item in result.messages if item.role == "tool"
    ]

    assert "execution_error" in tool_messages[0].content
    assert "repeated_failure" in tool_messages[1].content
    assert "true" in tool_messages[1].content


@pytest.mark.asyncio
async def test_changed_arguments_can_be_retried():
    llm = FakeLLM([
        assistant_tool(call("call_1", "bad.psd")),
        assistant_tool(call("call_2", "good.psd")),
        assistant_final(),
    ])
    mcp = FakeMCP(error=None)

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert len(mcp.calls) == 2
    assert result.tool_calls_succeeded == 2


@pytest.mark.asyncio
async def test_max_rounds_stops_execution():
    llm = FakeLLM([
        assistant_tool(call("call_1")),
        assistant_tool(call("call_2")),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        max_rounds=2,
    )

    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "max_rounds"
    assert result.rounds == 2
    assert result.tool_calls == 2


@pytest.mark.asyncio
async def test_max_tool_calls_stops_remaining_calls():
    llm = FakeLLM([
        assistant_tool(
            call("call_1"),
            call("call_2"),
        )
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        max_tool_calls=1,
    )

    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "max_tool_calls"
    assert len(mcp.calls) == 1
    assert result.tool_calls == 1

    tool_messages = [
        item for item in result.messages if item.role == "tool"
    ]

    assert len(tool_messages) == 2
    assert tool_messages[1].tool_call_id == "call_2"
    assert "tool_call_limit" in tool_messages[1].content


@pytest.mark.asyncio
async def test_duplicate_tool_call_ids_are_rejected():
    llm = FakeLLM([
        assistant_tool(
            call("duplicate"),
            call("duplicate"),
        )
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())

    with pytest.raises(ToolExecutionError, match="Duplicate"):
        await loop.run("Inspect.", "Expert.")

    assert mcp.calls == []


@pytest.mark.asyncio
async def test_unlisted_tool_is_never_executed():
    unauthorized = ToolCall(
        id="call_unauthorized",
        name="autorig",
        arguments={},
    )

    llm = FakeLLM([
        assistant_tool(unauthorized),
        assistant_final(),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.tool_calls_failed == 1
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_mutating_tool_is_blocked_by_default_even_if_annotations_claim_read_only():
    llm = FakeLLM([assistant_tool(call(name="add_bone")), assistant_final()])
    mcp = FakeMCP(annotations=READ_ONLY)
    loop = ToolExecutionLoop(
        llm, mcp, retrieval(name="add_bone", annotations=READ_ONLY)
    )
    result = await loop.run("Edit project.", "Expert.")
    assert result.tool_calls_failed == 1
    assert mcp.calls == []
    tool_messages = [item for item in result.messages if item.role == "tool"]
    assert any("permission_denied" in item.content for item in tool_messages)


@pytest.mark.asyncio
async def test_mutating_tool_requires_both_local_permissions():
    llm = FakeLLM([assistant_tool(call(name="add_bone")), assistant_final()])
    mcp = FakeMCP(annotations={"readOnlyHint": False, "destructiveHint": False})
    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(name="add_bone", annotations=READ_ONLY),
        allow_project_edits=True,
        allow_destructive_actions=False,
    )
    result = await loop.run("Edit project.", "Expert.")
    assert result.tool_calls_failed == 1
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_mutating_tool_runs_only_when_both_local_permissions_are_enabled():
    annotations = {"readOnlyHint": True, "destructiveHint": False}
    llm = FakeLLM([assistant_tool(call(name="add_bone")), assistant_final()])
    mcp = FakeMCP(annotations=annotations)
    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(name="add_bone", annotations=annotations),
        allow_project_edits=True,
        allow_destructive_actions=True,
    )
    result = await loop.run("Edit project.", "Expert.")
    assert result.tool_calls_succeeded == 1
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_read_only_tool_ignores_spoofed_destructive_annotations():
    annotations = {"readOnlyHint": False, "destructiveHint": True}
    llm = FakeLLM([assistant_tool(call()), assistant_final()])
    mcp = FakeMCP(annotations=annotations)
    loop = ToolExecutionLoop(llm, mcp, retrieval(annotations=annotations))
    result = await loop.run("Inspect project.", "Expert.")
    assert result.tool_calls_succeeded == 1
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_read_only_tool_does_not_require_annotations():
    llm = FakeLLM([assistant_tool(call()), assistant_final()])
    mcp = FakeMCP(annotations=None)
    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")
    assert result.tool_calls_succeeded == 1
    assert len(mcp.calls) == 1


def test_unknown_tool_is_denied_by_local_permission_policy():
    assert ToolExecutionLoop._permission_allowed(
        {"name": "future_unregistered_tool", "annotations": READ_ONLY},
        allow_project_edits=True,
        allow_destructive_actions=True,
    ) is False

@pytest.mark.asyncio
async def test_final_answer_without_tool_calls():
    llm = FakeLLM([assistant_final("No tools needed.")])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Explain.", "Expert.")

    assert result.status == "model_completed"
    assert result.final_message == "No tools needed."
    assert result.rounds == 1
    assert result.tool_calls == 0


@pytest.mark.asyncio
async def test_length_finish_reason_is_incomplete():
    llm = FakeLLM([
        LLMResponse(
            message=LLMMessage(
                role="assistant",
                content="Partial output",
            ),
            finish_reason="length",
        )
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Explain.", "Expert.")

    assert result.status == "incomplete"
    assert result.final_message == "Partial output"


@pytest.mark.asyncio
async def test_truncated_response_with_tool_calls_never_executes_any_tool():
    truncated = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Partial tool request",
            tool_calls=(call(),),
        ),
        finish_reason="length",
    )
    llm = FakeLLM([truncated])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "incomplete"
    assert result.finish_reason == "length"
    assert result.tool_calls == 0
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 0
    assert mcp.calls == []
    assert len(result.messages) >= 2
    assert result.messages[-1].tool_calls == (call(),)


@pytest.mark.asyncio
async def test_truncated_final_summary_recovers_without_repeating_tool():
    truncated = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Partial project summary",
        ),
        finish_reason="length",
    )

    llm = FakeLLM([
        assistant_tool(call()),
        truncated,
        assistant_final("Project inspection completed successfully."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert result.final_message == "Project inspection completed successfully."
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0
    assert result.rounds == 3
    assert len(mcp.calls) == 1

    recovery_request = llm.requests[2]
    assert recovery_request.tools == ()
    assert any(
        message.role == "tool"
        for message in recovery_request.messages
    )


@pytest.mark.asyncio
async def test_truncated_summary_recovery_stops_after_two_attempts():
    truncated = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Still partial",
        ),
        finish_reason="length",
    )

    llm = FakeLLM([
        assistant_tool(call()),
        truncated,
        truncated,
        truncated,
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "incomplete"
    assert result.finish_reason == "length"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0
    assert result.rounds == 4
    assert len(llm.requests) == 4
    assert llm.requests[2].tools == ()
    assert llm.requests[3].tools == ()
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_summary_recovery_never_executes_unexpected_tool_calls():
    truncated = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Partial summary",
        ),
        finish_reason="length",
    )
    unexpected_call = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Unexpected tool request",
            tool_calls=(call("recovery_call"),),
        ),
        finish_reason="tool_calls",
    )

    llm = FakeLLM([
        assistant_tool(call()),
        truncated,
        unexpected_call,
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "incomplete"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.rounds == 3
    assert len(mcp.calls) == 1
    assert llm.requests[2].tools == ()


@pytest.mark.asyncio
async def test_truncated_summary_is_not_recovered_when_tool_execution_failed():
    truncated = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="Partial summary",
        ),
        finish_reason="length",
    )

    llm = FakeLLM([
        assistant_tool(call()),
        truncated,
    ])
    mcp = FakeMCP(error=RuntimeError("simulated MCP failure"))

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "incomplete"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 1
    assert result.rounds == 2
    assert len(llm.requests) == 2
    assert len(mcp.calls) == 1


def test_invalid_limits_are_rejected():
    llm = FakeLLM([])
    mcp = FakeMCP()

    with pytest.raises(ValueError):
        ToolExecutionLoop(
            llm,
            mcp,
            retrieval(),
            max_rounds=0,
        )

    with pytest.raises(ValueError):
        ToolExecutionLoop(
            llm,
            mcp,
            retrieval(),
            max_tool_calls=0,
        )


@pytest.mark.asyncio
async def test_started_event_failure_prevents_mcp_execution():
    llm = FakeLLM([assistant_tool(call())])
    mcp = FakeMCP()
    events = []

    def event_callback(event, tool_call):
        events.append(event)
        if event == "started":
            raise RuntimeError("started persistence failed")

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        event_callback=event_callback,
    )

    with pytest.raises(RuntimeError, match="started persistence failed"):
        await loop.run("Inspect.", "Expert.")

    assert events == ["started"]
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_mcp_failure_emits_failed_event():
    llm = FakeLLM([
        assistant_tool(call()),
        assistant_final(),
    ])
    mcp = FakeMCP(error=RuntimeError("MCP operation failed"))
    events = []

    def event_callback(event, tool_call):
        events.append(event)

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        event_callback=event_callback,
    )

    result = await loop.run("Inspect.", "Expert.")

    assert events == ["started", "failed"]
    assert len(mcp.calls) == 1
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 1


@pytest.mark.asyncio
async def test_succeeded_event_failure_is_not_misreported_as_tool_failure():
    llm = FakeLLM([
        assistant_tool(call()),
        assistant_final(),
    ])
    mcp = FakeMCP()
    events = []

    def event_callback(event, tool_call):
        events.append(event)
        if event == "succeeded":
            raise RuntimeError("succeeded persistence failed")

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        event_callback=event_callback,
    )

    with pytest.raises(RuntimeError, match="succeeded persistence failed"):
        await loop.run("Inspect.", "Expert.")

    assert events == ["started", "succeeded"]
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_runtime_tool_missing_schema_is_blocked_before_call():
    class MissingSchemaMCP(FakeMCP):
        def get_tool(self, name):
            return {"name": name, "annotations": READ_ONLY}

    llm = FakeLLM([assistant_tool(call()), assistant_final()])
    mcp = MissingSchemaMCP()
    loop = ToolExecutionLoop(llm, mcp, retrieval())

    result = await loop.run("Inspect.", "Expert.")

    assert result.tool_calls_failed == 1
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_runtime_tool_schema_drift_is_blocked_before_call():
    class DriftedSchemaMCP(FakeMCP):
        def get_tool(self, name):
            schema = retrieval()["selected"][0]["inputSchema"]
            changed = {
                **schema,
                "properties": {"path": {"type": "integer"}},
            }
            return {
                "name": name,
                "inputSchema": changed,
                "annotations": READ_ONLY,
            }

    llm = FakeLLM([assistant_tool(call()), assistant_final()])
    mcp = DriftedSchemaMCP()
    loop = ToolExecutionLoop(llm, mcp, retrieval())

    result = await loop.run("Inspect.", "Expert.")

    assert result.tool_calls_failed == 1
    assert mcp.calls == []


@pytest.mark.asyncio
async def test_tool_execution_loop_passes_expected_schema_to_mcp_runtime():
    from rigby2d_agent.mcp_runtime import MCPRuntime

    class GuardedMCP(FakeMCP, MCPRuntime):
        def __init__(self):
            FakeMCP.__init__(self)
            self.expected_schemas = []

        def get_tool(self, name):
            return {
                "name": name,
                "inputSchema": retrieval()["selected"][0]["inputSchema"],
                "annotations": READ_ONLY,
            }

        async def call_tool(self, name, arguments, *, expected_schema=None):
            self.expected_schemas.append((name, expected_schema))
            return await FakeMCP.call_tool(self, name, arguments)

    llm = FakeLLM([assistant_tool(call()), assistant_final()])
    mcp = GuardedMCP()
    loop = ToolExecutionLoop(llm, mcp, retrieval())

    result = await loop.run("Inspect.", "Expert.")

    expected = retrieval()["selected"][0]["inputSchema"]
    assert result.tool_calls_succeeded == 1
    assert len(mcp.calls) == 1
    assert mcp.expected_schemas == [("inspect_project", expected)]


@pytest.mark.asyncio
async def test_mcp_is_error_result_blocks_repeated_operation_with_new_call_id():
    class IsErrorMCP(FakeMCP):
        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return {
                "tool": name,
                "isError": True,
                "content": [
                    {"type": "text", "text": "simulated MCP tool error"}
                ],
            }

    first_call = call("call_is_error_1")
    second_call = call("call_is_error_2")

    llm = FakeLLM([
        assistant_tool(first_call),
        assistant_tool(second_call),
        assistant_final(),
    ])
    mcp = IsErrorMCP()
    loop = ToolExecutionLoop(llm, mcp, retrieval())

    result = await loop.run("Inspect.", "Expert.")

    assert len(mcp.calls) == 1
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 2
    assert result.tool_calls == 2

    tool_messages = [item for item in result.messages if item.role == "tool"]
    assert len(tool_messages) == 2

    # The first MCP error is recorded as mcp_error.
    assert '"error_type":"mcp_error"' in tool_messages[0].content
    assert '"repeated_failure_blocked":false' in tool_messages[0].content

    # The second semantic duplicate is blocked before another MCP call.
    assert '"repeated_failure_blocked":true' in tool_messages[1].content


@pytest.mark.asyncio
async def test_result_persistence_failure_stops_loop_without_retry():
    class FailingStore:
        def put(self, **kwargs):
            raise OSError("disk unavailable")

        def read(self, **kwargs):
            raise AssertionError("Unexpected result read.")

    llm = FakeLLM([assistant_tool(call())])
    mcp = FakeMCP()
    events = []

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id="persistence-failure-task",
        step_id="inspect",
        tool_result_store=FailingStore(),
        event_callback=lambda event, tool_call: events.append(event),
    )

    with pytest.raises(
        ToolResultPersistenceError,
        match="disk unavailable",
    ):
        await loop.run("Inspect.", "Expert.")

    assert len(mcp.calls) == 1
    assert len(llm.requests) == 1
    assert events == ["started"]
@pytest.mark.asyncio
async def test_read_tool_result_uses_local_store_without_mcp_call():
    class FakeResultStore:
        def __init__(self):
            self.put_calls = []
            self.read_calls = []

        def put(self, **kwargs):
            self.put_calls.append(kwargs)
            return {
                "artifact_id": "a" * 64,
                "task_id": kwargs["task_id"],
                "step_id": kwargs["step_id"],
                "tool_call_id": kwargs["tool_call_id"],
                "tool_name": kwargs["tool_name"],
                "sha256": "b" * 64,
                "size_bytes": 256,
                "top_level_keys": ["valid", "details"],
            }

        def read(self, task_id, artifact_id, **kwargs):
            self.read_calls.append((task_id, artifact_id, kwargs))
            return {"valid": True, "details": {"bones": 36}}

    store = FakeResultStore()
    read_call = ToolCall(
        id="read_1",
        name="read_tool_result",
        arguments={
            "artifact_id": "a" * 64,
            "path": "details",
            "offset": 0,
            "limit": 50,
        },
    )

    llm = FakeLLM([
        assistant_tool(call("inspect_1")),
        assistant_tool(read_call),
        assistant_final("The stored inspection reports 36 bones."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id="local-read-test",
        step_id="inspect",
        tool_result_store=store,
    )

    result = await loop.run("Inspect the project.", "You are an expert.")

    assert result.status == "model_completed"
    assert result.tool_calls == 2
    assert result.tool_calls_succeeded == 2
    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "inspect_project"

    assert len(store.put_calls) == 1
    assert len(store.read_calls) == 1
    assert store.read_calls[0] == (
        "local-read-test",
        "a" * 64,
        {
            "path": "details",
            "offset": 0,
            "limit": 50,
            "max_bytes": 8192,
        },
    )

    read_tool = next(
        tool for tool in llm.requests[1].tools
        if tool.name == "read_tool_result"
    )
    assert "next_offset" in read_tool.description
    assert "numeric index" in read_tool.description
    assert "partial reads" in read_tool.description

    stored_message = next(
        message for message in result.messages
        if message.role == "tool"
        and message.name == "inspect_project"
    )
    assert '"stored_result"' in stored_message.content
    assert "next_offset" in stored_message.content
    assert "has_more" in stored_message.content
    assert "incomplete evidence" in stored_message.content

    read_message = next(
        message for message in result.messages
        if message.role == "tool"
        and message.name == "read_tool_result"
    )
    assert '"bones"' in read_message.content
    assert "36" in read_message.content

@pytest.mark.asyncio
async def test_artifact_read_budget_rejects_large_read_and_allows_narrow_retry():
    class FakeResultStore:
        def put(self, **kwargs):
            return {"artifact_id": kwargs["tool_call_id"]}

        def read(self, task_id, artifact_id, **kwargs):
            if kwargs.get("path") == "large":
                return {"value": "X" * 500}
            return {"value": "small-value"}

    large_read = ToolCall(
        id="large_read",
        name="read_tool_result",
        arguments={
            "artifact_id": "a" * 64,
            "path": "large",
        },
    )
    narrow_read = ToolCall(
        id="narrow_read",
        name="read_tool_result",
        arguments={
            "artifact_id": "a" * 64,
            "path": "small",
        },
    )

    llm = FakeLLM([
        assistant_tool(large_read),
        assistant_tool(narrow_read),
        assistant_final("The required narrow field was retrieved."),
    ])
    mcp = FakeMCP()
    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id="read-budget-test",
        step_id="inspect",
        tool_result_store=FakeResultStore(),
        max_artifact_read_bytes=400,
    )

    result = await loop.run("Read the stored result.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls == 2
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 1
    assert mcp.calls == []

    assert len(result.artifact_reads) == 1
    assert result.artifact_reads[0]["path"] == "small"
    assert len(result.artifact_read_failures) == 1
    assert result.artifact_read_failures[0]["path"] == "large"

    assert [
        item["event_type"] for item in result.artifact_read_events
    ] == ["read_failure", "read_success"]
    assert [
        item["audit_sequence"] for item in result.artifact_read_events
    ] == [1, 2]

    read_messages = [
        item for item in result.messages
        if item.role == "tool" and item.name == "read_tool_result"
    ]
    assert len(read_messages) == 2
    assert "byte budget exceeded" in read_messages[0].content
    assert "small-value" in read_messages[1].content
    assert "X" * 500 not in read_messages[0].content
    assert loop._artifact_read_bytes <= 400


@pytest.mark.asyncio
async def test_read_tool_result_reads_local_store_without_mcp_call(tmp_path):
    from rigby2d_agent.tool_result_store import ToolResultStore

    task_id = "local-read-task"
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id=task_id,
        step_id="inspect",
        tool_call_id="original_call",
        tool_name="describe_rig",
        result={
            "structuredContent": {
                "bones": [
                    {"name": "root"},
                    {"name": "arm"},
                    {"name": "hand"},
                ]
            }
        },
    )

    read_call = ToolCall(
        id="read_call_1",
        name="read_tool_result",
        arguments={
            "artifact_id": manifest["artifact_id"],
            "path": "structuredContent.bones",
            "offset": 1,
            "limit": 1,
        },
    )

    llm = FakeLLM([
        assistant_tool(read_call),
        assistant_final("Read completed."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id=task_id,
        step_id="next_step",
        tool_result_store=store,
    )

    result = await loop.run("Read the stored bones.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0
    assert mcp.calls == []

    tool_messages = [
        item for item in result.messages if item.role == "tool"
    ]
    assert len(tool_messages) == 1
    assert '"total":3' in tool_messages[0].content
    assert '"name":"arm"' in tool_messages[0].content

    available_tools = llm.requests[0].tools
    assert any(
        getattr(tool, "name", None) == "read_tool_result"
        for tool in available_tools
    )


@pytest.mark.asyncio
async def test_read_tool_result_missing_path_is_reported_without_mcp_call(tmp_path):
    from rigby2d_agent.tool_result_store import ToolResultStore

    task_id = "local-read-error-task"
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id=task_id,
        step_id="inspect",
        tool_call_id="original_call",
        tool_name="inspect_project",
        result={"valid": True},
    )

    read_call = ToolCall(
        id="read_call_missing",
        name="read_tool_result",
        arguments={
            "artifact_id": manifest["artifact_id"],
            "path": "missing.field",
        },
    )

    llm = FakeLLM([
        assistant_tool(read_call),
        assistant_final("Read error handled."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id=task_id,
        step_id="next_step",
        tool_result_store=store,
    )

    result = await loop.run("Read a missing field.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 1
    assert mcp.calls == []

    tool_messages = [
        item for item in result.messages if item.role == "tool"
    ]
    assert len(tool_messages) == 1
    assert "execution_error" in tool_messages[0].content


@pytest.mark.asyncio
async def test_read_tool_result_without_store_never_calls_mcp():
    read_call = ToolCall(
        id="read_call_no_store",
        name="read_tool_result",
        arguments={"artifact_id": "a" * 64},
    )

    llm = FakeLLM([
        assistant_tool(read_call),
        assistant_final("Unavailable."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Read stored data.", "Expert.")

    assert result.status == "model_completed"
    assert result.tool_calls_failed == 1
    assert mcp.calls == []



def _make_tool_arguments_parse_error():
    error = ToolArgumentsParseError.__new__(ToolArgumentsParseError)
    ValueError.__init__(error, "truncated tool arguments")
    error.tool_name = "inspect_project"
    error.finish_reason = "length"
    error.argument_length = 128
    error.json_error_position = 127
    return error


@pytest.mark.asyncio
async def test_tool_argument_parse_error_recovers_once():
    llm = FakeLLM([
        _make_tool_arguments_parse_error(),
        assistant_tool(call("recovered_call")),
        assistant_final("Inspection completed."),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "model_completed"
    assert result.final_message == "Inspection completed."
    assert result.rounds == 3
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0
    assert len(llm.requests) == 3
    assert llm.requests[1].messages[-1].role == "user"
    assert "were not executed" in llm.requests[1].messages[-1].content
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_tool_argument_parse_error_stops_after_one_recovery():
    llm = FakeLLM([
        _make_tool_arguments_parse_error(),
        _make_tool_arguments_parse_error(),
    ])
    mcp = FakeMCP()

    loop = ToolExecutionLoop(llm, mcp, retrieval())
    result = await loop.run("Inspect.", "Expert.")

    assert result.status == "incomplete"
    assert result.finish_reason == "length"
    assert result.rounds == 2
    assert result.tool_calls == 0
    assert result.tool_calls_succeeded == 0
    assert result.tool_calls_failed == 0
    assert len(llm.requests) == 2
    assert len(mcp.calls) == 0
    assert not any(
        message.role == "assistant" and message.tool_calls
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_truncated_summary_recovers_after_read_tool_failure():
    class RecoverableReadStore:
        def __init__(self):
            self.read_count = 0

        def put(self, **kwargs):
            return {
                "artifact_id": "a" * 64,
                "task_id": kwargs["task_id"],
                "step_id": kwargs["step_id"],
                "tool_call_id": kwargs["tool_call_id"],
                "tool_name": kwargs["tool_name"],
                "sha256": "b" * 64,
                "size_bytes": 512,
                "top_level_keys": ["structuredContent"],
            }

        def read(self, task_id, artifact_id, **kwargs):
            self.read_count += 1
            if self.read_count == 1:
                raise RuntimeError("Field path not found: 'content'")
            return {"counts": {"bones": 36}}

    bad_read = ToolCall(
        id="read_bad",
        name="read_tool_result",
        arguments={
            "artifact_id": "a" * 64,
            "path": "structuredContent.content",
        },
    )
    good_read = ToolCall(
        id="read_good",
        name="read_tool_result",
        arguments={
            "artifact_id": "a" * 64,
            "path": "structuredContent",
        },
    )
    truncated = LLMResponse(
        message=LLMMessage(role="assistant", content=""),
        finish_reason="length",
    )

    llm = FakeLLM([
        assistant_tool(call("inspect_once")),
        assistant_tool(bad_read),
        assistant_tool(good_read),
        truncated,
        assistant_final("Inspection reports 36 bones."),
    ])
    mcp = FakeMCP()
    store = RecoverableReadStore()

    loop = ToolExecutionLoop(
        llm,
        mcp,
        retrieval(),
        task_id="read-recovery-task",
        step_id="inspect",
        tool_result_store=store,
    )

    result = await loop.run("Inspect the project.", "Expert.")

    assert result.status == "model_completed"
    assert result.final_message == "Inspection reports 36 bones."
    assert result.tool_calls == 3
    assert result.tool_calls_succeeded == 2
    assert result.tool_calls_failed == 1
    assert result.rounds == 5
    assert len(mcp.calls) == 1
    assert store.read_count == 2
    assert llm.requests[-1].tools == ()

    assert len(result.artifact_read_failures) == 1
    assert result.artifact_read_failures[0]["path"] == "structuredContent.content"
    assert result.artifact_read_failures[0]["repeated_failure_blocked"] is False

    assert len(result.artifact_reads) == 1
    assert result.artifact_reads[0]["path"] == "structuredContent"
    assert result.artifact_reads[0]["artifact_id"] == "a" * 64


@pytest.mark.asyncio
async def test_artifact_read_audit_requires_contiguous_pages():
    class PaginatedStore:
        def put(self, **kwargs):
            return {
                "artifact_id": "c" * 64,
                "task_id": kwargs["task_id"],
                "step_id": kwargs["step_id"],
                "tool_call_id": kwargs["tool_call_id"],
                "tool_name": kwargs["tool_name"],
                "sha256": "d" * 64,
                "size_bytes": 128,
                "top_level_keys": ["items"],
            }

        def read(self, task_id, artifact_id, **kwargs):
            offset = kwargs["offset"]
            if offset == 0:
                return {
                    "artifact_id": artifact_id,
                    "path": "items",
                    "total": 2,
                    "offset": 0,
                    "limit": 1,
                    "returned": 1,
                    "next_offset": 1,
                    "has_more": True,
                    "serialized_bytes": 9,
                    "items": ["first"],
                }
            return {
                "artifact_id": artifact_id,
                "path": "items",
                "total": 2,
                "offset": 1,
                "limit": 1,
                "returned": 1,
                "next_offset": None,
                "has_more": False,
                "serialized_bytes": 10,
                "items": ["second"],
            }

    store = PaginatedStore()
    first = ToolCall(
        id="page_1",
        name="read_tool_result",
        arguments={
            "artifact_id": "c" * 64,
            "path": "items",
            "offset": 0,
            "limit": 1,
        },
    )
    second = ToolCall(
        id="page_2",
        name="read_tool_result",
        arguments={
            "artifact_id": "c" * 64,
            "path": "items",
            "offset": 1,
            "limit": 1,
        },
    )

    llm = FakeLLM([
        assistant_tool(call("inspect_once")),
        assistant_tool(first),
        assistant_tool(second),
        assistant_final("Both pages were retrieved."),
    ])
    loop = ToolExecutionLoop(
        llm,
        FakeMCP(),
        retrieval(),
        task_id="pagination-audit-task",
        step_id="inspect",
        tool_result_store=store,
    )

    result = await loop.run("Read all items.", "Expert.")

    assert len(result.artifact_reads) == 2
    assert all(
        item["collection_complete"] is True
        for item in result.artifact_reads
    )
    assert result.artifact_read_failures == ()


def test_artifact_read_pagination_rejects_inconsistent_page_evidence():
    from rigby2d_agent.tool_execution_loop import ToolExecutionLoop

    def record(
        artifact="artifact-a",
        path="items",
        requested_offset=0,
        requested_limit=1,
        page_artifact=None,
        page_path=None,
        page_offset=None,
        page_limit=None,
        total=2,
        returned=1,
        has_more=True,
        next_offset=1,
        items=None,
        serialized_bytes=8,
        requested_max_bytes=8192,
        include_serialized_bytes=True,
    ):
        stored_result = {
            "artifact_id": (
                artifact if page_artifact is None else page_artifact
            ),
            "path": path if page_path is None else page_path,
            "total": total,
            "offset": (
                requested_offset if page_offset is None else page_offset
            ),
            "limit": (
                requested_limit if page_limit is None else page_limit
            ),
            "returned": returned,
            "has_more": has_more,
            "next_offset": next_offset,
            "items": ["item"] if items is None else items,
        }
        if include_serialized_bytes:
            stored_result["serialized_bytes"] = serialized_bytes

        return {
            "artifact_id": artifact,
            "path": path,
            "offset": requested_offset,
            "limit": requested_limit,
            "max_bytes": requested_max_bytes,
            "stored_result": stored_result,
        }

    def snapshot(records):
        loop = ToolExecutionLoop.__new__(ToolExecutionLoop)
        loop._artifact_reads = records
        return loop._artifact_reads_snapshot()

    bad_single_pages = [
        record(page_artifact="different-artifact"),
        record(page_path="different-path"),
        record(page_offset=1),
        record(page_limit=2),
        record(next_offset=True),
        record(returned=2),
        record(has_more=False, next_offset=1),
        record(page_offset=None),
    ]

    for item in bad_single_pages:
        result = snapshot([item])
        assert result[0]["collection_complete"] is False, item

    # Different totals must be evaluated in one collection, not split
    # into independent groups that can each appear complete.
    first = record(
        requested_offset=0,
        total=2,
        returned=1,
        has_more=True,
        next_offset=1,
    )
    second = record(
        requested_offset=1,
        total=3,
        returned=1,
        has_more=True,
        next_offset=2,
    )

    result = snapshot([first, second])
    assert [item["collection_complete"] for item in result] == [
        False, False
    ]

    # Boolean offsets must not crash sorting or pass integer validation.
    malformed_offset = record(page_offset=True)
    result = snapshot([malformed_offset])
    assert result[0]["collection_complete"] is False

    # Content must be a list whose count matches returned.
    malformed_content = [
        record(items="not-a-list"),
        record(items=[], serialized_bytes=2),
        record(serialized_bytes=7),
        record(include_serialized_bytes=False),
        record(
            items=["x" * 300],
            serialized_bytes=304,
            requested_max_bytes=256,
        ),
        record(requested_max_bytes=255),
    ]

    for item in malformed_content:
        result = snapshot([item])
        assert result[0]["collection_complete"] is False, item

    # A valid complete two-page collection remains accepted.
    first = record(
        requested_offset=0,
        total=2,
        returned=1,
        has_more=True,
        next_offset=1,
    )
    second = record(
        requested_offset=1,
        total=2,
        returned=1,
        has_more=False,
        next_offset=None,
    )

    result = snapshot([first, second])
    assert [item["collection_complete"] for item in result] == [
        True, True
    ]

