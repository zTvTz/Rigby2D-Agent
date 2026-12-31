from rigby2d_agent.llm_client import LLMMessage, LLMResponse, ToolCall
from rigby2d_agent.model_router import ModelEndpoint, ModelRouter
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelTierCoordinator,
    ModelTierEndpoint,
    ModelUsagePolicy,
)
from rigby2d_agent.model_escalation import MODEL_ESCALATION_TOOL_NAME
from rigby2d_agent.tool_execution_loop import ToolExecutionLoop


class ScriptedClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected extra model request.")
        return self.responses.pop(0)


class RecordingMCP:
    def __init__(self):
        self.calls = []

    def get_tool(self, name):
        if name != "inspect_project":
            raise AssertionError(f"Unexpected tool lookup: {name}")
        return {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
        }

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return {
            "tool": name,
            "isError": False,
            "content": [],
            "structuredContent": {"inspected": arguments["path"]},
        }


def tool_response(call):
    return LLMResponse(
        message=LLMMessage(role="assistant", tool_calls=(call,)),
        finish_reason="tool_calls",
    )


def final_response(content):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content),
        finish_reason="stop",
    )


def make_escalation_call():
    return ToolCall(
        id="escalate-integration-1",
        name=MODEL_ESCALATION_TOOL_NAME,
        arguments={
            "reason": "reasoning_limit",
            "unresolved_problem": "The local model cannot resolve the remaining constraint.",
            "attempted_approaches": ["Inspected the project artifact."],
            "remaining_objective": "Complete the requested analysis.",
            "context_summary": "The project inspection tool already ran successfully.",
        },
    )


def make_inspection_call():
    return ToolCall(
        id="inspect-integration-1",
        name="inspect_project",
        arguments={"path": "Character.psd"},
    )


@__import__('pytest').mark.asyncio
async def test_real_coordinator_session_escalates_with_context_without_replaying_mcp():
    local = ScriptedClient([
        tool_response(make_inspection_call()),
        tool_response(make_escalation_call()),
    ])
    cloud = ScriptedClient([
        final_response("Cloud continuation completed."),
    ])

    local_endpoint = ModelTierEndpoint(
        tier=ModelTier.LOCAL,
        model_id="local-qwen-test",
        provider="llama.cpp",
        client=local,
    )
    cloud_router = ModelRouter(
        primary=ModelEndpoint(
            provider="cloud-test",
            model_id="cloud-qwen-test",
            client=cloud,
        )
    )
    cloud_endpoint = ModelTierEndpoint(
        tier=ModelTier.CLOUD,
        model_id="cloud-qwen-test",
        client=cloud_router,
    )

    coordinator = ModelTierCoordinator(
        local=local_endpoint,
        cloud=cloud_endpoint,
        usage_policy=ModelUsagePolicy.AUTO,
    )
    session = coordinator.create_escalation_session()
    mcp = RecordingMCP()

    retrieval = {
        "selected": [{
            "name": "inspect_project",
            "description": "Inspect a project artifact.",
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        }]
    }

    loop = ToolExecutionLoop(
        local,
        mcp,
        retrieval,
        escalation_session=session,
        task_id="v32d-integration-task",
    )

    result = await loop.run(
        "Inspect Character.psd and complete the remaining analysis.",
        "You are a project analysis agent.",
    )

    assert result.status == "model_completed"
    assert result.final_message == "Cloud continuation completed."

    # Local model was called twice: first MCP selection, then escalation.
    assert len(local.requests) == 2
    assert len(cloud.requests) == 1
    assert session.escalated is True

    # The MCP side effect occurred exactly once and was not replayed.
    assert mcp.calls == [
        ("inspect_project", {"path": "Character.psd"})
    ]
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0

    # Cloud receives the original task, the earlier MCP call/result,
    # and the escalation control call/result in one continuous history.
    cloud_messages = cloud.requests[0].messages
    assert cloud_messages[0].role == "system"
    assert cloud_messages[1].role == "user"
    assert cloud_messages[1].content.startswith("Inspect Character.psd")

    inspection_assistant = next(
        item for item in cloud_messages
        if any(call.id == "inspect-integration-1" for call in item.tool_calls)
    )
    inspection_result = next(
        item for item in cloud_messages
        if item.role == "tool" and item.tool_call_id == "inspect-integration-1"
    )
    escalation_assistant = next(
        item for item in cloud_messages
        if any(call.id == "escalate-integration-1" for call in item.tool_calls)
    )
    escalation_result = next(
        item for item in cloud_messages
        if item.role == "tool"
        and item.tool_call_id == "escalate-integration-1"
    )

    assert inspection_assistant is not None
    assert "Character.psd" in inspection_result.content
    assert escalation_assistant is not None
    assert "accepted" in escalation_result.content

    # The internal escalation control is not offered again to cloud.
    assert MODEL_ESCALATION_TOOL_NAME not in [
        item.name for item in cloud.requests[0].tools
    ]

    # Cloud completion does not cause another local request.
    assert len(local.requests) == 2
    assert len(mcp.calls) == 1
