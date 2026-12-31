import pytest

from rigby2d_agent.dynamic_planner import DynamicPlanner
from rigby2d_agent.execution_controller import ExecutionController
from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMResponse,
    ToolCall,
)
from rigby2d_agent.model_router import (
    ModelEndpoint,
    ModelProviderError,
    ModelRouter,
)
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelTierCoordinator,
    ModelTierEndpoint,
    ModelUsagePolicy,
)
from rigby2d_agent.task_understanding import TaskUnderstanding
from rigby2d_agent.tool_execution_loop import ToolExecutionLoop


LOCAL_MODEL = "qwen/qwen3-8b"
CLOUD_MODEL = "qwen/qwen3-27b"

TASK_GOAL = "Inspect the project and report its structure."

READ_ONLY = {
    "readOnlyHint": True,
    "destructiveHint": False,
}


def assistant_response(content):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content),
        finish_reason="stop",
    )


def tool_response():
    return LLMResponse(
        message=LLMMessage(
            role="assistant",
            content=None,
            tool_calls=(
                ToolCall(
                    id="call_inspect_1",
                    name="inspect_project",
                    arguments={"path": "Character.psd"},
                ),
            ),
        ),
        finish_reason="tool_calls",
    )


def final_response():
    return assistant_response(
        "Project inspection completed. The structure was inspected successfully."
    )


def task_payload():
    return {
        "schema_version": "1.0",
        "goal": TASK_GOAL,
        "scope": ["Project structure"],
        "constraints": ["Do not modify project files"],
        "expected_artifacts": ["Inspection report"],
        "acceptance_criteria": [
            "Report bone and slot counts",
            "Report validation warnings",
        ],
        "risk_level": "low",
        "allowed_operations": ["inspect"],
        "clarification_required": False,
        "clarification_questions": [],
    }


def plan_payload():
    return {
        "schema_version": "1.0",
        "task_goal": TASK_GOAL,
        "rationale": "Inspect the project structure using a read-only tool.",
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect the existing project structure.",
                "depends_on": [],
                "expected_outputs": ["Structure report"],
                "verification_criteria": [
                    "The inspection tool completed successfully."
                ],
                "risk_notes": [],
            }
        ],
        "replan_rationale": "",
    }


class SequenceClient:
    def __init__(self, results):
        self.results = list(results)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)

        if not self.results:
            raise AssertionError(
                "Unexpected additional model request."
            )

        result = self.results.pop(0)

        if isinstance(result, BaseException):
            raise result

        return result


class FakeMCP:
    def __init__(self):
        self.calls = []

    def list_tools(self):
        return [
            {
                "name": "inspect_project",
                "description": "Inspect project structure.",
                "annotations": READ_ONLY,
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

    def get_tool(self, name):
        assert name == "inspect_project"
        return next(
            tool for tool in self.list_tools()
            if tool["name"] == name
        )

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))

        return {
            "tool": name,
            "isError": False,
            "content": [
                {
                    "type": "text",
                    "text": "Inspection complete",
                }
            ],
            "structuredContent": {
                "valid": True,
            },
        }


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, task, tools, top_k=None):
        self.calls.append((task, tools, top_k))

        return {
            "selected": [
                {
                    "name": "inspect_project",
                    "description": "Inspect project structure.",
                    "annotations": READ_ONLY,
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


def make_cloud_endpoint(client):
    router = ModelRouter(
        primary=ModelEndpoint(
            provider="cloud-primary",
            model_id=CLOUD_MODEL,
            client=client,
        ),
        request_timeout=None,
    )

    return ModelTierEndpoint(
        tier=ModelTier.CLOUD,
        model_id=CLOUD_MODEL,
        provider=None,
        client=router,
        enabled=True,
    )


def make_local_endpoint(client):
    return ModelTierEndpoint(
        tier=ModelTier.LOCAL,
        model_id=LOCAL_MODEL,
        provider="llama.cpp",
        client=client,
        enabled=True,
    )


def make_coordinator(local_client, cloud_client, events):
    return ModelTierCoordinator(
        local=make_local_endpoint(local_client),
        cloud=make_cloud_endpoint(cloud_client),
        event_callback=events.append,
        usage_policy=ModelUsagePolicy.AUTO,
    )


def make_controller(coordinator):
    understanding = TaskUnderstanding(coordinator)
    planner = DynamicPlanner(coordinator)
    runtime = FakeMCP()
    retriever = FakeRetriever()
    loops = []

    def loop_factory(**options):
        loop = ToolExecutionLoop(**options)
        loops.append(loop)
        return loop

    controller = ExecutionController(
        llm_client=coordinator,
        mcp_runtime=runtime,
        tool_retriever=retriever,
        task_understanding=understanding,
        dynamic_planner=planner,
        execution_loop_factory=loop_factory,
    )

    assert understanding.llm_client is coordinator
    assert planner.llm_client is coordinator
    assert controller.llm_client is coordinator

    return controller, understanding, planner, runtime, retriever, loops


@pytest.mark.asyncio
async def test_integrated_local_success_uses_one_shared_coordinator():
    local = SequenceClient([
        assistant_response(__import__("json").dumps(task_payload())),
        assistant_response(__import__("json").dumps(plan_payload())),
        tool_response(),
        final_response(),
    ])
    cloud = SequenceClient([
        assistant_response("Cloud must not be called."),
    ])

    events = []
    coordinator = make_coordinator(local, cloud, events)

    (
        controller,
        understanding,
        planner,
        runtime,
        retriever,
        loops,
    ) = make_controller(coordinator)

    report = await controller.run(
        "Inspect the project and report its structure."
    )

    assert report.status == "needs_review"
    assert not report.errors

    assert len(local.requests) == 4
    assert len(cloud.requests) == 0

    assert len(runtime.calls) == 1
    assert runtime.calls[0] == (
        "inspect_project",
        {"path": "Character.psd"},
    )

    assert len(retriever.calls) == 1
    assert len(loops) == 1
    assert loops[0].llm_client is coordinator

    assert understanding.llm_client is coordinator
    assert planner.llm_client is coordinator

    assert len(events) == 4
    assert all(event.tier is ModelTier.LOCAL for event in events)
    assert all(event.outcome == "success" for event in events)

    assert coordinator.usage_policy is ModelUsagePolicy.AUTO


@pytest.mark.asyncio
async def test_integrated_retryable_local_failure_falls_back_per_request():
    local_error = ModelProviderError(
        "Local inference endpoint temporarily unavailable.",
        provider="llama.cpp",
        model_id=LOCAL_MODEL,
        status_code=503,
    )

    local = SequenceClient([
        local_error,
        assistant_response(__import__("json").dumps(plan_payload())),
        tool_response(),
        final_response(),
    ])

    cloud = SequenceClient([
        assistant_response(__import__("json").dumps(task_payload())),
    ])

    events = []
    coordinator = make_coordinator(local, cloud, events)

    (
        controller,
        understanding,
        planner,
        runtime,
        retriever,
        loops,
    ) = make_controller(coordinator)

    report = await controller.run(
        "Inspect the project and report its structure."
    )

    assert report.status == "needs_review"
    assert not report.errors

    # First request: Local fails, Cloud handles task understanding.
    # Subsequent requests: Local handles planning and both execution rounds.
    assert len(local.requests) == 4
    assert len(cloud.requests) == 1

    assert len(runtime.calls) == 1
    assert len(retriever.calls) == 1
    assert len(loops) == 1
    assert loops[0].llm_client is coordinator

    assert understanding.llm_client is coordinator
    assert planner.llm_client is coordinator

    assert len(events) == 5

    assert events[0].tier is ModelTier.LOCAL
    assert events[0].outcome == "failure"
    assert events[0].fallback_reason == (
        "local_retryable_provider_error:503"
    )

    assert events[1].tier is ModelTier.CLOUD
    assert events[1].outcome == "success"
    assert events[1].fallback_reason == (
        "local_retryable_provider_error:503"
    )

    assert all(
        event.tier is ModelTier.LOCAL
        for event in events[2:]
    )
    assert all(
        event.outcome == "success"
        for event in events[2:]
    )

    assert coordinator.usage_policy is ModelUsagePolicy.AUTO