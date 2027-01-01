import asyncio
import json

import pytest

from rigby2d_agent.llm_client import LLMMessage, LLMResponse, ToolCall
from rigby2d_agent.task_understanding import TaskDefinition
from rigby2d_agent.dynamic_planner import (
    DynamicPlanner,
    ExecutionPlan,
    PlanningError,
)


def make_task(**overrides):
    values = {
        "schema_version": "1.0",
        "original_request": "Create a character animation.",
        "goal": "Create a character animation.",
        "scope": ("character animation",),
        "constraints": ("Preserve the existing rig.",),
        "expected_artifacts": ("Updated project file",),
        "acceptance_criteria": ("Animation plays correctly.",),
        "risk_level": "medium",
        "allowed_operations": ("modify",),
        "clarification_required": False,
        "clarification_questions": (),
    }
    values.update(overrides)
    return TaskDefinition(**values)


def make_payload(**overrides):
    payload = {
        "schema_version": "1.0",
        "task_goal": "Create a character animation.",
        "rationale": "Inspect prerequisites before making changes.",
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect the existing character structure.",
                "depends_on": [],
                "expected_outputs": ["Structure report"],
                "verification_criteria": ["Report contains the rig structure."],
                "risk_notes": [],
            },
            {
                "step_id": "animate",
                "objective": "Create the requested animation.",
                "depends_on": ["inspect"],
                "expected_outputs": ["Updated animation"],
                "verification_criteria": ["Animation data is present."],
                "risk_notes": ["Preserve existing rig relationships."],
            },
        ],
        "replan_rationale": "",
    }
    payload.update(overrides)
    return payload


class FakeLLM:
    def __init__(self, content=None, error=None, finish_reason=None, tool_calls=()):
        self.content = content
        self.error = error
        self.finish_reason = finish_reason
        self.tool_calls = tool_calls
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return LLMResponse(
            message=LLMMessage(
                role="assistant",
                content=self.content,
                tool_calls=self.tool_calls,
            ),
            finish_reason=self.finish_reason,
        )


def run(coro):
    return asyncio.run(coro)


def planner_for(payload=None, **kwargs):
    content = json.dumps(payload or make_payload())
    client = FakeLLM(content=content, **kwargs)
    return DynamicPlanner(client), client


def test_initial_plan_returns_execution_plan():
    planner, client = planner_for()
    result = run(planner.plan(make_task()))

    assert isinstance(result, ExecutionPlan)
    assert result.revision == 1
    assert result.task_goal == "Create a character animation."
    assert [step.step_id for step in result.steps] == ["inspect", "animate"]
    assert result.steps[1].depends_on == ("inspect",)
    assert client.requests[0].tools == ()
    assert len(client.requests[0].messages) == 2


def test_plan_is_json_serializable():
    planner, _ = planner_for()
    result = run(planner.plan(make_task()))
    encoded = json.dumps(result.to_dict())
    assert "verification_criteria" in encoded


def test_plan_does_not_expose_tool_specs():
    planner, client = planner_for()
    run(planner.plan(make_task()))
    assert client.requests[0].tools == ()


def test_initial_plan_requires_empty_replan_rationale():
    payload = make_payload(replan_rationale="Unexpected initial rationale")
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="Initial plan"):
        run(planner.plan(make_task()))


def test_unknown_top_level_field_rejected():
    payload = make_payload(unrequested_permission="edit")
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unknown"):
        run(planner.plan(make_task()))


def test_permission_field_is_rejected():
    payload = make_payload()
    payload["permissions"] = ["modify"]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unknown"):
        run(planner.plan(make_task()))


def test_unknown_step_field_rejected():
    payload = make_payload()
    payload["steps"][0]["tool_name"] = "inspect_project"
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unknown"):
        run(planner.plan(make_task()))


def test_duplicate_step_ids_rejected():
    payload = make_payload()
    payload["steps"][1]["step_id"] = "inspect"
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unique"):
        run(planner.plan(make_task()))


def test_unknown_dependency_rejected():
    payload = make_payload()
    payload["steps"][1]["depends_on"] = ["missing"]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unknown dependency"):
        run(planner.plan(make_task()))


def test_self_dependency_rejected():
    payload = make_payload()
    payload["steps"][0]["depends_on"] = ["inspect"]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="itself"):
        run(planner.plan(make_task()))


def test_dependency_cycle_rejected():
    payload = make_payload()
    payload["steps"][0]["depends_on"] = ["animate"]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="cycle"):
        run(planner.plan(make_task()))


def test_non_topological_order_is_allowed_when_dag_is_valid():
    payload = make_payload()
    payload["steps"].reverse()
    planner, _ = planner_for(payload)
    result = run(planner.plan(make_task()))
    assert result.steps[0].step_id == "animate"


def test_empty_verification_criteria_rejected():
    payload = make_payload()
    payload["steps"][0]["verification_criteria"] = []
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="at least one"):
        run(planner.plan(make_task()))


def test_invalid_step_id_rejected():
    payload = make_payload()
    payload["steps"][0]["step_id"] = "Invalid ID"
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="invalid format"):
        run(planner.plan(make_task()))


def test_wrong_task_goal_rejected():
    payload = make_payload(task_goal="Different task")
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="does not match"):
        run(planner.plan(make_task()))


def test_duplicate_json_keys_rejected():
    content = (
        '{"schema_version":"1.0","schema_version":"1.0"}'
    )
    planner, _ = planner_for()
    planner.llm_client.content = content
    with pytest.raises(PlanningError, match="Duplicate JSON key"):
        run(planner.plan(make_task()))


def test_non_json_response_rejected():
    planner, _ = planner_for()
    planner.llm_client.content = "not json"
    with pytest.raises(PlanningError, match="Invalid plan JSON"):
        run(planner.plan(make_task()))


def test_non_object_json_rejected():
    planner, _ = planner_for()
    planner.llm_client.content = "[]"
    with pytest.raises(PlanningError, match="root must be an object"):
        run(planner.plan(make_task()))


def test_truncated_response_rejected():
    planner, _ = planner_for(finish_reason="length")
    with pytest.raises(PlanningError, match="truncated"):
        run(planner.plan(make_task()))


def test_truncated_response_recovers_and_returns_execution_plan():
    class SequenceLLM(FakeLLM):
        def __init__(self, responses):
            super().__init__()
            self.responses = list(responses)

        async def complete(self, request):
            self.requests.append(request)
            return self.responses.pop(0)

    client = SequenceLLM([
        LLMResponse(
            message=LLMMessage(role="assistant", content='{"partial":'),
            finish_reason="length",
        ),
        LLMResponse(
            message=LLMMessage(
                role="assistant",
                content=json.dumps(make_payload()),
            ),
        ),
    ])

    planner = DynamicPlanner(client)
    result = run(planner.plan(make_task()))

    assert isinstance(result, ExecutionPlan)
    assert result.revision == 1
    assert result.task_goal == "Create a character animation."
    assert len(client.requests) == 2


def test_tool_call_response_rejected():
    planner, _ = planner_for(
        tool_calls=(
            ToolCall(
                id="call_1",
                name="inspect_project",
                arguments={"path": "TestCharacter"},
            ),
        )
    )
    with pytest.raises(PlanningError, match="tool calls"):
        run(planner.plan(make_task()))


def test_llm_exception_is_wrapped():
    planner, _ = planner_for(error=RuntimeError("provider offline"))
    with pytest.raises(PlanningError, match="request failed"):
        run(planner.plan(make_task()))


def test_clarification_required_blocks_planning():
    planner, client = planner_for()
    task = make_task(
        clarification_required=True,
        clarification_questions=("Which character?",),
    )
    with pytest.raises(PlanningError, match="clarification"):
        run(planner.plan(task))
    assert client.requests == []


def test_invalid_task_type_rejected():
    planner, _ = planner_for()
    with pytest.raises(TypeError, match="TaskDefinition"):
        run(planner.plan({"goal": "wrong type"}))


def test_invalid_constructor_parameters_rejected():
    client = FakeLLM(content=json.dumps(make_payload()))
    with pytest.raises(ValueError):
        DynamicPlanner(client, temperature=float("nan"))
    with pytest.raises(ValueError):
        DynamicPlanner(client, max_output_tokens=0)


def test_replan_increments_revision_and_uses_feedback():
    first = make_payload()
    first["steps"] = first["steps"][:1]
    planner, client = planner_for(first)
    original = run(planner.plan(make_task()))

    revised_payload = make_payload(
        replan_rationale="The initial inspection found additional work."
    )
    client.content = json.dumps(revised_payload)

    revised = run(
        planner.replan(
            make_task(),
            original,
            "The existing rig has an unexpected constraint.",
            current_state={"completed_steps": ["inspect"]},
        )
    )

    assert revised.revision == 2
    assert revised.replan_rationale
    assert len(client.requests) == 2
    assert client.requests[1].tools == ()
    assert "unexpected constraint" in client.requests[1].messages[1].content


def test_replan_requires_rationale():
    planner, client = planner_for()
    original = run(planner.plan(make_task()))
    client.content = json.dumps(make_payload())

    with pytest.raises(PlanningError, match="replan_rationale"):
        run(
            planner.replan(
                make_task(),
                original,
                "A step failed.",
            )
        )


def test_replan_rejects_wrong_task_plan():
    planner, _ = planner_for()
    original = run(planner.plan(make_task()))

    with pytest.raises(PlanningError, match="does not belong"):
        run(
            planner.replan(
                make_task(goal="Another goal"),
                original,
                "A step failed.",
            )
        )


def test_replan_rejects_empty_feedback():
    planner, _ = planner_for()
    original = run(planner.plan(make_task()))

    with pytest.raises(PlanningError, match="must not be empty"):
        run(planner.replan(make_task(), original, "  "))


def test_current_state_must_be_json_serializable():
    planner, _ = planner_for()
    original = run(planner.plan(make_task()))

    with pytest.raises(PlanningError, match="JSON serializable"):
        run(
            planner.replan(
                make_task(),
                original,
                "A step failed.",
                current_state={"bad": object()},
            )
        )


def test_current_state_must_be_mapping():
    planner, _ = planner_for()
    original = run(planner.plan(make_task()))

    with pytest.raises(TypeError, match="mapping"):
        run(
            planner.replan(
                make_task(),
                original,
                "A step failed.",
                current_state=["not", "a", "mapping"],
            )
        )
