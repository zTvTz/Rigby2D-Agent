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


def test_compact_replan_state_preserves_critical_context():
    from rigby2d_agent.dynamic_planner import _compact_replan_state

    reports = [
        {
            "step_id": f"step_{index}",
            "status": "completed",
            "objective": f"Objective {index}",
            "final_message": "x" * 3000,
            "error": None,
            "internal_debug_data": "must not enter the planning prompt",
            "artifact_manifests": [
                {
                    "artifact_id": f"artifact_{index}",
                    "tool_name": "inspect_project",
                    "sha256": "a" * 64,
                    "size_bytes": 2048,
                    "top_level_keys": ["structuredContent"],
                    "raw_result": "must not enter the planning prompt",
                }
            ],
        }
        for index in range(5)
    ]
    original = {
        "completed_step_ids": ["step_0", "step_1"],
        "failed_step_id": "step_4",
        "failed_step_objective": "Investigate the failed step",
        "remaining_step_ids": ["step_5"],
        "step_reports": reports,
    }

    compact = _compact_replan_state(original)

    assert compact["completed_step_ids"] == ["step_0", "step_1"]
    assert compact["failed_step_id"] == "step_4"
    assert compact["remaining_step_ids"] == ["step_5"]
    assert [item["step_id"] for item in compact["step_reports"]] == [
        "step_2", "step_3", "step_4"
    ]

    last_report = compact["step_reports"][-1]
    assert len(last_report["final_message"]) < 1300
    assert last_report["artifact_manifests"][0]["artifact_id"] == "artifact_4"
    assert "raw_result" not in last_report["artifact_manifests"][0]
    assert "internal_debug_data" not in last_report

    # Compaction must not mutate the full persisted report.
    assert len(original["step_reports"]) == 5
    assert len(original["step_reports"][-1]["final_message"]) == 3000
    assert "raw_result" in original["step_reports"][-1]["artifact_manifests"][0]


def test_compact_replan_state_limits_long_failure_fields():
    from rigby2d_agent.dynamic_planner import _compact_replan_state

    compact = _compact_replan_state({
        "failed_step_id": "failed",
        "failed_step_objective": "o" * 1000,
        "step_reports": [{
            "step_id": "failed",
            "status": "failed",
            "error": "e" * 5000,
            "final_message": "m" * 5000,
        }],
    })

    assert len(compact["failed_step_objective"]) < 620
    assert len(compact["step_reports"][0]["error"]) < 1250
    assert len(compact["step_reports"][0]["final_message"]) < 1250
    assert compact["step_reports"][0]["error"].endswith("...[truncated]")


def test_replan_prompt_uses_compacted_state_and_bounded_feedback():
    planner, client = planner_for()
    original = run(planner.plan(make_task()))
    client.content = json.dumps(make_payload(
        replan_rationale="Continue with the remaining work."
    ))

    reports = [
        {
            "step_id": f"step_{index}",
            "status": "failed" if index == 11 else "completed",
            "final_message": "x" * 3000,
            "artifact_manifests": [{
                "artifact_id": f"artifact_{index}",
                "tool_name": "inspect_project",
                "sha256": "b" * 64,
                "size_bytes": 1024,
                "raw_result": "large raw result",
            }],
        }
        for index in range(12)
    ]

    run(planner.replan(
        make_task(),
        original,
        "failure details " * 500,
        current_state={
            "completed_step_ids": [f"step_{i}" for i in range(11)],
            "failed_step_id": "step_11",
            "remaining_step_ids": ["retry"],
            "step_reports": reports,
        },
    ))

    payload = json.loads(client.requests[1].messages[1].content)
    state = payload["current_state"]

    assert len(payload["execution_feedback"]) <= 1220
    assert payload["execution_feedback"].endswith("...[truncated]")
    assert state["completed_step_ids"] == [f"step_{i}" for i in range(11)]
    assert len(state["step_reports"]) == 3
    assert all(
        "raw_result" not in manifest
        for report in state["step_reports"]
        for manifest in report.get("artifact_manifests", [])
    )


def test_initial_plan_receives_bounded_tool_capability_context():
    planner, client = planner_for()
    capabilities = {
        "total_available": 1,
        "truncated": False,
        "tools": [{
            "name": "describe_rig",
            "description": "Read the rig hierarchy and bone relationships.",
        }],
    }
    run(planner.plan(make_task(), tool_capabilities=capabilities))
    payload = json.loads(client.requests[0].messages[1].content)
    assert payload["available_tool_capabilities"] == capabilities
    assert client.requests[0].tools == ()


def test_tool_capability_context_rejects_invalid_shapes():
    planner, _ = planner_for()
    with pytest.raises(PlanningError, match="invalid structure"):
        run(planner.plan(make_task(), tool_capabilities={
            "total_available": "one",
            "truncated": False,
            "tools": [],
        }))

def _schema_11_payload():
    payload = make_payload()
    payload["schema_version"] = "1.1"
    for step in payload["steps"]:
        step["verification_checks"] = []
    return payload


def test_schema_11_verification_check_is_serialized():
    from rigby2d_agent.dynamic_planner import VerificationCheck

    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "manifest_check",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 0,
        "parameters": {},
    }]
    planner, _ = planner_for(payload)
    result = run(planner.plan(make_task()))
    check = result.steps[0].verification_checks[0]

    assert isinstance(check, VerificationCheck)
    assert check.check_type == "artifact_manifest_exists"
    assert check.acceptance_criterion_index == 0
    assert result.to_dict()["steps"][0]["verification_checks"][0] == {
        "check_id": "manifest_check",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 0,
        "parameters": {},
    }


@pytest.mark.parametrize(
    "check_type",
    ["unknown", "python_expression", "tool_call"],
)
def test_schema_11_rejects_unregistered_verification_check(check_type):
    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "bad_check",
        "check_type": check_type,
        "acceptance_criterion_index": 0,
        "parameters": {},
    }]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unsupported check_type"):
        run(planner.plan(make_task()))


def test_schema_11_rejects_out_of_range_acceptance_index():
    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "bad_index",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 1,
        "parameters": {},
    }]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="outside"):
        run(planner.plan(make_task()))


def test_schema_11_rejects_nonempty_check_parameters():
    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "bad_parameters",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 0,
        "parameters": {"path": "anything"},
    }]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="empty object"):
        run(planner.plan(make_task()))


def test_schema_11_rejects_extra_check_fields():
    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "extra_field",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 0,
        "parameters": {},
        "execute": True,
    }]
    planner, _ = planner_for(payload)
    with pytest.raises(PlanningError, match="unknown"):
        run(planner.plan(make_task()))


def test_schema_10_plan_migrates_to_schema_11():
    payload = make_payload()
    planner, _ = planner_for(payload)
    result = run(planner.plan(make_task()))

    assert result.schema_version == "1.1"
    assert all(step.verification_checks == () for step in result.steps)
    assert all(
        step["verification_checks"] == []
        for step in result.to_dict()["steps"]
    )


def test_persisted_schema_11_checks_validate_acceptance_index():
    payload = _schema_11_payload()
    payload["steps"][0]["verification_checks"] = [{
        "check_id": "persisted_check",
        "check_type": "artifact_manifest_exists",
        "acceptance_criterion_index": 0,
        "parameters": {},
    }]
    plan_data = dict(payload)
    plan_data["revision"] = 1

    restored = ExecutionPlan.from_dict(
        plan_data,
        expected_goal="Create a character animation.",
        expected_acceptance_criteria=("Animation plays correctly.",),
    )
    assert restored.steps[0].verification_checks[0].acceptance_criterion_index == 0

    with pytest.raises(PlanningError, match="outside"):
        ExecutionPlan.from_dict(
            plan_data,
            expected_goal="Create a character animation.",
            expected_acceptance_criteria=(),
        )


def test_replan_rejects_modification_of_completed_step():
    first_payload = _schema_11_payload()
    first_payload["steps"] = first_payload["steps"][:1]
    planner, client = planner_for(first_payload)
    original = run(planner.plan(make_task()))

    revised_payload = _schema_11_payload()
    revised_payload["steps"][0]["objective"] = (
        "Replace the completed inspection objective."
    )
    revised_payload["replan_rationale"] = "Attempted completed-step change."
    client.content = json.dumps(revised_payload)

    with pytest.raises(PlanningError, match="completed step"):
        run(planner.replan(
            make_task(),
            original,
            "Continue after inspection.",
            current_state={"completed_step_ids": ["inspect"]},
        ))


def test_replan_preserves_completed_step_unchanged():
    first_payload = _schema_11_payload()
    first_payload["steps"] = first_payload["steps"][:1]
    planner, client = planner_for(first_payload)
    original = run(planner.plan(make_task()))

    revised_payload = _schema_11_payload()
    revised_payload["steps"] = (
        [original.steps[0].to_dict()] + revised_payload["steps"][1:]
    )
    revised_payload["replan_rationale"] = "Continue remaining work."
    client.content = json.dumps(revised_payload)

    revised = run(planner.replan(
        make_task(),
        original,
        "Continue after inspection.",
        current_state={"completed_step_ids": ["inspect"]},
    ))
    assert revised.steps[0].to_dict() == original.steps[0].to_dict()

