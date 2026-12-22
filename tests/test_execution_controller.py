
import asyncio

import pytest

from rigby2d_agent.task_understanding import TaskDefinition
from rigby2d_agent.dynamic_planner import ExecutionPlan, PlanStep
from rigby2d_agent.execution_controller import (
    ExecutionController,
    ExecutionControllerError,
)


def make_task(**overrides):
    values = {
        "schema_version": "1.0",
        "original_request": "Inspect the project.",
        "goal": "Inspect the project.",
        "scope": ("Project structure",),
        "constraints": ("Do not modify project files.",),
        "expected_artifacts": ("Inspection report",),
        "acceptance_criteria": ("Report structure.",),
        "risk_level": "low",
        "allowed_operations": ("inspect",),
        "clarification_required": False,
        "clarification_questions": (),
    }
    values.update(overrides)
    return TaskDefinition(**values)


def make_step(step_id="inspect", depends_on=(), objective=None):
    return PlanStep(
        step_id=step_id,
        objective=objective or f"Inspect {step_id}.",
        depends_on=tuple(depends_on),
        expected_outputs=("Inspection result",),
        verification_criteria=("Tool evidence is present.",),
        risk_notes=(),
    )


def make_plan(steps=None, revision=1):
    return ExecutionPlan(
        schema_version="1.0",
        task_goal="Inspect the project.",
        rationale="Inspect the requested project.",
        steps=tuple(steps or [make_step()]),
        replan_rationale="" if revision == 1 else "Adjust after feedback.",
        revision=revision,
    )


class FakeLLM:
    async def complete(self, request):
        raise AssertionError("Fake execution loop should own model calls.")


class FakeRuntime:
    def __init__(self):
        self.tools = [{
            "name": "inspect_project",
            "description": "Inspect a project.",
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
            "inputSchema": {"type": "object", "properties": {}},
        }]

    def list_tools(self):
        return list(self.tools)

    def get_tool(self, name):
        return {"name": name, "annotations": {
            "readOnlyHint": True, "destructiveHint": False
        }}

    async def call_tool(self, name, arguments):
        raise AssertionError("Controller must not call MCP directly.")


class FakeRetriever:
    def __init__(self, empty=False):
        self.calls = []
        self.empty = empty

    def retrieve(self, task, tools, top_k=None):
        self.calls.append((task, tools, top_k))
        return {"selected": [] if self.empty else [{
            "name": "inspect_project",
            "description": "Inspect a project.",
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
            "inputSchema": {"type": "object", "properties": {}},
        }]}


class FakeUnderstanding:
    async def understand(self, task):
        return make_task(original_request=task)


class FakePlanner:
    def __init__(self, plan=None, replanned=None):
        self.initial = plan or make_plan()
        self.replanned = replanned
        self.replan_calls = []

    async def plan(self, task):
        return self.initial

    async def replan(self, task, current_plan, feedback, *, current_state=None):
        self.replan_calls.append((feedback, current_state))
        if self.replanned is None:
            raise RuntimeError("No replan configured.")
        return self.replanned


class FakeLoop:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def run(self, task, system_prompt):
        self.calls.append((task, system_prompt))
        return self.result


class FakeResult:
    def __init__(
        self,
        status="model_completed",
        final_message="Tool execution finished.",
        tool_calls=1,
        succeeded=1,
        failed=0,
        finish_reason="stop",
    ):
        self.status = status
        self.final_message = final_message
        self.tool_calls = tool_calls
        self.tool_calls_succeeded = succeeded
        self.tool_calls_failed = failed
        self.finish_reason = finish_reason


def controller(
    *,
    plan=None,
    result=None,
    retriever=None,
    planner=None,
    understanding=None,
    verifier=None,
    factory=None,
    **kwargs,
):
    loops = []

    def default_factory(**options):
        loop = FakeLoop(result or FakeResult())
        loop.options = options
        loops.append(loop)
        return loop

    instance = ExecutionController(
        llm_client=FakeLLM(),
        mcp_runtime=FakeRuntime(),
        tool_retriever=retriever or FakeRetriever(),
        task_understanding=understanding or FakeUnderstanding(),
        dynamic_planner=planner or FakePlanner(plan=plan),
        task_verifier=verifier,
        execution_loop_factory=factory or default_factory,
        **kwargs,
    )
    return instance, loops


def run(coro):
    return asyncio.run(coro)


def test_executes_plan_step_and_returns_needs_review():
    instance, loops = controller()
    report = run(instance.run(make_task()))

    assert report.status == "needs_review"
    assert report.execution_status == "execution_completed"
    assert report.steps[0]["status"] == "completed"
    assert report.tool_calls == 1
    assert len(loops) == 1
    assert loops[0].options["allow_project_edits"] is False
    assert loops[0].options["allow_destructive_actions"] is False
    assert "acceptance_criteria" in report.to_dict()["task_definition"]


def test_string_task_uses_task_understanding():
    instance, _ = controller()
    report = run(instance.run("Inspect the project."))

    assert report.task_definition["original_request"] == "Inspect the project."


def test_clarification_stops_before_planning_or_tools():
    task = make_task(
        clarification_required=True,
        clarification_questions=("Which project file?",),
    )
    instance, loops = controller()
    report = run(instance.run(task))

    assert report.status == "clarification_required"
    assert report.execution_status == "not_started"
    assert report.clarification_questions == ("Which project file?",)
    assert loops == []


def test_dependency_order_is_respected():
    plan = make_plan([
        make_step("second", ("first",)),
        make_step("first"),
    ])
    instance, loops = controller(plan=plan)
    report = run(instance.run(make_task()))

    assert report.execution_status == "execution_completed"
    assert [item["step_id"] for item in report.steps] == ["first", "second"]
    assert len(loops) == 2


def test_each_step_gets_fresh_tool_retrieval_and_loop():
    plan = make_plan([make_step("one"), make_step("two", ("one",))])
    retriever = FakeRetriever()
    instance, loops = controller(plan=plan, retriever=retriever)

    run(instance.run(make_task()))

    assert len(retriever.calls) == 2
    assert len(loops) == 2
    assert loops[0] is not loops[1]


def test_no_tool_retrieval_blocks_execution():
    instance, loops = controller(retriever=FakeRetriever(empty=True))
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.execution_status == "step_failed"
    assert loops == []


def test_model_text_without_successful_tool_call_is_not_completion():
    instance, _ = controller(result=FakeResult(tool_calls=0, succeeded=0))
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.steps[0]["status"] == "failed"


def test_tool_failure_is_not_counted_as_completed():
    instance, _ = controller(
        result=FakeResult(tool_calls=1, succeeded=0, failed=1)
    )
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.steps[0]["status"] == "failed"


def test_failed_step_replans_with_bounded_feedback():
    replanned = make_plan(
        [make_step("inspect", objective="Inspect with an alternate approach.")],
        revision=2,
    )
    planner = FakePlanner(
        plan=make_plan(),
        replanned=replanned,
    )
    results = iter([
        FakeResult(status="incomplete", final_message="Blocked."),
        FakeResult(),
    ])
    loops = []

    def factory(**options):
        loop = FakeLoop(next(results))
        loops.append(loop)
        return loop

    instance, _ = controller(
        planner=planner,
        factory=factory,
        max_replans=1,
    )
    report = run(instance.run(make_task()))

    assert report.replans == 1
    assert report.execution_status == "execution_completed"
    assert len(planner.replan_calls) == 1
    assert "failed" in planner.replan_calls[0][0].lower()
    assert len(loops) == 2


def test_replan_cannot_remove_completed_step():
    plan = make_plan([
        make_step("first"),
        make_step("second", ("first",)),
    ])
    changed = make_plan([make_step("second")], revision=2)
    planner = FakePlanner(plan=plan, replanned=changed)
    results = iter([
        FakeResult(),
        FakeResult(status="incomplete", final_message="Cannot continue."),
    ])

    def factory(**options):
        return FakeLoop(next(results))

    instance, _ = controller(
        planner=planner,
        factory=factory,
        max_replans=1,
    )
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.execution_status == "replanning_rejected"
    assert any("completed step" in item.lower() for item in report.errors)


def test_replan_cannot_repeat_identical_failed_step():
    planner = FakePlanner(
        plan=make_plan(),
        replanned=make_plan(revision=2),
    )
    instance, _ = controller(
        planner=planner,
        result=FakeResult(status="incomplete"),
        max_replans=1,
    )
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.execution_status == "blocked"
    assert any("repeat" in item.lower() for item in report.errors)


def test_max_step_limit_is_enforced():
    plan = make_plan([
        make_step("one"),
        make_step("two", ("one",)),
    ])
    instance, _ = controller(plan=plan, max_steps=1)
    report = run(instance.run(make_task()))

    assert report.status == "blocked"
    assert report.execution_status == "limit_reached"


def test_verifier_result_is_reported_but_acceptance_is_not_claimed():
    class Verifier:
        async def verify(self, task, project_path, animation_name=None):
            return {"status": "passed", "passed": ["structure"]}

    instance, _ = controller(verifier=Verifier())
    report = run(instance.run(make_task(), project_path="TestCharacter"))

    assert report.verification["status"] == "passed"
    assert report.status == "needs_review"
    assert any("acceptance" in item.lower() for item in report.warnings)


def test_invalid_constructor_limits_are_rejected():
    with pytest.raises(ExecutionControllerError):
        controller(max_steps=0)


def test_report_to_dict_returns_json_compatible_data():
    instance, _ = controller()
    report = run(instance.run(make_task()))
    exported = report.to_dict()

    import json
    encoded = json.dumps(exported, ensure_ascii=False)
    assert '"needs_review"' in encoded
    assert isinstance(exported["steps"], list)
