
import asyncio
import json

import pytest

from rigby2d_agent.task_understanding import TaskDefinition
from rigby2d_agent.tool_execution_loop import ToolResultPersistenceError
from rigby2d_agent.dynamic_planner import ExecutionPlan, PlanStep, VerificationCheck
from rigby2d_agent.tool_result_store import ToolResultStore
from rigby2d_agent.execution_controller import _build_step_verification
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
        schema_version="1.1",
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
        return next(
            (tool for tool in self.tools if tool.get("name") == name),
            None,
        )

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

    assert report.status == "needs_review", report.errors
    assert report.execution_status == "execution_completed"
    assert report.steps[0]["status"] == "completed"
    assert report.tool_calls == 1
    assert len(loops) == 1
    assert loops[0].options["allow_project_edits"] is False
    assert loops[0].options["allow_destructive_actions"] is False
    assert "acceptance_criteria" in report.to_dict()["task_definition"]


def test_controller_passes_artifact_read_budget_to_loop(tmp_path):
    configured_store = ToolResultStore(tmp_path / "configured")
    instance, loops = controller(
        tool_result_store=configured_store,
        max_artifact_read_bytes_per_step=4096,
    )
    report = run(instance.run(make_task()))

    assert report.execution_status == "execution_completed"
    assert loops[0].options["max_artifact_read_bytes"] == 4096

    default_store = ToolResultStore(tmp_path / "default")
    default_instance, default_loops = controller(
        tool_result_store=default_store,
    )
    default_report = run(default_instance.run(make_task()))

    assert default_report.execution_status == "execution_completed"
    assert default_loops[0].options["max_artifact_read_bytes"] == 16384


def test_controller_rejects_invalid_artifact_read_budget():
    for invalid in (True, False, 0, -1, 1.5, "4096", None):
        with pytest.raises(ExecutionControllerError):
            controller(max_artifact_read_bytes_per_step=invalid)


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


def test_completed_context_contains_only_transitive_dependencies():
    plan = make_plan([
        make_step("unrelated"),
        make_step("base"),
        make_step("middle", ("base",)),
        make_step("target", ("middle",)),
    ])
    instance, _ = controller(plan=plan)

    reports = [
        {
            "step_id": "unrelated",
            "objective": "Unrelated objective",
            "status": "completed",
            "final_message": "UNRELATED_CONTEXT_SENTINEL",
            "artifact_manifests": [],
        },
        {
            "step_id": "base",
            "objective": "Base objective",
            "status": "completed",
            "final_message": "Base result",
            "artifact_manifests": [
                {"artifact_id": "base-artifact"}
            ],
        },
        {
            "step_id": "middle",
            "objective": "Middle objective",
            "status": "completed",
            "final_message": "Middle result",
            "artifact_manifests": [],
        },
    ]

    context = instance._completed_step_context(
        plan, plan.steps[3], reports
    )

    assert [item["step_id"] for item in context] == ["base", "middle"]
    assert context[0]["final_message"] == "Base result"
    assert context[0]["artifact_manifests"] == [
        {"artifact_id": "base-artifact"}
    ]
    assert all(
        "UNRELATED_CONTEXT_SENTINEL" not in str(item)
        for item in context
    )


def test_completed_step_manifests_are_passed_to_next_step():
    plan = make_plan([
        make_step("first"),
        make_step("second", ("first",)),
    ])

    first_result = FakeResult()
    first_result.artifact_manifests = ({
        "artifact_id": "saved-first-result",
        "task_id": "task-cross-step",
        "step_id": "first",
        "tool_name": "inspect_project",
        "sha256": "a" * 64,
    },)

    second_result = FakeResult()
    results = [first_result, second_result]
    prompts = []
    loops = []

    def factory(**options):
        result = results[len(loops)]
        loop = FakeLoop(result)
        loop.options = options

        original_run = loop.run

        async def capture_run(task, system_prompt):
            prompts.append(system_prompt)
            return await original_run(task, system_prompt)

        loop.run = capture_run
        loops.append(loop)
        return loop

    instance, _ = controller(plan=plan, factory=factory)
    report = run(instance.run(make_task()))

    assert report.execution_status == "execution_completed"
    assert [item["step_id"] for item in report.steps] == ["first", "second"]
    assert len(prompts) == 2

    second_prompt = prompts[1]
    assert "saved-first-result" in second_prompt
    assert '"artifact_manifests"' in second_prompt
    assert '"step_id": "first"' in second_prompt
    assert '"tool_name": "inspect_project"' in second_prompt



def test_retrieval_receives_only_locally_permitted_tools():
    instance, _ = controller()
    instance.mcp_runtime.tools.extend([
        {
            "name": "add_animation",
            "description": "Create an animation.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "unknown_remote_tool",
            "description": "Unknown operation.",
            "inputSchema": {"type": "object"},
        },
    ])

    retriever = instance.tool_retriever
    report = run(instance.run(make_task()))

    assert report.execution_status == "execution_completed"
    assert len(retriever.calls) == 1
    supplied_names = {
        tool["name"] for tool in retriever.calls[0][1]
    }
    assert supplied_names == {"inspect_project"}
    assert "add_animation" not in supplied_names
    assert "unknown_remote_tool" not in supplied_names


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
        async def verify(
            self, task, project_path, animation_name=None,
            acceptance_criteria=None,
        ):
            return {
                'status': 'passed',
                'passed': ['structure'],
                'acceptance_criteria': acceptance_criteria,
            }

    instance, _ = controller(verifier=Verifier())
    report = run(instance.run(make_task(), project_path='TestCharacter'))

    assert report.verification['status'] == 'passed'
    assert report.verification['acceptance_criteria'] == ('Report structure.',)
    assert report.status == 'needs_review', report.errors
    assert not any(
        "does not enforce TaskDefinition.acceptance_criteria" in item
        for item in report.warnings
    )


def test_explicit_task_verification_failure_blocks_and_persists_run(
    tmp_path,
):
    class Verifier:
        async def verify(
            self, task, project_path, animation_name=None,
            acceptance_criteria=None,
        ):
            return {
                "status": "failed",
                "failed": ["project_validation"],
                "errors": ["Project validation failed."],
            }

    store = TaskStateStore(tmp_path / "state")
    instance, _ = controller(
        verifier=Verifier(),
        task_state_store=store,
    )

    report = run(instance.run(
        make_task(),
        project_path="TestCharacter",
        task_id="verify-failed-run",
    ))

    persisted = store.load("verify-failed-run")
    assert report.status == "failed"
    assert report.execution_status == "task_verification_failed"
    assert report.verification["status"] == "failed"
    assert persisted.status == "failed"
    assert persisted.execution_status == "task_verification_failed"


def test_explicit_task_verification_failure_blocks_and_persists_resume(
    tmp_path,
):
    class Verifier:
        async def verify(
            self, task, project_path, animation_name=None,
            acceptance_criteria=None,
        ):
            return {
                "status": "failed",
                "failed": ["project_validation"],
                "errors": ["Project validation failed."],
            }

    task, plan, store, task_id, state = _make_interrupted_resume_task(
        tmp_path
    )
    state = _authorize_resume(store, task_id, state)

    instance, loops = _resume_controller(store, FakeResult())
    instance.task_verifier = Verifier()

    report = run(instance.resume(
        task_id,
        project_path="TestCharacter",
    ))

    persisted = store.load(task_id)
    assert report.status == "failed"
    assert report.execution_status == "task_verification_failed"
    assert report.verification["status"] == "failed"
    assert persisted.status == "failed"
    assert persisted.execution_status == "task_verification_failed"
    assert len(loops) == 1


def test_step_verification_is_recorded_and_persisted(tmp_path):
    store = TaskStateStore(tmp_path / "state")
    instance, _ = controller(task_state_store=store)

    report = run(instance.run(
        make_task(),
        task_id="step-verification-run",
    ))

    verification = report.steps[0]["verification"]
    persisted = store.load("step-verification-run")
    evidence = persisted.steps[0]["evidence"]

    assert verification["status"] == "needs_review"
    assert verification["method"] == "evidence_inventory"
    assert verification["criteria"][0]["criterion"] == (
        "Tool evidence is present."
    )
    assert verification["criteria"][0]["status"] == "needs_review"
    assert verification["evidence_summary"]["tool_calls_succeeded"] == 1
    assert evidence["step_verification"] == verification


def test_resume_records_step_verification_without_replaying_completed_step(
    tmp_path,
):
    task, plan, store, task_id, state = _make_interrupted_resume_task(
        tmp_path
    )
    state = _authorize_resume(store, task_id, state)

    instance, loops = _resume_controller(store, FakeResult())
    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    first_report = next(
        item for item in report.steps if item["step_id"] == "first"
    )
    second_report = next(
        item for item in report.steps if item["step_id"] == "second"
    )
    second_state = next(
        item for item in persisted.steps if item["step_id"] == "second"
    )

    assert first_report["verification"]["status"] == "needs_review"
    assert second_report["verification"]["status"] == "needs_review"
    assert second_state["evidence"]["step_verification"] == (
        second_report["verification"]
    )
    assert len(loops) == 1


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
# ---------------------------------------------------------------------------
# V2.4.3-B: human-authorized persisted resume tests
# ---------------------------------------------------------------------------

from rigby2d_agent.task_state import TaskStateStore


def _make_interrupted_resume_task(
    tmp_path,
    artifact_manifests=None,
    artifact_read_failure=False,
    plan=None,
):
    task = make_task()
    plan = plan or make_plan([
        make_step("first"),
        make_step("second", ("first",)),
    ])
    store = TaskStateStore(tmp_path)
    task_id = "resume-controller-test"

    state = store.create(
        task_id,
        task_definition=task.to_dict(),
        plan=plan.to_dict(),
    )
    state = store.transition_task(
        task_id, "planning", execution_status="planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        task_id, "executing", execution_status="executing",
        expected_revision=state.revision,
    )

    # First step completed before interruption.
    state = store.transition_step(
        task_id, "first", "ready", expected_revision=state.revision,
    )
    state = store.transition_step(
        task_id, "first", "running", expected_revision=state.revision,
    )
    state = store.record_step_progress(
        task_id, "first", "started", expected_revision=state.revision,
    )
    state = store.record_step_progress(
        task_id, "first", "succeeded", expected_revision=state.revision,
    )
    state = store.transition_step(
        task_id,
        "first",
        "completed",
        evidence={
            "tool_calls": 1,
            "tool_calls_succeeded": 1,
            "tool_calls_failed": 0,
            "artifact_manifests": list(artifact_manifests or []),
        },
        final_message="First step completed.",
        tool_calls=1,
        tool_calls_succeeded=1,
        tool_calls_failed=0,
        expected_revision=state.revision,
    )

    # Second step was running when the process stopped. Its tool outcome
    # remains unknown and must not be converted into a failure.
    state = store.transition_step(
        task_id, "second", "ready", expected_revision=state.revision,
    )
    state = store.transition_step(
        task_id, "second", "running", expected_revision=state.revision,
    )
    state = store.record_step_progress(
        task_id, "second", "started", expected_revision=state.revision,
    )

    if artifact_read_failure:
        state = store.record_step_progress(
            task_id,
            "second",
            "failed",
            expected_revision=state.revision,
            audit_event={
                "event_type": "read_failure",
                "tool_call_id": "read-before-interruption",
                "artifact_id": "artifact-before-interruption",
                "path": "missing",
                "offset": 0,
                "limit": 100,
                "max_bytes": 8192,
            },
        )

    state = store.recover_interrupted(task_id)

    state = store.authorize_interrupted_step_retry(
        task_id,
        "second",
        expected_revision=state.revision,
        reviewer_rationale="Reviewed the uncertain external side effect.",
        acknowledge_possible_duplicate_side_effects=True,
    )

    return task, plan, store, task_id, state


class _ResumeFakeLoop:
    def __init__(self, result, options):
        self.result = result
        self.options = options

    async def run(self, task, system_prompt):
        self.system_prompt = system_prompt
        callback = self.options["event_callback"]
        marker = object()
        await callback("started", marker)

        if self.result.status == "model_completed":
            await callback("succeeded", marker)
        else:
            await callback("failed", marker)

        return self.result


def _resume_controller(store, result):
    loops = []

    def factory(**options):
        loop = _ResumeFakeLoop(result, options)
        loops.append(loop)
        return loop

    instance, _ = controller(
        factory=factory,
        task_state_store=store,
    )
    return instance, loops


def _authorize_resume(store, task_id, state):
    return store.authorize_interrupted_task_resume(
        task_id,
        expected_revision=state.revision,
        reviewer_rationale="Reviewed the interrupted task before resuming.",
        acknowledge_possible_duplicate_side_effects=True,
    )


def test_resume_preserves_completed_steps_and_cumulative_unknown_calls(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    instance, loops = _resume_controller(store, FakeResult())
    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    first = next(item for item in persisted.steps if item["step_id"] == "first")
    second = next(item for item in persisted.steps if item["step_id"] == "second")

    assert report.status == "needs_review", report.errors
    assert report.execution_status == "execution_completed"
    assert persisted.status == "needs_review"
    assert first["status"] == "completed"
    assert first["tool_calls"] == 1
    assert second["status"] == "completed"

    # One old call is still unknown; one new call succeeded.
    assert second["tool_calls"] == 2
    assert second["tool_calls_succeeded"] == 1
    assert second["tool_calls_failed"] == 0
    assert persisted.tool_calls == 3
    assert len(loops) == 1
    assert len(report.steps) == 2
    assert report.steps[0]["step_id"] == "first"
    assert report.steps[0]["status"] == "completed"


def test_resume_restores_completed_step_manifests_into_next_step(tmp_path):
    manifest = {
        "artifact_id": "persisted-before-interruption",
        "task_id": "resume-controller-test",
        "step_id": "first",
        "tool_name": "inspect_project",
        "sha256": "b" * 64,
    }

    task, plan, store, task_id, state = _make_interrupted_resume_task(
        tmp_path,
        artifact_manifests=[manifest],
    )
    state = _authorize_resume(store, task_id, state)

    instance, loops = _resume_controller(store, FakeResult())
    report = run(instance.resume(task_id))

    assert report.execution_status == "execution_completed"
    assert len(loops) == 1

    first_report = next(
        item for item in report.steps if item["step_id"] == "first"
    )
    assert first_report["artifact_manifests"] == [manifest]

    second_prompt = loops[0].system_prompt
    assert "persisted-before-interruption" in second_prompt
    assert '"artifact_manifests"' in second_prompt
    assert '"step_id": "first"' in second_prompt
    assert '"tool_name": "inspect_project"' in second_prompt


def test_resume_rejects_missing_task_level_authorization(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)

    instance, loops = _resume_controller(store, FakeResult())

    with pytest.raises(ExecutionControllerError):
        run(instance.resume(task_id))

    assert loops == []
    persisted = store.load(task_id)
    assert persisted.status == "blocked"
    assert persisted.execution_status == "interrupted_recovery_required"


def test_resume_failure_blocks_task_without_replanning(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    failed_result = FakeResult(
        status="incomplete",
        final_message="The resumed operation did not complete.",
        tool_calls=1,
        succeeded=0,
        failed=1,
    )
    instance, loops = _resume_controller(store, failed_result)

    report = run(instance.resume(task_id))
    persisted = store.load(task_id)

    second = next(item for item in persisted.steps if item["step_id"] == "second")

    assert report.status == "blocked"
    assert report.execution_status == "resume_step_failed"
    assert persisted.status == "blocked"
    assert persisted.execution_status == "resume_step_failed"
    assert second["status"] == "failed"

    # The interrupted call remains unresolved; only the retry is failed.
    assert second["tool_calls"] == 2
    assert second["tool_calls_succeeded"] == 0
    assert second["tool_calls_failed"] == 1
    assert len(loops) == 1
    assert instance.dynamic_planner.replan_calls == []

def test_concurrent_resume_is_rejected_without_corrupting_active_resume(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    entered = asyncio.Event()
    release = asyncio.Event()
    loops = []

    class BlockingResumeLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            callback = self.options["event_callback"]
            marker = object()

            await callback("started", marker)
            entered.set()

            await release.wait()

            await callback("succeeded", marker)
            return FakeResult()

    def factory(**options):
        loop = BlockingResumeLoop(options)
        loops.append(loop)
        return loop

    instance, _ = controller(
        factory=factory,
        task_state_store=store,
    )

    async def exercise():
        first_resume = asyncio.create_task(instance.resume(task_id))

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)

            with pytest.raises(
                ExecutionControllerError,
                match="already active",
            ):
                await instance.resume(task_id)

            persisted = store.load(task_id)

            assert persisted.status == "executing"
            assert persisted.execution_status == "manual_resume_authorized"

            second = next(
                item for item in persisted.steps
                if item["step_id"] == "second"
            )

            assert second["status"] == "running"
            assert len(loops) == 1

        finally:
            release.set()

        return await asyncio.wait_for(first_resume, timeout=10)

    report = run(exercise())

    persisted = store.load(task_id)
    second = next(
        item for item in persisted.steps
        if item["step_id"] == "second"
    )

    assert report.status == "needs_review", report.errors
    assert persisted.status == "needs_review"
    assert second["status"] == "completed"
    assert len(loops) == 1

def _rewrite_resume_task_warnings(store, task_id, transform):
    path = store._path(task_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["warnings"] = transform(payload["warnings"])
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_resume_rejects_invalid_task_authorization_audit(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    def corrupt(warnings):
        result = list(warnings)
        for index, warning in enumerate(result):
            prefix = "manual_resume_authorization:v1:"
            if warning.startswith(prefix):
                payload = json.loads(warning[len(prefix):])
                payload["reviewer_rationale"] = ""
                result[index] = prefix + json.dumps(payload)
                return result
        raise AssertionError("Task-resume audit record not found.")

    _rewrite_resume_task_warnings(store, task_id, corrupt)
    controller, _ = _resume_controller(store, FakeResult())

    with pytest.raises(Exception, match="audit record is invalid"):
        run(controller.resume(task_id))


def test_resume_rejects_future_task_authorization_revision(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    def corrupt(warnings):
        result = list(warnings)
        for index, warning in enumerate(result):
            prefix = "manual_resume_authorization:v1:"
            if warning.startswith(prefix):
                payload = json.loads(warning[len(prefix):])
                payload["source_revision"] = state.revision + 100
                result[index] = prefix + json.dumps(payload)
                return result
        raise AssertionError("Task-resume audit record not found.")

    _rewrite_resume_task_warnings(store, task_id, corrupt)
    controller, _ = _resume_controller(store, FakeResult())

    with pytest.raises(Exception, match="source revision"):
        run(controller.resume(task_id))


def test_resume_rejects_unhashable_authorized_step_id(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    def corrupt(warnings):
        result = list(warnings)
        for index, warning in enumerate(result):
            prefix = "manual_resume_authorization:v1:"
            if warning.startswith(prefix):
                payload = json.loads(warning[len(prefix):])
                payload["authorized_step_ids"] = [{}]
                result[index] = prefix + json.dumps(payload)
                return result
        raise AssertionError("Task-resume audit record not found.")

    _rewrite_resume_task_warnings(store, task_id, corrupt)
    controller, _ = _resume_controller(store, FakeResult())

    with pytest.raises(Exception, match="audit record is invalid"):
        run(controller.resume(task_id))


def test_resume_rejects_invalid_interrupted_step_retry_audit(tmp_path):
    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    def corrupt(warnings):
        result = list(warnings)
        for index, warning in enumerate(result):
            prefix = "manual_retry_authorization:v1:"
            if warning.startswith(prefix):
                payload = json.loads(warning[len(prefix):])
                payload["reviewer_rationale"] = ""
                result[index] = prefix + json.dumps(payload)
                return result
        raise AssertionError("Step-retry audit record not found.")

    _rewrite_resume_task_warnings(store, task_id, corrupt)
    controller, _ = _resume_controller(store, FakeResult())

    with pytest.raises(Exception, match="audit record is invalid"):
        run(controller.resume(task_id))
# ---------------------------------------------------------------------------
# V2.4.3-D2: integrated success-event persistence failure window
# ---------------------------------------------------------------------------

def test_resume_success_event_persistence_failure_preserves_unknown_outcome(
    tmp_path,
    monkeypatch,
):
    from rigby2d_agent.llm_client import (
        LLMMessage,
        LLMResponse,
        ToolCall,
    )
    from rigby2d_agent.tool_execution_loop import ToolExecutionLoop

    task, plan, store, task_id, state = _make_interrupted_resume_task(
        tmp_path
    )
    _authorize_resume(store, task_id, state)

    original_record = store.record_step_progress

    def fail_succeeded_event(
        task_id_arg,
        step_id,
        event,
        *,
        expected_revision,
    ):
        if event == "succeeded":
            raise OSError("injected succeeded-event persistence failure")

        return original_record(
            task_id_arg,
            step_id,
            event,
            expected_revision=expected_revision,
        )

    monkeypatch.setattr(
        store,
        "record_step_progress",
        fail_succeeded_event,
    )

    class SequenceLLM:
        def __init__(self):
            self.responses = [
                LLMResponse(
                    message=LLMMessage(
                        role="assistant",
                        content=None,
                        tool_calls=(
                            ToolCall(
                                id="d2-call-1",
                                name="inspect_project",
                                arguments={},
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    message=LLMMessage(
                        role="assistant",
                        content="Inspection finished.",
                    ),
                    finish_reason="stop",
                ),
            ]
            self.index = 0

        async def complete(self, request):
            if self.index >= len(self.responses):
                raise AssertionError("Unexpected additional LLM request.")

            response = self.responses[self.index]
            self.index += 1
            return response

    mcp_calls = []
    loops = []

    def factory(**options):
        options["llm_client"] = SequenceLLM()
        runtime = options["mcp_runtime"]

        async def successful_mcp_call(name, arguments):
            mcp_calls.append((name, arguments))
            return {
                "tool": name,
                "isError": False,
                "content": [
                    {"type": "text", "text": "Inspection complete"}
                ],
                "structuredContent": {"valid": True},
            }

        runtime.call_tool = successful_mcp_call
        loop = ToolExecutionLoop(**options)
        loops.append(loop)
        return loop

    instance, _ = controller(
        factory=factory,
        task_state_store=store,
    )

    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    resumed_step_id = plan.steps[1].step_id

    # TaskState.steps contains dictionaries, not Step objects.
    resumed_step = next(
        item for item in persisted.steps
        if item["step_id"] == resumed_step_id
    )

    assert len(mcp_calls) == 1
    assert mcp_calls[0] == ("inspect_project", {})

    assert len(loops) == 1
    assert instance.dynamic_planner.replan_calls == []

    assert report.status == "blocked"
    assert report.execution_status == "resume_step_failed"
    assert persisted.status == "blocked"
    assert persisted.execution_status == "resume_step_failed"

    # The old interrupted call and the new call remain unresolved.
    assert resumed_step["status"] == "failed"
    assert resumed_step["tool_calls"] == 2
    assert resumed_step["tool_calls_succeeded"] == 0
    assert resumed_step["tool_calls_failed"] == 0

    assert persisted.tool_calls == 3
    assert persisted.replans == 0


def test_resume_claims_pending_handoff_and_injects_context_after_authorization(
    tmp_path,
):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import (
        ModelEscalationHandoffStore,
    )

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoff_store = ModelEscalationHandoffStore(tmp_path / "handoffs")
    request = ModelEscalationRequest(
        reason="Local model cannot resolve the remaining dependency.",
        unresolved_problem="The resumed step needs a cloud continuation.",
        attempted_approaches=("Inspected the local dependency graph.",),
        remaining_objective="Complete the second step.",
        context_summary="The first step is already complete; do not replay it.",
    )
    handoff_store.create(
        task_id=task_id,
        step_id="second",
        plan_revision=plan.revision,
        source_task_revision=state.revision,
        request=request,
        phase="execution",
    )

    class RestorableSession:
        def __init__(self):
            self.escalated = False
            self.request = None

        def validate_escalation_restore(self):
            return True

        def restore_escalation(
            self, request, *, phase, task_id=None, request_id=None
        ):
            self.escalated = True
            self.request = request
            self.phase = phase
            self.task_id = task_id
            self.request_id = request_id
            return True

    session = RestorableSession()
    prompts = []

    class CapturingLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            prompts.append(system_prompt)
            callback = self.options["event_callback"]
            marker = object()
            await callback("started", marker)
            await callback("succeeded", marker)
            return FakeResult()

    def factory(**options):
        return CapturingLoop(options)

    instance, _ = controller(
        factory=factory,
        task_state_store=store,
        handoff_store=handoff_store,
    )
    instance._create_escalation_session = lambda: session

    report = run(instance.resume(task_id))

    claimed = handoff_store.load(
        task_id=task_id,
        step_id="second",
        plan_revision=plan.revision,
    )

    assert report.status == "needs_review", report.errors
    assert claimed.status == "completed"
    assert claimed.claim_id
    assert claimed.fencing_token == 1
    assert session.escalated is True
    assert session.request == request
    assert session.phase == "execution"
    assert len(prompts) == 1
    assert "Persisted model-escalation handoff context" in prompts[0]
    assert "The resumed step needs a cloud continuation." in prompts[0]
    assert "do not replay it" in prompts[0]


def test_resume_authorization_failure_does_not_load_or_claim_handoff(tmp_path):
    from rigby2d_agent.model_escalation_handoff import (
        ModelEscalationHandoffStore,
    )

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)

    class SpyStore:
        def __init__(self):
            self.inner = ModelEscalationHandoffStore(tmp_path / "handoffs")
            self.loads = 0
            self.claims = 0

        def create(self, **kwargs):
            return self.inner.create(**kwargs)

        def load_if_exists(self, **kwargs):
            self.loads += 1
            return self.inner.load_if_exists(**kwargs)

        def claim(self, **kwargs):
            self.claims += 1
            return self.inner.claim(**kwargs)

        def reclaim_expired(self, **kwargs):
            return self.inner.reclaim_expired(**kwargs)

    spy = SpyStore()
    instance, _ = controller(
        task_state_store=store,
        handoff_store=spy,
    )

    with pytest.raises(ExecutionControllerError):
        run(instance.resume(task_id))

    assert spy.loads == 0
    assert spy.claims == 0


def test_resume_rejects_multiple_active_handoffs_without_claiming(tmp_path):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import (
        ModelEscalationHandoffStore,
    )

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoff_store = ModelEscalationHandoffStore(tmp_path / "handoffs")
    request = ModelEscalationRequest(
        reason="Local model cannot proceed.",
        unresolved_problem="Recovery ambiguity.",
        attempted_approaches=("Reviewed prior context.",),
        remaining_objective="Continue safely.",
        context_summary="No tools should be replayed automatically.",
    )
    for step_id in ("first", "second"):
        handoff_store.create(
            task_id=task_id,
            step_id=step_id,
            plan_revision=plan.revision,
            source_task_revision=state.revision,
            request=request,
            phase="execution",
        )

    class RestorableSession:
        def validate_escalation_restore(self):
            return True

        def restore_escalation(self, *args, **kwargs):
            raise AssertionError("Must not restore ambiguous handoffs.")

    instance, _ = controller(
        task_state_store=store,
        handoff_store=handoff_store,
    )
    instance._create_escalation_session = lambda: RestorableSession()

    with pytest.raises(
        ExecutionControllerError,
        match="Multiple active",
    ):
        run(instance.resume(task_id))

    for step_id in ("first", "second"):
        record = handoff_store.load(
            task_id=task_id,
            step_id=step_id,
            plan_revision=plan.revision,
        )
        assert record.status == "pending"

def _install_c3_restorable_session(instance):
    class RestorableSession:
        def __init__(self):
            self.escalated = False
            self.request = None

        def validate_escalation_restore(self):
            return True

        def restore_escalation(
            self, request, *, phase, task_id=None, request_id=None
        ):
            self.escalated = True
            self.request = request
            self.phase = phase
            self.task_id = task_id
            self.request_id = request_id
            return True

    session = RestorableSession()
    instance._create_escalation_session = lambda: session
    return session


def test_c3_resume_renews_long_running_handoff_and_completes_it(tmp_path):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import ModelEscalationHandoffStore

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoffs = ModelEscalationHandoffStore(
        tmp_path / "handoffs", lease_seconds=5
    )
    request = ModelEscalationRequest(
        reason="Local execution requires cloud continuation.",
        unresolved_problem="The resumed operation is still running.",
        attempted_approaches=("Local inspection was attempted.",),
        remaining_objective="Complete the second step.",
        context_summary="The first step is already complete.",
    )
    handoffs.create(
        task_id=task_id,
        step_id="second",
        plan_revision=plan.revision,
        source_task_revision=state.revision,
        request=request,
        phase="execution",
    )

    class BlockingLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            callback = self.options["event_callback"]
            marker = object()
            await callback("started", marker)
            await asyncio.sleep(2.0)
            await callback("succeeded", marker)
            return FakeResult()

    instance, _ = controller(
        factory=lambda **options: BlockingLoop(options),
        task_state_store=store,
        handoff_store=handoffs,
    )
    session = _install_c3_restorable_session(instance)

    report = run(instance.resume(task_id))
    persisted = handoffs.load(
        task_id=task_id, step_id="second", plan_revision=plan.revision
    )

    assert report.status == "needs_review"
    assert session.escalated is True
    assert persisted.status == "completed"
    assert persisted.revision >= 3
    assert persisted.fencing_token == 1


def test_c3_lease_renewal_failure_cancels_and_preserves_claim(
    tmp_path, monkeypatch
):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import ModelEscalationHandoffStore

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoffs = ModelEscalationHandoffStore(
        tmp_path / "handoffs", lease_seconds=5
    )
    request = ModelEscalationRequest(
        reason="Local execution requires cloud continuation.",
        unresolved_problem="Lease renewal must remain active.",
        attempted_approaches=("Local execution was attempted.",),
        remaining_objective="Complete the second step.",
        context_summary="The first step is already complete.",
    )
    handoffs.create(
        task_id=task_id,
        step_id="second",
        plan_revision=plan.revision,
        source_task_revision=state.revision,
        request=request,
        phase="execution",
    )

    cancelled = []

    def fail_renewal(**kwargs):
        raise OSError("injected lease renewal failure")

    monkeypatch.setattr(handoffs, "renew_claim", fail_renewal)

    class BlockingLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            await self.options["event_callback"]("started", object())
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

    instance, _ = controller(
        factory=lambda **options: BlockingLoop(options),
        task_state_store=store,
        handoff_store=handoffs,
    )
    _install_c3_restorable_session(instance)

    report = run(instance.resume(task_id))
    persisted = handoffs.load(
        task_id=task_id, step_id="second", plan_revision=plan.revision
    )

    assert report.status == "blocked"
    assert persisted.status == "claimed"
    assert cancelled


def test_v33d_handoff_completion_failure_requires_manual_reauthorization(
    tmp_path, monkeypatch
):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import ModelEscalationHandoffStore

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoffs = ModelEscalationHandoffStore(
        tmp_path / "handoffs", lease_seconds=5
    )
    request = ModelEscalationRequest(
        reason="Local execution requires continuation.",
        unresolved_problem="The handoff terminal write may fail.",
        attempted_approaches=("Local execution was attempted.",),
        remaining_objective="Complete the second step.",
        context_summary="The first step is already complete.",
    )
    handoffs.create(
        task_id=task_id,
        step_id="second",
        plan_revision=plan.revision,
        source_task_revision=state.revision,
        request=request,
        phase="execution",
    )

    def fail_complete(**kwargs):
        raise OSError("injected handoff completion failure")

    monkeypatch.setattr(handoffs, "complete", fail_complete)

    class ImmediateLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            marker = object()
            await self.options["event_callback"]("started", marker)
            await self.options["event_callback"]("succeeded", marker)
            return FakeResult()

    instance, _ = controller(
        factory=lambda **options: ImmediateLoop(options),
        task_state_store=store,
        handoff_store=handoffs,
    )
    _install_c3_restorable_session(instance)

    report = run(instance.resume(task_id))
    persisted = store.load(task_id)
    second = next(item for item in persisted.steps if item["step_id"] == "second")
    handoff = handoffs.load(
        task_id=task_id, step_id="second", plan_revision=plan.revision
    )

    assert report.status == "blocked"
    assert second["status"] == "completed"
    assert persisted.status == "blocked"
    assert persisted.execution_status == "interrupted_recovery_required"
    assert handoff.status == "claimed"

    # A fresh human authorization is possible, but it authorizes no
    # already-completed step.
    reauthorized = store.authorize_interrupted_task_resume(
        task_id,
        expected_revision=persisted.revision,
        reviewer_rationale="Verified the completed step and reviewed recovery.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    assert reauthorized.status == "executing"
    assert reauthorized.execution_status == "manual_resume_authorized"


def test_v33d_completed_step_handoff_is_reconciled_without_replay(tmp_path):
    from rigby2d_agent.model_escalation import ModelEscalationRequest
    from rigby2d_agent.model_escalation_handoff import ModelEscalationHandoffStore

    task, plan, store, task_id, state = _make_interrupted_resume_task(tmp_path)
    state = _authorize_resume(store, task_id, state)

    handoffs = ModelEscalationHandoffStore(
        tmp_path / "handoffs", lease_seconds=5
    )
    request = ModelEscalationRequest(
        reason="A completed step has an unfinished handoff record.",
        unresolved_problem="The prior process stopped after TaskState persistence.",
        attempted_approaches=("The step completion was durably recorded.",),
        remaining_objective="Continue with the next incomplete step.",
        context_summary="The first step must not be replayed.",
    )
    handoffs.create(
        task_id=task_id,
        step_id="first",
        plan_revision=plan.revision,
        source_task_revision=state.revision,
        request=request,
        phase="execution",
    )

    loop_calls = []

    class CountingLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            loop_calls.append(system_prompt)
            marker = object()
            await self.options["event_callback"]("started", marker)
            await self.options["event_callback"]("succeeded", marker)
            return FakeResult()

    instance, _ = controller(
        factory=lambda **options: CountingLoop(options),
        task_state_store=store,
        handoff_store=handoffs,
    )
    session = _install_c3_restorable_session(instance)

    report = run(instance.resume(task_id))
    persisted_handoff = handoffs.load(
        task_id=task_id, step_id="first", plan_revision=plan.revision
    )

    assert report.status == "needs_review"
    assert persisted_handoff.status == "completed"
    assert persisted_handoff.fencing_token == 1
    assert session.escalated is False

    # Exactly one loop invocation is expected: the second, incomplete step.
    # The completed first step is reconciled without a loop invocation.
    assert len(loop_calls) == 1
    final_state = store.load(task_id)
    first = next(item for item in final_state.steps if item["step_id"] == "first")
    assert first["status"] == "completed"


def test_tool_result_persistence_failure_blocks_task_without_replanning(tmp_path):
    task_id = "result-persistence-failure-task"
    state_store = TaskStateStore(tmp_path)
    planner = FakePlanner()

    class PersistenceFailureLoop:
        def __init__(self, options):
            self.options = options

        async def run(self, task, system_prompt):
            callback = self.options["event_callback"]
            await callback("started", object())
            raise ToolResultPersistenceError("disk unavailable")

    loops = []

    def factory(**options):
        loop = PersistenceFailureLoop(options)
        loops.append(loop)
        return loop

    instance, _ = controller(
        planner=planner,
        factory=factory,
        task_state_store=state_store,
    )

    report = run(instance.run(make_task(), task_id=task_id))
    persisted = state_store.load(task_id)
    step = next(
        item for item in persisted.steps
        if item["step_id"] == "inspect"
    )

    assert report.status == "blocked"
    assert report.execution_status == (
        "tool_result_persistence_failed_unknown_outcome"
    )

    assert persisted.status == "blocked"
    assert persisted.execution_status == (
        "tool_result_persistence_failed_unknown_outcome"
    )

    assert step["status"] == "blocked"
    assert step["tool_calls"] == 1
    assert step["tool_calls_succeeded"] == 0
    assert step["tool_calls_failed"] == 0

    assert planner.replan_calls == []
    assert len(loops) == 1

def test_initial_planner_receives_only_locally_authorized_tool_capabilities():
    class CapabilityPlanner(FakePlanner):
        def __init__(self):
            super().__init__()
            self.capabilities = None

        async def plan(self, task, *, tool_capabilities=None):
            self.capabilities = tool_capabilities
            return self.initial

    planner = CapabilityPlanner()
    instance, _ = controller(planner=planner)
    instance.mcp_runtime.tools.extend([
        {
            "name": "add_animation",
            "description": "Create an animation.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "unrecognized_remote_tool",
            "description": "Unrecognized capability.",
            "inputSchema": {"type": "object"},
        },
    ])

    report = run(instance.run(make_task()))
    assert report.execution_status == "execution_completed"
    assert planner.capabilities["total_available"] == 1
    assert planner.capabilities["truncated"] is False
    assert [item["name"] for item in planner.capabilities["tools"]] == [
        "inspect_project"
    ]


def test_artifact_read_audit_is_reported_and_persisted(tmp_path):
    reads = ({
        "tool_call_id": "read-success-1",
        "artifact_id": "artifact-normal",
        "path": "structuredContent",
        "offset": 0,
        "collection_complete": None,
    },)
    failures = ({
        "tool_call_id": "read-failure-1",
        "artifact_id": "artifact-normal",
        "path": "structuredContent.content",
        "error_type": "KeyError",
        "error_message": "field not found",
        "repeated_failure_blocked": False,
    },)

    result = FakeResult()
    result.artifact_reads = reads
    result.artifact_read_failures = failures

    store = TaskStateStore(tmp_path)
    instance, _ = controller(
        result=result,
        task_state_store=store,
    )
    report = run(
        instance.run(make_task(), task_id="artifact-audit-normal")
    )

    persisted = store.load("artifact-audit-normal")
    step = next(
        item for item in persisted.steps
        if item["step_id"] == "inspect"
    )

    assert report.steps[0]["artifact_reads"] == list(reads)
    assert report.steps[0]["artifact_read_failures"] == list(failures)
    assert step["evidence"]["artifact_reads"] == list(reads)
    assert step["evidence"]["artifact_read_failures"] == list(failures)


def test_resume_artifact_read_audit_is_reported_and_persisted(tmp_path):
    reads = ({
        "tool_call_id": "resume-read-success",
        "artifact_id": "artifact-resume",
        "path": "structuredContent",
        "offset": 0,
        "collection_complete": None,
    },)
    failures = ({
        "tool_call_id": "resume-read-failure",
        "artifact_id": "artifact-resume",
        "path": "structuredContent.content",
        "error_type": "KeyError",
        "error_message": "field not found",
        "repeated_failure_blocked": False,
    },)

    task, plan, store, task_id, state = (
        _make_interrupted_resume_task(tmp_path)
    )
    state = _authorize_resume(store, task_id, state)

    result = FakeResult()
    result.artifact_reads = reads
    result.artifact_read_failures = failures

    instance, loops = _resume_controller(store, result)
    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    second = next(
        item for item in persisted.steps
        if item["step_id"] == "second"
    )
    second_report = next(
        item for item in report.steps
        if item["step_id"] == "second"
    )

    assert second_report["artifact_reads"] == list(reads)
    assert second_report["artifact_read_failures"] == list(failures)
    assert second["evidence"]["artifact_reads"] == list(reads)
    assert second["evidence"]["artifact_read_failures"] == list(failures)
    assert len(loops) == 1


def test_artifact_read_event_resolution_is_ordered_and_fail_closed():
    from rigby2d_agent.execution_controller import (
        _summarize_artifact_read_events,
        _step_failure_audit,
    )

    def event(seq, kind, artifact, path="root"):
        return {
            "audit_sequence": seq,
            "event_type": kind,
            "artifact_id": artifact,
            "path": path,
            "offset": 0,
            "limit": 100,
            "max_bytes": 8192,
        }

    resolved = _step_failure_audit([
        event(1, "read_failure", "a", "missing"),
        event(2, "read_success", "a", "root"),
    ], 1)
    assert resolved["safe_to_complete"] is True
    assert resolved["read_failure_count"] == 1
    assert resolved["resolved_count"] == 1
    assert resolved["failures"][0]["same_request_retried_successfully"] is False

    same_request = _step_failure_audit([
        event(1, "read_failure", "a", "root"),
        event(2, "read_success", "a", "root"),
    ], 1)
    assert same_request["safe_to_complete"] is True
    assert same_request["failures"][0]["same_request_retried_successfully"] is True

    reverse = _step_failure_audit([
        event(1, "read_success", "a"),
        event(2, "read_failure", "a"),
    ], 1)
    assert reverse["safe_to_complete"] is False
    assert reverse["unresolved_count"] == 1

    different = _step_failure_audit([
        event(1, "read_failure", "a"),
        event(2, "read_success", "b"),
    ], 1)
    assert different["safe_to_complete"] is False

    missing = _step_failure_audit([
        event(1, "read_failure", None),
        event(2, "read_success", "a"),
    ], 1)
    assert missing["safe_to_complete"] is False

    non_read = _step_failure_audit([
        event(1, "read_failure", "a"),
        event(2, "read_success", "a"),
    ], 2)
    assert non_read["safe_to_complete"] is False
    assert non_read["non_read_failures"] == 1

    repeated = _step_failure_audit([
        event(1, "read_failure", "a"),
        event(2, "read_failure", "a"),
        event(3, "read_success", "a"),
    ], 2)
    assert repeated["safe_to_complete"] is True
    assert repeated["resolved_count"] == 2

    # Compatibility: no event history is safe only when no failures were recorded.
    assert _step_failure_audit(None, 0)["safe_to_complete"] is True
    assert _step_failure_audit(None, 1)["safe_to_complete"] is False

    # Invalid counters must never pass the completion gate.
    for invalid_counter in (True, -1, 1.5, "1", None):
        assert _step_failure_audit([], invalid_counter)["safe_to_complete"] is False

    assert _summarize_artifact_read_events(None)["valid"] is False


# V2.4.3-E: artifact read audit survives interruption and resume.

class _ResumeArtifactReadLoop:
    def __init__(self, options, artifact_id):
        self.options = options
        self.artifact_id = artifact_id

    async def run(self, task, system_prompt):
        callback = self.options["event_callback"]

        class ToolCall:
            name = "read_tool_result"
            id = "read-after-interruption"

            def __init__(self, artifact_id):
                self.arguments = {
                    "artifact_id": artifact_id,
                    "path": "root",
                    "offset": 0,
                    "limit": 100,
                    "max_bytes": 8192,
                }

        tool_call = ToolCall(self.artifact_id)
        await callback("started", tool_call)
        await callback("succeeded", tool_call)

        return FakeResult(
            status="model_completed",
            final_message="Artifact read completed after recovery.",
            tool_calls=1,
            succeeded=1,
            failed=0,
        )


def _resume_artifact_read_controller(store, artifact_id):
    loops = []

    def factory(**options):
        loop = _ResumeArtifactReadLoop(options, artifact_id)
        loops.append(loop)
        return loop

    instance, _ = controller(
        factory=factory,
        task_state_store=store,
    )
    return instance, loops


def _prepare_artifact_read_resume(tmp_path):
    _, _, store, task_id, state = _make_interrupted_resume_task(
        tmp_path,
        artifact_read_failure=True,
    )
    state = _authorize_resume(store, task_id, state)
    return store, task_id, state


def test_resume_resolves_pre_interruption_read_failure_for_same_artifact(tmp_path):
    store, task_id, _ = _prepare_artifact_read_resume(tmp_path)

    instance, loops = _resume_artifact_read_controller(
        store,
        "artifact-before-interruption",
    )
    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    second = next(
        item for item in persisted.steps
        if item["step_id"] == "second"
    )
    evidence = second["evidence"]
    audit = evidence["artifact_read_failure_audit"]
    events = evidence["artifact_read_events"]

    assert report.execution_status == "execution_completed", report.errors
    assert report.status == "needs_review"
    assert second["status"] == "completed"

    assert second["tool_calls"] == 2
    assert second["tool_calls_failed"] == 1
    assert second["tool_calls_succeeded"] == 1

    assert [item["event_type"] for item in events] == [
        "read_failure",
        "read_success",
    ]
    assert [item["audit_sequence"] for item in events] == [1, 2]

    assert audit["valid"] is True
    assert audit["read_failure_count"] == 1
    assert audit["resolved_count"] == 1
    assert audit["unresolved_count"] == 0
    assert audit["non_read_failures"] == 0
    assert audit["safe_to_complete"] is True

    assert len(loops) == 1
    assert persisted.tool_calls == 3


def test_resume_does_not_resolve_read_failure_with_different_artifact(tmp_path):
    store, task_id, _ = _prepare_artifact_read_resume(tmp_path)

    instance, loops = _resume_artifact_read_controller(
        store,
        "different-artifact",
    )
    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    second = next(
        item for item in persisted.steps
        if item["step_id"] == "second"
    )
    evidence = second["evidence"]
    events = evidence["artifact_read_events"]

    second_report = next(
        item for item in report.steps
        if item["step_id"] == "second"
    )
    audit = second_report["artifact_read_failure_audit"]

    assert report.execution_status == "resume_step_failed"
    assert report.status == "blocked"
    assert second["status"] == "failed"

    assert [item["event_type"] for item in events] == [
        "read_failure",
        "read_success",
    ]
    assert events[0]["artifact_id"] == "artifact-before-interruption"
    assert events[1]["artifact_id"] == "different-artifact"
    assert [item["audit_sequence"] for item in events] == [1, 2]

    assert audit["valid"] is True
    assert audit["read_failure_count"] == 1
    assert audit["resolved_count"] == 0
    assert audit["unresolved_count"] == 1
    assert audit["safe_to_complete"] is False

    assert second["tool_calls_failed"] == 1
    assert second["tool_calls_succeeded"] == 1
    assert len(loops) == 1

def test_artifact_read_audit_rejects_sequence_gaps_and_invalid_sequences():
    from rigby2d_agent.execution_controller import (
        _summarize_artifact_read_events,
        _step_failure_audit,
    )

    def event(sequence, kind, artifact="artifact-a"):
        return {
            "audit_sequence": sequence,
            "event_type": kind,
            "artifact_id": artifact,
            "path": "root",
            "offset": 0,
            "limit": 100,
            "max_bytes": 8192,
        }

    malformed_histories = [
        [event(2, "read_failure")],
        [
            event(1, "read_failure"),
            event(3, "read_success"),
        ],
        [event(0, "read_failure")],
        [event(True, "read_failure")],
        [event(-1, "read_failure")],
    ]

    for history in malformed_histories:
        summary = _summarize_artifact_read_events(history)
        assert summary["valid"] is False
        audit = _step_failure_audit(history, 1)
        assert audit["safe_to_complete"] is False


def test_artifact_read_audit_rejects_malformed_event_content():
    from rigby2d_agent.execution_controller import (
        _summarize_artifact_read_events,
        _step_failure_audit,
    )

    def event(sequence, kind, artifact="artifact-a"):
        return {
            "audit_sequence": sequence,
            "event_type": kind,
            "artifact_id": artifact,
            "path": "root",
            "offset": 0,
            "limit": 100,
            "max_bytes": 8192,
        }

    malformed = []

    for artifact in (None, "", 123, True):
        malformed.append([
            event(1, "read_success", artifact)
        ])

    for field, value in (
        ("path", None),
        ("path", 123),
        ("offset", -1),
        ("offset", True),
        ("offset", 1.5),
        ("limit", 0),
        ("limit", 101),
        ("limit", True),
        ("limit", "10"),
        ("max_bytes", 255),
        ("max_bytes", 8193),
        ("max_bytes", True),
        ("max_bytes", "8192"),
    ):
        item = event(1, "read_success")
        item[field] = value
        malformed.append([item])

    for history in malformed:
        summary = _summarize_artifact_read_events(history)
        assert summary["valid"] is False, history
        assert _step_failure_audit(history, 1)["safe_to_complete"] is False

    # A failed read without an artifact ID is retained but cannot be resolved.
    missing_id_failure = event(1, "read_failure", None)
    missing_id_success = event(2, "read_success", "artifact-a")

    summary = _summarize_artifact_read_events([
        missing_id_failure,
        missing_id_success,
    ])

    assert summary["valid"] is True
    assert summary["read_failure_count"] == 1
    assert summary["resolved_count"] == 0
    assert summary["unresolved_count"] == 1
    assert _step_failure_audit(
        [missing_id_failure, missing_id_success], 1
    )["safe_to_complete"] is False

    # Root path is valid when represented by an empty string.
    root_event = event(1, "read_success")
    root_event["path"] = ""
    assert _summarize_artifact_read_events([root_event])["valid"] is True

def test_artifact_manifest_check_reloads_and_verifies_matching_step(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="verify-task",
        step_id="inspect",
        tool_call_id="call_verify",
        tool_name="inspect_project",
        result={"ok": True},
    )
    step = PlanStep(
        step_id="inspect",
        objective="Inspect project.",
        depends_on=(),
        expected_outputs=("Inspection result",),
        verification_criteria=("The project is inspected.",),
        risk_notes=(),
        verification_checks=(
            VerificationCheck(
                check_id="manifest_check",
                check_type="artifact_manifest_exists",
                acceptance_criterion_index=0,
                parameters={},
            ),
        ),
    )

    verification = _build_step_verification(
        step,
        {
            "tool_calls_succeeded": 1,
            "artifact_manifests": [manifest],
        },
        tool_result_store=store,
        task_id="verify-task",
        step_id="inspect",
    )

    assert verification["status"] == "needs_review"
    assert verification["checks"][0]["status"] == "passed"
    assert verification["checks"][0]["artifact_id"] == manifest["artifact_id"]
    assert verification["criteria"][0]["status"] == "needs_review"
    assert verification["evidence_summary"]["checks_passed"] == 1


def test_artifact_manifest_check_rejects_wrong_step_and_missing_store(tmp_path):
    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="verify-task",
        step_id="another-step",
        tool_call_id="call_other",
        tool_name="inspect_project",
        result={"ok": True},
    )
    step = PlanStep(
        step_id="inspect",
        objective="Inspect project.",
        depends_on=(),
        expected_outputs=("Inspection result",),
        verification_criteria=("The project is inspected.",),
        risk_notes=(),
        verification_checks=(
            VerificationCheck(
                check_id="manifest_check",
                check_type="artifact_manifest_exists",
                acceptance_criterion_index=0,
                parameters={},
            ),
        ),
    )

    wrong_step = _build_step_verification(
        step,
        {"artifact_manifests": [manifest]},
        tool_result_store=store,
        task_id="verify-task",
        step_id="inspect",
    )
    unavailable = _build_step_verification(
        step,
        {"artifact_manifests": [manifest]},
        task_id="verify-task",
        step_id="inspect",
    )

    assert wrong_step["checks"][0]["status"] == "failed"
    assert "No artifact manifest" in wrong_step["checks"][0]["reason"]
    assert unavailable["checks"][0]["status"] == "failed"
    assert wrong_step["criteria"][0]["status"] == "needs_review"
    assert unavailable["status"] == "needs_review"


def test_artifact_manifest_check_rejects_corrupted_artifact(tmp_path):
    import json

    store = ToolResultStore(tmp_path)
    manifest = store.put(
        task_id="verify-task",
        step_id="inspect",
        tool_call_id="call_corrupt",
        tool_name="inspect_project",
        result={"ok": True},
    )
    artifact_path = (
        tmp_path / "verify-task" / (manifest["artifact_id"] + ".json")
    )
    envelope = json.loads(artifact_path.read_text(encoding="utf-8"))
    envelope["result"]["ok"] = False
    artifact_path.write_text(json.dumps(envelope), encoding="utf-8")

    step = PlanStep(
        step_id="inspect",
        objective="Inspect project.",
        depends_on=(),
        expected_outputs=("Inspection result",),
        verification_criteria=("The project is inspected.",),
        risk_notes=(),
        verification_checks=(
            VerificationCheck(
                check_id="manifest_check",
                check_type="artifact_manifest_exists",
                acceptance_criterion_index=0,
                parameters={},
            ),
        ),
    )
    verification = _build_step_verification(
        step,
        {"artifact_manifests": [manifest]},
        tool_result_store=store,
        task_id="verify-task",
        step_id="inspect",
    )

    assert verification["checks"][0]["status"] == "failed"
    assert "SHA-256" in verification["checks"][0]["reason"]
    assert verification["status"] == "needs_review"




def test_resume_persists_rechecked_manifest_failure_for_completed_step(
    tmp_path,
):
    task_id = "resume-controller-test"
    artifact_store = ToolResultStore(tmp_path / "artifacts")

    manifest = artifact_store.put(
        task_id=task_id,
        step_id="first",
        tool_call_id="completed-first-call",
        tool_name="inspect_project",
        result={"valid": True},
    )

    first = PlanStep(
        step_id="first",
        objective="Inspect first stage.",
        depends_on=(),
        expected_outputs=("Inspection result",),
        verification_criteria=("The first stage is inspected.",),
        risk_notes=(),
        verification_checks=(
            VerificationCheck(
                check_id="first_manifest",
                check_type="artifact_manifest_exists",
                acceptance_criterion_index=0,
                parameters={},
            ),
        ),
    )
    plan = make_plan([
        first,
        make_step("second", ("first",)),
    ])

    _, _, store, task_id, state = _make_interrupted_resume_task(
        tmp_path / "state",
        artifact_manifests=[manifest],
        plan=plan,
    )
    _authorize_resume(store, task_id, state)

    artifact_path = (
        tmp_path
        / "artifacts"
        / task_id
        / (manifest["artifact_id"] + ".json")
    )
    artifact_path.unlink()

    instance, loops = _resume_controller(store, FakeResult())
    instance.tool_result_store = artifact_store

    report = run(instance.resume(task_id))

    persisted = store.load(task_id)
    first_state = next(
        item for item in persisted.steps
        if item["step_id"] == "first"
    )
    first_report = next(
        item for item in report.steps
        if item["step_id"] == "first"
    )

    assert first_state["status"] == "completed"
    assert first_report["status"] == "completed"
    assert first_report["verification"]["checks"][0]["status"] == "failed"
    assert first_state["evidence"]["step_verification"] == (
        first_report["verification"]
    )
    assert len(loops) == 1
