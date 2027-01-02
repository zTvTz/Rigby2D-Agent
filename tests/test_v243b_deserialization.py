import pytest

from rigby2d_agent.task_understanding import (
    TaskDefinition,
    TaskUnderstandingError,
)
from rigby2d_agent.dynamic_planner import (
    ExecutionPlan,
    PlanningError,
    PlanStep,
)


def make_task():
    return TaskDefinition(
        schema_version="1.0",
        original_request="Inspect the project.",
        goal="Inspect the project.",
        scope=("Project structure",),
        constraints=("Do not modify project files.",),
        expected_artifacts=("Inspection report",),
        acceptance_criteria=("Report structure.",),
        risk_level="low",
        allowed_operations=("inspect",),
        clarification_required=False,
        clarification_questions=(),
    )


def make_plan(revision=1):
    return ExecutionPlan(
        schema_version="1.1",
        task_goal="Inspect the project.",
        rationale="Inspect the requested project.",
        steps=(
            PlanStep(
                step_id="inspect",
                objective="Inspect project files.",
                depends_on=(),
                expected_outputs=("Inspection result",),
                verification_criteria=("Tool evidence is present.",),
                risk_notes=(),
            ),
        ),
        replan_rationale="" if revision == 1 else "Adjust after feedback.",
        revision=revision,
    )


def test_task_definition_round_trip():
    original = make_task()
    restored = TaskDefinition.from_dict(original.to_dict())
    assert restored == original


def test_task_definition_rejects_unknown_field():
    payload = make_task().to_dict()
    payload["unexpected"] = True
    with pytest.raises(TaskUnderstandingError):
        TaskDefinition.from_dict(payload)


def test_task_definition_rejects_missing_field():
    payload = make_task().to_dict()
    del payload["original_request"]
    with pytest.raises(TaskUnderstandingError):
        TaskDefinition.from_dict(payload)


def test_task_definition_rejects_invalid_boolean():
    payload = make_task().to_dict()
    payload["clarification_required"] = 1
    with pytest.raises(TaskUnderstandingError):
        TaskDefinition.from_dict(payload)


def test_execution_plan_round_trip_initial():
    original = make_plan()
    restored = ExecutionPlan.from_dict(
        original.to_dict(),
        expected_goal="Inspect the project.",
    )
    assert restored == original


def test_execution_plan_round_trip_replan():
    original = make_plan(revision=2)
    restored = ExecutionPlan.from_dict(
        original.to_dict(),
        expected_goal="Inspect the project.",
    )
    assert restored == original


def test_execution_plan_rejects_unknown_field():
    payload = make_plan().to_dict()
    payload["unexpected"] = True
    with pytest.raises(PlanningError):
        ExecutionPlan.from_dict(
            payload,
            expected_goal="Inspect the project.",
        )


def test_execution_plan_rejects_boolean_revision():
    payload = make_plan().to_dict()
    payload["revision"] = True
    with pytest.raises(PlanningError):
        ExecutionPlan.from_dict(
            payload,
            expected_goal="Inspect the project.",
        )


def test_execution_plan_rejects_wrong_goal():
    with pytest.raises(PlanningError):
        ExecutionPlan.from_dict(
            make_plan().to_dict(),
            expected_goal="Different task.",
        )


def test_execution_plan_rejects_invalid_dependency():
    payload = make_plan().to_dict()
    payload["steps"][0]["depends_on"] = ["missing"]
    with pytest.raises(PlanningError):
        ExecutionPlan.from_dict(
            payload,
            expected_goal="Inspect the project.",
        )
