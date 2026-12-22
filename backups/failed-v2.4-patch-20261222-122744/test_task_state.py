import json
import pytest

from rigby2d_agent.task_state import (
    TaskState,
    TaskStateError,
    TaskStateStore,
)


def make_store(tmp_path):
    store = TaskStateStore(tmp_path)
    plan = {
        "revision": 1,
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect project",
                "depends_on": [],
            },
            {
                "step_id": "edit",
                "objective": "Edit project",
                "depends_on": ["inspect"],
            },
        ],
    }
    state = store.create(
        "task-001",
        task_definition={"goal": "Update project"},
        plan=plan,
    )
    return store, state


def test_create_and_load_round_trip(tmp_path):
    store, created = make_store(tmp_path)
    loaded = store.load("task-001")
    assert loaded == created
    assert loaded.steps[0]["status"] == "pending"
    assert loaded.revision == 0


def test_duplicate_task_is_rejected(tmp_path):
    store, _ = make_store(tmp_path)
    with pytest.raises(TaskStateError, match="already exists"):
        store.create("task-001")


def test_invalid_task_id_cannot_escape_directory(tmp_path):
    store = TaskStateStore(tmp_path)
    with pytest.raises(TaskStateError):
        store.create("../outside")


def test_task_transition_checks_state_machine(tmp_path):
    store, _ = make_store(tmp_path)
    state = store.transition_task("task-001", "planning")
    assert state.status == "planning"
    state = store.transition_task("task-001", "executing")
    assert state.status == "executing"
    with pytest.raises(TaskStateError, match="Invalid task transition"):
        store.transition_task("task-001", "created")


def test_step_cannot_become_ready_before_dependencies_complete(tmp_path):
    store, _ = make_store(tmp_path)
    with pytest.raises(TaskStateError, match="dependencies"):
        store.transition_step("task-001", "edit", "ready")


def test_step_completion_requires_success_evidence(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")

    with pytest.raises(TaskStateError, match="Completion requires"):
        store.transition_step(
            "task-001", "inspect", "completed",
            evidence={"tool_calls_succeeded": 0},
            final_message="Done",
        )

    with pytest.raises(TaskStateError, match="Completion requires"):
        store.transition_step(
            "task-001", "inspect", "completed",
            evidence={"tool_calls_succeeded": 1},
            final_message=" ",
        )


def test_step_completion_and_dependency_release(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    state = store.transition_step(
        "task-001", "inspect", "completed",
        evidence={"tool_calls_succeeded": 1, "tool": "inspect_project"},
        final_message="Inspection completed.",
        tool_calls=1,
        tool_calls_succeeded=1,
    )
    assert state.steps[0]["status"] == "completed"
    state = store.transition_step("task-001", "edit", "ready")
    assert state.steps[1]["status"] == "ready"


def test_completed_step_cannot_be_reopened(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    store.transition_step(
        "task-001", "inspect", "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Done",
    )
    with pytest.raises(TaskStateError, match="Invalid step transition"):
        store.transition_step("task-001", "inspect", "running")


def test_optimistic_revision_rejects_stale_writer(tmp_path):
    store, original = make_store(tmp_path)
    updated = store.transition_task(
        "task-001", "planning", expected_revision=original.revision
    )
    assert updated.revision == 1

    with pytest.raises(TaskStateError, match="Stale state revision"):
        store.transition_task(
            "task-001", "executing", expected_revision=original.revision
        )


def test_revision_increments_on_each_update(tmp_path):
    store, _ = make_store(tmp_path)
    first = store.transition_task("task-001", "planning")
    second = store.transition_task("task-001", "executing")
    assert first.revision == 1
    assert second.revision == 2


def test_recovery_marks_running_step_failed_and_task_blocked(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")

    recovered = store.recover_interrupted("task-001")
    assert recovered.status == "blocked"
    assert recovered.execution_status == "interrupted_recovery_required"
    assert recovered.steps[0]["status"] == "failed"
    assert "Interrupted" in recovered.steps[0]["error"]


def test_recovery_does_not_change_completed_steps(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    store.transition_step(
        "task-001", "inspect", "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Done",
    )
    state = store.load("task-001")
    recovered = store.recover_interrupted("task-001")
    assert recovered == state


def test_corrupt_json_is_rejected(tmp_path):
    store, _ = make_store(tmp_path)
    (tmp_path / "task-001.json").write_text("{invalid", encoding="utf-8")
    with pytest.raises(TaskStateError, match="Cannot read"):
        store.load("task-001")


def test_duplicate_json_keys_are_rejected(tmp_path):
    store, _ = make_store(tmp_path)
    (tmp_path / "task-001.json").write_text(
        '{"task_id":"a","task_id":"b"}', encoding="utf-8"
    )
    with pytest.raises(TaskStateError, match="Duplicate JSON key"):
        store.load("task-001")


def test_unknown_schema_version_is_rejected(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["schema_version"] = "999"
    (tmp_path / "task-001.json").write_text(
        json.dumps(data), encoding="utf-8"
    )
    with pytest.raises(TaskStateError, match="Unsupported schema"):
        store.load("task-001")


def test_unknown_state_fields_are_rejected(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["unexpected"] = True
    with pytest.raises(TaskStateError, match="Invalid state fields"):
        TaskState.from_dict(data)


def test_state_serialization_is_json_compatible(tmp_path):
    store, state = make_store(tmp_path)
    encoded = json.dumps(state.to_dict(), ensure_ascii=False)
    assert '"task-001"' in encoded
    assert store.load("task-001").to_dict() == state.to_dict()


def test_failed_step_can_be_retried_but_not_assumed_complete(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    store.transition_step(
        "task-001", "inspect", "failed", error="Tool failed"
    )
    state = store.transition_step("task-001", "inspect", "ready")
    assert state.steps[0]["status"] == "ready"


def test_counters_reject_boolean_values(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["tool_calls"] = True
    with pytest.raises(TaskStateError, match="non-negative integer"):
        TaskState.from_dict(data)


def test_save_cannot_bypass_task_transition_rules(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["status"] = "executing"
    with pytest.raises(TaskStateError, match="Invalid task transition"):
        store.save(TaskState.from_dict(data))


def test_save_cannot_mark_task_completed_without_acceptance(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    store.transition_step(
        "task-001", "inspect", "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Inspection complete",
    )
    store.transition_step("task-001", "edit", "ready")
    store.transition_step("task-001", "edit", "running")
    store.transition_step(
        "task-001", "edit", "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Edit complete",
    )
    store.transition_task("task-001", "needs_review")

    state = store.load("task-001")
    data = state.to_dict()
    data["status"] = "completed"
    with pytest.raises(TaskStateError, match="verified acceptance"):
        store.save(TaskState.from_dict(data))


def test_save_cannot_bypass_step_transition_rules(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["steps"][0]["status"] = "completed"
    data["steps"][0]["evidence"] = {"tool_calls_succeeded": 1}
    data["steps"][0]["final_message"] = "Done"
    data["steps"][0]["tool_calls"] = 1
    data["steps"][0]["tool_calls_succeeded"] = 1
    data["tool_calls"] = 1

    with pytest.raises(TaskStateError, match="Invalid step transition"):
        store.save(TaskState.from_dict(data))


def test_task_cannot_enter_review_with_incomplete_steps(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    with pytest.raises(TaskStateError, match="incomplete steps"):
        store.transition_task("task-001", "needs_review")


# V2.3.1-V2.3.4 regression tests

def test_state_rejects_dependency_cycles(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()

    data["steps"][0]["depends_on"] = ["edit"]
    data["plan"]["steps"][0]["depends_on"] = ["edit"]

    with pytest.raises(TaskStateError, match="cycle"):
        TaskState.from_dict(data)


def test_state_rejects_plan_state_mismatch(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["plan"]["steps"][0]["objective"] = "Different objective"

    with pytest.raises(TaskStateError, match="inconsistent"):
        TaskState.from_dict(data)


def test_step_counters_cannot_exceed_total(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()

    data["steps"][0]["tool_calls"] = 1
    data["steps"][0]["tool_calls_succeeded"] = 1
    data["steps"][0]["tool_calls_failed"] = 1
    data["tool_calls"] = 1

    with pytest.raises(TaskStateError, match="exceed total"):
        TaskState.from_dict(data)


def test_task_tool_call_total_must_match_step_totals(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()

    data["steps"][0]["tool_calls"] = 1

    with pytest.raises(TaskStateError, match="sum of step"):
        TaskState.from_dict(data)


def test_save_rejects_task_definition_and_plan_mutation(tmp_path):
    store, state = make_store(tmp_path)

    data = state.to_dict()
    data["task_definition"]["goal"] = "Tampered goal"

    with pytest.raises(TaskStateError, match="immutable"):
        store.save(TaskState.from_dict(data))

    data = state.to_dict()
    data["plan"]["rationale"] = "Tampered rationale"

    with pytest.raises(TaskStateError, match="immutable"):
        store.save(TaskState.from_dict(data))


def test_save_rejects_step_mutation_without_transition(tmp_path):
    store, state = make_store(tmp_path)
    data = state.to_dict()
    data["steps"][0]["final_message"] = "Unexpected modification"

    with pytest.raises(TaskStateError, match="without a status transition"):
        store.save(TaskState.from_dict(data))


def test_save_requires_append_only_errors_and_warnings(tmp_path):
    store, state = make_store(tmp_path)

    data = state.to_dict()
    data["warnings"].append("New warning")
    updated = store.save(TaskState.from_dict(data))

    data = updated.to_dict()
    data["warnings"] = []

    with pytest.raises(TaskStateError, match="append-only"):
        store.save(TaskState.from_dict(data))


def test_completion_derives_tool_counters_from_evidence(tmp_path):
    store, state = make_store(tmp_path)

    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")

    updated = store.transition_step(
        "task-001",
        "inspect",
        "completed",
        evidence={
            "tool_calls": 3,
            "tool_calls_succeeded": 2,
            "tool_calls_failed": 1,
        },
        final_message="Inspection completed.",
    )

    step = updated.steps[0]

    assert step["tool_calls"] == 3
    assert step["tool_calls_succeeded"] == 2
    assert step["tool_calls_failed"] == 1
    assert updated.tool_calls == 3


def _make_replan_store(tmp_path):
    store = TaskStateStore(tmp_path)
    plan = {
        "schema_version": "1.0",
        "task_goal": "Inspect the project.",
        "rationale": "Initial plan.",
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect the project.",
                "depends_on": [],
                "expected_outputs": ["Inspection result"],
                "verification_criteria": ["Inspection evidence exists"],
                "risk_notes": [],
            },
            {
                "step_id": "report",
                "objective": "Prepare the report.",
                "depends_on": ["inspect"],
                "expected_outputs": ["Report"],
                "verification_criteria": ["Report exists"],
                "risk_notes": [],
            },
        ],
        "replan_rationale": "",
        "revision": 1,
    }
    state = store.create(
        "replan-task",
        task_definition={"goal": "Inspect the project."},
        plan=plan,
    )
    return store, state, plan


def _revised_plan(old_plan, *, steps=None):
    result = json.loads(json.dumps(old_plan))
    result["revision"] += 1
    result["replan_rationale"] = "Adjust after execution feedback."
    if steps is not None:
        result["steps"] = steps
    return result


def test_recovery_preserves_error_evidence_counters_and_message(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step(
        "task-001",
        "inspect",
        "running",
        evidence={"tool": "inspect_project", "checkpoint": "before_shutdown"},
        error="Existing diagnostic",
        final_message="Partial execution message",
        tool_calls=3,
        tool_calls_succeeded=2,
        tool_calls_failed=1,
    )

    before = store.load("task-001")
    recovered = store.recover_interrupted("task-001")
    step = recovered.steps[0]
    old_step = before.steps[0]

    assert recovered.status == "blocked"
    assert recovered.execution_status == "interrupted_recovery_required"
    assert step["status"] == "failed"
    assert "Existing diagnostic" in step["error"]
    assert "Interrupted by process shutdown" in step["error"]
    assert step["evidence"] == old_step["evidence"]
    assert step["tool_calls"] == old_step["tool_calls"] == 3
    assert step["tool_calls_succeeded"] == old_step["tool_calls_succeeded"] == 2
    assert step["tool_calls_failed"] == old_step["tool_calls_failed"] == 1
    assert step["final_message"] == old_step["final_message"]


def test_recovery_is_idempotent_after_first_recovery(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")

    first = store.recover_interrupted("task-001")
    second = store.recover_interrupted("task-001")

    assert second == first
    assert second.revision == first.revision


def test_replan_increments_revisions_and_archives_changed_failed_step(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    store.transition_step(
        "replan-task",
        "inspect",
        "failed",
        evidence={"tool": "inspect_project", "detail": "partial"},
        error="Inspection attempt failed",
        final_message="Partial result",
        tool_calls=2,
        tool_calls_succeeded=1,
        tool_calls_failed=1,
    )

    changed_steps = json.loads(json.dumps(plan["steps"]))
    changed_steps[0]["objective"] = "Inspect using an alternate approach."
    proposed = _revised_plan(plan, steps=changed_steps)

    before = store.load("replan-task")
    after = store.replan(
        "replan-task",
        proposed,
        expected_revision=before.revision,
    )

    assert after.revision == before.revision + 1
    assert after.replans == before.replans + 1
    assert after.plan["revision"] == 2
    assert after.steps[0]["status"] == "pending"
    assert after.steps[0]["objective"] == "Inspect using an alternate approach."
    assert after.steps[0]["tool_calls"] == 0
    assert any(
        "Inspection attempt failed" in item
        and "inspect_project" in item
        for item in after.errors
    )


def test_replan_preserves_unchanged_step_records(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    completed = store.transition_step(
        "replan-task",
        "inspect",
        "completed",
        evidence={"tool_calls_succeeded": 1, "tool": "inspect_project"},
        final_message="Inspection complete",
    )

    proposed = _revised_plan(plan)
    after = store.replan(
        "replan-task",
        proposed,
        expected_revision=completed.revision,
    )

    assert after.steps[0] == completed.steps[0]
    assert after.steps[1]["status"] == "pending"


def test_replan_rejects_stale_revision(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    before = store.load("replan-task")

    with pytest.raises(TaskStateError, match="Stale task revision"):
        store.replan(
            "replan-task",
            _revised_plan(plan),
            expected_revision=before.revision + 10,
        )

    assert store.load("replan-task") == before


def test_replan_rejects_modifying_completed_step(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    store.transition_step(
        "replan-task",
        "inspect",
        "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Done",
    )

    changed_steps = json.loads(json.dumps(plan["steps"]))
    changed_steps[0]["risk_notes"] = ["Changed after completion"]
    proposed = _revised_plan(plan, steps=changed_steps)
    before = store.load("replan-task")

    with pytest.raises(TaskStateError, match="cannot modify completed step"):
        store.replan("replan-task", proposed)

    assert store.load("replan-task") == before


def test_replan_rejects_removing_completed_step(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    store.transition_step(
        "replan-task",
        "inspect",
        "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Done",
    )

    proposed = _revised_plan(plan, steps=[plan["steps"][1]])
    before = store.load("replan-task")

    with pytest.raises(TaskStateError, match="cannot remove completed step"):
        store.replan("replan-task", proposed)

    assert store.load("replan-task") == before


def test_replan_rejects_running_step(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    before = store.load("replan-task")

    with pytest.raises(TaskStateError, match="while a step is running"):
        store.replan("replan-task", _revised_plan(plan))

    assert store.load("replan-task") == before


def test_replan_archives_removed_failed_step(tmp_path):
    store, _, plan = _make_replan_store(tmp_path)
    store.transition_task("replan-task", "planning")
    store.transition_task("replan-task", "executing")
    store.transition_step("replan-task", "inspect", "ready")
    store.transition_step("replan-task", "inspect", "running")
    store.transition_step(
        "replan-task",
        "inspect",
        "failed",
        evidence={"tool": "inspect_project"},
        error="Old failed attempt",
        final_message="Partial",
        tool_calls=1,
        tool_calls_succeeded=0,
        tool_calls_failed=1,
    )

    proposed = _revised_plan(plan, steps=[plan["steps"][1]])
    # The report step depends on inspect, so make it independent for this test.
    proposed["steps"][0]["depends_on"] = []
    before = store.load("replan-task")

    after = store.replan(
        "replan-task",
        proposed,
        expected_revision=before.revision,
    )

    assert [step["step_id"] for step in after.steps] == ["report"]
    assert any(
        "Old failed attempt" in item and "inspect_project" in item
        for item in after.errors
    )
