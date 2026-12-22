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


def test_recovery_preserves_interrupted_step_data(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step(
        "task-001",
        "inspect",
        "running",
        error="Original tool error",
        evidence={"checkpoint": "before_shutdown"},
        final_message="Partial execution result",
        tool_calls=2,
        tool_calls_succeeded=1,
        tool_calls_failed=1,
    )

    recovered = store.recover_interrupted("task-001")
    step = recovered.steps[0]

    assert recovered.status == "blocked"
    assert step["status"] == "failed"
    assert "Original tool error" in step["error"]
    assert "Interrupted by process shutdown" in step["error"]
    assert step["evidence"] == {"checkpoint": "before_shutdown"}
    assert step["final_message"] == "Partial execution result"
    assert step["tool_calls"] == 2
    assert step["tool_calls_succeeded"] == 1
    assert step["tool_calls_failed"] == 1
    assert recovered.tool_calls == 2


def test_recovery_is_idempotent(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")

    first = store.recover_interrupted("task-001")
    second = store.recover_interrupted("task-001")

    assert second == first
    assert second.revision == first.revision
    assert second.warnings.count(
        "Interrupted execution was not automatically resumed."
    ) == 1
