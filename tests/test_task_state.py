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



# V2.4.1 Replan persistence tests

def make_replan_store(tmp_path):
    store = TaskStateStore(tmp_path)

    first = {
        "step_id": "inspect",
        "objective": "Inspect project",
        "depends_on": [],
        "expected_outputs": ["Inspection report"],
        "verification_criteria": ["Report exists"],
        "risk_notes": [],
    }
    second = {
        "step_id": "edit",
        "objective": "Edit project",
        "depends_on": ["inspect"],
        "expected_outputs": ["Updated project"],
        "verification_criteria": ["Changes are present"],
        "risk_notes": [],
    }

    plan = {
        "schema_version": "1.0",
        "task_goal": "Update project",
        "rationale": "Inspect before editing.",
        "steps": [first, second],
        "replan_rationale": "",
        "revision": 1,
    }

    store.create(
        "replan-001",
        task_definition={"goal": "Update project"},
        plan=plan,
    )
    store.transition_task("replan-001", "planning")
    store.transition_task("replan-001", "executing")

    return store, first, second


def make_revised_plan(first, second, *, extra=None):
    steps = [dict(first), dict(second)]
    if extra is not None:
        steps.append(dict(extra))

    return {
        "schema_version": "1.0",
        "task_goal": "Update project",
        "rationale": "Revised execution sequence.",
        "steps": steps,
        "replan_rationale": "Additional work is required.",
        "revision": 2,
    }


def complete_inspect_step(store):
    store.transition_step("replan-001", "inspect", "ready")
    store.transition_step("replan-001", "inspect", "running")
    return store.transition_step(
        "replan-001",
        "inspect",
        "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Inspection completed.",
        tool_calls=1,
        tool_calls_succeeded=1,
    )


def test_apply_replan_persists_plan_and_projection_atomically(tmp_path):
    store, first, second = make_replan_store(tmp_path)

    revised = make_revised_plan(
        first,
        second,
        extra={
            "step_id": "verify",
            "objective": "Verify changes",
            "depends_on": ["edit"],
            "expected_outputs": ["Verification report"],
            "verification_criteria": ["Report confirms changes"],
            "risk_notes": [],
        },
    )

    before = store.load("replan-001")
    result = store.apply_replan(
        "replan-001",
        revised,
        expected_revision=before.revision,
    )
    loaded = store.load("replan-001")

    assert result == loaded
    assert loaded.revision == before.revision + 1
    assert loaded.replans == before.replans + 1
    assert loaded.plan == revised
    assert [item["step_id"] for item in loaded.steps] == [
        "inspect", "edit", "verify"
    ]
    assert all(item["status"] == "pending" for item in loaded.steps)


def test_apply_replan_preserves_completed_step_exactly(tmp_path):
    store, first, second = make_replan_store(tmp_path)
    completed = complete_inspect_step(store)
    original_completed = completed.steps[0]

    revised = make_revised_plan(first, second)
    result = store.apply_replan(
        "replan-001",
        revised,
        expected_revision=completed.revision,
    )

    assert result.steps[0] == original_completed
    assert result.steps[0]["status"] == "completed"
    assert result.steps[0]["evidence"] == {
        "tool_calls_succeeded": 1
    }
    assert result.tool_calls == 1


def test_apply_replan_rejects_modification_of_completed_step(tmp_path):
    store, first, second = make_replan_store(tmp_path)
    completed = complete_inspect_step(store)

    changed = dict(first)
    changed["objective"] = "Different inspection"

    revised = make_revised_plan(changed, second)

    with pytest.raises(TaskStateError, match="modify completed step"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=completed.revision,
        )


def test_apply_replan_rejects_stale_revision(tmp_path):
    store, first, second = make_replan_store(tmp_path)
    before = store.load("replan-001")

    store.transition_step("replan-001", "inspect", "ready")

    revised = make_revised_plan(first, second)

    with pytest.raises(TaskStateError, match="Stale state revision"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=before.revision,
        )


def test_apply_replan_rejects_wrong_plan_revision(tmp_path):
    store, first, second = make_replan_store(tmp_path)
    before = store.load("replan-001")

    revised = make_revised_plan(first, second)
    revised["revision"] = 3

    with pytest.raises(TaskStateError, match="exactly one"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=before.revision,
        )


def test_apply_replan_rejects_changed_step_with_tool_history(tmp_path):
    store, first, second = make_replan_store(tmp_path)

    store.transition_step("replan-001", "inspect", "ready")
    store.transition_step("replan-001", "inspect", "running")
    failed = store.transition_step(
        "replan-001",
        "inspect",
        "failed",
        error="Inspection tool failed.",
        tool_calls=1,
        tool_calls_failed=1,
    )

    changed = dict(first)
    changed["objective"] = "Replace inspection objective"
    revised = make_revised_plan(changed, second)

    with pytest.raises(TaskStateError, match="recorded tool calls"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=failed.revision,
        )


def test_apply_replan_rejects_dependency_cycle(tmp_path):
    store, first, second = make_replan_store(tmp_path)
    before = store.load("replan-001")

    changed_first = dict(first)
    changed_second = dict(second)
    changed_first["depends_on"] = ["edit"]

    revised = make_revised_plan(changed_first, changed_second)

    with pytest.raises(TaskStateError, match="cycle"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=before.revision,
        )


def test_apply_replan_write_failure_keeps_disk_state_unchanged(
    tmp_path,
    monkeypatch,
):
    store, first, second = make_replan_store(tmp_path)
    before = store.load("replan-001")
    revised = make_revised_plan(first, second)

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="Simulated"):
        store.apply_replan(
            "replan-001",
            revised,
            expected_revision=before.revision,
        )

    assert store.load("replan-001") == before

# V2.4.3 interrupted retry authorization tests

def make_interrupted_retry_store(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    recovered = store.recover_interrupted("task-001")
    return store, recovered


def test_v243_interrupted_retry_authorization_succeeds_and_audits(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    authorized = store.authorize_interrupted_step_retry(
        "task-001", "inspect",
        expected_revision=recovered.revision,
        reviewer_rationale="Reviewed external state; retry is necessary.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    assert authorized.status == "blocked"
    assert authorized.execution_status == "interrupted_recovery_required"
    assert authorized.steps[0]["status"] == "ready"
    assert authorized.revision == recovered.revision + 1
    assert len(authorized.warnings) == len(recovered.warnings) + 1
    audit = authorized.warnings[-1]
    assert audit.startswith("manual_retry_authorization:v1:")
    payload = json.loads(audit.split(":", 2)[2])
    assert payload["step_id"] == "inspect"
    assert payload["source_revision"] == recovered.revision
    assert payload["reviewer_rationale"] == (
        "Reviewed external state; retry is necessary."
    )
    assert payload["acknowledge_possible_duplicate_side_effects"] is True
    assert store.load("task-001") == authorized


def test_v243_interrupted_retry_requires_explicit_side_effect_acknowledgement(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    with pytest.raises(TaskStateError, match="explicitly acknowledged"):
        store.authorize_interrupted_step_retry(
            "task-001", "inspect",
            expected_revision=recovered.revision,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=False,
        )
    assert store.load("task-001") == recovered


def test_v243_interrupted_retry_requires_nonempty_rationale(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    with pytest.raises(TaskStateError, match="reviewer_rationale"):
        store.authorize_interrupted_step_retry(
            "task-001", "inspect",
            expected_revision=recovered.revision,
            reviewer_rationale="  ",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


def test_v243_interrupted_retry_rejects_stale_revision(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    with pytest.raises(TaskStateError, match="Stale state revision"):
        store.authorize_interrupted_step_retry(
            "task-001", "inspect",
            expected_revision=recovered.revision - 1,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


def test_v243_transition_step_cannot_bypass_interrupted_retry_authorization(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    with pytest.raises(TaskStateError, match="explicit retry authorization"):
        store.transition_step("task-001", "inspect", "ready")
    assert store.load("task-001") == recovered


def test_v243_save_cannot_bypass_interrupted_retry_authorization(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    data = recovered.to_dict()
    data["steps"][0]["status"] = "ready"
    forged = TaskState.from_dict(data)
    with pytest.raises(TaskStateError, match="explicit retry authorization"):
        store.save(forged, expected_revision=recovered.revision)
    assert store.load("task-001") == recovered


def test_v243_interrupted_retry_rejects_non_recovery_task(tmp_path):
    store, _ = make_store(tmp_path)
    state = store.load("task-001")
    with pytest.raises(TaskStateError, match="interrupted recovery state"):
        store.authorize_interrupted_step_retry(
            "task-001", "inspect",
            expected_revision=state.revision,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == state

# V2.4.3-A task-level interrupted resume authorization tests

def make_pending_interrupted_store(tmp_path):
    store, _ = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    recovered = store.recover_interrupted("task-001")
    return store, recovered


def test_v243_task_resume_authorization_succeeds_and_audits(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    authorized = store.authorize_interrupted_task_resume(
        "task-001",
        expected_revision=recovered.revision,
        reviewer_rationale="Reviewed task state and confirmed it is safe to continue.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    assert authorized.status == "executing"
    assert authorized.execution_status == "manual_resume_authorized"
    assert authorized.revision == recovered.revision + 1
    assert authorized.steps == recovered.steps
    assert authorized.warnings[-1].startswith("manual_resume_authorization:v1:")
    payload = json.loads(authorized.warnings[-1].split(":", 2)[2])
    assert payload["source_revision"] == recovered.revision
    assert payload["acknowledge_possible_duplicate_side_effects"] is True
    assert store.load("task-001") == authorized


def test_v243_task_resume_requires_interrupted_step_retry_authorization(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    with pytest.raises(TaskStateError, match="Unresolved failed or running steps"):
        store.authorize_interrupted_task_resume(
            "task-001",
            expected_revision=recovered.revision,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


def test_v243_task_resume_after_step_retry_authorization(tmp_path):
    store, recovered = make_interrupted_retry_store(tmp_path)
    retry = store.authorize_interrupted_step_retry(
        "task-001", "inspect",
        expected_revision=recovered.revision,
        reviewer_rationale="Verified external state before retry.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    resumed = store.authorize_interrupted_task_resume(
        "task-001",
        expected_revision=retry.revision,
        reviewer_rationale="Approved continuation after reviewing the retry.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    assert resumed.status == "executing"
    assert resumed.execution_status == "manual_resume_authorized"
    assert resumed.steps[0]["status"] == "ready"
    assert resumed.steps[1]["status"] == "pending"
    assert any(x.startswith("manual_retry_authorization:v1:") for x in resumed.warnings)
    assert resumed.warnings[-1].startswith("manual_resume_authorization:v1:")


def test_v243_task_resume_requires_explicit_side_effect_acknowledgement(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    with pytest.raises(TaskStateError, match="explicitly acknowledged"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=recovered.revision,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=False,
        )
    assert store.load("task-001") == recovered


def test_v243_task_resume_requires_nonempty_rationale(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    with pytest.raises(TaskStateError, match="reviewer_rationale"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=recovered.revision,
            reviewer_rationale="  ",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


def test_v243_task_resume_rejects_stale_revision(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    with pytest.raises(TaskStateError, match="Stale state revision"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=recovered.revision - 1,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


def test_v243_task_resume_rejects_non_interrupted_task(tmp_path):
    store, _ = make_store(tmp_path)
    state = store.transition_task("task-001", "planning")
    with pytest.raises(TaskStateError, match="interrupted recovery state"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=state.revision,
            reviewer_rationale="Reviewed.",
            acknowledge_possible_duplicate_side_effects=True,
        )


def test_v243_transition_task_cannot_bypass_resume_authorization(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    with pytest.raises(TaskStateError, match="task-level authorization"):
        store.transition_task(
            "task-001", "executing",
            execution_status="manual_resume_authorized",
            expected_revision=recovered.revision,
        )
    assert store.load("task-001") == recovered


def test_v243_direct_save_cannot_bypass_resume_authorization(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    data = recovered.to_dict()
    data["status"] = "executing"
    data["execution_status"] = "manual_resume_authorized"
    candidate = TaskState.from_dict(data)
    with pytest.raises(TaskStateError, match="task-level authorization"):
        store.save(candidate, expected_revision=recovered.revision)
    assert store.load("task-001") == recovered


def test_v243_task_resume_authorization_cannot_be_reused(tmp_path):
    store, recovered = make_pending_interrupted_store(tmp_path)
    authorized = store.authorize_interrupted_task_resume(
        "task-001", expected_revision=recovered.revision,
        reviewer_rationale="Approved once.",
        acknowledge_possible_duplicate_side_effects=True,
    )
    with pytest.raises(TaskStateError, match="interrupted recovery state"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=authorized.revision,
            reviewer_rationale="Attempt duplicate approval.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == authorized


def test_v243_task_resume_write_failure_keeps_disk_state_unchanged(tmp_path, monkeypatch):
    store, recovered = make_pending_interrupted_store(tmp_path)

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)
    with pytest.raises(TaskStateError, match="Simulated atomic write failure"):
        store.authorize_interrupted_task_resume(
            "task-001", expected_revision=recovered.revision,
            reviewer_rationale="Approved after review.",
            acknowledge_possible_duplicate_side_effects=True,
        )
    assert store.load("task-001") == recovered


# V2.4.3-D3: persistence failure-window coverage.

def _make_v243d3_running_step_store(tmp_path):
    store, state = make_store(tmp_path)

    state = store.transition_task(
        "task-001",
        "planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        "task-001",
        "executing",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "task-001",
        "inspect",
        "ready",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "task-001",
        "inspect",
        "running",
        expected_revision=state.revision,
    )

    return store, state


def test_v243d3_transition_step_write_failure_keeps_state_unchanged(
    tmp_path,
    monkeypatch,
):
    store, before = make_store(tmp_path)

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="Simulated atomic write failure"):
        store.transition_step(
            "task-001",
            "inspect",
            "ready",
            expected_revision=before.revision,
        )

    assert store.load("task-001") == before


def test_v243d3_transition_task_write_failure_keeps_state_unchanged(
    tmp_path,
    monkeypatch,
):
    store, before = make_store(tmp_path)

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="Simulated atomic write failure"):
        store.transition_task(
            "task-001",
            "planning",
            expected_revision=before.revision,
        )

    assert store.load("task-001") == before


def test_v243d3_recover_interrupted_write_failure_keeps_state_unchanged(
    tmp_path,
    monkeypatch,
):
    store, state = _make_v243d3_running_step_store(tmp_path)

    state = store.record_step_progress(
        "task-001",
        "inspect",
        "started",
        expected_revision=state.revision,
    )
    before = store.load("task-001")

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="Simulated atomic write failure"):
        store.recover_interrupted("task-001")

    assert store.load("task-001") == before


def test_v243d3_started_progress_write_failure_keeps_state_unchanged(
    tmp_path,
    monkeypatch,
):
    store, state = _make_v243d3_running_step_store(tmp_path)
    before = store.load("task-001")

    def fail_write(path, state):
        raise TaskStateError("Simulated atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="Simulated atomic write failure"):
        store.record_step_progress(
            "task-001",
            "inspect",
            "started",
            expected_revision=before.revision,
        )

    assert store.load("task-001") == before


def test_artifact_read_audit_events_append_across_store_reopen(tmp_path):
    store, state = _make_v243d3_running_step_store(tmp_path)

    state = store.record_step_progress(
        "task-001",
        "inspect",
        "started",
        expected_revision=state.revision,
    )
    state = store.record_step_progress(
        "task-001",
        "inspect",
        "failed",
        expected_revision=state.revision,
        audit_event={
            "event_type": "read_failure",
            "tool_call_id": "read-before-restart",
            "artifact_id": "artifact-persisted",
            "path": "missing",
            "offset": 0,
            "limit": 100,
            "max_bytes": 8192,
        },
    )

    first_store = store
    first_state = first_store.load("task-001")
    first_step = next(
        item for item in first_state.steps
        if item["step_id"] == "inspect"
    )
    assert first_step["evidence"]["artifact_read_events"][0]["audit_sequence"] == 1

    # Simulate a new process creating a fresh store instance.
    reopened_store = TaskStateStore(tmp_path)
    state = reopened_store.load("task-001")

    state = reopened_store.record_step_progress(
        "task-001",
        "inspect",
        "started",
        expected_revision=state.revision,
    )
    state = reopened_store.record_step_progress(
        "task-001",
        "inspect",
        "succeeded",
        expected_revision=state.revision,
        audit_event={
            "event_type": "read_success",
            "tool_call_id": "read-after-restart",
            "artifact_id": "artifact-persisted",
            "path": "root",
            "offset": 0,
            "limit": 100,
            "max_bytes": 8192,
        },
    )

    final_state = reopened_store.load("task-001")
    step = next(
        item for item in final_state.steps
        if item["step_id"] == "inspect"
    )
    events = step["evidence"]["artifact_read_events"]

    assert [item["audit_sequence"] for item in events] == [1, 2]
    assert [item["event_type"] for item in events] == [
        "read_failure",
        "read_success",
    ]
    assert events[0]["artifact_id"] == events[1]["artifact_id"]
    assert step["tool_calls"] == 2
    assert step["tool_calls_failed"] == 1
    assert step["tool_calls_succeeded"] == 1


def test_artifact_read_audit_write_failure_keeps_counters_and_events_unchanged(
    tmp_path,
    monkeypatch,
):
    store, state = _make_v243d3_running_step_store(tmp_path)

    state = store.record_step_progress(
        "task-001",
        "inspect",
        "started",
        expected_revision=state.revision,
    )
    before = store.load("task-001")

    def fail_write(path, state):
        raise TaskStateError("Simulated audit atomic write failure")

    monkeypatch.setattr(store, "_write_atomic", fail_write)

    with pytest.raises(TaskStateError, match="audit atomic write failure"):
        store.record_step_progress(
            "task-001",
            "inspect",
            "failed",
            expected_revision=before.revision,
            audit_event={
                "event_type": "read_failure",
                "tool_call_id": "read-atomic-failure",
                "artifact_id": "artifact-atomic",
                "path": "missing",
                "offset": 0,
                "limit": 100,
                "max_bytes": 8192,
            },
        )

    assert store.load("task-001") == before


def _make_completed_executing_state(tmp_path):
    store, _ = make_store(tmp_path)
    state = store.transition_task("task-001", "planning")
    state = store.transition_task("task-001", "executing")
    state = store.transition_step(
        "task-001", "inspect", "ready",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "task-001", "inspect", "running",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "task-001",
        "inspect",
        "completed",
        evidence={
            "tool_calls": 1,
            "tool_calls_succeeded": 1,
            "tool_calls_failed": 0,
            "checkpoint": "original",
        },
        final_message="Inspection completed.",
        tool_calls=1,
        tool_calls_succeeded=1,
        tool_calls_failed=0,
        expected_revision=state.revision,
    )
    return store, state


def test_completed_step_verification_update_preserves_other_evidence(tmp_path):
    store, before = _make_completed_executing_state(tmp_path)
    old_step = before.steps[0]
    verification = {
        "status": "needs_review",
        "checks": [{"check_id": "manifest", "status": "failed"}],
    }

    updated = store.update_completed_step_verification(
        "task-001",
        "inspect",
        verification,
        expected_revision=before.revision,
    )

    step = updated.steps[0]
    assert updated.revision == before.revision + 1
    assert step["status"] == "completed"
    assert step["tool_calls"] == old_step["tool_calls"]
    assert step["tool_calls_succeeded"] == old_step["tool_calls_succeeded"]
    assert step["tool_calls_failed"] == old_step["tool_calls_failed"]
    assert step["final_message"] == old_step["final_message"]
    assert step["evidence"]["checkpoint"] == "original"
    assert step["evidence"]["step_verification"] == verification
    assert store.load("task-001") == updated


def test_completed_step_verification_update_rejects_noncompleted_step(tmp_path):
    store, state = make_store(tmp_path)
    state = store.transition_task("task-001", "planning")
    state = store.transition_task("task-001", "executing")

    with pytest.raises(TaskStateError, match="completed step"):
        store.update_completed_step_verification(
            "task-001",
            "inspect",
            {"status": "failed"},
            expected_revision=state.revision,
        )


def test_completed_step_verification_update_rejects_stale_revision(tmp_path):
    store, state = _make_completed_executing_state(tmp_path)
    stale_revision = state.revision

    store.transition_task(
        "task-001",
        "blocked",
        expected_revision=state.revision,
    )

    with pytest.raises(TaskStateError, match="Stale state revision"):
        store.update_completed_step_verification(
            "task-001",
            "inspect",
            {"status": "failed"},
            expected_revision=stale_revision,
        )


def test_completed_step_verification_update_rejects_non_json_data(tmp_path):
    store, state = _make_completed_executing_state(tmp_path)

    with pytest.raises(TaskStateError, match="JSON serializable"):
        store.update_completed_step_verification(
            "task-001",
            "inspect",
            {"invalid": object()},
            expected_revision=state.revision,
        )


def test_completed_step_verification_atomic_failure_preserves_state(
    tmp_path,
    monkeypatch,
):
    store, state = _make_completed_executing_state(tmp_path)
    path = store._path("task-001")
    original_bytes = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("injected atomic replace failure")

    # Exercise the real _write_atomic OSError handler.
    monkeypatch.setattr(
        "rigby2d_agent.task_state.os.replace",
        fail_replace,
    )

    with pytest.raises(TaskStateError, match="Atomic state write failed"):
        store.update_completed_step_verification(
            "task-001",
            "inspect",
            {"status": "failed"},
            expected_revision=state.revision,
        )

    assert path.read_bytes() == original_bytes
    assert store.load("task-001") == state
