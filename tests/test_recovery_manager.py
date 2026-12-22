import pytest

from rigby2d_agent.recovery_manager import (
    RecoveryManager,
    RecoveryManagerError,
)
from rigby2d_agent.task_state import TaskStateStore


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

    store.create(
        "task-001",
        task_definition={"goal": "Update project"},
        plan=plan,
    )

    return store


def make_executing_store(tmp_path):
    store = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    return store


def test_constructor_requires_store_protocol():
    with pytest.raises(TypeError, match="load"):
        RecoveryManager(object())


def test_invalid_task_id_is_rejected(tmp_path):
    manager = RecoveryManager(make_store(tmp_path))

    with pytest.raises(RecoveryManagerError, match="task_id"):
        manager.inspect("../outside")


def test_inspect_without_interruption_is_read_only(tmp_path):
    store = make_store(tmp_path)
    manager = RecoveryManager(store)

    before = store.load("task-001")
    decision = manager.inspect("task-001")
    after = store.load("task-001")

    assert decision.decision == "no_recovery_needed"
    assert decision.source_revision == before.revision
    assert decision.automatic_resume_allowed is False
    assert after == before


def test_inspect_detects_running_step_without_mutation(tmp_path):
    store = make_executing_store(tmp_path)
    manager = RecoveryManager(store)

    before = store.load("task-001")
    decision = manager.inspect("task-001")
    after = store.load("task-001")

    assert decision.decision == "recovery_required"
    assert decision.interrupted_step_ids == ("inspect",)
    assert decision.requires_manual_review is True
    assert decision.automatic_resume_allowed is False
    assert after == before


def test_inspect_detects_executing_task_without_running_step(tmp_path):
    store = make_store(tmp_path)
    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")

    decision = RecoveryManager(store).inspect("task-001")

    assert decision.decision == "recovery_required"
    assert decision.interrupted_step_ids == ()
    assert decision.automatic_resume_allowed is False


def test_recover_persists_interruption_and_requires_review(tmp_path):
    store = make_executing_store(tmp_path)
    manager = RecoveryManager(store)

    decision = manager.recover("task-001")
    state = store.load("task-001")

    assert decision.decision == "manual_review_required"
    assert decision.source_revision == state.revision
    assert decision.interrupted_step_ids == ("inspect",)
    assert decision.completed_step_ids == ()
    assert decision.requires_manual_review is True
    assert decision.automatic_resume_allowed is False

    assert state.status == "blocked"
    assert state.execution_status == "interrupted_recovery_required"
    assert state.steps[0]["status"] == "failed"
    assert "Interrupted by process shutdown" in state.steps[0]["error"]


def test_recover_is_idempotent(tmp_path):
    store = make_executing_store(tmp_path)
    manager = RecoveryManager(store)

    first = manager.recover("task-001")
    state_after_first = store.load("task-001")

    second = manager.recover("task-001")
    state_after_second = store.load("task-001")

    assert first.decision == "manual_review_required"
    assert second.decision == "manual_review_required"
    assert state_after_second == state_after_first
    assert second.source_revision == first.source_revision
    assert state_after_second.warnings.count(
        "Interrupted execution was not automatically resumed."
    ) == 1


def test_recover_preserves_completed_steps(tmp_path):
    store = make_store(tmp_path)

    store.transition_step("task-001", "inspect", "ready")
    store.transition_step("task-001", "inspect", "running")
    store.transition_step(
        "task-001",
        "inspect",
        "completed",
        evidence={"tool_calls_succeeded": 1},
        final_message="Inspection completed.",
    )

    store.transition_task("task-001", "planning")
    store.transition_task("task-001", "executing")
    store.transition_step("task-001", "edit", "ready")
    store.transition_step("task-001", "edit", "running")

    decision = RecoveryManager(store).recover("task-001")
    state = store.load("task-001")

    assert decision.decision == "manual_review_required"
    assert decision.completed_step_ids == ("inspect",)
    assert state.steps[0]["status"] == "completed"
    assert state.steps[1]["status"] == "failed"


def test_recover_does_not_change_non_interrupted_task(tmp_path):
    store = make_store(tmp_path)
    manager = RecoveryManager(store)

    before = store.load("task-001")
    decision = manager.recover("task-001")
    after = store.load("task-001")

    assert decision.decision == "no_recovery_needed"
    assert before == after


def test_corrupt_state_fails_closed(tmp_path):
    store = make_store(tmp_path)
    path = tmp_path / "task-001.json"
    path.write_text("{invalid", encoding="utf-8")

    manager = RecoveryManager(store)

    inspected = manager.inspect("task-001")
    recovered = manager.recover("task-001")

    assert inspected.decision == "recovery_blocked"
    assert recovered.decision == "recovery_blocked"
    assert inspected.requires_manual_review is True
    assert recovered.automatic_resume_allowed is False
