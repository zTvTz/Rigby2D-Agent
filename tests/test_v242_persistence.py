import pytest

from rigby2d_agent.task_state import TaskStateError, TaskStateStore


def make_plan():
    return {
        "schema_version": "1.0",
        "task_goal": "Inspect project.",
        "rationale": "Initial plan.",
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect project files.",
                "depends_on": [],
                "expected_outputs": ["Inspection result"],
                "verification_criteria": ["Evidence is recorded"],
                "risk_notes": [],
            }
        ],
        "replan_rationale": "",
        "revision": 1,
    }


def make_store(tmp_path):
    store = TaskStateStore(tmp_path)
    state = store.create(
        "progress-test",
        task_definition={"goal": "Inspect project."},
        plan=make_plan(),
    )
    state = store.transition_task(
        "progress-test", "planning",
        execution_status="planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        "progress-test", "executing",
        execution_status="executing",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "progress-test", "inspect", "ready",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "progress-test", "inspect", "running",
        expected_revision=state.revision,
    )
    return store, state


def test_tool_progress_is_persisted_incrementally(tmp_path):
    store, state = make_store(tmp_path)
    initial_revision = state.revision

    state = store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )
    assert state.tool_calls == 1
    assert state.steps[0]["tool_calls"] == 1
    assert state.steps[0]["tool_calls_succeeded"] == 0

    state = store.record_step_progress(
        "progress-test", "inspect", "succeeded",
        expected_revision=state.revision,
    )
    assert state.tool_calls == 1
    assert state.steps[0]["tool_calls_succeeded"] == 1
    assert state.revision == initial_revision + 2


def test_failed_tool_progress_is_persisted(tmp_path):
    store, state = make_store(tmp_path)

    state = store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )
    state = store.record_step_progress(
        "progress-test", "inspect", "failed",
        expected_revision=state.revision,
    )

    assert state.steps[0]["tool_calls"] == 1
    assert state.steps[0]["tool_calls_failed"] == 1
    assert state.tool_calls == 1


def test_progress_rejects_stale_revision(tmp_path):
    store, state = make_store(tmp_path)

    store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )

    with pytest.raises(TaskStateError, match="Stale"):
        store.record_step_progress(
            "progress-test", "inspect", "succeeded",
            expected_revision=state.revision,
        )


def test_progress_cannot_resolve_without_started_call(tmp_path):
    store, state = make_store(tmp_path)

    with pytest.raises(TaskStateError, match="outstanding"):
        store.record_step_progress(
            "progress-test", "inspect", "succeeded",
            expected_revision=state.revision,
        )


def test_progress_requires_running_step(tmp_path):
    store = TaskStateStore(tmp_path)
    state = store.create(
        "progress-test",
        task_definition={"goal": "Inspect project."},
        plan=make_plan(),
    )
    state = store.transition_task(
        "progress-test", "planning",
        execution_status="planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        "progress-test", "executing",
        execution_status="executing",
        expected_revision=state.revision,
    )

    with pytest.raises(TaskStateError, match="running step"):
        store.record_step_progress(
            "progress-test", "inspect", "started",
            expected_revision=state.revision,
        )
