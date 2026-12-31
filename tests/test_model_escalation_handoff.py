from concurrent.futures import ThreadPoolExecutor

import pytest

from rigby2d_agent.model_escalation import ModelEscalationRequest
from rigby2d_agent.model_escalation_handoff import (
    ModelEscalationHandoffError,
    ModelEscalationHandoffStore,
)


def request():
    return ModelEscalationRequest(
        reason="insufficient_progress",
        unresolved_problem="The local model cannot resolve the dependency.",
        attempted_approaches=("Checked the project structure.",),
        remaining_objective="Complete the pending implementation step.",
        context_summary="Earlier completed steps must remain untouched.",
    )


def create(store, plan_revision=1):
    return store.create(
        task_id="task-v33",
        step_id="step-alpha",
        plan_revision=plan_revision,
        source_task_revision=12,
        request=request(),
        phase="execution",
    )


def test_handoff_round_trip_survives_store_recreation(tmp_path):
    first = ModelEscalationHandoffStore(tmp_path)
    original = create(first)

    second = ModelEscalationHandoffStore(tmp_path)
    loaded = second.load(task_id="task-v33", step_id="step-alpha")

    assert loaded == original
    assert loaded.request.context_summary == (
        "Earlier completed steps must remain untouched."
    )


def test_handoff_rejects_duplicate_creation(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)

    with pytest.raises(ModelEscalationHandoffError):
        create(store)


def test_handoff_claim_complete_state_machine(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)

    claimed = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    assert claimed.status == "claimed"
    assert claimed.revision == 1

    completed = store.complete(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-a", fencing_token=claimed.fencing_token,
    )
    assert completed.status == "completed"
    assert completed.revision == 2


def test_handoff_rejects_wrong_claim_owner(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )

    with pytest.raises(ModelEscalationHandoffError):
        store.complete(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=1, claim_id="worker-b", fencing_token=1,
        )


def test_handoff_rejects_stale_revision(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )

    with pytest.raises(ModelEscalationHandoffError):
        store.complete(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=0, claim_id="worker-a", fencing_token=1,
        )


def test_handoff_concurrent_claim_has_single_winner(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)

    def attempt(claim_id):
        try:
            return store.claim(
                task_id="task-v33", step_id="step-alpha", plan_revision=1,
                expected_revision=0, claim_id=claim_id,
            )
        except ModelEscalationHandoffError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ("worker-a", "worker-b")))

    winners = [item for item in results if item is not None]
    assert len(winners) == 1
    assert winners[0].status == "claimed"
    assert store.load(
        task_id="task-v33", step_id="step-alpha"
    ).revision == 1


def test_handoff_rejects_unknown_schema_fields(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    path = next(tmp_path.glob("task-v33-*.json"))
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    data["unexpected"] = True
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ModelEscalationHandoffError):
        store.load(task_id="task-v33", step_id="step-alpha")


def test_handoff_rejects_corrupt_json(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    path = next(tmp_path.glob("task-v33-*.json"))
    path.write_text('{"schema_version":', encoding="utf-8")

    with pytest.raises(ModelEscalationHandoffError):
        store.load(task_id="task-v33", step_id="step-alpha")


def test_handoff_abandon_is_terminal(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    claimed = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    abandoned = store.abandon(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-a", fencing_token=claimed.fencing_token,
    )
    assert abandoned.status == "abandoned"

    with pytest.raises(ModelEscalationHandoffError):
        store.claim(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=2, claim_id="worker-b",
        )

def test_handoffs_are_isolated_by_plan_revision(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)

    first = create(store, plan_revision=1)
    second = create(store, plan_revision=2)

    assert first.plan_revision == 1
    assert second.plan_revision == 2
    assert first.handoff_id != second.handoff_id

    loaded_first = store.load(
        task_id="task-v33", step_id="step-alpha", plan_revision=1
    )
    loaded_second = store.load(
        task_id="task-v33", step_id="step-alpha", plan_revision=2
    )

    assert loaded_first == first
    assert loaded_second == second

    claimed_first = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    claimed_second = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=2,
        expected_revision=0, claim_id="worker-b",
    )

    assert claimed_first.status == "claimed"
    assert claimed_second.status == "claimed"
    assert claimed_first.claim_id != claimed_second.claim_id



from datetime import datetime, timedelta, timezone
import json


class FakeClock:
    def __init__(self):
        self.value = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += timedelta(seconds=seconds)


def test_claimed_handoff_survives_store_recreation(tmp_path):
    clock = FakeClock()
    first_store = ModelEscalationHandoffStore(
        tmp_path, clock=clock, lease_seconds=30
    )
    create(first_store)
    claimed = first_store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )

    second_store = ModelEscalationHandoffStore(
        tmp_path, clock=clock, lease_seconds=30
    )
    loaded = second_store.load(
        task_id="task-v33", step_id="step-alpha"
    )
    assert loaded == claimed

    completed = second_store.complete(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-a",
        fencing_token=loaded.fencing_token,
    )
    assert completed.status == "completed"


def test_lease_renewal_extends_expiry(tmp_path):
    clock = FakeClock()
    store = ModelEscalationHandoffStore(tmp_path, clock=clock, lease_seconds=10)
    create(store)
    claimed = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    clock.advance(1)
    renewed = store.renew_claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-a",
        fencing_token=claimed.fencing_token,
    )
    assert renewed.revision == 2
    assert renewed.fencing_token == claimed.fencing_token
    assert renewed.claim_expires_at > claimed.claim_expires_at


def test_expired_claim_can_be_reclaimed_with_new_fencing_token(tmp_path):
    clock = FakeClock()
    store = ModelEscalationHandoffStore(tmp_path, clock=clock, lease_seconds=5)
    create(store)
    first = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    clock.advance(6)
    second = store.reclaim_expired(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-b",
    )
    assert second.claim_id == "worker-b"
    assert second.fencing_token == first.fencing_token + 1
    assert second.revision == 2


def test_old_worker_is_fenced_after_reclaim(tmp_path):
    clock = FakeClock()
    store = ModelEscalationHandoffStore(tmp_path, clock=clock, lease_seconds=5)
    create(store)
    first = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    clock.advance(6)
    second = store.reclaim_expired(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=1, claim_id="worker-b",
    )

    with pytest.raises(ModelEscalationHandoffError):
        store.complete(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=2, claim_id="worker-a",
            fencing_token=first.fencing_token,
        )

    completed = store.complete(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=2, claim_id="worker-b",
        fencing_token=second.fencing_token,
    )
    assert completed.status == "completed"


@pytest.mark.parametrize("operation", ["complete", "abandon"])
def test_expired_owner_cannot_finish_before_reclaim(tmp_path, operation):
    clock = FakeClock()
    store = ModelEscalationHandoffStore(tmp_path, clock=clock, lease_seconds=5)
    create(store)
    claimed = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    clock.advance(6)

    before = store.load(task_id="task-v33", step_id="step-alpha")
    with pytest.raises(ModelEscalationHandoffError):
        getattr(store, operation)(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=1, claim_id="worker-a",
            fencing_token=claimed.fencing_token,
        )
    after = store.load(task_id="task-v33", step_id="step-alpha")
    assert after == before


def test_reclaim_rejects_unexpired_lease(tmp_path):
    clock = FakeClock()
    store = ModelEscalationHandoffStore(tmp_path, clock=clock, lease_seconds=10)
    create(store)
    store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    with pytest.raises(ModelEscalationHandoffError):
        store.reclaim_expired(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=1, claim_id="worker-b",
        )


def test_legacy_v10_pending_record_can_be_claimed(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    path = next(tmp_path.glob("task-v33-*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "1.0"
    data.pop("claim_expires_at", None)
    data.pop("fencing_token", None)
    path.write_text(json.dumps(data), encoding="utf-8")

    legacy = store.load(task_id="task-v33", step_id="step-alpha")
    assert legacy.schema_version == "1.0"

    claimed = store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    assert claimed.schema_version == "1.1"
    assert claimed.fencing_token == 1


def test_legacy_v10_claimed_record_requires_manual_intervention(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)
    create(store)
    store.claim(
        task_id="task-v33", step_id="step-alpha", plan_revision=1,
        expected_revision=0, claim_id="worker-a",
    )
    path = next(tmp_path.glob("task-v33-*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "1.0"
    data.pop("claim_expires_at", None)
    data.pop("fencing_token", None)
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ModelEscalationHandoffError):
        store.reclaim_expired(
            task_id="task-v33", step_id="step-alpha", plan_revision=1,
            expected_revision=1, claim_id="worker-b",
        )


@pytest.mark.parametrize("seconds", [True, 0, 4, 3601, -1])
def test_invalid_lease_duration_is_rejected(tmp_path, seconds):
    with pytest.raises(ValueError):
        ModelEscalationHandoffStore(tmp_path, lease_seconds=seconds)


def test_load_if_exists_distinguishes_absence_from_corruption(tmp_path):
    store = ModelEscalationHandoffStore(tmp_path)

    assert store.load_if_exists(
        task_id="task-v33",
        step_id="step-alpha",
        plan_revision=1,
    ) is None

    create(store)
    path = next(tmp_path.glob("task-v33-*.json"))
    path.write_text('{"schema_version":', encoding="utf-8")

    with pytest.raises(ModelEscalationHandoffError):
        store.load_if_exists(
            task_id="task-v33",
            step_id="step-alpha",
            plan_revision=1,
        )
