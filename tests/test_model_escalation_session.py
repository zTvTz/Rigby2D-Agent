import asyncio
import json

import pytest

from rigby2d_agent.llm_client import LLMMessage, LLMRequest, LLMResponse
from rigby2d_agent.model_escalation import (
    ModelEscalationRequest,
    JsonlModelEscalationAuditSink,
)
from rigby2d_agent.model_router import ModelEndpoint, ModelRouter
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelTierCoordinator,
    ModelTierEndpoint,
    ModelUsagePolicy,
)


LOCAL_MODEL = "qwen/qwen3-8b"
CLOUD_MODEL = "qwen/qwen3-27b"


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result or LLMResponse(
            message=LLMMessage(role="assistant", content="OK")
        )
        self.error = error
        self.calls = 0
        self.requests = []

    async def complete(self, request):
        self.calls += 1
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.result


def make_request():
    return LLMRequest(
        messages=(LLMMessage(role="user", content="Continue this task."),)
    )


def make_escalation_request():
    return ModelEscalationRequest(
        reason="The local model cannot make further progress.",
        unresolved_problem="The remaining constraints are unresolved.",
        attempted_approaches=("Checked the constraints.",),
        remaining_objective="Complete the requested task.",
        context_summary="The current task context is preserved.",
    )


def make_local(client, enabled=True):
    return ModelTierEndpoint(
        tier=ModelTier.LOCAL,
        model_id=LOCAL_MODEL,
        provider="llama.cpp",
        client=client,
        enabled=enabled,
    )


def make_cloud(client, enabled=True):
    router = ModelRouter(
        primary=ModelEndpoint(
            provider="cloud-primary",
            model_id=CLOUD_MODEL,
            client=client,
        )
    )
    return ModelTierEndpoint(
        tier=ModelTier.CLOUD,
        model_id=CLOUD_MODEL,
        client=router,
        enabled=enabled,
    )


def make_coordinator(local, cloud, policy=ModelUsagePolicy.AUTO):
    return ModelTierCoordinator(
        local,
        cloud,
        usage_policy=policy,
    )


@pytest.mark.asyncio
async def test_session_starts_local_and_continues_on_cloud_after_acceptance():
    local = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="local response")
    ))
    cloud = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="cloud continuation")
    ))
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    events = []
    session = coordinator.create_escalation_session(
        event_callback=events.append
    )
    request = make_request()

    first = await session.complete(request)
    assert first.message.content == "local response"
    assert local.calls == 1
    assert cloud.calls == 0

    accepted = session.request_escalation(
        make_escalation_request(),
        phase="execution",
        task_id="task-001",
        request_id="escalation-001",
    )
    assert accepted is True
    assert session.escalated is True

    second = await session.complete(request)
    assert second.message.content == "cloud continuation"
    assert local.calls == 1
    assert cloud.calls == 1
    assert cloud.requests[0] is request
    assert [event.outcome for event in events] == [
        "requested", "accepted"
    ]
    assert events[-1].reason_code == "local_capability_insufficient"


def test_escalation_before_successful_local_response_is_rejected():
    local = FakeClient()
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local), make_cloud(cloud)
    ).create_escalation_session()

    assert session.request_escalation(
        make_escalation_request(), phase="planning"
    ) is False
    assert session.escalated is False


@pytest.mark.asyncio
async def test_local_only_session_never_escalates():
    local = FakeClient()
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local),
        make_cloud(cloud),
        ModelUsagePolicy.LOCAL_ONLY,
    ).create_escalation_session()

    await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False
    assert await session.complete(make_request())
    assert local.calls == 2
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_cloud_only_session_rejects_semantic_escalation():
    local = FakeClient()
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local),
        make_cloud(cloud),
        ModelUsagePolicy.CLOUD_ONLY,
    ).create_escalation_session()

    await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False
    assert local.calls == 0
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_technical_fallback_marks_session_as_already_on_cloud():
    local = FakeClient(error=TimeoutError("local timeout"))
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local), make_cloud(cloud)
    ).create_escalation_session()

    await session.complete(make_request())

    assert local.calls == 1
    assert cloud.calls == 1
    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False


@pytest.mark.asyncio
async def test_disabled_cloud_rejects_escalation():
    local = FakeClient()
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local), make_cloud(cloud, enabled=False)
    ).create_escalation_session()

    await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_session_accepts_only_one_escalation():
    local = FakeClient()
    cloud = FakeClient()
    session = make_coordinator(
        make_local(local), make_cloud(cloud)
    ).create_escalation_session()

    await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is True
    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False

    await session.complete(make_request())
    assert local.calls == 1
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_session_policy_is_snapshotted_at_creation():
    local = FakeClient()
    cloud = FakeClient()
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    session = coordinator.create_escalation_session()

    coordinator.set_usage_policy(ModelUsagePolicy.CLOUD_ONLY)

    await session.complete(make_request())
    assert local.calls == 1
    assert cloud.calls == 0

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is True
    await session.complete(make_request())
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_concurrent_sessions_have_independent_escalation_state():
    local = FakeClient()
    cloud = FakeClient()
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    first = coordinator.create_escalation_session()
    second = coordinator.create_escalation_session()

    await first.complete(make_request())
    await second.complete(make_request())

    assert first.request_escalation(
        make_escalation_request(), phase="execution"
    ) is True

    await first.complete(make_request())
    await second.complete(make_request())

    assert local.calls == 3
    assert cloud.calls == 1
    assert first.escalated is True
    assert second.escalated is False


@pytest.mark.asyncio
async def test_escalation_audit_sink_failure_does_not_change_session():
    local = FakeClient()
    cloud = FakeClient()
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))

    def broken_sink(event):
        raise OSError("audit unavailable")

    session = coordinator.create_escalation_session(
        event_callback=broken_sink
    )
    await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is True
    await session.complete(make_request())

    assert local.calls == 1
    assert cloud.calls == 1


def test_async_escalation_callback_is_rejected():
    async def callback(event):
        return None

    coordinator = make_coordinator(make_local(FakeClient()), None)

    with pytest.raises(TypeError, match="synchronous"):
        coordinator.create_escalation_session(event_callback=callback)


@pytest.mark.asyncio
async def test_escalation_audit_contains_no_prompt_or_context(tmp_path):
    local = FakeClient()
    cloud = FakeClient()
    path = tmp_path / "escalation.jsonl"
    sink = JsonlModelEscalationAuditSink(path)
    session = make_coordinator(
        make_local(local), make_cloud(cloud)
    ).create_escalation_session(event_callback=sink)

    await session.complete(make_request())
    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is True

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert records[0]["outcome"] == "requested"
    assert records[1]["outcome"] == "accepted"
    assert "context_summary" not in records[0]
    assert "unresolved_problem" not in records[0]
    assert "prompt" not in records[0]


@pytest.mark.asyncio
async def test_cancelled_local_request_cannot_be_escalated():
    class CancelledClient:
        async def complete(self, request):
            raise asyncio.CancelledError()

    session = make_coordinator(
        make_local(CancelledClient()), make_cloud(FakeClient())
    ).create_escalation_session()

    with pytest.raises(asyncio.CancelledError):
        await session.complete(make_request())

    assert session.request_escalation(
        make_escalation_request(), phase="execution"
    ) is False


# V3.3-C1 production regression coverage:
# These tests use the real ModelEscalationSession implementation.

@pytest.mark.asyncio
async def test_real_session_before_accept_persists_before_state_transition():
    local = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="local response")
    ))
    cloud = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="cloud response")
    ))
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    session = coordinator.create_escalation_session()

    await session.complete(make_request())
    observations = []

    def persist_before_accept(request, phase):
        observations.append({
            "escalated_during_callback": session.escalated,
            "request": request,
            "phase": phase,
        })

    accepted = session.request_escalation(
        make_escalation_request(),
        phase="execution",
        task_id="v33c1-real-session-success",
        before_accept=persist_before_accept,
    )

    assert accepted is True
    assert len(observations) == 1
    assert observations[0]["escalated_during_callback"] is False
    assert observations[0]["phase"] == "execution"
    assert session.escalated is True


@pytest.mark.asyncio
async def test_real_session_persistence_failure_prevents_escalation():
    local = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="local response")
    ))
    cloud = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="cloud response")
    ))
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    session = coordinator.create_escalation_session()

    await session.complete(make_request())
    callback_observations = []

    def failed_persistence(request, phase):
        callback_observations.append(session.escalated)
        raise OSError("simulated handoff persistence failure")

    with pytest.raises(OSError, match="simulated handoff persistence failure"):
        session.request_escalation(
            make_escalation_request(),
            phase="execution",
            task_id="v33c1-real-session-failure",
            before_accept=failed_persistence,
        )

    assert callback_observations == [False]
    assert session.escalated is False


def test_real_session_rejection_does_not_call_before_accept():
    local = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="unused")
    ))
    cloud = FakeClient(LLMResponse(
        message=LLMMessage(role="assistant", content="unused")
    ))
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    session = coordinator.create_escalation_session()
    callback_calls = []

    def persist_before_accept(request, phase):
        callback_calls.append((request, phase))

    accepted = session.request_escalation(
        make_escalation_request(),
        phase="execution",
        task_id="v33c1-real-session-ineligible",
        before_accept=persist_before_accept,
    )

    assert accepted is False
    assert callback_calls == []
    assert session.escalated is False


def test_real_session_restores_persisted_escalation_without_local_replay():
    local = FakeClient()
    cloud = FakeClient()
    coordinator = make_coordinator(make_local(local), make_cloud(cloud))
    events = []
    session = coordinator.create_escalation_session(
        event_callback=events.append
    )
    request = make_escalation_request()

    assert session.validate_escalation_restore() is True
    assert session.restore_escalation(
        request,
        phase="execution",
        task_id="task-restore",
        request_id="handoff-restore",
    ) is True

    assert session.escalated is True
    assert session.restored_request == request
    assert local.calls == 0
    assert cloud.calls == 0
    assert [item.outcome for item in events] == ["requested", "accepted"]

    import asyncio
    asyncio.run(session.complete(make_request()))
    assert local.calls == 0
    assert cloud.calls == 1


@pytest.mark.parametrize(
    "policy,cloud_enabled",
    [
        (ModelUsagePolicy.LOCAL_ONLY, True),
        (ModelUsagePolicy.CLOUD_ONLY, True),
        (ModelUsagePolicy.AUTO, False),
    ],
)
def test_real_session_rejects_unsafe_persisted_restore(policy, cloud_enabled):
    coordinator = make_coordinator(
        make_local(FakeClient()),
        make_cloud(FakeClient(), enabled=cloud_enabled),
        policy,
    )
    session = coordinator.create_escalation_session()

    with pytest.raises(RuntimeError):
        session.validate_escalation_restore()

    with pytest.raises(RuntimeError):
        session.restore_escalation(
            make_escalation_request(),
            phase="execution",
            task_id="task-restore-rejected",
        )

    assert session.escalated is False
