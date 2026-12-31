import asyncio

import pytest

from rigby2d_agent.model_audit import JsonlModelAuditSink
from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
)
from rigby2d_agent.model_router import (
    ModelEndpoint,
    ModelProviderError,
    ModelRouter,
    ModelRouterError,
)
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelUsagePolicy,
    ModelTierConfigurationError,
    ModelTierEndpoint,
    ModelTierEvent,
    ModelTierUnavailableError,
    ModelTierCoordinator,
)


LOCAL_MODEL = "qwen/qwen3-8b"
CLOUD_MODEL = "qwen/qwen3-27b"


def request():
    return LLMRequest(
        messages=(LLMMessage(role="user", content="Test request."),)
    )


def response(content="OK"):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content)
    )


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else response()
        self.error = error
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def local_endpoint(client, model_id=LOCAL_MODEL, provider="llama.cpp", enabled=True):
    return ModelTierEndpoint(
        tier=ModelTier.LOCAL,
        model_id=model_id,
        provider=provider,
        client=client,
        enabled=enabled,
    )


def cloud_endpoint(client, model_id=CLOUD_MODEL, enabled=True):
    router = ModelRouter(
        primary=ModelEndpoint(
            provider="cloud-primary",
            model_id=model_id,
            client=client,
        )
    )
    return ModelTierEndpoint(
        tier=ModelTier.CLOUD,
        model_id=model_id,
        client=router,
        enabled=enabled,
    )


@pytest.mark.asyncio
async def test_local_success_does_not_call_cloud():
    local = FakeClient(result=response("local"))
    cloud = FakeClient(result=response("cloud"))
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "local"
    assert local.calls == 1
    assert cloud.calls == 0
    assert len(events) == 1
    assert events[0].tier is ModelTier.LOCAL
    assert events[0].outcome == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("local timed out"),
        ConnectionError("local connection failed"),
    ],
)
async def test_retryable_network_failure_uses_cloud(error):
    local = FakeClient(error=error)
    cloud = FakeClient(result=response("cloud"))
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 1
    assert [event.tier for event in events] == [
        ModelTier.LOCAL,
        ModelTier.CLOUD,
    ]
    assert events[0].fallback_reason is not None
    assert events[1].fallback_reason == events[0].fallback_reason


@pytest.mark.asyncio
async def test_retryable_matching_provider_error_uses_cloud():
    error = ModelProviderError(
        "temporary server error",
        provider="llama.cpp",
        model_id=LOCAL_MODEL,
        status_code=503,
    )
    local = FakeClient(error=error)
    cloud = FakeClient(result=response("cloud"))

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ModelProviderError(
            "wrong provider",
            provider="other-provider",
            model_id=LOCAL_MODEL,
            status_code=503,
        ),
        ModelProviderError(
            "wrong model",
            provider="llama.cpp",
            model_id="different-model",
            status_code=503,
        ),
    ],
)
async def test_provider_identity_mismatch_never_uses_cloud(error):
    local = FakeClient(error=error)
    cloud = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    with pytest.raises(ModelProviderError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_non_retryable_provider_error_does_not_use_cloud():
    error = ModelProviderError(
        "authentication failed",
        provider="llama.cpp",
        model_id=LOCAL_MODEL,
        status_code=401,
    )
    local = FakeClient(error=error)
    cloud = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    with pytest.raises(ModelProviderError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_malformed_local_output_does_not_use_cloud():
    local = FakeClient(result={"unexpected": "value"})
    cloud = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    with pytest.raises(TypeError, match="non-LLMResponse"):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_unknown_local_exception_does_not_use_cloud():
    local = FakeClient(error=ValueError("invalid response"))
    cloud = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    with pytest.raises(ValueError, match="invalid response"):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 0


@pytest.mark.asyncio
async def test_cloud_failure_never_returns_to_local():
    local = FakeClient(error=TimeoutError("local unavailable"))
    cloud = FakeClient(
        error=ModelRouterError(
            "cloud endpoints exhausted",
            retryable=True,
            cause=TimeoutError("cloud timeout"),
        )
    )

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
    )

    with pytest.raises(ModelRouterError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_disabled_local_uses_cloud_directly():
    local = FakeClient()
    cloud = FakeClient(result=response("cloud"))

    coordinator = ModelTierCoordinator(
        local_endpoint(local, enabled=False),
        cloud_endpoint(cloud),
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert local.calls == 0
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_missing_cloud_after_local_retryable_failure_is_explicit():
    error = TimeoutError("local timeout")
    local = FakeClient(error=error)

    coordinator = ModelTierCoordinator(local_endpoint(local))

    with pytest.raises(ModelTierUnavailableError) as captured:
        await coordinator.complete(request())

    assert captured.value.cause is error
    assert local.calls == 1


@pytest.mark.asyncio
async def test_no_enabled_tier_is_configuration_error():
    coordinator = ModelTierCoordinator(
        local_endpoint(FakeClient(), enabled=False)
    )

    with pytest.raises(ModelTierConfigurationError):
        await coordinator.complete(request())


@pytest.mark.asyncio
async def test_cloud_only_configuration_works_without_local():
    cloud = FakeClient(result=response("cloud"))

    coordinator = ModelTierCoordinator(cloud=cloud_endpoint(cloud))

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert cloud.calls == 1


@pytest.mark.asyncio
async def test_event_callback_failure_does_not_change_model_result():
    local = FakeClient(result=response("local"))
    cloud = FakeClient()
    callback_calls = []

    def broken_callback(event):
        callback_calls.append(event)
        raise RuntimeError("audit sink unavailable")

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=broken_callback,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "local"
    assert local.calls == 1
    assert cloud.calls == 0
    assert len(callback_calls) == 1


@pytest.mark.asyncio
async def test_event_callback_failure_does_not_block_cloud_fallback():
    local = FakeClient(error=TimeoutError("local timeout"))
    cloud = FakeClient(result=response("cloud"))

    def broken_callback(event):
        raise RuntimeError("audit sink unavailable")

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=broken_callback,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 1


def test_local_and_cloud_may_use_different_model_ids():
    local = local_endpoint(FakeClient(), model_id=LOCAL_MODEL)
    cloud = cloud_endpoint(FakeClient(), model_id=CLOUD_MODEL)

    coordinator = ModelTierCoordinator(local, cloud)

    assert coordinator.local_endpoint.model_id == LOCAL_MODEL
    assert coordinator.cloud_endpoint.model_id == CLOUD_MODEL


def test_cloud_endpoint_rejects_model_id_mismatch():
    client = FakeClient()
    router = ModelRouter(
        primary=ModelEndpoint(
            provider="cloud",
            model_id=CLOUD_MODEL,
            client=client,
        )
    )

    with pytest.raises(ValueError, match="must match ModelRouter.model_id"):
        ModelTierEndpoint(
            tier=ModelTier.CLOUD,
            model_id=LOCAL_MODEL,
            client=router,
        )


def test_local_endpoint_requires_provider_identity():
    with pytest.raises(ValueError, match="requires an explicit provider"):
        ModelTierEndpoint(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            client=FakeClient(),
        )


def test_endpoint_is_immutable():
    endpoint = local_endpoint(FakeClient())

    with pytest.raises(AttributeError):
        endpoint.model_id = "changed"


def test_event_is_immutable_and_validated():
    event = ModelTierEvent(
        tier=ModelTier.LOCAL,
        model_id=LOCAL_MODEL,
        provider="llama.cpp",
        outcome="success",
    )

    with pytest.raises(AttributeError):
        event.outcome = "failure"

    with pytest.raises(ValueError):
        ModelTierEvent(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            provider="llama.cpp",
            outcome="unknown",
        )


def test_constructor_rejects_wrong_tier_assignment():
    with pytest.raises(ValueError, match="tier LOCAL"):
        ModelTierCoordinator(
            local=ModelTierEndpoint(
                tier=ModelTier.CLOUD,
                model_id=CLOUD_MODEL,
                client=ModelRouter(
                    primary=ModelEndpoint(
                        provider="cloud",
                        model_id=CLOUD_MODEL,
                        client=FakeClient(),
                    )
                ),
            )
        )


def test_invalid_event_callback_is_rejected():
    with pytest.raises(TypeError, match="event_callback must be callable"):
        ModelTierCoordinator(event_callback="not callable")


def test_event_normalizes_model_id_provider_and_fallback_reason():
    event = ModelTierEvent(
        tier=ModelTier.LOCAL,
        model_id="  local-qwen  ",
        provider="  llama.cpp  ",
        outcome="success",
        fallback_reason="  local unavailable  ",
    )
    assert event.model_id == "local-qwen"
    assert event.provider == "llama.cpp"
    assert event.fallback_reason == "local unavailable"


def test_event_rejects_invalid_outcome_type():
    with pytest.raises(TypeError, match="outcome must be a string"):
        ModelTierEvent(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            provider="llama.cpp",
            outcome=[],
        )


def test_event_rejects_blank_provider_and_fallback_reason():
    with pytest.raises(ValueError, match="provider must not be empty"):
        ModelTierEvent(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            provider="   ",
            outcome="success",
        )

    with pytest.raises(ValueError, match="fallback_reason must not be empty"):
        ModelTierEvent(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            provider="llama.cpp",
            outcome="success",
            fallback_reason="   ",
        )


def test_async_event_callback_is_rejected():
    async def callback(event):
        return None

    with pytest.raises(TypeError, match="event_callback must be synchronous"):
        ModelTierCoordinator(event_callback=callback)


def test_async_callable_event_callback_is_rejected():
    class AsyncCallback:
        async def __call__(self, event):
            return None

    with pytest.raises(TypeError, match="event_callback must be synchronous"):
        ModelTierCoordinator(event_callback=AsyncCallback())


def test_sync_event_callback_returning_awaitable_is_isolated():
    async def deferred_callback(event):
        raise RuntimeError("must not be awaited")

    def callback(event):
        return deferred_callback()

    coordinator = ModelTierCoordinator(event_callback=callback)
    event = ModelTierEvent(
        tier=ModelTier.LOCAL,
        model_id=LOCAL_MODEL,
        provider="llama.cpp",
        outcome="success",
    )
    coordinator._emit(event)


def test_usage_policy_defaults_to_auto_and_is_read_only():
    coordinator = ModelTierCoordinator()
    assert coordinator.usage_policy is ModelUsagePolicy.AUTO

    with pytest.raises(AttributeError):
        coordinator.usage_policy = ModelUsagePolicy.CLOUD_ONLY


def test_constructor_rejects_invalid_usage_policy():
    with pytest.raises(TypeError, match="usage_policy must be"):
        ModelTierCoordinator(usage_policy="auto")


def test_set_usage_policy_rejects_invalid_type():
    coordinator = ModelTierCoordinator()

    with pytest.raises(TypeError, match="policy must be"):
        coordinator.set_usage_policy("cloud_only")


@pytest.mark.asyncio
async def test_local_only_never_uses_cloud_after_retryable_provider_error():
    error = ModelProviderError(
        message="simulated retryable provider failure",
        provider="llama.cpp",
        model_id=LOCAL_MODEL,
        status_code=503,
        retryable=True,
    )
    local_client = FakeClient(error=error)
    cloud_client = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local_client),
        cloud_endpoint(cloud_client),
        usage_policy=ModelUsagePolicy.LOCAL_ONLY,
    )

    with pytest.raises(ModelProviderError):
        await coordinator.complete(request())

    assert local_client.calls == 1
    assert cloud_client.calls == 0


@pytest.mark.asyncio
async def test_local_only_requires_enabled_local_endpoint():
    coordinator = ModelTierCoordinator(
        local_endpoint(FakeClient(), enabled=False),
        cloud_endpoint(FakeClient()),
        usage_policy=ModelUsagePolicy.LOCAL_ONLY,
    )

    with pytest.raises(ModelTierConfigurationError, match="LOCAL_ONLY"):
        await coordinator.complete(request())


@pytest.mark.asyncio
async def test_cloud_only_never_calls_local():
    local_client = FakeClient()
    cloud_client = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local_client),
        cloud_endpoint(cloud_client),
        usage_policy=ModelUsagePolicy.CLOUD_ONLY,
    )

    result = await coordinator.complete(request())

    assert isinstance(result, LLMResponse)
    assert local_client.calls == 0
    assert cloud_client.calls == 1


@pytest.mark.asyncio
async def test_cloud_only_requires_enabled_cloud_endpoint():
    local_client = FakeClient()
    coordinator = ModelTierCoordinator(
        local_endpoint(local_client),
        cloud_endpoint(FakeClient(), enabled=False),
        usage_policy=ModelUsagePolicy.CLOUD_ONLY,
    )

    with pytest.raises(ModelTierConfigurationError, match="CLOUD_ONLY"):
        await coordinator.complete(request())

    assert local_client.calls == 0


@pytest.mark.asyncio
async def test_auto_policy_can_be_restored_after_runtime_change():
    local_client = FakeClient()
    cloud_client = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local_client),
        cloud_endpoint(cloud_client),
    )

    coordinator.set_usage_policy(ModelUsagePolicy.CLOUD_ONLY)
    assert coordinator.usage_policy is ModelUsagePolicy.CLOUD_ONLY
    await coordinator.complete(request())

    coordinator.set_usage_policy(ModelUsagePolicy.AUTO)
    await coordinator.complete(request())

    assert local_client.calls == 1
    assert cloud_client.calls == 1


@pytest.mark.asyncio
async def test_inflight_request_keeps_policy_snapshot_after_policy_change():
    class BlockingLocalClient:
        def __init__(self):
            self.calls = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def complete(self, request):
            self.calls += 1
            self.started.set()
            await self.release.wait()
            raise TimeoutError("simulated local timeout")

    local_client = BlockingLocalClient()
    cloud_client = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local_client),
        cloud_endpoint(cloud_client),
    )

    first_request = asyncio.create_task(
        coordinator.complete(request())
    )

    await asyncio.wait_for(local_client.started.wait(), timeout=2)

    # This change must affect only requests started after this point.
    coordinator.set_usage_policy(ModelUsagePolicy.CLOUD_ONLY)
    local_client.release.set()

    first_result = await asyncio.wait_for(first_request, timeout=2)
    second_result = await asyncio.wait_for(
        coordinator.complete(request()),
        timeout=2,
    )

    assert isinstance(first_result, LLMResponse)
    assert isinstance(second_result, LLMResponse)
    assert local_client.calls == 1
    assert cloud_client.calls == 2


@pytest.mark.asyncio
async def test_auto_with_disabled_local_uses_cloud_directly():
    local_client = FakeClient()
    cloud_client = FakeClient()

    coordinator = ModelTierCoordinator(
        local_endpoint(local_client, enabled=False),
        cloud_endpoint(cloud_client),
        usage_policy=ModelUsagePolicy.AUTO,
    )

    await coordinator.complete(request())

    assert local_client.calls == 0
    assert cloud_client.calls == 1


@pytest.mark.asyncio
async def test_auto_without_any_enabled_tier_is_configuration_error():
    coordinator = ModelTierCoordinator(
        local_endpoint(FakeClient(), enabled=False),
        cloud_endpoint(FakeClient(), enabled=False),
        usage_policy=ModelUsagePolicy.AUTO,
    )

    with pytest.raises(ModelTierConfigurationError, match="AUTO"):
        await coordinator.complete(request())


@pytest.mark.asyncio
async def test_event_callback_policy_change_does_not_change_current_request():
    local = FakeClient(error=TimeoutError("local timeout"))
    cloud = FakeClient(result=response("cloud"))
    events = []
    coordinator = None

    def callback(event):
        events.append(event)
        if event.tier is ModelTier.LOCAL and event.outcome == "failure":
            coordinator.set_usage_policy(ModelUsagePolicy.CLOUD_ONLY)

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=callback,
        usage_policy=ModelUsagePolicy.AUTO,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert coordinator.usage_policy is ModelUsagePolicy.CLOUD_ONLY
    assert local.calls == 1
    assert cloud.calls == 1
    assert [event.tier for event in events] == [
        ModelTier.LOCAL,
        ModelTier.CLOUD,
    ]
    assert events[0].fallback_reason is not None
    assert events[1].fallback_reason == events[0].fallback_reason


@pytest.mark.asyncio
async def test_concurrent_requests_keep_independent_policy_snapshots():
    class BlockingLocalClient:
        def __init__(self):
            self.calls = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def complete(self, request):
            self.calls += 1
            self.started.set()
            await self.release.wait()
            raise TimeoutError("first request local timeout")

    local = BlockingLocalClient()
    cloud = FakeClient(result=response("cloud"))
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
        usage_policy=ModelUsagePolicy.AUTO,
    )

    first_task = asyncio.create_task(coordinator.complete(request()))

    await asyncio.wait_for(local.started.wait(), timeout=2)

    coordinator.set_usage_policy(ModelUsagePolicy.CLOUD_ONLY)

    second_result = await asyncio.wait_for(
        coordinator.complete(request()),
        timeout=2,
    )

    assert second_result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 1

    local.release.set()

    first_result = await asyncio.wait_for(first_task, timeout=2)

    assert first_result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 2

    assert [(event.tier, event.outcome) for event in events] == [
        (ModelTier.CLOUD, "success"),
        (ModelTier.LOCAL, "failure"),
        (ModelTier.CLOUD, "success"),
    ]

    assert events[0].fallback_reason is None
    assert events[1].fallback_reason is not None
    assert events[2].fallback_reason == events[1].fallback_reason


@pytest.mark.asyncio
async def test_local_cancellation_does_not_trigger_cloud_fallback():
    class CancelledLocalClient:
        def __init__(self):
            self.calls = 0

        async def complete(self, request):
            self.calls += 1
            raise asyncio.CancelledError()

    local = CancelledLocalClient()
    cloud = FakeClient()
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
    )

    with pytest.raises(asyncio.CancelledError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 0
    assert events == []


@pytest.mark.asyncio
async def test_cloud_cancellation_does_not_return_to_local():
    local = FakeClient(error=TimeoutError("local timeout"))

    class CancelledCloudClient:
        def __init__(self):
            self.calls = 0

        async def complete(self, request):
            self.calls += 1
            raise asyncio.CancelledError()

    cloud = CancelledCloudClient()
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
    )

    with pytest.raises(asyncio.CancelledError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 1
    assert len(events) == 1
    assert events[0].tier is ModelTier.LOCAL
    assert events[0].outcome == "failure"
    assert events[0].fallback_reason is not None


@pytest.mark.asyncio
async def test_cloud_failure_event_preserves_fallback_reason():
    local = FakeClient(error=TimeoutError("local timeout"))
    cloud_error = ModelRouterError(
        "cloud endpoints exhausted",
        retryable=True,
        cause=TimeoutError("cloud timeout"),
    )
    cloud = FakeClient(error=cloud_error)
    events = []

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=events.append,
    )

    with pytest.raises(ModelRouterError):
        await coordinator.complete(request())

    assert local.calls == 1
    assert cloud.calls == 1
    assert len(events) == 2

    local_event, cloud_event = events

    assert local_event.tier is ModelTier.LOCAL
    assert local_event.outcome == "failure"
    assert local_event.fallback_reason is not None

    assert cloud_event.tier is ModelTier.CLOUD
    assert cloud_event.outcome == "failure"
    assert cloud_event.fallback_reason == local_event.fallback_reason


@pytest.mark.asyncio
async def test_audit_events_share_request_id_across_local_cloud_fallback(tmp_path):
    import json

    local = FakeClient(error=TimeoutError("local timeout"))
    cloud = FakeClient(result=response("cloud"))
    audit_path = tmp_path / "model-audit.jsonl"
    sink = JsonlModelAuditSink(audit_path)

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=sink,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "cloud"
    assert local.calls == 1
    assert cloud.calls == 1

    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    assert [item["tier"] for item in records] == ["local", "cloud"]
    assert records[0]["request_id"] == records[1]["request_id"]
    assert records[0]["timestamp"].endswith("Z")
    assert records[1]["timestamp"].endswith("Z")

    expected_fields = {
        "schema_version", "request_id", "timestamp",
        "tier", "model_id", "provider", "outcome",
        "fallback_reason",
    }
    assert all(set(item) == expected_fields for item in records)


@pytest.mark.asyncio
async def test_audit_sink_write_failure_does_not_change_model_result(tmp_path):
    local = FakeClient(result=response("local"))
    cloud = FakeClient()
    sink = JsonlModelAuditSink(
        tmp_path / "missing-parent" / "model-audit.jsonl"
    )

    coordinator = ModelTierCoordinator(
        local_endpoint(local),
        cloud_endpoint(cloud),
        event_callback=sink,
    )

    result = await coordinator.complete(request())

    assert result.message.content == "local"
    assert local.calls == 1
    assert cloud.calls == 0


def test_model_tier_event_serializes_only_allowlisted_fields():
    event = ModelTierEvent(
        tier=ModelTier.LOCAL,
        model_id=LOCAL_MODEL,
        provider="llama.cpp",
        outcome="success",
    )

    record = event.to_dict()
    assert record["request_id"] == event.request_id
    assert record["timestamp"] == event.timestamp
    assert record["tier"] == "local"
    assert "prompt" not in record
    assert "response" not in record
    assert "api_key" not in record


def test_jsonl_audit_sink_serializes_concurrent_appends(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor

    audit_path = tmp_path / "concurrent-audit.jsonl"
    sink = JsonlModelAuditSink(audit_path)

    events = [
        ModelTierEvent(
            tier=ModelTier.LOCAL,
            model_id=LOCAL_MODEL,
            provider="llama.cpp",
            outcome="success",
        )
        for _ in range(64)
    ]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(sink, events))

    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 64

    records = [json.loads(line) for line in lines]
    assert len(records) == 64
    assert len({record["request_id"] for record in records}) == 64
