import asyncio

import pytest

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


MODEL_ID = "qwen/qwen3-8b"


def request():
    return LLMRequest(
        messages=(
            LLMMessage(role="user", content="Inspect the project."),
        )
    )


def response(content="OK"):
    return LLMResponse(
        message=LLMMessage(role="assistant", content=content)
    )


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result or response()
        self.error = error
        self.calls = 0

    async def complete(self, request):
        self.calls += 1

        if self.error is not None:
            raise self.error

        return self.result


def endpoint(provider, client, model_id=MODEL_ID, enabled=True):
    return ModelEndpoint(
        provider=provider,
        model_id=model_id,
        client=client,
        enabled=enabled,
    )


@pytest.mark.asyncio
async def test_primary_endpoint_is_used_first():
    primary = FakeClient(response("Primary"))
    fallback = FakeClient(response("Fallback"))

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    result = await router.complete(request())

    assert result.message.content == "Primary"
    assert primary.calls == 1
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_retryable_provider_error_uses_same_model_fallback():
    primary = FakeClient(
        error=ModelProviderError(
            "Rate limited",
            provider="primary",
            model_id=MODEL_ID,
            status_code=429,
        )
    )
    fallback = FakeClient(response("Fallback response"))

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    result = await router.complete(request())

    assert result.message.content == "Fallback response"
    assert primary.calls == 1
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_server_error_allows_failover():
    primary = FakeClient(
        error=ModelProviderError(
            "Server unavailable",
            provider="primary",
            model_id=MODEL_ID,
            status_code=503,
        )
    )
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    result = await router.complete(request())

    assert result.message.content == "OK"
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_authentication_error_does_not_failover():
    primary = FakeClient(
        error=ModelProviderError(
            "Unauthorized",
            provider="primary",
            model_id=MODEL_ID,
            status_code=401,
        )
    )
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ModelRouterError, match="Non-retryable"):
        await router.complete(request())

    assert primary.calls == 1
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_connection_error_allows_failover():
    primary = FakeClient(error=ConnectionError("Network unavailable"))
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    result = await router.complete(request())

    assert result.message.content == "OK"
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_timeout_allows_failover():
    class SlowClient:
        async def complete(self, request):
            await asyncio.sleep(0.1)
            return response("Too late")

    fallback = FakeClient(response("Fallback"))

    router = ModelRouter(
        endpoint("primary", SlowClient()),
        [endpoint("fallback", fallback)],
        request_timeout=0.01,
    )

    result = await router.complete(request())

    assert result.message.content == "Fallback"
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_generic_exception_does_not_failover():
    primary = FakeClient(error=ValueError("Invalid request"))
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ValueError, match="Invalid request"):
        await router.complete(request())

    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_all_retryable_endpoints_failed():
    primary = FakeClient(error=ConnectionError("Primary offline"))
    fallback = FakeClient(error=ConnectionError("Fallback offline"))

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ModelRouterError, match="All configured endpoints"):
        await router.complete(request())

    assert primary.calls == 1
    assert fallback.calls == 1


def test_different_model_ids_are_rejected():
    primary = FakeClient()
    fallback = FakeClient()

    with pytest.raises(ValueError, match="exact same model_id"):
        ModelRouter(
            endpoint("primary", primary),
            [
                endpoint(
                    "fallback",
                    fallback,
                    model_id="qwen/qwen3-14b",
                )
            ],
        )


def test_duplicate_provider_is_rejected():
    with pytest.raises(ValueError, match="configured more than once"):
        ModelRouter(
            endpoint("same", FakeClient()),
            [endpoint("same", FakeClient())],
        )


def test_disabled_fallback_is_not_used():
    primary = FakeClient()
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback, enabled=False)],
    )

    assert len(router.endpoints) == 1


def test_invalid_timeout_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        ModelRouter(
            endpoint("primary", FakeClient()),
            request_timeout=0,
        )


def test_provider_error_retry_policy():
    assert ModelProviderError(
        "Rate limited",
        provider="p",
        model_id=MODEL_ID,
        status_code=429,
    ).retryable is True

    assert ModelProviderError(
        "Unauthorized",
        provider="p",
        model_id=MODEL_ID,
        status_code=401,
    ).retryable is False

    assert ModelProviderError(
        "Custom retry",
        provider="p",
        model_id=MODEL_ID,
        retryable=True,
    ).retryable is True

@pytest.mark.asyncio
async def test_all_retryable_endpoints_error_is_marked_retryable():
    primary_error = ConnectionError("Primary offline")
    fallback_error = TimeoutError("Fallback timed out")
    primary = FakeClient(error=primary_error)
    fallback = FakeClient(error=fallback_error)

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ModelRouterError) as exc_info:
        await router.complete(request())

    error = exc_info.value
    assert error.retryable is True
    assert error.cause is fallback_error
    assert len(error.attempts) == 2
    assert primary.calls == 1
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_non_retryable_provider_error_exposes_structured_cause():
    provider_error = ModelProviderError(
        "Unauthorized",
        provider="primary",
        model_id=MODEL_ID,
        status_code=401,
    )
    primary = FakeClient(error=provider_error)
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ModelRouterError) as exc_info:
        await router.complete(request())

    error = exc_info.value
    assert error.retryable is False
    assert error.cause is provider_error
    assert len(error.attempts) == 1
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_provider_identity_mismatch_is_not_retryable():
    provider_error = ModelProviderError(
        "Wrong model identity",
        provider="another-provider",
        model_id=MODEL_ID,
        status_code=503,
    )
    primary = FakeClient(error=provider_error)
    fallback = FakeClient()

    router = ModelRouter(
        endpoint("primary", primary),
        [endpoint("fallback", fallback)],
    )

    with pytest.raises(ModelRouterError) as exc_info:
        await router.complete(request())

    error = exc_info.value
    assert error.retryable is False
    assert error.cause is provider_error
    assert error.attempts == ()
    assert fallback.calls == 0


def test_model_router_error_defaults_to_non_retryable():
    error = ModelRouterError("Routing failed", ["attempt"])
    assert error.retryable is False
    assert error.cause is None
    assert error.attempts == ("attempt",)
    assert str(error) == "Routing failed"


def test_model_router_error_rejects_invalid_retryable_value():
    with pytest.raises(TypeError, match="retryable must be bool"):
        ModelRouterError("Invalid", retryable=1)


def test_model_router_error_rejects_invalid_cause():
    with pytest.raises(TypeError, match="cause must be an exception"):
        ModelRouterError("Invalid", cause="not an exception")
