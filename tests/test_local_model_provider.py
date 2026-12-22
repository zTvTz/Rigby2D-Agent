import pytest

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
)
from rigby2d_agent.local_model_provider import (
    LocalModelConfig,
    LocalModelProvider,
)


def test_default_local_model_config():
    config = LocalModelConfig()

    assert config.base_url == "http://127.0.0.1:8080/v1"
    assert config.model_id == "local-model"
    assert config.timeout == 120.0
    assert config.api_key is None


def test_custom_local_model_config():
    config = LocalModelConfig(
        base_url="http://localhost:9000/v1/",
        model_id="Qwen3-8B-Q4_K_M",
        timeout=60,
        api_key="local-secret",
    )

    assert config.base_url == "http://localhost:9000/v1"
    assert config.model_id == "Qwen3-8B-Q4_K_M"
    assert config.timeout == 60.0
    assert config.api_key == "local-secret"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "ftp://localhost:8080/v1",
        "localhost:8080/v1",
        "http:///v1",
        "http://user:password@localhost:8080/v1",
        "http://localhost:8080/v1?token=secret",
        "http://localhost:8080/v1#fragment",
    ],
)
def test_invalid_base_url_is_rejected(value):
    with pytest.raises(ValueError):
        LocalModelConfig(base_url=value)


@pytest.mark.parametrize("value", ["", "   ", None])
def test_invalid_model_id_is_rejected(value):
    with pytest.raises(ValueError):
        LocalModelConfig(model_id=value)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected(value):
    with pytest.raises(ValueError):
        LocalModelConfig(timeout=value)


def test_boolean_timeout_is_rejected():
    with pytest.raises(TypeError):
        LocalModelConfig(timeout=True)


@pytest.mark.parametrize("value", ["", "   ", 123])
def test_invalid_api_key_is_rejected(value):
    with pytest.raises(ValueError):
        LocalModelConfig(api_key=value)


def test_config_is_immutable():
    config = LocalModelConfig()

    with pytest.raises(AttributeError):
        config.model_id = "changed"


def test_protocol_accepts_async_local_client():
    class FakeLocalProvider:
        def __init__(self):
            self._config = LocalModelConfig()

        @property
        def config(self):
            return self._config

        async def complete(self, request):
            return LLMResponse(
                message=LLMMessage(
                    role="assistant",
                    content="Local response",
                )
            )

        async def health_check(self):
            return True

        async def model_info(self):
            return {"model": self._config.model_id}

    provider = FakeLocalProvider()

    assert isinstance(provider, LocalModelProvider)


@pytest.mark.asyncio
async def test_local_provider_uses_existing_llm_contract():
    class FakeLocalProvider:
        config = LocalModelConfig()

        async def complete(self, request):
            return LLMResponse(
                message=LLMMessage(
                    role="assistant",
                    content="Local response",
                )
            )

        async def health_check(self):
            return True

        async def model_info(self):
            return {"model": "local-model"}

    provider = FakeLocalProvider()
    request = LLMRequest(
        messages=(LLMMessage(role="user", content="Hello"),)
    )

    response = await provider.complete(request)

    assert response.message.content == "Local response"
    assert await provider.health_check() is True
    assert (await provider.model_info())["model"] == "local-model"