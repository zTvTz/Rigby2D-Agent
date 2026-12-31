import json
import socket
import urllib.error

import pytest

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ToolSpec,
)
from rigby2d_agent.local_model_provider import LocalModelConfig
from rigby2d_agent.llama_cpp_provider import LlamaCppProvider


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        if isinstance(self.payload, bytes):
            return self.payload
        return json.dumps(self.payload).encode("utf-8")


def make_provider():
    return LlamaCppProvider(
        LocalModelConfig(
            base_url="http://127.0.0.1:8080/v1",
            model_id="Qwen3-8B-Q4_K_M",
            timeout=5,
        )
    )


def test_provider_implements_existing_llm_protocol():
    from rigby2d_agent.llm_client import LLMClient

    assert isinstance(make_provider(), LLMClient)


def test_provider_keeps_local_config():
    provider = make_provider()

    assert provider.config.model_id == "Qwen3-8B-Q4_K_M"
    assert provider.config.api_key is None


def test_openai_client_accepts_missing_api_key():
    provider = make_provider()

    assert provider._client.api_key is None


def test_openai_client_keeps_authorization_when_key_exists():
    from rigby2d_agent.openai_compatible import OpenAICompatibleClient

    client = OpenAICompatibleClient(
        provider="test",
        api_model_id="model",
        canonical_model_id="model",
        api_key="secret",
        base_url="http://localhost:8080/v1",
    )

    assert client.api_key == "secret"


def test_health_check_uses_server_root(monkeypatch):
    provider = make_provider()
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return FakeResponse({"status": "ok"})

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    assert provider._health_check_sync() is True
    assert seen["url"] == "http://127.0.0.1:8080/health"


def test_health_check_returns_false_while_loading(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            503,
            "Loading",
            {},
            None,
        )

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    assert provider._health_check_sync() is False


def test_health_check_returns_false_when_server_unavailable(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    assert provider._health_check_sync() is False


def test_model_info_reads_v1_models(monkeypatch):
    provider = make_provider()
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return FakeResponse({
            "object": "list",
            "data": [{"id": "Qwen3-8B-Q4_K_M", "object": "model"}],
        })

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    result = provider._model_info_sync()

    assert seen["url"] == "http://127.0.0.1:8080/v1/models"
    assert result["data"][0]["id"] == "Qwen3-8B-Q4_K_M"
    assert result["context_tokens"] is None
    assert result["max_output_tokens"] is None
    assert result["capabilities_source"] == "llama_cpp_v1_models"


def test_model_info_extracts_runtime_context_not_training_context(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        return FakeResponse({
            "object": "list",
            "data": [{
                "id": "Qwen3-8B-Local",
                "meta": {"n_ctx": 4096, "n_ctx_train": 40960},
            }],
        })

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )
    result = provider._model_info_sync()

    assert result["context_tokens"] == 4096
    assert result["max_output_tokens"] == 4096
    assert result["training_context_tokens"] == 40960
    assert result["data"][0]["meta"]["n_ctx"] == 4096


def test_model_info_ignores_invalid_context_metadata(monkeypatch):
    provider = make_provider()
    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        lambda request, timeout: FakeResponse({
            "data": [{
                "id": "local",
                "meta": {"n_ctx": "unknown", "n_ctx_train": 40960},
            }],
        }),
    )
    result = provider._model_info_sync()

    assert result["context_tokens"] is None
    assert result["max_output_tokens"] is None
    assert result["training_context_tokens"] == 40960


def test_model_info_rejects_invalid_response(monkeypatch):
    provider = make_provider()

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        lambda request, timeout: FakeResponse({"unexpected": True}),
    )

    with pytest.raises(ValueError, match="data list"):
        provider._model_info_sync()


@pytest.mark.asyncio
async def test_complete_uses_existing_openai_compatible_parser(monkeypatch):
    provider = make_provider()

    def fake_post(payload):
        assert payload["model"] == "Qwen3-8B-Q4_K_M"
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Local inference works.",
                },
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 8},
        }

    monkeypatch.setattr(provider._client, "_post_sync", fake_post)

    response = await provider.complete(
        LLMRequest(
            messages=(
                LLMMessage(role="user", content="Hello"),
            )
        )
    )

    assert isinstance(response, LLMResponse)
    assert response.message.content == "Local inference works."
    assert response.usage["total_tokens"] == 8


@pytest.mark.asyncio
async def test_complete_rejects_invalid_request():
    provider = make_provider()

    with pytest.raises(TypeError, match="LLMRequest"):
        await provider.complete("invalid")


def test_tool_schema_is_serialized_for_local_server():
    provider = make_provider()

    request = LLMRequest(
        messages=(LLMMessage(role="user", content="Inspect project"),),
        tools=(
            ToolSpec(
                name="inspect_project",
                description="Inspect project structure",
                input_schema={"type": "object", "properties": {}},
            ),
        ),
    )

    payload = provider._client._build_payload(request)

    assert payload["tools"][0]["function"]["name"] == "inspect_project"

# V1.3 fault-handling coverage

# V1.3 fault-handling coverage

def test_health_check_returns_false_for_invalid_json(monkeypatch):
    provider = make_provider()

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(b"{invalid"),
    )

    assert provider._health_check_sync() is False


def test_health_check_returns_false_for_non_object_json(monkeypatch):
    provider = make_provider()

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(b'["unexpected"]'),
    )

    assert provider._health_check_sync() is False


def test_model_info_preserves_connection_error(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(ConnectionError, match="Cannot connect"):
        provider._model_info_sync()


def test_model_info_classifies_url_timeout(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(TimeoutError, match="timed out"):
        provider._model_info_sync()


def test_model_info_classifies_direct_socket_timeout(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise socket.timeout("timed out")

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(TimeoutError, match="timed out"):
        provider._model_info_sync()


def test_model_info_preserves_http_error_status(monkeypatch):
    provider = make_provider()

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Context length exceeded",
            {},
            None,
        )

    monkeypatch.setattr(
        "rigby2d_agent.llama_cpp_provider.urllib.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(RuntimeError, match="HTTP 400"):
        provider._model_info_sync()


