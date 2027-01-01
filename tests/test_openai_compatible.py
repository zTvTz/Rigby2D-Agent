import json

import pytest

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    ToolSpec,
)
from rigby2d_agent.openai_compatible import OpenAICompatibleClient, ToolArgumentsParseError
from rigby2d_agent.provider_factory import (
    ProviderConfigurationError,
    build_model_router_from_env,
)


def make_client():
    return OpenAICompatibleClient(
        provider="openrouter",
        api_model_id="qwen/qwen3-8b",
        canonical_model_id="qwen3-8b-canonical",
        api_key="test-key",
        base_url="https://example.invalid/v1",
    )


def test_request_serialization_includes_tools_and_parameters():
    client = make_client()

    request = LLMRequest(
        messages=(
            LLMMessage(role="system", content="System"),
            LLMMessage(role="user", content="Run a tool"),
        ),
        tools=(
            ToolSpec(
                name="inspect_project",
                description="Inspect a project",
                input_schema={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            ),
        ),
        temperature=0.2,
        max_output_tokens=1024,
    )

    payload = client._build_payload(request)

    assert payload["model"] == "qwen/qwen3-8b"
    assert len(payload["messages"]) == 2
    assert payload["tools"][0]["function"]["name"] == "inspect_project"
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 1024


def test_tool_call_response_is_normalized():
    client = make_client()

    response = client._parse_response({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "inspect_project",
                        "arguments": '{"path":"TestCharacter"}',
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"total_tokens": 20},
    })

    call = response.message.tool_calls[0]

    assert call.id == "call_1"
    assert call.name == "inspect_project"
    assert call.arguments == {"path": "TestCharacter"}
    assert response.finish_reason == "tool_calls"
    assert response.usage["total_tokens"] == 20


def test_assistant_tool_call_message_serialization():
    client = make_client()

    message = LLMMessage(
        role="assistant",
        content=None,
        tool_calls=(),
    ) if False else None

    from rigby2d_agent.llm_client import ToolCall

    message = LLMMessage(
        role="assistant",
        content=None,
        tool_calls=(
            ToolCall(
                id="call_2",
                name="inspect_project",
                arguments={"path": "Demo"},
            ),
        ),
    )

    result = client._serialize_message(message)

    assert result["tool_calls"][0]["id"] == "call_2"
    assert json.loads(
        result["tool_calls"][0]["function"]["arguments"]
    ) == {"path": "Demo"}


def test_invalid_tool_arguments_are_rejected():
    client = make_client()

    with pytest.raises(ValueError, match="Invalid JSON arguments"):
        client._parse_response({
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {
                            "name": "inspect_project",
                            "arguments": "{invalid",
                        },
                    }],
                },
            }],
        })


def test_provider_factory_uses_canonical_model_identity():
    router = build_model_router_from_env({
        "RIGBY_MODEL_ID": "qwen3-8b-canonical",
        "OPENROUTER_API_KEY": "test-key",
        "RIGBY_OPENROUTER_MODEL": "Qwen/Qwen3-8B",
        "GROQ_API_KEY": "groq-test-key",
        "RIGBY_GROQ_MODEL": "Qwen/Qwen3-8B",
        "RIGBY_PROVIDER_ORDER": "openrouter,groq",
    })

    assert len(router.endpoints) == 2
    assert router.endpoints[0].provider == "openrouter"
    assert router.endpoints[1].provider == "groq"
    assert all(
        item.model_id == "qwen3-8b-canonical"
        for item in router.endpoints
    )
    assert router.endpoints[0].client.api_model_id == "Qwen/Qwen3-8B"


def test_provider_factory_requires_canonical_model_identity():
    with pytest.raises(ProviderConfigurationError, match="RIGBY_MODEL_ID"):
        build_model_router_from_env({
            "OPENROUTER_API_KEY": "test-key",
            "RIGBY_OPENROUTER_MODEL": "Qwen/Qwen3-8B",
        })


def test_provider_factory_requires_native_model_id():
    with pytest.raises(
        ProviderConfigurationError,
        match="RIGBY_OPENROUTER_MODEL",
    ):
        build_model_router_from_env({
            "RIGBY_MODEL_ID": "qwen3-8b-canonical",
            "OPENROUTER_API_KEY": "test-key",
        })


def test_provider_factory_rejects_unknown_provider():
    with pytest.raises(ProviderConfigurationError, match="Unknown providers"):
        build_model_router_from_env({
            "RIGBY_MODEL_ID": "qwen3-8b-canonical",
            "RIGBY_PROVIDER_ORDER": "openrouter,unknown",
        })


def test_provider_factory_rejects_empty_provider_configuration():
    with pytest.raises(ProviderConfigurationError, match="No provider"):
        build_model_router_from_env({
            "RIGBY_MODEL_ID": "qwen3-8b-canonical",
        })


@pytest.mark.parametrize("finish_reason", ["length", "tool_calls"])
def test_truncated_tool_arguments_include_diagnostics(finish_reason):
    client = make_client()

    with pytest.raises(ToolArgumentsParseError) as exc_info:
        client._parse_response({
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call_truncated",
                        "function": {
                            "name": "read_tool_result",
                            "arguments": '{"artifact_id":"abc","path":',
                        },
                    }],
                },
                "finish_reason": finish_reason,
            }],
        })

    error = exc_info.value
    assert error.tool_name == "read_tool_result"
    assert error.finish_reason == finish_reason
    assert error.argument_length == len('{"artifact_id":"abc","path":')
    assert isinstance(error.json_error_position, int)
    assert error.json_error_position >= 0
