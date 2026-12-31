import pytest

from rigby2d_agent.llm_client import (
    LLMClient,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ToolCall,
    ToolSpec,
)


def test_user_request_can_be_created():
    request = LLMRequest(
        messages=(LLMMessage(role="user", content="Inspect this PSD."),)
    )

    assert len(request.messages) == 1
    assert request.messages[0].role == "user"


def test_assistant_tool_call_message():
    call = ToolCall(
        id="call_001",
        name="inspect_project",
        arguments={"path": "Character.psd"},
    )

    message = LLMMessage(
        role="assistant",
        tool_calls=(call,),
    )

    assert message.tool_calls[0].name == "inspect_project"
    assert message.tool_calls[0].arguments["path"] == "Character.psd"


def test_tool_message_requires_call_id():
    with pytest.raises(ValueError):
        LLMMessage(role="tool", content="Done.")


def test_non_assistant_message_cannot_contain_tool_calls():
    call = ToolCall(
        id="call_001",
        name="inspect_project",
        arguments={},
    )

    with pytest.raises(ValueError):
        LLMMessage(role="user", content="Run this.", tool_calls=(call,))


def test_request_rejects_duplicate_tool_names():
    tool = ToolSpec(
        name="inspect_project",
        description="Inspect a project.",
        input_schema={"type": "object"},
    )

    with pytest.raises(ValueError):
        LLMRequest(
            messages=(LLMMessage(role="user", content="Inspect."),),
            tools=(tool, tool),
        )


def test_response_requires_assistant_message():
    with pytest.raises(ValueError):
        LLMResponse(
            message=LLMMessage(role="user", content="Not an assistant reply.")
        )


def test_tool_result_message():
    message = LLMMessage(
        role="tool",
        content='{"success": true}',
        tool_call_id="call_001",
        name="inspect_project",
    )

    assert message.tool_call_id == "call_001"


def test_protocol_supports_async_mock_client():
    class MockLLMClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                message=LLMMessage(
                    role="assistant",
                    content="Mock response.",
                )
            )

    client = MockLLMClient()

    assert isinstance(client, LLMClient)


def test_tool_arguments_must_be_mapping():
    with pytest.raises(TypeError):
        ToolCall(
            id="call_001",
            name="inspect_project",
            arguments="invalid",
        )


def test_output_token_limit_must_be_positive():
    with pytest.raises(ValueError):
        LLMRequest(
            messages=(LLMMessage(role="user", content="Test."),),
            max_output_tokens=0,
        )