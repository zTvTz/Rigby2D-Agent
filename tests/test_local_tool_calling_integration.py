import json

import pytest

from rigby2d_agent.llm_client import ToolCall
from rigby2d_agent.local_model_provider import LocalModelConfig
from rigby2d_agent.llama_cpp_provider import LlamaCppProvider
from rigby2d_agent.tool_execution_loop import ToolExecutionLoop


READ_ONLY = {
    "readOnlyHint": True,
    "destructiveHint": False,
}


class FakeMCP:
    def __init__(self):
        self.calls = []

    def get_tool(self, name):
        return {
            "name": name,
            "inputSchema": make_retrieval()["selected"][0]["inputSchema"],
            "annotations": READ_ONLY,
        }

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return {
            "isError": False,
            "structuredContent": {
                "bones": 36,
                "slots": 51,
            },
        }


def make_retrieval():
    return {
        "selected": [
            {
                "name": "inspect_project",
                "description": "Inspect a Rigby2D project.",
                "annotations": READ_ONLY,
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            }
        ]
    }


def make_provider():
    return LlamaCppProvider(
        LocalModelConfig(
            base_url="http://127.0.0.1:8080/v1",
            model_id="Qwen3-8B-Q4_K_M",
            timeout=5,
        )
    )


@pytest.mark.asyncio
async def test_local_model_tool_call_full_round_trip(monkeypatch):
    provider = make_provider()
    mcp = FakeMCP()

    model_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_inspect_001",
                                "type": "function",
                                "function": {
                                    "name": "inspect_project",
                                    "arguments": json.dumps(
                                        {"path": "TestCharacter"},
                                    ),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"total_tokens": 30},
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "The project contains 36 bones and 51 slots.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"total_tokens": 50},
        },
    ]

    captured_payloads = []

    def fake_post(payload):
        captured_payloads.append(payload)

        if not model_responses:
            raise AssertionError("Unexpected additional model request.")

        return model_responses.pop(0)

    monkeypatch.setattr(
        provider._client,
        "_post_sync",
        fake_post,
    )

    loop = ToolExecutionLoop(
        llm_client=provider,
        mcp_runtime=mcp,
        retrieval=make_retrieval(),
    )

    result = await loop.run(
        task="Inspect the TestCharacter project.",
        system_prompt="You are a Rigby2D project analysis agent.",
    )

    # Final task-loop result.
    assert result.status == "model_completed"
    assert result.final_message == (
        "The project contains 36 bones and 51 slots."
    )
    assert result.rounds == 2
    assert result.tool_calls == 1
    assert result.tool_calls_succeeded == 1
    assert result.tool_calls_failed == 0

    # Exactly one MCP call with the model-generated arguments.
    assert mcp.calls == [
        ("inspect_project", {"path": "TestCharacter"})
    ]

    # The first model request contains the tool definition.
    assert len(captured_payloads) == 2

    first_payload = captured_payloads[0]
    assert first_payload["model"] == "Qwen3-8B-Q4_K_M"
    assert first_payload["tools"][0]["function"]["name"] == (
        "inspect_project"
    )

    # The second request must contain the assistant tool call
    # followed by the corresponding tool result.
    second_payload = captured_payloads[1]
    messages = second_payload["messages"]

    assert len(messages) == 4

    assistant_tool_message = messages[2]
    tool_result_message = messages[3]

    assert assistant_tool_message["role"] == "assistant"
    assert assistant_tool_message["tool_calls"][0]["id"] == (
        "call_inspect_001"
    )

    assert tool_result_message["role"] == "tool"
    assert tool_result_message["tool_call_id"] == (
        "call_inspect_001"
    )
    assert tool_result_message["name"] == "inspect_project"

    tool_result = json.loads(tool_result_message["content"])

    assert tool_result["ok"] is True
    assert tool_result["result"]["structuredContent"] == {
        "bones": 36,
        "slots": 51,
    }

    # No unused mock response should remain.
    assert model_responses == []