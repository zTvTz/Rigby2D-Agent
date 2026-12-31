import asyncio
import json

import pytest

from rigby2d_agent.llm_client import (
    LLMMessage, LLMRequest, LLMResponse, ToolCall
)
from rigby2d_agent.openai_compatible import OpenAICompatibleClient
from rigby2d_agent.model_escalation import MODEL_ESCALATION_TOOL_NAME
from rigby2d_agent.model_escalation_flow import complete_with_model_escalation
from rigby2d_agent.task_understanding import TaskUnderstanding


def make_request(**kwargs):
    return LLMRequest(
        messages=(LLMMessage(role="user", content="test"),),
        **kwargs,
    )


def make_client():
    return OpenAICompatibleClient(
        provider="test",
        api_model_id="test-model",
        canonical_model_id="test-model",
        api_key=None,
        base_url="http://127.0.0.1:8080/v1",
    )


def test_response_format_is_optional():
    payload = make_client()._build_payload(make_request())
    assert "response_format" not in payload


def test_response_format_is_forwarded_generically():
    value = {"type": "json_object"}
    payload = make_client()._build_payload(
        make_request(response_format=value)
    )
    assert payload["response_format"] == value


def test_invalid_response_format_is_rejected():
    with pytest.raises(TypeError, match="response_format"):
        make_request(response_format="json_object")


class CaptureClient:
    def __init__(self, content):
        self.content = content
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return LLMResponse(
            message=LLMMessage(role="assistant", content=self.content)
        )


def valid_task_json():
    return json.dumps({
        "schema_version": "1.0",
        "goal": "Inspect the project",
        "scope": ["test project"],
        "constraints": ["Do not modify original files"],
        "expected_artifacts": ["inspection result"],
        "acceptance_criteria": ["Inspection completed"],
        "risk_level": "low",
        "allowed_operations": ["inspect"],
        "clarification_required": False,
        "clarification_questions": [],
    })


def test_task_understanding_requests_json_object():
    client = CaptureClient(valid_task_json())
    asyncio.run(TaskUnderstanding(client).understand("Inspect project"))
    assert client.requests[0].response_format == {"type": "json_object"}


class EscalationSession:
    def __init__(self):
        self.requests = []
        self.escalated = False

    async def complete(self, request):
        self.requests.append(request)

        if request.tools:
            call = ToolCall(
                id="escalate-1",
                name=MODEL_ESCALATION_TOOL_NAME,
                arguments={
                    "reason": "reasoning_limit",
                    "unresolved_problem": "Need another model",
                    "attempted_approaches": ["Initial attempt"],
                    "remaining_objective": "Return JSON",
                    "context_summary": "Preserve request",
                },
            )
            return LLMResponse(
                message=LLMMessage(
                    role="assistant",
                    tool_calls=(call,),
                )
            )

        return LLMResponse(
            message=LLMMessage(role="assistant", content='{"ok":true}')
        )

    def request_escalation(self, request, *, phase, task_id=None):
        self.escalated = True
        return True


def test_escalation_preserves_response_format():
    session = EscalationSession()
    request = make_request(response_format={"type": "json_object"})

    result = asyncio.run(
        complete_with_model_escalation(
            object(),
            request,
            session=session,
            phase="task_understanding",
        )
    )

    assert result.message.content == '{"ok":true}'
    assert len(session.requests) == 1
    assert session.requests[0].tools == ()
    assert session.requests[0].response_format == {"type": "json_object"}