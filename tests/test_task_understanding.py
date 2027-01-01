import asyncio
import json

import pytest

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMResponse,
    ToolCall,
)
from rigby2d_agent.task_understanding import (
    TaskDefinition,
    TaskUnderstanding,
    TaskUnderstandingError,
)


def make_payload(**overrides):
    payload = {
        "schema_version": "1.0",
        "goal": "Inspect the project and report its structure.",
        "scope": ["Project structure"],
        "constraints": ["Do not modify project files"],
        "expected_artifacts": ["Inspection report"],
        "acceptance_criteria": [
            "Report bone and slot counts",
            "Report validation warnings",
        ],
        "risk_level": "low",
        "allowed_operations": ["inspect"],
        "clarification_required": False,
        "clarification_questions": [],
    }
    payload.update(overrides)
    return payload


class FakeLLM:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)

        if self.error is not None:
            raise self.error

        return self.response


def make_response(content, finish_reason=None):
    return LLMResponse(
        message=LLMMessage(
            role="assistant",
            content=content,
        ),
        finish_reason=finish_reason,
    )


def run_understanding(client, task="Inspect the project."):
    return asyncio.run(
        TaskUnderstanding(client).understand(task)
    )


def test_valid_task_definition():
    client = FakeLLM(
        response=make_response(json.dumps(make_payload()))
    )

    result = run_understanding(client)

    assert isinstance(result, TaskDefinition)
    assert result.goal == "Inspect the project and report its structure."
    assert result.allowed_operations == ("inspect",)
    assert result.risk_level == "low"
    assert result.clarification_required is False
    assert result.original_request == "Inspect the project."

    assert len(client.requests) == 1
    assert client.requests[0].tools == ()
    assert client.requests[0].messages[0].role == "system"
    assert client.requests[0].messages[1].role == "user"


def test_task_definition_to_dict_is_json_serializable():
    client = FakeLLM(
        response=make_response(json.dumps(make_payload()))
    )

    result = run_understanding(client)
    exported = result.to_dict()

    assert exported["scope"] == ["Project structure"]
    assert exported["allowed_operations"] == ["inspect"]
    assert json.loads(json.dumps(exported))["risk_level"] == "low"


def test_task_definition_is_immutable():
    client = FakeLLM(
        response=make_response(json.dumps(make_payload()))
    )

    result = run_understanding(client)

    with pytest.raises(AttributeError):
        result.goal = "Changed"


def test_malformed_json_is_rejected():
    client = FakeLLM(response=make_response("{invalid json"))

    with pytest.raises(TaskUnderstandingError, match="strict valid JSON"):
        run_understanding(client)


def test_truncated_response_is_rejected_before_json_parsing():
    content = json.dumps(make_payload())
    client = FakeLLM(
        response=make_response(content, finish_reason="length")
    )

    with pytest.raises(TaskUnderstandingError, match="truncated"):
        run_understanding(client)

    assert len(client.requests) == 3
    assert all(
        "regenerate the entire task definition" in request.messages[-1].content
        for request in client.requests[1:]
    )


def test_truncated_response_recovers_and_returns_task_definition():
    class SequenceLLM(FakeLLM):
        def __init__(self, responses):
            super().__init__()
            self.responses = list(responses)

        async def complete(self, request):
            self.requests.append(request)
            return self.responses.pop(0)

    client = SequenceLLM([
        make_response('{"partial":', finish_reason="length"),
        make_response(json.dumps(make_payload())),
    ])

    result = run_understanding(client)

    assert isinstance(result, TaskDefinition)
    assert result.goal == "Inspect the project and report its structure."
    assert result.allowed_operations == ("inspect",)
    assert len(client.requests) == 2


def test_markdown_code_fence_is_rejected():
    content = "```json\n" + json.dumps(make_payload()) + "\n```"
    client = FakeLLM(response=make_response(content))

    with pytest.raises(TaskUnderstandingError):
        run_understanding(client)


def test_non_object_json_is_rejected():
    client = FakeLLM(response=make_response("[]"))

    with pytest.raises(TaskUnderstandingError, match="JSON object"):
        run_understanding(client)


def test_missing_required_field_is_rejected():
    payload = make_payload()
    del payload["goal"]

    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="Missing required"):
        run_understanding(client)


def test_unknown_field_is_rejected():
    payload = make_payload(unexpected="value")
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="Unknown fields"):
        run_understanding(client)


def test_wrong_array_type_is_rejected():
    payload = make_payload(scope="not-an-array")
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="scope must be an array"):
        run_understanding(client)


def test_empty_array_items_are_rejected():
    payload = make_payload(scope=[""])
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="must not be empty"):
        run_understanding(client)


def test_duplicate_array_items_are_rejected():
    payload = make_payload(scope=["same", "same"])
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="duplicate"):
        run_understanding(client)


def test_wrong_boolean_type_is_rejected():
    payload = make_payload(clarification_required="false")
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="must be a boolean"):
        run_understanding(client)


def test_unknown_operation_is_rejected():
    payload = make_payload(allowed_operations=["execute_shell"])
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="Unknown operation"):
        run_understanding(client)


def test_modify_operation_escalates_risk_to_medium():
    payload = make_payload(
        risk_level="low",
        allowed_operations=["inspect", "modify"],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    result = run_understanding(client)

    assert result.risk_level == "medium"


def test_delete_operation_escalates_risk_to_high():
    payload = make_payload(
        risk_level="low",
        allowed_operations=["delete"],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    result = run_understanding(client)

    assert result.risk_level == "high"


def test_program_never_downgrades_model_risk():
    payload = make_payload(
        risk_level="critical",
        allowed_operations=["inspect"],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    result = run_understanding(client)

    assert result.risk_level == "critical"


def test_invalid_risk_level_is_rejected():
    payload = make_payload(risk_level="unknown")
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="risk_level"):
        run_understanding(client)


def test_clarification_requires_questions():
    payload = make_payload(
        clarification_required=True,
        clarification_questions=[],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="no questions"):
        run_understanding(client)


def test_questions_are_rejected_when_clarification_is_not_required():
    payload = make_payload(
        clarification_required=False,
        clarification_questions=["Which file should be used?"],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    with pytest.raises(TaskUnderstandingError, match="must be empty"):
        run_understanding(client)


def test_valid_clarification_is_preserved():
    payload = make_payload(
        clarification_required=True,
        clarification_questions=["Which project file should be modified?"],
    )
    client = FakeLLM(response=make_response(json.dumps(payload)))

    result = run_understanding(client)

    assert result.clarification_required is True
    assert result.clarification_questions == (
        "Which project file should be modified?",
    )


def test_duplicate_json_keys_are_rejected():
    content = (
        '{"schema_version":"1.0",'
        '"schema_version":"1.0"}'
    )
    client = FakeLLM(response=make_response(content))

    with pytest.raises(TaskUnderstandingError, match="strict valid JSON"):
        run_understanding(client)


def test_empty_user_task_is_rejected_before_llm_call():
    client = FakeLLM(response=make_response(json.dumps(make_payload())))

    with pytest.raises(ValueError, match="non-empty"):
        run_understanding(client, "   ")

    assert client.requests == []


def test_invalid_response_type_is_rejected():
    client = FakeLLM(response={"message": "not an LLMResponse"})

    with pytest.raises(TaskUnderstandingError, match="invalid response type"):
        run_understanding(client)


def test_tool_call_response_is_rejected():
    response = LLMResponse(
        message=LLMMessage(
            role="assistant",
            tool_calls=(
                ToolCall(
                    id="call_001",
                    name="inspect_project",
                    arguments={"path": "TestCharacter"},
                ),
            ),
        )
    )
    client = FakeLLM(response=response)

    with pytest.raises(TaskUnderstandingError, match="must not invoke tools"):
        run_understanding(client)


def test_llm_exception_is_wrapped():
    client = FakeLLM(error=RuntimeError("connection lost"))

    with pytest.raises(TaskUnderstandingError, match="request failed"):
        run_understanding(client)


def test_constructor_rejects_invalid_token_limit():
    client = FakeLLM()

    with pytest.raises(ValueError, match="positive integer"):
        TaskUnderstanding(client, max_output_tokens=0)


def test_constructor_rejects_invalid_temperature():
    client = FakeLLM()

    with pytest.raises(ValueError, match="temperature"):
        TaskUnderstanding(client, temperature=-1)
