import json

from rigby2d_agent.dialogue_observer import DialogueObserver
from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ToolCall,
)


def test_model_request_and_response_are_recorded(tmp_path):
    log = tmp_path / "dialogue.jsonl"
    observer = DialogueObserver(log_path=str(log))
    request = LLMRequest(
        messages=(
            LLMMessage(role="system", content="system prompt must not be logged"),
            LLMMessage(role="user", content="Inspect the project."),
        ),
        phase="task_understanding",
        task_id="task-1",
    )
    observer.record_model_request(
        request_id="req-1",
        phase=request.phase,
        task_id=request.task_id,
        tier="local",
        provider="llama.cpp",
        model_id="test-model",
        fallback_reason=None,
        request=request,
    )
    response = LLMResponse(
        message=LLMMessage(
            role="assistant",
            content="I will inspect it. <think>hidden text</think>Done.",
        ),
        finish_reason="stop",
        usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    )
    observer.record_model_response(
        request_id="req-1",
        phase="task_understanding",
        task_id="task-1",
        tier="local",
        provider="llama.cpp",
        model_id="test-model",
        duration_ms=25,
        response=response,
    )
    raw = log.read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines()]
    assert [item["event"] for item in records] == [
        "model_request", "model_response"
    ]
    assert "system prompt must not be logged" not in raw
    assert records[0]["messages"][0]["content"] == "Inspect the project."
    assert "hidden text" not in raw
    assert "[hidden reasoning omitted]" in records[1]["message"]["content"]
    assert records[1]["usage"]["total_tokens"] == 20


def test_tool_arguments_and_payload_are_redacted(tmp_path):
    log = tmp_path / "tools.jsonl"
    observer = DialogueObserver(log_path=str(log))
    call = ToolCall(
        id="call-1",
        name="inspect_project",
        arguments={"path": "D:/project", "api_key": "do-not-log"},
    )
    observer.record_tool_event(
        event="started",
        task_id="task-2",
        tool_call=call,
        payload={"access_token": "secret-value"},
    )
    raw = log.read_text(encoding="utf-8")
    record = json.loads(raw)
    assert record["arguments"]["api_key"] == "[REDACTED]"
    assert record["payload"]["access_token"] == "[REDACTED]"
    assert "do-not-log" not in raw
    assert "secret-value" not in raw


def test_model_error_records_structured_tool_parse_diagnostics(tmp_path):
    from rigby2d_agent.openai_compatible import ToolArgumentsParseError

    log = tmp_path / "errors.jsonl"
    observer = DialogueObserver(log_path=str(log))

    error = ToolArgumentsParseError(
        tool_name="read_tool_result",
        finish_reason="length",
        argument_length=137,
        json_error_position=136,
    )

    observer.record_model_error(
        request_id="req-diagnostic",
        phase="execution",
        task_id="task-diagnostic",
        tier="local",
        provider="llama.cpp",
        model_id="Qwen3-8B-Local",
        duration_ms=1200,
        error=error,
    )

    raw = log.read_text(encoding="utf-8")
    record = json.loads(raw)

    assert record["event"] == "model_error"
    assert record["error_type"] == "ToolArgumentsParseError"
    assert record["error_diagnostics"] == {
        "tool_name": "read_tool_result",
        "finish_reason": "length",
        "argument_length": 137,
        "json_error_position": 136,
    }


def test_normal_model_error_has_no_structured_diagnostics(tmp_path):
    log = tmp_path / "errors.jsonl"
    observer = DialogueObserver(log_path=str(log))

    observer.record_model_error(
        request_id="req-normal",
        phase="execution",
        task_id="task-normal",
        tier="local",
        provider="llama.cpp",
        model_id="test-model",
        duration_ms=100,
        error=ValueError("ordinary error"),
    )

    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["error_type"] == "ValueError"
    assert record["error"] == "ordinary error"
    assert "error_diagnostics" not in record


def test_observer_failure_does_not_raise(tmp_path):
    target = tmp_path / "occupied"
    target.write_text("file", encoding="utf-8")
    observer = DialogueObserver(log_path=str(target / "child.jsonl"))
    call = ToolCall(id="call-2", name="test_tool", arguments={})
    observer.record_tool_event(
        event="failed",
        task_id=None,
        tool_call=call,
        payload={"ok": False},
    )


def test_console_output_is_opt_in(capsys):
    observer = DialogueObserver(console=True)
    call = ToolCall(id="call-3", name="test_tool", arguments={})
    observer.record_tool_event(
        event="started",
        task_id="task-3",
        tool_call=call,
    )
    output = capsys.readouterr().out
    assert "[RIGBY DIALOGUE]" in output
    assert "tool_started" in output
