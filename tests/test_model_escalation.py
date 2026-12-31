import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from rigby2d_agent.llm_client import ToolCall
from rigby2d_agent.model_escalation import (
    MODEL_ESCALATION_TOOL_NAME,
    JsonlModelEscalationAuditSink,
    ModelEscalationEvent,
    ModelEscalationRequest,
    ModelEscalationValidationError,
    model_escalation_tool_spec,
)


def valid_arguments():
    return {
        "reason": "The local model cannot resolve the dependency conflict.",
        "unresolved_problem": "Two constraints remain incompatible.",
        "attempted_approaches": [
            "Checked the dependency graph.",
            "Tried a compatible version constraint.",
        ],
        "remaining_objective": "Produce a valid dependency plan.",
        "context_summary": "The project uses the existing locked environment.",
    }


def escalation_call(arguments=None, name=MODEL_ESCALATION_TOOL_NAME):
    return ToolCall(
        id="escalation-001",
        name=name,
        arguments=valid_arguments() if arguments is None else arguments,
    )


def test_valid_escalation_request_parses_and_normalizes():
    request = ModelEscalationRequest.from_tool_call(escalation_call())

    assert request.reason.startswith("The local model")
    assert len(request.attempted_approaches) == 2
    assert request.remaining_objective == "Produce a valid dependency plan."


def test_escalation_request_is_immutable():
    request = ModelEscalationRequest.from_tool_call(escalation_call())

    with pytest.raises((AttributeError, TypeError)):
        request.reason = "changed"


def test_wrong_tool_name_is_rejected():
    with pytest.raises(ModelEscalationValidationError, match="tool name"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(name="inspect_project")
        )


def test_missing_argument_is_rejected():
    arguments = valid_arguments()
    arguments.pop("context_summary")

    with pytest.raises(ModelEscalationValidationError, match="missing"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_unknown_argument_is_rejected():
    arguments = valid_arguments()
    arguments["unexpected"] = "value"

    with pytest.raises(ModelEscalationValidationError, match="unknown"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("reason", ""),
        ("reason", " " * 2),
        ("unresolved_problem", ""),
        ("remaining_objective", ""),
        ("context_summary", ""),
        ("attempted_approaches", "not-an-array"),
    ],
)
def test_invalid_argument_values_are_rejected(field, value):
    arguments = valid_arguments()
    arguments[field] = value

    with pytest.raises(ModelEscalationValidationError):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_reason_length_limit_is_enforced():
    arguments = valid_arguments()
    arguments["reason"] = "x" * 501

    with pytest.raises(ModelEscalationValidationError, match="500"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_attempted_approach_count_limit_is_enforced():
    arguments = valid_arguments()
    arguments["attempted_approaches"] = ["attempt"] * 9

    with pytest.raises(ModelEscalationValidationError, match="too many"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_attempted_approach_item_length_limit_is_enforced():
    arguments = valid_arguments()
    arguments["attempted_approaches"] = ["x" * 1001]

    with pytest.raises(ModelEscalationValidationError, match="1000"):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_non_string_approach_is_rejected():
    arguments = valid_arguments()
    arguments["attempted_approaches"] = ["valid", 123]

    with pytest.raises(ModelEscalationValidationError):
        ModelEscalationRequest.from_tool_call(
            escalation_call(arguments)
        )


def test_tool_spec_is_strict_and_has_no_extra_properties():
    spec = model_escalation_tool_spec()

    assert spec.name == MODEL_ESCALATION_TOOL_NAME
    assert spec.input_schema["additionalProperties"] is False
    assert set(spec.input_schema["required"]) == {
        "reason",
        "unresolved_problem",
        "attempted_approaches",
        "remaining_objective",
        "context_summary",
    }


def test_tool_spec_returns_independent_schema_objects():
    first = model_escalation_tool_spec()
    second = model_escalation_tool_spec()

    assert first is not second
    assert first.input_schema is not second.input_schema


def test_event_serialization_is_allowlisted():
    event = ModelEscalationEvent(
        request_id="request-001",
        task_id="task-001",
        phase="execution",
        outcome="accepted",
        reason_code="local_capability_insufficient",
    )

    record = event.to_dict()

    assert set(record) == {
        "schema_version",
        "request_id",
        "timestamp",
        "task_id",
        "phase",
        "outcome",
        "reason_code",
    }
    assert record["schema_version"] == "1.0"
    assert record["timestamp"].endswith("Z")
    assert "unresolved_problem" not in record
    assert "context_summary" not in record


@pytest.mark.parametrize(
    "kwargs",
    [
        {"phase": "unknown"},
        {"outcome": "maybe"},
        {"reason_code": "UpperCase"},
        {"reason_code": "contains spaces"},
        {"timestamp": "not-a-timestamp"},
        {"timestamp": "2026-12-24T12:00:00"},
    ],
)
def test_invalid_event_values_are_rejected(kwargs):
    values = {
        "request_id": "request-001",
        "phase": "execution",
        "outcome": "requested",
    }
    values.update(kwargs)

    with pytest.raises(ModelEscalationValidationError):
        ModelEscalationEvent(**values)


def test_audit_sink_appends_jsonl_records(tmp_path):
    path = tmp_path / "escalation.jsonl"
    sink = JsonlModelEscalationAuditSink(path)

    sink(ModelEscalationEvent(
        request_id="request-001",
        phase="planning",
        outcome="requested",
        reason_code="insufficient_progress",
    ))
    sink(ModelEscalationEvent(
        request_id="request-002",
        phase="execution",
        outcome="accepted",
        reason_code="local_capability_insufficient",
    ))

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 2
    assert records[0]["request_id"] == "request-001"
    assert records[1]["request_id"] == "request-002"


def test_audit_sink_rejects_wrong_event_type(tmp_path):
    sink = JsonlModelEscalationAuditSink(
        tmp_path / "escalation.jsonl"
    )

    with pytest.raises(TypeError, match="ModelEscalationEvent"):
        sink({"request_id": "invalid"})


def test_audit_sink_does_not_create_missing_parent(tmp_path):
    path = tmp_path / "missing" / "escalation.jsonl"
    sink = JsonlModelEscalationAuditSink(path)

    event = ModelEscalationEvent(
        request_id="request-001",
        phase="execution",
        outcome="requested",
    )

    with pytest.raises(FileNotFoundError):
        sink(event)

    assert not path.parent.exists()


def test_audit_sink_serializes_concurrent_appends(tmp_path):
    path = tmp_path / "concurrent-escalation.jsonl"
    sink = JsonlModelEscalationAuditSink(path)

    events = [
        ModelEscalationEvent(
            request_id=f"request-{index:03d}",
            phase="execution",
            outcome="requested",
        )
        for index in range(64)
    ]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(sink, events))

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 64
    assert len({item["request_id"] for item in records}) == 64
