import json
from pathlib import Path
from types import SimpleNamespace

from rigby2d_agent.task_understanding import (
    _write_parse_failure_diagnostic,
)


def test_diagnostic_saves_raw_response_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "RIGBY_TASK_UNDERSTANDING_DIAGNOSTIC_DIR",
        str(tmp_path),
    )
    raw = '{"schema_version":"1.0",\n  "goal":'
    response = SimpleNamespace(
        finish_reason="length",
        usage={"completion_tokens": 700},
    )

    result = _write_parse_failure_diagnostic(raw, response)
    assert result is not None

    path = Path(result)
    assert path.is_file()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["content"] == raw
    assert payload["content_length"] == len(raw)
    assert payload["finish_reason"] == "length"
    assert payload["usage"]["completion_tokens"] == 700


def test_diagnostic_disabled_without_environment_variable(tmp_path, monkeypatch):
    monkeypatch.delenv(
        "RIGBY_TASK_UNDERSTANDING_DIAGNOSTIC_DIR",
        raising=False,
    )
    response = SimpleNamespace(finish_reason="stop", usage=None)

    result = _write_parse_failure_diagnostic("{invalid json", response)
    assert result is None
    assert list(tmp_path.iterdir()) == []
