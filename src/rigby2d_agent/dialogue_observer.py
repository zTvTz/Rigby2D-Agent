"""Opt-in structured dialogue logging for model and tool activity."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SECRET_KEY = re.compile(
    r"(?:api.?key|access.?token|refresh.?token|authorization|password|passwd|"
    r"secret|credential|private.?key)",
    re.IGNORECASE,
)
_SECRET_TEXT = re.compile(
    r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"
    r"|((?:api[_-]?key|access[_-]?token|password|secret|authorization)"
    r"\s*[:=]\s*)[^\s,;]+"
)
_HIDDEN_BLOCK = re.compile(
    r"<(think|analysis|reasoning)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_MAX_TEXT = 12000


def _clean_text(value: str) -> str:
    value = _HIDDEN_BLOCK.sub("[hidden reasoning omitted]", value)
    value = _SECRET_TEXT.sub(
        lambda match: (match.group(1) or match.group(2) or "") + "[REDACTED]",
        value,
    )
    if len(value) > _MAX_TEXT:
        value = value[:_MAX_TEXT] + "\n[truncated]"
    return value


def _clean(value: Any, key: str = "") -> Any:
    if key and _SECRET_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, Mapping):
        return {
            str(k): _clean(v, str(k))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _clean_text(str(value))


def _message_dict(message) -> dict[str, Any]:
    calls = []
    for call in getattr(message, "tool_calls", ()) or ():
        calls.append({
            "id": getattr(call, "id", None),
            "name": getattr(call, "name", None),
            "arguments": _clean(dict(getattr(call, "arguments", {}) or {})),
        })
    return {
        "role": getattr(message, "role", "unknown"),
        "name": getattr(message, "name", None),
        "tool_call_id": getattr(message, "tool_call_id", None),
        "content": _clean_text(getattr(message, "content", None) or ""),
        "tool_calls": calls,
    }


class DialogueObserver:
    """Append structured records; observation errors never affect execution."""

    def __init__(self, *, log_path: str | None = None, console: bool = False):
        if log_path is not None:
            if not isinstance(log_path, str) or not log_path.strip():
                raise ValueError("log_path must be a non-empty string or None")
        if not isinstance(console, bool):
            raise TypeError("console must be bool")
        self._path = Path(log_path).expanduser() if log_path else None
        self._console = console
        self._lock = threading.Lock()

    def _write(self, event: str, **fields) -> None:
        payload = {
            "schema_version": "1.0",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **_clean(fields),
        }
        try:
            line = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), default=str
            )
            with self._lock:
                if self._path is not None:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    with self._path.open("a", encoding="utf-8") as stream:
                        stream.write(line + "\n")
                if self._console:
                    print("[RIGBY DIALOGUE] " + line, flush=True)
        except Exception:
            return

    def record_model_request(
        self, *, request_id, phase, task_id, tier, provider, model_id,
        fallback_reason, request
    ):
        messages = [
            _message_dict(message)
            for message in request.messages
            if message.role != "system"
        ]
        tools = [
            {"name": tool.name, "description": _clean_text(tool.description)}
            for tool in request.tools
        ]
        self._write(
            "model_request",
            request_id=request_id,
            phase=phase,
            task_id=task_id,
            tier=tier,
            provider=provider,
            model_id=model_id,
            fallback_reason=fallback_reason,
            messages=messages,
            tools=tools,
        )

    def record_model_response(
        self, *, request_id, phase, task_id, tier, provider, model_id,
        duration_ms, response
    ):
        usage = dict(response.usage) if response.usage is not None else None
        self._write(
            "model_response",
            request_id=request_id,
            phase=phase,
            task_id=task_id,
            tier=tier,
            provider=provider,
            model_id=model_id,
            duration_ms=duration_ms,
            finish_reason=response.finish_reason,
            usage=usage,
            message=_message_dict(response.message),
        )

    def record_model_error(
        self, *, request_id, phase, task_id, tier, provider, model_id,
        duration_ms, error
    ):
        fields = {
            "request_id": request_id,
            "phase": phase,
            "task_id": task_id,
            "tier": tier,
            "provider": provider,
            "model_id": model_id,
            "duration_ms": duration_ms,
            "error_type": type(error).__name__,
            "error": _clean_text(str(error)),
        }

        diagnostics = {}

        if isinstance(getattr(error, "tool_name", None), str):
            diagnostics["tool_name"] = error.tool_name

        if hasattr(error, "finish_reason"):
            finish_reason = error.finish_reason
            if finish_reason is None or isinstance(finish_reason, str):
                diagnostics["finish_reason"] = finish_reason

        argument_length = getattr(error, "argument_length", None)
        if type(argument_length) is int and argument_length >= 0:
            diagnostics["argument_length"] = argument_length

        error_position = getattr(error, "json_error_position", None)
        if type(error_position) is int and error_position >= 0:
            diagnostics["json_error_position"] = error_position

        if diagnostics:
            fields["error_diagnostics"] = diagnostics

        self._write("model_error", **fields)

    def record_tool_event(self, *, event, task_id, tool_call, payload=None):
        self._write(
            "tool_" + str(event),
            task_id=task_id,
            tool_call_id=getattr(tool_call, "id", None),
            tool_name=getattr(tool_call, "name", None),
            arguments=_clean(dict(getattr(tool_call, "arguments", {}) or {})),
            payload=_clean(payload) if payload is not None else None,
        )
