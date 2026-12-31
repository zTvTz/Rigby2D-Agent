from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from rigby2d_agent.llm_client import ToolCall, ToolSpec


MODEL_ESCALATION_TOOL_NAME = "request_model_escalation"

_REASON_MAX = 500
_UNRESOLVED_MAX = 4000
_APPROACH_MAX = 1000
_APPROACH_COUNT_MAX = 8
_OBJECTIVE_MAX = 2000
_CONTEXT_MAX = 6000
_TASK_ID_MAX = 128

_PHASES = frozenset({
    "task_understanding",
    "planning",
    "execution",
})

_OUTCOMES = frozenset({
    "requested",
    "accepted",
    "rejected",
    "failed",
})

_REASON_CODE_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


class ModelEscalationError(RuntimeError):
    """Base error for model-escalation protocol operations."""


class ModelEscalationValidationError(ModelEscalationError, ValueError):
    """Raised when an escalation request or event is invalid."""


def _validated_text(value: Any, field_name: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ModelEscalationValidationError(
            f"{field_name} must be a string."
        )

    normalized = value.strip()

    if not normalized:
        raise ModelEscalationValidationError(
            f"{field_name} must not be empty."
        )

    if len(normalized) > max_length:
        raise ModelEscalationValidationError(
            f"{field_name} exceeds {max_length} characters."
        )

    return normalized


@dataclass(frozen=True, slots=True)
class ModelEscalationRequest:
    """Validated, model-generated request to ask for a stronger model."""

    reason: str
    unresolved_problem: str
    attempted_approaches: tuple[str, ...]
    remaining_objective: str
    context_summary: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reason",
            _validated_text(self.reason, "reason", _REASON_MAX),
        )
        object.__setattr__(
            self, "unresolved_problem",
            _validated_text(
                self.unresolved_problem,
                "unresolved_problem",
                _UNRESOLVED_MAX,
            ),
        )
        object.__setattr__(
            self, "remaining_objective",
            _validated_text(
                self.remaining_objective,
                "remaining_objective",
                _OBJECTIVE_MAX,
            ),
        )
        object.__setattr__(
            self, "context_summary",
            _validated_text(
                self.context_summary,
                "context_summary",
                _CONTEXT_MAX,
            ),
        )

        if not isinstance(self.attempted_approaches, tuple):
            raise ModelEscalationValidationError(
                "attempted_approaches must be a tuple."
            )

        if len(self.attempted_approaches) > _APPROACH_COUNT_MAX:
            raise ModelEscalationValidationError(
                "attempted_approaches contains too many entries."
            )

        normalized = tuple(
            _validated_text(
                item,
                f"attempted_approaches[{index}]",
                _APPROACH_MAX,
            )
            for index, item in enumerate(self.attempted_approaches)
        )
        object.__setattr__(self, "attempted_approaches", normalized)

    @classmethod
    def from_tool_call(cls, call: ToolCall) -> ModelEscalationRequest:
        """Parse only the designated internal escalation tool call."""
        if not isinstance(call, ToolCall):
            raise TypeError("call must be a ToolCall.")

        if call.name != MODEL_ESCALATION_TOOL_NAME:
            raise ModelEscalationValidationError(
                "Unexpected model-escalation tool name."
            )

        if not isinstance(call.arguments, Mapping):
            raise ModelEscalationValidationError(
                "Escalation arguments must be a mapping."
            )

        required = {
            "reason",
            "unresolved_problem",
            "attempted_approaches",
            "remaining_objective",
            "context_summary",
        }

        actual = set(call.arguments)
        if actual != required:
            missing = sorted(required - actual)
            unknown = sorted(actual - required)
            raise ModelEscalationValidationError(
                f"Invalid escalation fields; missing={missing}, "
                f"unknown={unknown}."
            )

        approaches = call.arguments["attempted_approaches"]
        if not isinstance(approaches, (list, tuple)):
            raise ModelEscalationValidationError(
                "attempted_approaches must be an array."
            )

        return cls(
            reason=call.arguments["reason"],
            unresolved_problem=call.arguments["unresolved_problem"],
            attempted_approaches=tuple(approaches),
            remaining_objective=call.arguments["remaining_objective"],
            context_summary=call.arguments["context_summary"],
        )


def model_escalation_tool_spec() -> ToolSpec:
    """Return a fresh platform-independent internal tool specification."""
    return ToolSpec(
        name=MODEL_ESCALATION_TOOL_NAME,
        description=(
            "Request escalation to a stronger model when the current "
            "model cannot make sufficient progress. This request does "
            "not execute project tools or perform external side effects."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": [
                "reason",
                "unresolved_problem",
                "attempted_approaches",
                "remaining_objective",
                "context_summary",
            ],
            "properties": {
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _REASON_MAX,
                },
                "unresolved_problem": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _UNRESOLVED_MAX,
                },
                "attempted_approaches": {
                    "type": "array",
                    "maxItems": _APPROACH_COUNT_MAX,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _APPROACH_MAX,
                    },
                },
                "remaining_objective": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _OBJECTIVE_MAX,
                },
                "context_summary": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _CONTEXT_MAX,
                },
            },
        },
    )


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


@dataclass(frozen=True, slots=True)
class ModelEscalationEvent:
    """Allowlisted audit record; deliberately excludes prompt contents."""

    request_id: str
    phase: str
    outcome: str
    reason_code: str | None = None
    task_id: str | None = None
    timestamp: str = field(default_factory=_utc_timestamp)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "request_id",
            _validated_text(self.request_id, "request_id", 128),
        )

        if self.phase not in _PHASES:
            raise ModelEscalationValidationError(
                "phase is not a supported escalation phase."
            )

        if self.outcome not in _OUTCOMES:
            raise ModelEscalationValidationError(
                "outcome is not a supported escalation outcome."
            )

        if self.reason_code is not None:
            if (
                not isinstance(self.reason_code, str)
                or not _REASON_CODE_PATTERN.fullmatch(self.reason_code)
            ):
                raise ModelEscalationValidationError(
                    "reason_code must be a lowercase snake-case code."
                )

        if self.task_id is not None:
            object.__setattr__(
                self, "task_id",
                _validated_text(self.task_id, "task_id", _TASK_ID_MAX),
            )

        timestamp = _validated_text(
            self.timestamp, "timestamp", 64
        )
        try:
            parsed = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ModelEscalationValidationError(
                "timestamp must be a valid ISO-8601 value."
            ) from exc

        if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
            raise ModelEscalationValidationError(
                "timestamp must use UTC."
            )

        object.__setattr__(self, "timestamp", timestamp)

    def to_dict(self) -> dict[str, str | None]:
        """Return a strict allowlisted representation."""
        return {
            "schema_version": "1.0",
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "phase": self.phase,
            "outcome": self.outcome,
            "reason_code": self.reason_code,
        }


class JsonlModelEscalationAuditSink:
    """Thread-safe append-only JSONL sink for escalation events.

    The sink does not create parent directories. Callers are responsible
    for isolating audit failures from model execution semantics.
    """

    def __init__(self, path: str | Path):
        if not isinstance(path, (str, Path)):
            raise TypeError("path must be a string or Path.")

        if not str(path).strip():
            raise ValueError("path must not be empty.")

        self.path = Path(path)

        if self.path.exists() and self.path.is_dir():
            raise ValueError("audit path must identify a file.")

        self._lock = threading.Lock()

    def __call__(self, event: ModelEscalationEvent) -> None:
        if not isinstance(event, ModelEscalationEvent):
            raise TypeError("event must be a ModelEscalationEvent.")

        record = json.dumps(
            event.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(record + "\n")
                stream.flush()
