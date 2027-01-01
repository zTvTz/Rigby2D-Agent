"""Convert natural-language requests into validated task definitions."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .llm_client import LLMClient, LLMMessage, LLMRequest, LLMResponse
from .model_escalation_flow import complete_with_model_escalation


TASK_DEFINITION_SCHEMA_VERSION = "1.0"

RISK_LEVELS = ("low", "medium", "high", "critical")

# These are abstract descriptions of requested intent.
# They are NOT execution permissions.
ALLOWED_OPERATION_CATEGORIES = frozenset({
    "inspect",
    "create",
    "modify",
    "delete",
    "export",
    "render",
})

_REQUIRED_FIELDS = frozenset({
    "schema_version",
    "goal",
    "scope",
    "constraints",
    "expected_artifacts",
    "acceptance_criteria",
    "risk_level",
    "allowed_operations",
    "clarification_required",
    "clarification_questions",
})


class TaskUnderstandingError(ValueError):
    """Raised when a task definition cannot be safely constructed."""


@dataclass(frozen=True, slots=True)
class TaskDefinition:
    """Immutable, validated interpretation of a user's task.

    allowed_operations records requested operation categories only.
    It does not grant permission to execute those operations.
    """

    schema_version: str
    original_request: str
    goal: str
    scope: tuple[str, ...]
    constraints: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    acceptance_criteria: tuple[str, ...]
    risk_level: str
    allowed_operations: tuple[str, ...]
    clarification_required: bool
    clarification_questions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "schema_version": self.schema_version,
            "original_request": self.original_request,
            "goal": self.goal,
            "scope": list(self.scope),
            "constraints": list(self.constraints),
            "expected_artifacts": list(self.expected_artifacts),
            "acceptance_criteria": list(self.acceptance_criteria),
            "risk_level": self.risk_level,
            "allowed_operations": list(self.allowed_operations),
            "clarification_required": self.clarification_required,
            "clarification_questions": list(self.clarification_questions),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "TaskDefinition":
        """Strictly reconstruct a previously validated task definition."""
        if not isinstance(value, dict):
            raise TaskUnderstandingError(
                "Task definition must be a JSON object."
            )

        expected = set(_REQUIRED_FIELDS) | {"original_request"}
        actual = set(value)
        if actual != expected:
            raise TaskUnderstandingError(
                "Task definition fields mismatch; "
                f"missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )

        original_request = _require_string(
            value["original_request"], "original_request"
        )
        payload = {
            key: item
            for key, item in value.items()
            if key != "original_request"
        }
        return _build_task_definition(payload, original_request)


_SYSTEM_PROMPT = """
You are the task-understanding component of a software agent.

Your job is to interpret the user's request and produce a structured task
definition. Do not execute the task and do not call tools.

Return exactly one raw JSON object. Do not use Markdown or code fences.
Do not add explanatory text before or after the JSON.

The JSON object must contain exactly these fields:

{
  "schema_version": "1.0",
  "goal": "A concise description of the desired outcome",
  "scope": ["Included work areas"],
  "constraints": ["Explicit or strongly implied constraints"],
  "expected_artifacts": ["Expected files or other deliverables"],
  "acceptance_criteria": ["Observable conditions for success"],
  "risk_level": "low | medium | high | critical",
  "allowed_operations": [
    "inspect | create | modify | delete | export | render"
  ],
  "clarification_required": false,
  "clarification_questions": []
}

Rules:

1. All fields are required. Use arrays even when there are no items.
2. Every array item must be a non-empty string.
3. goal must be a non-empty string.
4. Do not invent user requirements. Distinguish explicit requirements from
   reasonable implementation assumptions.
5. Acceptance criteria must describe observable or verifiable outcomes.
   Do not claim that work has already been completed.
6. If essential information is missing, set clarification_required to true
   and provide one or more specific clarification_questions.
7. If clarification_required is false, clarification_questions must be empty.
8. allowed_operations describes the user's requested operation categories.
   It is NOT authorization to execute them.
9. Use only these operation categories:
   inspect, create, modify, delete, export, render.
10. Choose a conservative risk level. Deleting existing work is high risk.
    Modifying existing project data is at least medium risk.
11. Do not add fields outside the specified structure.
12. Preserve important constraints from the original request.
""".strip()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {value}")


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TaskUnderstandingError(f"{field} must be a string")

    normalized = value.strip()
    if not normalized:
        raise TaskUnderstandingError(f"{field} must not be empty")

    return normalized


def _require_string_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TaskUnderstandingError(f"{field} must be an array")

    normalized: list[str] = []

    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise TaskUnderstandingError(
                f"{field}[{index}] must be a string"
            )

        item = item.strip()
        if not item:
            raise TaskUnderstandingError(
                f"{field}[{index}] must not be empty"
            )

        normalized.append(item)

    if len(set(normalized)) != len(normalized):
        raise TaskUnderstandingError(
            f"{field} must not contain duplicate items"
        )

    return tuple(normalized)


def _apply_risk_floor(
    model_risk: str,
    operations: tuple[str, ...],
) -> str:
    """Escalate risk when requested operations require a minimum level.

    This function never lowers the risk selected by the model.
    """
    risk_order = {
        "low": 0,
        "medium": 1,
        "high": 2,
        "critical": 3,
    }

    minimum = "low"

    if "modify" in operations:
        minimum = "medium"

    if "delete" in operations:
        minimum = "high"

    if risk_order[model_risk] >= risk_order[minimum]:
        return model_risk

    return minimum


def _build_task_definition(
    payload: Any,
    original_request: str,
) -> TaskDefinition:
    if not isinstance(payload, dict):
        raise TaskUnderstandingError(
            "The model response must be a JSON object"
        )

    actual_fields = frozenset(payload.keys())

    missing = _REQUIRED_FIELDS - actual_fields
    unknown = actual_fields - _REQUIRED_FIELDS

    if missing:
        raise TaskUnderstandingError(
            f"Missing required fields: {sorted(missing)}"
        )

    if unknown:
        raise TaskUnderstandingError(
            f"Unknown fields: {sorted(unknown)}"
        )

    schema_version = _require_string(
        payload["schema_version"], "schema_version"
    )

    if schema_version != TASK_DEFINITION_SCHEMA_VERSION:
        raise TaskUnderstandingError(
            f"Unsupported schema_version: {schema_version}"
        )

    goal = _require_string(payload["goal"], "goal")
    scope = _require_string_list(payload["scope"], "scope")
    constraints = _require_string_list(
        payload["constraints"], "constraints"
    )
    expected_artifacts = _require_string_list(
        payload["expected_artifacts"], "expected_artifacts"
    )
    acceptance_criteria = _require_string_list(
        payload["acceptance_criteria"], "acceptance_criteria"
    )

    risk_level = _require_string(
        payload["risk_level"], "risk_level"
    ).lower()

    if risk_level not in RISK_LEVELS:
        raise TaskUnderstandingError(
            f"risk_level must be one of: {', '.join(RISK_LEVELS)}"
        )

    operations = _require_string_list(
        payload["allowed_operations"], "allowed_operations"
    )

    unknown_operations = set(operations) - ALLOWED_OPERATION_CATEGORIES
    if unknown_operations:
        raise TaskUnderstandingError(
            "Unknown operation categories: "
            f"{sorted(unknown_operations)}"
        )

    clarification_required = payload["clarification_required"]

    if type(clarification_required) is not bool:
        raise TaskUnderstandingError(
            "clarification_required must be a boolean"
        )

    clarification_questions = _require_string_list(
        payload["clarification_questions"],
        "clarification_questions",
    )

    if clarification_required and not clarification_questions:
        raise TaskUnderstandingError(
            "Clarification is required but no questions were provided"
        )

    if not clarification_required and clarification_questions:
        raise TaskUnderstandingError(
            "Clarification questions must be empty when "
            "clarification_required is false"
        )

    risk_level = _apply_risk_floor(risk_level, operations)

    return TaskDefinition(
        schema_version=schema_version,
        original_request=original_request,
        goal=goal,
        scope=scope,
        constraints=constraints,
        expected_artifacts=expected_artifacts,
        acceptance_criteria=acceptance_criteria,
        risk_level=risk_level,
        allowed_operations=operations,
        clarification_required=clarification_required,
        clarification_questions=clarification_questions,
    )


def _write_parse_failure_diagnostic(content: str, response: Any):
    """Save raw model output only when diagnostic capture is enabled."""
    diagnostic_dir = os.environ.get(
        "RIGBY_TASK_UNDERSTANDING_DIAGNOSTIC_DIR"
    )
    if not diagnostic_dir:
        return None

    try:
        directory = Path(diagnostic_dir)
        directory.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        path = directory / (
            f"task-understanding-parse-failure-{timestamp}-{uuid4().hex}.json"
        )

        usage = response.usage
        if usage is not None:
            try:
                usage = dict(usage)
            except (TypeError, ValueError):
                usage = str(usage)

        payload = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "finish_reason": response.finish_reason,
            "usage": usage,
            "content_length": len(content),
            "content": content,
        }

        # Use the platform default newline handling.
        # No explicit newline argument is needed.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
            stream.write(chr(10))

        return str(path)

    except Exception as exc:
        return f"diagnostic_write_failed:{type(exc).__name__}:{exc}"


class TaskUnderstanding:
    """Use an LLM to interpret a request without executing any tools."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        temperature: float = 0.1,
        max_output_tokens: int = 1200,
    ) -> None:
        if not callable(getattr(llm_client, "complete", None)):
            raise TypeError("llm_client must provide complete()")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be a finite non-negative number")

        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")

        self.llm_client = llm_client
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens

    async def understand(
        self, task: str, *, escalation_session=None,
        task_id: str | None = None,
    ) -> TaskDefinition:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")

        original_request = task.strip()

        request = LLMRequest(
            messages=(
                LLMMessage(
                    role="system",
                    content=_SYSTEM_PROMPT,
                ),
                LLMMessage(
                    role="user",
                    content=original_request,
                ),
            ),
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            response_format={"type": "json_object"},
        )

        try:
            response = await complete_with_model_escalation(
                self.llm_client, request,
                session=escalation_session,
                phase="task_understanding",
                task_id=task_id,
                max_truncation_retries=2,
                truncation_recovery_instruction=(
                    "The previous task-understanding response was truncated. "
                    "Discard it and regenerate the entire task definition as "
                    "one complete JSON object. Do not continue or append to "
                    "the partial response. Follow the required schema and "
                    "the original user request."
                ),
            )
        except Exception as exc:
            raise TaskUnderstandingError(
                f"LLM task-understanding request failed: {exc}"
            ) from exc

        if not isinstance(response, LLMResponse):
            raise TaskUnderstandingError(
                "LLM client returned an invalid response type"
            )

        if response.finish_reason == "length":
            raise TaskUnderstandingError(
                "LLM task-understanding response was truncated "
                "by the output token limit"
            )

        message = response.message

        if message.role != "assistant":
            raise TaskUnderstandingError(
                "LLM response must contain an assistant message"
            )

        if message.tool_calls:
            raise TaskUnderstandingError(
                "Task understanding must not invoke tools"
            )

        content = message.content
        if not isinstance(content, str) or not content.strip():
            raise TaskUnderstandingError(
                "LLM response content is empty"
            )

        try:
            payload = json.loads(
                content,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonstandard_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            diagnostic = _write_parse_failure_diagnostic(content, response)
            message = f"LLM response is not strict valid JSON: {exc}"
            if diagnostic:
                message += f" [diagnostic: {diagnostic}]"
            raise TaskUnderstandingError(message) from exc

        return _build_task_definition(payload, original_request)
