"""Versioned, persistent task state for Rigby2D Agent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import os
import re
import tempfile
import threading


SCHEMA_VERSION = "1.0"

TASK_STATUSES = frozenset({
    "created", "planning", "executing", "needs_review",
    "completed", "failed", "blocked", "cancelled",
})

STEP_STATUSES = frozenset({
    "pending", "ready", "running", "completed", "failed", "blocked",
})

TASK_TRANSITIONS = {
    "created": {"planning", "failed", "blocked", "cancelled"},
    "planning": {"executing", "failed", "blocked", "cancelled"},
    "executing": {"needs_review", "failed", "blocked", "cancelled"},
    "needs_review": {"completed", "failed", "blocked", "cancelled", "executing"},
    "blocked": {"planning", "executing", "cancelled"},
    "failed": {"planning", "cancelled"},
    "completed": set(),
    "cancelled": set(),
}

STEP_TRANSITIONS = {
    "pending": {"ready", "blocked"},
    "ready": {"running", "blocked"},
    "running": {"completed", "failed", "blocked"},
    "failed": {"ready", "blocked"},
    "blocked": {"ready"},
    "completed": set(),
}

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class TaskStateError(RuntimeError):
    """Invalid task state, transition, or persistence operation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(value: Any, name: str) -> Any:
    try:
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False,
            separators=(",", ":"),
        )
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise TaskStateError(f"{name} must be JSON serializable: {exc}") from exc


def _validate_state_integrity(plan, steps, tool_calls):
    """Validate plan consistency, DAG structure, and call counters."""

    state_projection = [
        (
            item["step_id"],
            item["objective"],
            tuple(item["depends_on"]),
        )
        for item in steps
    ]

    if plan is None:
        plan_steps = []
    else:
        plan_steps = plan.get("steps", [])
        if not isinstance(plan_steps, list):
            raise TaskStateError("plan.steps must be a list.")

    plan_projection = []

    for item in plan_steps:
        if not isinstance(item, dict):
            raise TaskStateError("Every plan step must be a mapping.")

        dependencies = item.get("depends_on", [])

        if (
            not isinstance(dependencies, list)
            or any(not isinstance(value, str) or not value for value in dependencies)
        ):
            raise TaskStateError("Invalid plan step dependencies.")

        objective = item.get("objective", "")
        step_id = item.get("step_id")

        if not isinstance(step_id, str) or not isinstance(objective, str):
            raise TaskStateError("Invalid plan step identity.")

        plan_projection.append(
            (step_id, objective, tuple(dependencies))
        )

    if plan_projection != state_projection:
        raise TaskStateError(
            "Plan steps and task state steps are inconsistent."
        )

    ids = {item["step_id"] for item in steps}

    remaining = {
        item["step_id"]: set(item["depends_on"])
        for item in steps
    }

    completed_ids = set()

    for step_id, dependencies in remaining.items():
        if step_id in dependencies:
            raise TaskStateError("A step cannot depend on itself.")

        unknown = dependencies - ids
        if unknown:
            raise TaskStateError(
                f"Unknown dependencies for {step_id}: {sorted(unknown)}"
            )

    while True:
        ready = [
            step_id
            for step_id, dependencies in remaining.items()
            if step_id not in completed_ids
            and dependencies.issubset(completed_ids)
        ]

        if not ready:
            break

        completed_ids.update(ready)

    if len(completed_ids) != len(steps):
        cyclic = sorted(ids - completed_ids)
        raise TaskStateError(
            f"Dependency cycle detected: {cyclic}"
        )

    calculated_total = 0

    for item in steps:
        total = item["tool_calls"]
        succeeded = item["tool_calls_succeeded"]
        failed = item["tool_calls_failed"]

        if succeeded + failed > total:
            raise TaskStateError(
                f"Step {item['step_id']} counters exceed total tool calls."
            )

        calculated_total += total

        if item["status"] == "completed":
            evidence = item["evidence"]

            if not isinstance(evidence, dict):
                raise TaskStateError(
                    "Completed step requires evidence mapping."
                )

            evidence_success = evidence.get("tool_calls_succeeded")

            if (
                isinstance(evidence_success, bool)
                or not isinstance(evidence_success, int)
                or evidence_success < 1
            ):
                raise TaskStateError(
                    "Completed step requires successful tool evidence."
                )

            if evidence_success != succeeded:
                raise TaskStateError(
                    "Completed step evidence and success counter disagree."
                )

            evidence_failed = evidence.get("tool_calls_failed")
            if evidence_failed is not None:
                if (
                    isinstance(evidence_failed, bool)
                    or not isinstance(evidence_failed, int)
                    or evidence_failed < 0
                    or evidence_failed != failed
                ):
                    raise TaskStateError(
                        "Completed step evidence and failure counter disagree."
                    )

            evidence_total = evidence.get("tool_calls")
            if evidence_total is not None:
                if (
                    isinstance(evidence_total, bool)
                    or not isinstance(evidence_total, int)
                    or evidence_total < 0
                    or evidence_total != total
                ):
                    raise TaskStateError(
                        "Completed step evidence and total counter disagree."
                    )

            if not item["final_message"].strip():
                raise TaskStateError(
                    "Completed step requires a final message."
                )

    if calculated_total != tool_calls:
        raise TaskStateError(
            "Task tool_calls must equal the sum of step tool_calls."
        )

def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TaskStateError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve()).casefold()
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


@dataclass(frozen=True, slots=True)
class TaskState:
    schema_version: str
    task_id: str
    revision: int
    status: str
    execution_status: str
    task_definition: dict[str, Any] | None
    plan: dict[str, Any] | None
    steps: tuple[dict[str, Any], ...]
    replans: int
    tool_calls: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "revision": self.revision,
            "status": self.status,
            "execution_status": self.execution_status,
            "task_definition": _json_copy(self.task_definition, "task_definition"),
            "plan": _json_copy(self.plan, "plan"),
            "steps": [_json_copy(item, "step") for item in self.steps],
            "replans": self.replans,
            "tool_calls": self.tool_calls,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskState":
        if not isinstance(data, Mapping):
            raise TaskStateError("Task state must be a mapping.")

        expected = {
            "schema_version", "task_id", "revision", "status",
            "execution_status", "task_definition", "plan", "steps",
            "replans", "tool_calls", "errors", "warnings",
            "created_at", "updated_at",
        }
        if set(data) != expected:
            missing = sorted(expected - set(data))
            extra = sorted(set(data) - expected)
            raise TaskStateError(
                f"Invalid state fields; missing={missing}, extra={extra}"
            )

        if data["schema_version"] != SCHEMA_VERSION:
            raise TaskStateError(
                f"Unsupported schema version: {data['schema_version']}"
            )

        task_id = data["task_id"]
        if not isinstance(task_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", task_id
        ):
            raise TaskStateError("Invalid task_id.")

        for name in ("revision", "replans", "tool_calls"):
            value = data[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TaskStateError(f"{name} must be a non-negative integer.")

        if data["status"] not in TASK_STATUSES:
            raise TaskStateError("Invalid task status.")

        if not isinstance(data["execution_status"], str):
            raise TaskStateError("execution_status must be a string.")

        for name in ("task_definition", "plan"):
            if data[name] is not None and not isinstance(data[name], dict):
                raise TaskStateError(f"{name} must be a mapping or None.")
            _json_copy(data[name], name)

        if not isinstance(data["steps"], list):
            raise TaskStateError("steps must be a list.")

        steps = []
        seen = set()
        for item in data["steps"]:
            if not isinstance(item, dict):
                raise TaskStateError("Every step must be a mapping.")
            required = {
                "step_id", "objective", "depends_on", "status",
                "tool_calls", "tool_calls_succeeded",
                "tool_calls_failed", "final_message", "evidence", "error",
            }
            if set(item) != required:
                raise TaskStateError("Invalid step fields.")

            step_id = item["step_id"]
            if not isinstance(step_id, str) or not step_id.strip():
                raise TaskStateError("Invalid step_id.")
            if step_id in seen:
                raise TaskStateError(f"Duplicate step_id: {step_id}")
            seen.add(step_id)

            if not isinstance(item["objective"], str):
                raise TaskStateError("Step objective must be a string.")
            if item["status"] not in STEP_STATUSES:
                raise TaskStateError("Invalid step status.")

            dependencies = item["depends_on"]
            if (
                not isinstance(dependencies, list)
                or any(not isinstance(x, str) or not x for x in dependencies)
                or len(set(dependencies)) != len(dependencies)
            ):
                raise TaskStateError("Invalid step dependencies.")

            for name in (
                "tool_calls", "tool_calls_succeeded", "tool_calls_failed"
            ):
                value = item[name]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise TaskStateError(f"Invalid step counter: {name}.")

            if not isinstance(item["final_message"], str):
                raise TaskStateError("final_message must be a string.")
            if item["evidence"] is not None and not isinstance(item["evidence"], dict):
                raise TaskStateError("evidence must be a mapping or None.")
            if item["error"] is not None and not isinstance(item["error"], str):
                raise TaskStateError("error must be a string or None.")

            steps.append(_json_copy(item, "step"))

        ids = {item["step_id"] for item in steps}
        for item in steps:
            if item["step_id"] in item["depends_on"]:
                raise TaskStateError("A step cannot depend on itself.")
            unknown = set(item["depends_on"]) - ids
            if unknown:
                raise TaskStateError(
                    f"Unknown dependencies for {item['step_id']}: {sorted(unknown)}"
                )

        for name in ("errors", "warnings"):
            if (
                not isinstance(data[name], list)
                or any(not isinstance(x, str) for x in data[name])
            ):
                raise TaskStateError(f"{name} must be a list of strings.")

        for name in ("created_at", "updated_at"):
            if not isinstance(data[name], str) or not data[name]:
                raise TaskStateError(f"{name} must be a non-empty string.")
            try:
                datetime.fromisoformat(data[name])
            except ValueError as exc:
                raise TaskStateError(f"Invalid timestamp: {name}") from exc

        _validate_state_integrity(data['plan'], steps, data['tool_calls'])
        return cls(
            schema_version=SCHEMA_VERSION,
            task_id=task_id,
            revision=data["revision"],
            status=data["status"],
            execution_status=data["execution_status"],
            task_definition=_json_copy(data["task_definition"], "task_definition"),
            plan=_json_copy(data["plan"], "plan"),
            steps=tuple(steps),
            replans=data["replans"],
            tool_calls=data["tool_calls"],
            errors=tuple(data["errors"]),
            warnings=tuple(data["warnings"]),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
        )


class TaskStateStore:
    """Atomic JSON state store with optimistic revision checks."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, task_id: str) -> Path:
        if not isinstance(task_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", task_id
        ):
            raise TaskStateError("Invalid task_id.")
        path = (self.directory / f"{task_id}.json").resolve()
        if path.parent != self.directory:
            raise TaskStateError("Task path escapes the state directory.")
        return path

    def exists(self, task_id: str) -> bool:
        return self._path(task_id).is_file()

    def create(
        self,
        task_id: str,
        *,
        task_definition: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
    ) -> TaskState:
        path = self._path(task_id)
        if task_definition is not None and not isinstance(task_definition, Mapping):
            raise TaskStateError("task_definition must be a mapping.")
        if plan is not None and not isinstance(plan, Mapping):
            raise TaskStateError("plan must be a mapping.")

        plan_copy = _json_copy(dict(plan), "plan") if plan is not None else None
        raw_steps = plan_copy.get("steps", []) if plan_copy else []
        if not isinstance(raw_steps, list):
            raise TaskStateError("plan.steps must be a list.")

        steps = []
        for item in raw_steps:
            if not isinstance(item, dict):
                raise TaskStateError("Plan steps must be mappings.")
            steps.append({
                "step_id": item.get("step_id"),
                "objective": item.get("objective", ""),
                "depends_on": list(item.get("depends_on", [])),
                "status": "pending",
                "tool_calls": 0,
                "tool_calls_succeeded": 0,
                "tool_calls_failed": 0,
                "final_message": "",
                "evidence": None,
                "error": None,
            })

        now = _now()
        state = TaskState.from_dict({
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "revision": 0,
            "status": "created",
            "execution_status": "not_started",
            "task_definition": (
                _json_copy(dict(task_definition), "task_definition")
                if task_definition is not None else None
            ),
            "plan": plan_copy,
            "steps": steps,
            "replans": 0,
            "tool_calls": 0,
            "errors": [],
            "warnings": [],
            "created_at": now,
            "updated_at": now,
        })

        with _lock_for(path):
            if path.exists():
                raise TaskStateError(f"Task already exists: {task_id}")
            self._write_atomic(path, state)
        return state

    def load(self, task_id: str) -> TaskState:
        path = self._path(task_id)
        with _lock_for(path):
            if not path.is_file():
                raise TaskStateError(f"Task state not found: {task_id}")
            try:
                raw = path.read_text(encoding="utf-8")
                data = json.loads(raw, object_pairs_hook=_unique_pairs)
            except TaskStateError:
                raise
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise TaskStateError(f"Cannot read task state: {exc}") from exc
            state = TaskState.from_dict(data)
            if state.task_id != task_id:
                raise TaskStateError("Task ID does not match the requested file.")
            return state

    def save(
        self,
        state: TaskState,
        *,
        expected_revision: int | None = None,
    ) -> TaskState:
        if not isinstance(state, TaskState):
            raise TaskStateError("state must be TaskState.")

        validated = TaskState.from_dict(state.to_dict())
        path = self._path(validated.task_id)

        with _lock_for(path):
            if not path.is_file():
                raise TaskStateError("Cannot update a missing task.")

            current = self.load(validated.task_id)

            immutable_fields = (
                "schema_version",
                "task_id",
                "created_at",
                "task_definition",
                "plan",
                "replans",
            )

            for name in immutable_fields:
                if getattr(validated, name) != getattr(current, name):
                    raise TaskStateError(
                        f"{name} is immutable in the current state API."
                    )

            if validated.status == current.status:
                if validated.execution_status != current.execution_status:
                    raise TaskStateError(
                        "execution_status can only change with a task status transition."
                    )

            for name in ("errors", "warnings"):
                old_values = list(getattr(current, name))
                new_values = list(getattr(validated, name))

                if new_values[:len(old_values)] != old_values:
                    raise TaskStateError(
                        f"{name} is append-only."
                    )

            if validated.status != current.status:
                if validated.status not in TASK_TRANSITIONS.get(current.status, set()):
                    raise TaskStateError(
                        f"Invalid task transition: {current.status} -> {validated.status}"
                    )

                if (
                    current.status == "blocked"
                    and current.execution_status == "interrupted_recovery_required"
                    and validated.status == "executing"
                ):
                    raise TaskStateError(
                        "Interrupted task resume requires explicit task-level authorization."
                    )

                if validated.status == "completed":
                    raise TaskStateError(
                        "Task completion requires verified acceptance; "
                        "this operation is not enabled in V2.3."
                    )

                if validated.status == "needs_review":
                    incomplete = [
                        item["step_id"]
                        for item in validated.steps
                        if item["status"] != "completed"
                    ]

                    if incomplete:
                        raise TaskStateError(
                            "Cannot enter needs_review with incomplete steps: "
                            f"{incomplete}"
                        )

            old_ids = [item["step_id"] for item in current.steps]
            new_ids = [item["step_id"] for item in validated.steps]

            if old_ids != new_ids:
                raise TaskStateError(
                    "Steps cannot be added, removed, or reordered without a replan API."
                )

            current_steps = {
                item["step_id"]: item
                for item in current.steps
            }

            updated_steps = {
                item["step_id"]: item
                for item in validated.steps
            }

            for step_id, old_item in current_steps.items():
                new_item = updated_steps[step_id]

                for name in ("step_id", "objective", "depends_on"):
                    if new_item[name] != old_item[name]:
                        raise TaskStateError(
                            f"Step {step_id} field {name} is immutable."
                        )

                old_status = old_item["status"]
                new_status = new_item["status"]

                if new_status == old_status:
                    if new_item != old_item:
                        raise TaskStateError(
                            f"Step {step_id} data cannot change without a status transition."
                        )
                    continue

                if (
                    old_status == "failed"
                    and new_status == "ready"
                    and "Interrupted by process shutdown; completion must be verified."
                    in (old_item.get("error") or "")
                ):
                    raise TaskStateError(
                        "Interrupted steps require explicit retry authorization."
                    )

                if new_status not in STEP_TRANSITIONS.get(old_status, set()):
                    raise TaskStateError(
                        f"Invalid step transition: {old_status} -> {new_status}"
                    )

                if new_status == "ready":
                    completed_ids = {
                        key
                        for key, value in updated_steps.items()
                        if value["status"] == "completed"
                    }

                    missing = set(new_item["depends_on"]) - completed_ids

                    if missing:
                        raise TaskStateError(
                            f"Step dependencies are incomplete: {sorted(missing)}"
                        )

            if expected_revision is not None:
                if (
                    isinstance(expected_revision, bool)
                    or not isinstance(expected_revision, int)
                    or expected_revision < 0
                ):
                    raise TaskStateError(
                        "expected_revision must be non-negative."
                    )

                if current.revision != expected_revision:
                    raise TaskStateError(
                        f"Stale state revision: expected {expected_revision}, "
                        f"current {current.revision}."
                    )

            if validated.revision != current.revision:
                raise TaskStateError(
                    "State revision must match the current stored revision."
                )

            updated = TaskState.from_dict({
                **validated.to_dict(),
                "revision": current.revision + 1,
                "updated_at": _now(),
            })

            self._write_atomic(path, updated)
            return updated


    def apply_replan(
        self,
        task_id: str,
        new_plan: Mapping[str, Any],
        *,
        expected_revision: int,
    ) -> TaskState:
        """Atomically persist a validated replacement plan.

        This is the only supported path for changing an existing plan.
        Ordinary save() deliberately continues to reject plan mutations.
        """
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise TaskStateError("expected_revision must be a non-negative integer.")

        if not isinstance(new_plan, Mapping):
            raise TaskStateError("new_plan must be a mapping.")

        plan_copy = _json_copy(dict(new_plan), "new_plan")

        required_plan_fields = {
            "schema_version",
            "task_goal",
            "rationale",
            "steps",
            "replan_rationale",
            "revision",
        }
        if set(plan_copy) != required_plan_fields:
            raise TaskStateError("Invalid replanned plan fields.")

        if plan_copy["schema_version"] != "1.0":
            raise TaskStateError("Unsupported replanned plan schema.")

        for field in ("task_goal", "rationale", "replan_rationale"):
            value = plan_copy[field]
            if not isinstance(value, str) or not value.strip():
                raise TaskStateError(
                    f"Replanned plan {field} must be non-empty text."
                )

        plan_revision = plan_copy["revision"]
        if (
            isinstance(plan_revision, bool)
            or not isinstance(plan_revision, int)
            or plan_revision < 1
        ):
            raise TaskStateError("Invalid replanned plan revision.")

        raw_steps = plan_copy["steps"]
        if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= 64:
            raise TaskStateError(
                "Replanned plan must contain between 1 and 64 steps."
            )

        required_step_fields = {
            "step_id",
            "objective",
            "depends_on",
            "expected_outputs",
            "verification_criteria",
            "risk_notes",
        }

        seen_ids = set()

        for index, item in enumerate(raw_steps):
            if not isinstance(item, dict):
                raise TaskStateError(
                    f"Replanned step {index} must be a mapping."
                )

            if set(item) != required_step_fields:
                raise TaskStateError(
                    f"Invalid fields in replanned step {index}."
                )

            step_id = item["step_id"]
            if (
                not isinstance(step_id, str)
                or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", step_id)
            ):
                raise TaskStateError(
                    f"Invalid replanned step_id at index {index}."
                )

            if step_id in seen_ids:
                raise TaskStateError(
                    f"Duplicate replanned step_id: {step_id}"
                )
            seen_ids.add(step_id)

            if (
                not isinstance(item["objective"], str)
                or not item["objective"].strip()
            ):
                raise TaskStateError(
                    f"Invalid objective for step {step_id}."
                )

            dependencies = item["depends_on"]
            if (
                not isinstance(dependencies, list)
                or any(
                    not isinstance(value, str) or not value
                    for value in dependencies
                )
                or len(set(dependencies)) != len(dependencies)
            ):
                raise TaskStateError(
                    f"Invalid dependencies for step {step_id}."
                )

            for field in (
                "expected_outputs",
                "verification_criteria",
                "risk_notes",
            ):
                values = item[field]
                if (
                    not isinstance(values, list)
                    or any(
                        not isinstance(value, str) or not value.strip()
                        for value in values
                    )
                ):
                    raise TaskStateError(
                        f"Invalid {field} for step {step_id}."
                    )

            if not item["expected_outputs"]:
                raise TaskStateError(
                    f"Step {step_id} requires expected_outputs."
                )
            if not item["verification_criteria"]:
                raise TaskStateError(
                    f"Step {step_id} requires verification_criteria."
                )

        path = self._path(task_id)

        with _lock_for(path):
            current = self.load(task_id)

            if current.revision != expected_revision:
                raise TaskStateError(
                    "Stale state revision: expected "
                    f"{expected_revision}, current {current.revision}."
                )

            if current.status != "executing":
                raise TaskStateError(
                    "Replan is permitted only while task status is executing."
                )

            if not isinstance(current.plan, dict):
                raise TaskStateError(
                    "Cannot replan a task without an existing plan."
                )

            old_plan_revision = current.plan.get("revision")
            if (
                isinstance(old_plan_revision, bool)
                or not isinstance(old_plan_revision, int)
                or old_plan_revision < 1
            ):
                raise TaskStateError("Existing plan revision is invalid.")

            if plan_revision != old_plan_revision + 1:
                raise TaskStateError(
                    "Replanned plan revision must increase by exactly one."
                )

            definition = current.task_definition
            if not isinstance(definition, dict):
                raise TaskStateError(
                    "Task definition is required for Replan."
                )

            original_goal = definition.get("goal")
            if (
                not isinstance(original_goal, str)
                or plan_copy["task_goal"] != original_goal
            ):
                raise TaskStateError(
                    "Replanned plan goal does not match the original task goal."
                )

            old_plan_steps = current.plan.get("steps")
            if not isinstance(old_plan_steps, list):
                raise TaskStateError("Existing plan steps are invalid.")

            old_plan_by_id = {
                item["step_id"]: item for item in old_plan_steps
            }
            old_state_by_id = {
                item["step_id"]: item for item in current.steps
            }
            new_plan_by_id = {
                item["step_id"]: item for item in raw_steps
            }

            completed_ids = [
                item["step_id"]
                for item in current.steps
                if item["status"] == "completed"
            ]

            new_positions = {
                item["step_id"]: index
                for index, item in enumerate(raw_steps)
            }

            # Completed steps must remain present and retain their
            # original relative ordering and complete plan definition.
            completed_positions = []
            for step_id in completed_ids:
                if step_id not in new_plan_by_id:
                    raise TaskStateError(
                        f"Replan cannot remove completed step: {step_id}"
                    )

                if old_plan_by_id.get(step_id) != new_plan_by_id[step_id]:
                    raise TaskStateError(
                        f"Replan cannot modify completed step: {step_id}"
                    )

                completed_positions.append(new_positions[step_id])

            if completed_positions != sorted(completed_positions):
                raise TaskStateError(
                    "Replan cannot reorder completed steps."
                )

            # Do not discard or misattribute historical tool calls.
            for step_id, old_state in old_state_by_id.items():
                if old_state["status"] == "completed":
                    continue

                old_definition = old_plan_by_id.get(step_id)
                new_definition = new_plan_by_id.get(step_id)

                if (
                    old_state["tool_calls"] > 0
                    and old_definition != new_definition
                ):
                    raise TaskStateError(
                        "Replan cannot remove or modify a step with "
                        f"recorded tool calls: {step_id}"
                    )

            new_steps = []

            for item in raw_steps:
                step_id = item["step_id"]
                old_state = old_state_by_id.get(step_id)

                if old_state is not None and old_state["status"] == "completed":
                    # Preserve every field, including evidence and counters.
                    new_steps.append(_json_copy(old_state, "completed step"))
                    continue

                if (
                    old_state is not None
                    and old_plan_by_id.get(step_id) == item
                ):
                    # Same unfinished step: retain historical counters,
                    # but never carry running/ready/failed state forward.
                    new_steps.append({
                        "step_id": step_id,
                        "objective": item["objective"],
                        "depends_on": list(item["depends_on"]),
                        "status": "pending",
                        "tool_calls": old_state["tool_calls"],
                        "tool_calls_succeeded": old_state["tool_calls_succeeded"],
                        "tool_calls_failed": old_state["tool_calls_failed"],
                        "final_message": "",
                        "evidence": None,
                        "error": None,
                    })
                else:
                    new_steps.append({
                        "step_id": step_id,
                        "objective": item["objective"],
                        "depends_on": list(item["depends_on"]),
                        "status": "pending",
                        "tool_calls": 0,
                        "tool_calls_succeeded": 0,
                        "tool_calls_failed": 0,
                        "final_message": "",
                        "evidence": None,
                        "error": None,
                    })

            total_tool_calls = sum(
                item["tool_calls"] for item in new_steps
            )

            state_data = current.to_dict()
            state_data.update({
                "revision": current.revision + 1,
                "plan": plan_copy,
                "steps": new_steps,
                "replans": current.replans + 1,
                "tool_calls": total_tool_calls,
                "warnings": list(current.warnings) + [
                    "Plan revised: " + plan_copy["replan_rationale"]
                ],
                "updated_at": _now(),
            })

            # from_dict validates plan projection, dependency integrity,
            # DAG structure, counters and completed-step evidence.
            candidate = TaskState.from_dict(state_data)

            # One atomic replacement: plan and step projection cannot
            # be persisted independently.
            self._write_atomic(path, candidate)

            return candidate

    def update_completed_step_verification(
        self,
        task_id: str,
        step_id: str,
        verification: Mapping[str, Any],
        *,
        expected_revision: int,
    ) -> TaskState:
        """Update only verification evidence for an already completed step."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise TaskStateError("step_id must be a non-empty string.")

        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise TaskStateError(
                "expected_revision must be a non-negative integer."
            )

        if not isinstance(verification, Mapping):
            raise TaskStateError("verification must be a mapping.")

        verification_copy = _json_copy(
            dict(verification),
            "verification",
        )

        path = self._path(task_id)

        with _lock_for(path):
            if not path.is_file():
                raise TaskStateError("Cannot update a missing task.")

            current = self.load(task_id)

            if current.revision != expected_revision:
                raise TaskStateError(
                    f"Stale state revision: expected {expected_revision}, "
                    f"current {current.revision}."
                )

            if current.status != "executing":
                raise TaskStateError(
                    "Completed-step verification can only be updated "
                    "while task status is executing."
                )

            data = current.to_dict()
            item = next(
                (
                    step for step in data["steps"]
                    if step["step_id"] == step_id
                ),
                None,
            )

            if item is None:
                raise TaskStateError(f"Unknown step: {step_id}")

            if item["status"] != "completed":
                raise TaskStateError(
                    "Verification updates require a completed step."
                )

            evidence = item.get("evidence")
            if not isinstance(evidence, dict):
                raise TaskStateError(
                    "Completed step evidence must be a mapping."
                )

            evidence = dict(evidence)
            evidence["step_verification"] = verification_copy
            item["evidence"] = evidence

            data["revision"] = current.revision + 1
            data["updated_at"] = _now()

            candidate = TaskState.from_dict(data)
            self._write_atomic(path, candidate)
            return candidate

    def record_step_progress(
        self,
        task_id: str,
        step_id: str,
        event: str,
        *,
        expected_revision: int,
        audit_event: Mapping[str, Any] | None = None,
    ) -> TaskState:
        """Atomically persist one tool-call lifecycle event and optional read audit.

        Events:
        - started: increments total calls before the external operation.
        - succeeded: resolves one outstanding call as successful.
        - failed: resolves one outstanding call as failed.

        This dedicated API is intentionally separate from save(), whose
        same-status mutation restrictions remain unchanged.
        """
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise TaskStateError(
                "expected_revision must be a non-negative integer."
            )

        if event not in {"started", "succeeded", "failed"}:
            raise TaskStateError("Invalid tool progress event.")

        path = self._path(task_id)

        with _lock_for(path):
            current = self.load(task_id)

            if current.revision != expected_revision:
                raise TaskStateError(
                    f"Stale state revision: expected {expected_revision}, "
                    f"current {current.revision}."
                )

            if current.status != "executing":
                raise TaskStateError(
                    "Tool progress can only be recorded while task is executing."
                )

            data = current.to_dict()
            item = next(
                (
                    step for step in data["steps"]
                    if step["step_id"] == step_id
                ),
                None,
            )

            if item is None:
                raise TaskStateError(f"Unknown step: {step_id}")

            if item["status"] != "running":
                raise TaskStateError(
                    "Tool progress requires a running step."
                )

            if audit_event is not None:
                if event not in {"succeeded", "failed"}:
                    raise TaskStateError(
                        "Audit events require a terminal tool-call event."
                    )
                if not isinstance(audit_event, Mapping):
                    raise TaskStateError("audit_event must be a mapping.")
                event_copy = _json_copy(dict(audit_event), "audit_event")
                event_type = event_copy.get("event_type")
                if event_type not in {"read_success", "read_failure"}:
                    raise TaskStateError("Invalid artifact read audit event.")
                if (event == "succeeded") != (event_type == "read_success"):
                    raise TaskStateError("Audit event does not match tool outcome.")
                evidence = item.get("evidence")
                if evidence is None:
                    evidence = {}
                if not isinstance(evidence, dict):
                    raise TaskStateError("Step evidence is invalid.")
                evidence = dict(evidence)
                events = evidence.get("artifact_read_events", [])
                if not isinstance(events, list):
                    raise TaskStateError("Artifact read event history is invalid.")
                event_copy["audit_sequence"] = len(events) + 1
                events = list(events)
                events.append(event_copy)
                evidence["artifact_read_events"] = events
                item["evidence"] = evidence

            if event == "started":
                item["tool_calls"] += 1
            else:
                outstanding = (
                    item["tool_calls"]
                    - item["tool_calls_succeeded"]
                    - item["tool_calls_failed"]
                )

                if outstanding < 1:
                    raise TaskStateError(
                        "No outstanding tool call is available to resolve."
                    )

                if event == "succeeded":
                    item["tool_calls_succeeded"] += 1
                else:
                    item["tool_calls_failed"] += 1

            data["tool_calls"] = sum(
                step["tool_calls"] for step in data["steps"]
            )
            data["revision"] = current.revision + 1
            data["updated_at"] = _now()

            candidate = TaskState.from_dict(data)
            self._write_atomic(path, candidate)
            return candidate

    def transition_task(
        self,
        task_id: str,
        new_status: str,
        *,
        execution_status: str | None = None,
        expected_revision: int | None = None,
    ) -> TaskState:
        state = self.load(task_id)
        if new_status not in TASK_TRANSITIONS.get(state.status, set()):
            raise TaskStateError(
                f"Invalid task transition: {state.status} -> {new_status}"
            )
        data = state.to_dict()
        data["status"] = new_status
        if execution_status is not None:
            if not isinstance(execution_status, str):
                raise TaskStateError("execution_status must be a string.")
            data["execution_status"] = execution_status
        return self.save(
            TaskState.from_dict(data),
            expected_revision=(
                state.revision if expected_revision is None else expected_revision
            ),
        )

    def authorize_interrupted_step_retry(
        self,
        task_id: str,
        step_id: str,
        *,
        expected_revision: int,
        reviewer_rationale: str,
        acknowledge_possible_duplicate_side_effects: bool,
    ) -> TaskState:
        """Authorize one interrupted step for a deliberate manual retry."""
        if not isinstance(step_id, str) or not step_id:
            raise TaskStateError("step_id must be a non-empty string.")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise TaskStateError("expected_revision must be non-negative.")
        if not isinstance(reviewer_rationale, str) or not reviewer_rationale.strip():
            raise TaskStateError("A non-empty reviewer_rationale is required.")
        if acknowledge_possible_duplicate_side_effects is not True:
            raise TaskStateError(
                "Possible duplicate side effects must be explicitly acknowledged."
            )

        path = self._path(task_id)
        with _lock_for(path):
            if not path.is_file():
                raise TaskStateError("Cannot authorize a missing task.")
            current = self.load(task_id)

            if current.revision != expected_revision:
                raise TaskStateError(
                    f"Stale state revision: expected {expected_revision}, "
                    f"current {current.revision}."
                )
            if (
                current.status != "blocked"
                or current.execution_status != "interrupted_recovery_required"
            ):
                raise TaskStateError("Task is not in interrupted recovery state.")

            current_steps = {
                item["step_id"]: item for item in current.steps
            }
            if step_id not in current_steps:
                raise TaskStateError(f"Unknown step_id: {step_id}")

            step = current_steps[step_id]
            if step["status"] != "failed":
                raise TaskStateError(
                    "Only failed interrupted steps can be authorized."
                )

            marker = (
                "Interrupted by process shutdown; completion must be verified."
            )
            if marker not in (step.get("error") or ""):
                raise TaskStateError(
                    "Step does not contain the interrupted-execution marker."
                )

            completed_ids = {
                item["step_id"]
                for item in current.steps
                if item["status"] == "completed"
            }
            missing = set(step["depends_on"]) - completed_ids
            if missing:
                raise TaskStateError(
                    f"Step dependencies are incomplete: {sorted(missing)}"
                )

            audit_payload = {
                "step_id": step_id,
                "source_revision": current.revision,
                "reviewer_rationale": reviewer_rationale.strip(),
                "acknowledge_possible_duplicate_side_effects": True,
            }
            audit_record = (
                "manual_retry_authorization:v1:"
                + json.dumps(
                    audit_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )

            data = current.to_dict()
            for item in data["steps"]:
                if item["step_id"] == step_id:
                    item["status"] = "ready"
                    break

            data["warnings"].append(audit_record)
            data["revision"] = current.revision + 1
            data["updated_at"] = _now()

            updated = TaskState.from_dict(data)
            self._write_atomic(path, updated)
            return updated


    def authorize_interrupted_task_resume(
        self,
        task_id: str,
        *,
        expected_revision: int,
        reviewer_rationale: str,
        acknowledge_possible_duplicate_side_effects: bool,
    ) -> TaskState:
        """Record explicit human approval before resuming interrupted execution."""
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise TaskStateError("expected_revision must be non-negative.")

        if not isinstance(reviewer_rationale, str) or not reviewer_rationale.strip():
            raise TaskStateError("A non-empty reviewer_rationale is required.")

        if acknowledge_possible_duplicate_side_effects is not True:
            raise TaskStateError(
                "Possible duplicate side effects must be explicitly acknowledged."
            )

        path = self._path(task_id)

        with _lock_for(path):
            if not path.is_file():
                raise TaskStateError("Cannot authorize a missing task.")

            current = self.load(task_id)

            if current.revision != expected_revision:
                raise TaskStateError(
                    f"Stale state revision: expected {expected_revision}, "
                    f"current {current.revision}."
                )

            if (
                current.status != "blocked"
                or current.execution_status != "interrupted_recovery_required"
            ):
                raise TaskStateError("Task is not in interrupted recovery state.")

            if "executing" not in TASK_TRANSITIONS.get(current.status, set()):
                raise TaskStateError("Interrupted task cannot transition to executing.")

            unresolved = [
                item["step_id"]
                for item in current.steps
                if item["status"] in {"failed", "running"}
            ]

            if unresolved:
                raise TaskStateError(
                    "Unresolved failed or running steps require separate review: "
                    f"{unresolved}"
                )

            audit_payload = {
                "source_revision": current.revision,
                "reviewer_rationale": reviewer_rationale.strip(),
                "acknowledge_possible_duplicate_side_effects": True,
                "authorized_step_ids": [
                    item["step_id"]
                    for item in current.steps
                    if item["status"] in {"ready", "pending"}
                ],
            }

            audit_record = (
                "manual_resume_authorization:v1:"
                + json.dumps(
                    audit_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )

            data = current.to_dict()
            data["status"] = "executing"
            data["execution_status"] = "manual_resume_authorized"
            data["warnings"].append(audit_record)
            data["revision"] = current.revision + 1
            data["updated_at"] = _now()

            updated = TaskState.from_dict(data)
            self._write_atomic(path, updated)
            return updated


    def transition_step(
        self,
        task_id: str,
        step_id: str,
        new_status: str,
        *,
        evidence: Mapping[str, Any] | None = None,
        error: str | None = None,
        final_message: str | None = None,
        tool_calls: int | None = None,
        tool_calls_succeeded: int | None = None,
        tool_calls_failed: int | None = None,
        expected_revision: int | None = None,
    ) -> TaskState:
        state = self.load(task_id)
        data = state.to_dict()
        steps = data["steps"]

        index = next(
            (i for i, item in enumerate(steps) if item["step_id"] == step_id),
            None,
        )

        if index is None:
            raise TaskStateError(f"Unknown step: {step_id}")

        item = steps[index]
        old_status = item["status"]

        if new_status not in STEP_TRANSITIONS.get(old_status, set()):
            raise TaskStateError(
                f"Invalid step transition: {old_status} -> {new_status}"
            )

        if new_status == "ready":
            completed = {
                step["step_id"]
                for step in steps
                if step["status"] == "completed"
            }

            missing = set(item["depends_on"]) - completed

            if missing:
                raise TaskStateError(
                    f"Step dependencies are incomplete: {sorted(missing)}"
                )

        evidence_copy = None

        if evidence is not None:
            if not isinstance(evidence, Mapping):
                raise TaskStateError("evidence must be a mapping.")

            evidence_copy = _json_copy(dict(evidence), "evidence")

        if new_status == "completed":
            if not isinstance(evidence_copy, dict):
                raise TaskStateError(
                    "Completion requires evidence mapping."
                )

            success_count = evidence_copy.get("tool_calls_succeeded")
            failed_count = evidence_copy.get("tool_calls_failed", 0)

            for name, value in (
                ("tool_calls_succeeded", success_count),
                ("tool_calls_failed", failed_count),
            ):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise TaskStateError(
                        f"Evidence {name} must be a non-negative integer."
                    )

            if success_count < 1:
                raise TaskStateError(
                    "Completion requires successful tool evidence."
                )

            if not isinstance(final_message, str) or not final_message.strip():
                raise TaskStateError(
                    "Completion requires successful tool evidence and final_message."
                )

            evidence_total = evidence_copy.get(
                "tool_calls",
                success_count + failed_count,
            )

            if (
                isinstance(evidence_total, bool)
                or not isinstance(evidence_total, int)
                or evidence_total < 0
            ):
                raise TaskStateError(
                    "Evidence tool_calls must be a non-negative integer."
                )

            if evidence_total < success_count + failed_count:
                raise TaskStateError(
                    "Evidence counters exceed evidence tool_calls."
                )

            if tool_calls_succeeded is None:
                tool_calls_succeeded = success_count

            if tool_calls_failed is None:
                tool_calls_failed = failed_count

            if tool_calls is None:
                tool_calls = evidence_total

        item["status"] = new_status

        if evidence_copy is not None:
            item["evidence"] = evidence_copy

        if error is not None:
            if not isinstance(error, str):
                raise TaskStateError("error must be a string.")
            item["error"] = error

        if final_message is not None:
            if not isinstance(final_message, str):
                raise TaskStateError("final_message must be a string.")
            item["final_message"] = final_message

        for name, value in (
            ("tool_calls", tool_calls),
            ("tool_calls_succeeded", tool_calls_succeeded),
            ("tool_calls_failed", tool_calls_failed),
        ):
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise TaskStateError(
                        f"{name} must be non-negative."
                    )
                item[name] = value

        data["steps"] = steps
        data["tool_calls"] = sum(
            step["tool_calls"]
            for step in steps
        )

        return self.save(
            TaskState.from_dict(data),
            expected_revision=(
                state.revision
                if expected_revision is None
                else expected_revision
            ),
        )

    def recover_interrupted(self, task_id: str) -> TaskState:
        """Fail closed while preserving all evidence from interrupted steps."""
        state = self.load(task_id)
        data = state.to_dict()
        changed = False

        interruption_message = (
            "Interrupted by process shutdown; completion must be verified."
        )

        for item in data["steps"]:
            if item["status"] == "running":
                item["status"] = "failed"

                previous_error = item["error"]
                if previous_error:
                    if interruption_message not in previous_error:
                        item["error"] = (
                            previous_error.rstrip()
                            + "\n"
                            + interruption_message
                        )
                else:
                    item["error"] = interruption_message

                changed = True

        if data["status"] == "executing":
            data["status"] = "blocked"
            data["execution_status"] = "interrupted_recovery_required"
            changed = True

        if not changed:
            return state

        warning = (
            "Interrupted execution was not automatically resumed."
        )
        if warning not in data["warnings"]:
            data["warnings"].append(warning)

        return self.save(
            TaskState.from_dict(data),
            expected_revision=state.revision,
        )

    @staticmethod
    def _write_atomic(path: Path, state: TaskState) -> None:
        payload = json.dumps(
            state.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n"

        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=str(path.parent),
                prefix=f".{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_name = handle.name
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(temp_name, path)
            temp_name = None
        except OSError as exc:
            raise TaskStateError(f"Atomic state write failed: {exc}") from exc
        finally:
            if temp_name is not None:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
