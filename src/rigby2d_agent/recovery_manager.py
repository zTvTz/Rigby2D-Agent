"""Recovery decisions for persisted Rigby2D tasks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


_INTERRUPTION_MARKER = "Interrupted by process shutdown"
_RECOVERY_EXECUTION_STATUS = "interrupted_recovery_required"

_DECISIONS = frozenset({
    "no_recovery_needed",
    "recovery_required",
    "manual_review_required",
    "recovery_blocked",
})

_TASK_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


class RecoveryManagerError(RuntimeError):
    """Raised when recovery manager configuration or input is invalid."""


@dataclass(frozen=True, slots=True)
class RecoveryDecision:
    """Immutable description of a task recovery decision."""

    task_id: str
    source_revision: int | None
    decision: str
    reason: str
    interrupted_step_ids: tuple[str, ...]
    completed_step_ids: tuple[str, ...]
    requires_manual_review: bool
    automatic_resume_allowed: bool

    def __post_init__(self) -> None:
        if self.decision not in _DECISIONS:
            raise ValueError(f"Unsupported recovery decision: {self.decision}")

        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string.")

        if self.source_revision is not None:
            if (
                isinstance(self.source_revision, bool)
                or not isinstance(self.source_revision, int)
                or self.source_revision < 0
            ):
                raise ValueError("source_revision must be a non-negative integer.")

        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string.")

        if not isinstance(self.interrupted_step_ids, tuple):
            raise TypeError("interrupted_step_ids must be a tuple.")

        if not isinstance(self.completed_step_ids, tuple):
            raise TypeError("completed_step_ids must be a tuple.")

        if not isinstance(self.requires_manual_review, bool):
            raise TypeError("requires_manual_review must be a boolean.")

        if not isinstance(self.automatic_resume_allowed, bool):
            raise TypeError("automatic_resume_allowed must be a boolean.")

        if self.automatic_resume_allowed:
            raise ValueError(
                "Automatic resume is disabled in RecoveryManager V2.4.0."
            )


class RecoveryManager:
    """Inspect and record interrupted task state without resuming execution."""

    def __init__(self, state_store: Any):
        if not callable(getattr(state_store, "load", None)):
            raise TypeError("state_store must implement load().")

        if not callable(getattr(state_store, "recover_interrupted", None)):
            raise TypeError(
                "state_store must implement recover_interrupted()."
            )

        self.state_store = state_store

    @staticmethod
    def _validate_task_id(task_id: str) -> None:
        if (
            not isinstance(task_id, str)
            or _TASK_ID_PATTERN.fullmatch(task_id) is None
        ):
            raise RecoveryManagerError("Invalid task_id.")

    @staticmethod
    def _snapshot(state: Any) -> dict[str, Any]:
        required = (
            "task_id",
            "revision",
            "status",
            "execution_status",
            "steps",
        )

        for name in required:
            if not hasattr(state, name):
                raise RecoveryManagerError(
                    f"Loaded task state is missing field: {name}"
                )

        task_id = state.task_id
        revision = state.revision
        status = state.status
        execution_status = state.execution_status
        steps = state.steps

        if not isinstance(task_id, str):
            raise RecoveryManagerError("Loaded task_id is invalid.")

        if (
            isinstance(revision, bool)
            or not isinstance(revision, int)
            or revision < 0
        ):
            raise RecoveryManagerError("Loaded revision is invalid.")

        if not isinstance(status, str):
            raise RecoveryManagerError("Loaded task status is invalid.")

        if not isinstance(execution_status, str):
            raise RecoveryManagerError("Loaded execution_status is invalid.")

        if not isinstance(steps, (tuple, list)):
            raise RecoveryManagerError("Loaded steps must be a sequence.")

        completed = []
        running = []
        interruption_marked = []

        for item in steps:
            if not isinstance(item, dict):
                raise RecoveryManagerError(
                    "Loaded step state must contain mappings."
                )

            step_id = item.get("step_id")
            step_status = item.get("status")

            if not isinstance(step_id, str) or not step_id:
                raise RecoveryManagerError("Loaded step_id is invalid.")

            if step_status == "completed":
                completed.append(step_id)

            if step_status == "running":
                running.append(step_id)

            error = item.get("error")
            if (
                isinstance(error, str)
                and _INTERRUPTION_MARKER in error
            ):
                interruption_marked.append(step_id)

        return {
            "task_id": task_id,
            "revision": revision,
            "status": status,
            "execution_status": execution_status,
            "completed": tuple(completed),
            "running": tuple(running),
            "interruption_marked": tuple(interruption_marked),
        }

    @staticmethod
    def _decision(
        snapshot: dict[str, Any],
        decision: str,
        reason: str,
        *,
        interrupted_step_ids: tuple[str, ...] = (),
        requires_manual_review: bool = False,
    ) -> RecoveryDecision:
        return RecoveryDecision(
            task_id=snapshot["task_id"],
            source_revision=snapshot["revision"],
            decision=decision,
            reason=reason,
            interrupted_step_ids=interrupted_step_ids,
            completed_step_ids=snapshot["completed"],
            requires_manual_review=requires_manual_review,
            automatic_resume_allowed=False,
        )

    def inspect(self, task_id: str) -> RecoveryDecision:
        """Inspect persisted state without modifying it."""

        self._validate_task_id(task_id)

        try:
            state = self.state_store.load(task_id)
            snapshot = self._snapshot(state)

            if snapshot["task_id"] != task_id:
                raise RecoveryManagerError(
                    "Loaded task_id does not match requested task_id."
                )

        except Exception as exc:
            return RecoveryDecision(
                task_id=task_id,
                source_revision=None,
                decision="recovery_blocked",
                reason=(
                    f"Unable to inspect persisted state: "
                    f"{type(exc).__name__}: {exc}"
                ),
                interrupted_step_ids=(),
                completed_step_ids=(),
                requires_manual_review=True,
                automatic_resume_allowed=False,
            )

        marked = snapshot["interruption_marked"]
        running = snapshot["running"]

        if (
            snapshot["execution_status"] == _RECOVERY_EXECUTION_STATUS
            or marked
        ):
            return self._decision(
                snapshot,
                "manual_review_required",
                "Interruption has already been recorded. "
                "The outcome of interrupted tool calls must be reviewed.",
                interrupted_step_ids=marked,
                requires_manual_review=True,
            )

        if running or snapshot["status"] == "executing":
            return self._decision(
                snapshot,
                "recovery_required",
                "Persisted execution appears interrupted. "
                "Recovery must be recorded before any further execution.",
                interrupted_step_ids=running,
                requires_manual_review=bool(running),
            )

        return self._decision(
            snapshot,
            "no_recovery_needed",
            "No interrupted execution was detected.",
        )

    def recover(self, task_id: str) -> RecoveryDecision:
        """Record interrupted execution; never automatically resume it."""

        self._validate_task_id(task_id)

        try:
            state = self.state_store.load(task_id)
            before = self._snapshot(state)

            if before["task_id"] != task_id:
                raise RecoveryManagerError(
                    "Loaded task_id does not match requested task_id."
                )

        except Exception as exc:
            return RecoveryDecision(
                task_id=task_id,
                source_revision=None,
                decision="recovery_blocked",
                reason=(
                    f"Unable to load task state: "
                    f"{type(exc).__name__}: {exc}"
                ),
                interrupted_step_ids=(),
                completed_step_ids=(),
                requires_manual_review=True,
                automatic_resume_allowed=False,
            )

        if (
            before["execution_status"] == _RECOVERY_EXECUTION_STATUS
            or before["interruption_marked"]
        ):
            return self._decision(
                before,
                "manual_review_required",
                "Interruption was already recorded. "
                "Manual review is required; no execution was started.",
                interrupted_step_ids=before["interruption_marked"],
                requires_manual_review=True,
            )

        if not before["running"] and before["status"] != "executing":
            return self._decision(
                before,
                "no_recovery_needed",
                "No interrupted execution was detected. State was not changed.",
            )

        try:
            recovered_state = self.state_store.recover_interrupted(task_id)
            after = self._snapshot(recovered_state)

            if after["task_id"] != task_id:
                raise RecoveryManagerError(
                    "Recovery returned a different task_id."
                )

        except Exception as exc:
            return RecoveryDecision(
                task_id=task_id,
                source_revision=before["revision"],
                decision="recovery_blocked",
                reason=(
                    f"Recovery operation failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
                interrupted_step_ids=before["running"],
                completed_step_ids=before["completed"],
                requires_manual_review=True,
                automatic_resume_allowed=False,
            )

        interrupted = tuple(dict.fromkeys(
            before["running"] + after["interruption_marked"]
        ))

        if (
            after["execution_status"] != _RECOVERY_EXECUTION_STATUS
            and not after["interruption_marked"]
            and after["status"] != "blocked"
            and after["status"] != before["status"]
        ):
            return self._decision(
                after,
                "recovery_blocked",
                "Recovery returned an unexpected task state.",
                interrupted_step_ids=interrupted,
                requires_manual_review=True,
            )

        if not interrupted and after["status"] != "blocked":
            return self._decision(
                after,
                "recovery_blocked",
                "Recovery did not produce a recognizable interruption marker.",
                requires_manual_review=True,
            )

        return self._decision(
            after,
            "manual_review_required",
            "Interrupted state has been persisted. Tool outcomes remain "
            "uncertain and must be checked before any retry or continuation.",
            interrupted_step_ids=interrupted,
            requires_manual_review=True,
        )
