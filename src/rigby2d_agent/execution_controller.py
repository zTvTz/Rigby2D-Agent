
"""Bounded, in-memory orchestration for Rigby2D agent execution."""

from __future__ import annotations
import asyncio

import json
import inspect
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .task_understanding import TaskDefinition
from .dynamic_planner import ExecutionPlan
from .tool_execution_loop import ToolExecutionLoop, ToolResultPersistenceError
from .task_state import TaskStateStore
from .tool_result_store import ToolResultStore
from .tool_permissions import is_tool_permitted
import threading




_RESUME_LOCKS_GUARD = threading.Lock()
_RESUME_LOCKS = {}

def _resume_lock_for(task_state_store, task_id):
    path_getter = getattr(task_state_store, "_path", None)
    if callable(path_getter):
        task_path = path_getter(task_id)
        resolver = getattr(task_path, "resolve", None)
        key = str(resolver() if callable(resolver) else task_path)
    else:
        key = f"{id(task_state_store)}:{task_id}"
    with _RESUME_LOCKS_GUARD:
        lock = _RESUME_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _RESUME_LOCKS[key] = lock
        return lock

class ExecutionControllerError(RuntimeError):
    """Raised for invalid controller configuration or input."""


class NoToolsRetrievedError(ExecutionControllerError):
    """Raised when retrieval produces no executable tools."""


def _build_step_verification(
    step,
    evidence,
    *,
    tool_result_store=None,
    task_id=None,
    step_id=None,
):
    """Build conservative criterion evidence and execute registered checks."""
    if not isinstance(evidence, Mapping):
        evidence = {}

    criteria = tuple(
        item for item in getattr(step, "verification_criteria", ())
        if isinstance(item, str) and item.strip()
    )

    manifests = evidence.get("artifact_manifests", [])
    if not isinstance(manifests, (list, tuple)):
        manifests = []

    artifact_ids = []
    for item in manifests:
        if isinstance(item, Mapping):
            artifact_id = item.get("artifact_id")
            if isinstance(artifact_id, str) and artifact_id:
                artifact_ids.append(artifact_id)

    succeeded = evidence.get("tool_calls_succeeded")
    if (
        isinstance(succeeded, bool)
        or not isinstance(succeeded, int)
        or succeeded < 0
    ):
        succeeded = None

    events = evidence.get("artifact_read_events", [])
    event_count = (
        len(events) if isinstance(events, (list, tuple)) else None
    )

    check_results = []
    for check in getattr(step, "verification_checks", ()):
        check_id = getattr(check, "check_id", None)
        check_type = getattr(check, "check_type", None)
        criterion_index = getattr(
            check, "acceptance_criterion_index", None
        )

        result = {
            "check_id": check_id,
            "check_type": check_type,
            "acceptance_criterion_index": criterion_index,
            "status": "failed",
            "reason": "The registered check could not be verified.",
            "artifact_id": None,
        }

        if check_type != "artifact_manifest_exists":
            result["reason"] = "Unsupported verification check."
            check_results.append(result)
            continue

        if (
            not isinstance(task_id, str)
            or not task_id
            or not isinstance(step_id, str)
            or not step_id
            or tool_result_store is None
            or not callable(getattr(tool_result_store, "manifest", None))
        ):
            result["reason"] = (
                "Task identity or manifest verification service is unavailable."
            )
            check_results.append(result)
            continue

        matching = [
            item for item in manifests
            if isinstance(item, Mapping)
            and item.get("task_id") == task_id
            and item.get("step_id") == step_id
            and isinstance(item.get("artifact_id"), str)
        ]

        verified = None
        errors = []
        for candidate in matching:
            artifact_id = candidate["artifact_id"]
            try:
                canonical = tool_result_store.manifest(
                    task_id, artifact_id
                )
                if canonical != dict(candidate):
                    errors.append(
                        "Stored manifest metadata does not match recorded evidence."
                    )
                    continue
                verified = artifact_id
                break
            except Exception as exc:
                errors.append(
                    "{}: {}".format(type(exc).__name__, exc)
                )

        if verified is not None:
            result.update({
                "status": "passed",
                "reason": (
                    "Manifest was reloaded and its result integrity "
                    "metadata was verified for this task and step."
                ),
                "artifact_id": verified,
            })
        elif not matching:
            result["reason"] = (
                "No artifact manifest is recorded for this task and step."
            )
        else:
            result["reason"] = (
                "No matching manifest passed integrity verification: "
                + "; ".join(errors[:3])
            )

        check_results.append(result)

    return {
        "status": "needs_review",
        "method": "evidence_inventory",
        "criteria": [
            {
                "criterion": criterion,
                "status": "needs_review",
                "reason": (
                    "No deterministic verifier is registered for this "
                    "natural-language criterion."
                ),
            }
            for criterion in criteria
        ],
        "checks": check_results,
        "evidence_summary": {
            "tool_calls_succeeded": succeeded,
            "artifact_ids": artifact_ids[:32],
            "artifact_read_event_count": event_count,
            "checks_passed": sum(
                item["status"] == "passed" for item in check_results
            ),
            "checks_failed": sum(
                item["status"] == "failed" for item in check_results
            ),
        },
        "reason": (
            "Registered evidence checks are reported separately. "
            "Passing an artifact manifest check does not prove a "
            "natural-language acceptance criterion."
        ),
    }


def _summarize_artifact_read_events(events):
    """Resolve failures only against later successes for the same artifact."""
    if not isinstance(events, list):
        return {"valid": False, "read_failure_count": 0,
                "resolved_count": 0, "unresolved_count": 0,
                "failures": [], "events": []}

    normalized = []
    failures = []
    for index, raw in enumerate(events):
        if not isinstance(raw, Mapping):
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}
        event = dict(raw)
        kind = event.get("event_type")
        if not isinstance(kind, str) or kind not in (
            "read_success", "read_failure"
        ):
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}
        sequence = event.get("audit_sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}
        # The durable event list is append-only and sequences start at one.
        # Gaps or a non-one starting point indicate incomplete/corrupt evidence.
        if sequence != index + 1:
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}

        # Validate the recorded read request before trusting its evidence.
        # Empty path is valid because it selects the stored root value.
        path = event.get("path")
        offset = event.get("offset")
        limit = event.get("limit")
        max_bytes = event.get("max_bytes")

        if not isinstance(path, str):
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}

        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
            or isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 256 <= max_bytes <= 8192
        ):
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}

        artifact_id = event.get("artifact_id")
        if kind == "read_success":
            if not isinstance(artifact_id, str) or not artifact_id:
                return {"valid": False, "read_failure_count": 0,
                        "resolved_count": 0, "unresolved_count": 0,
                        "failures": [], "events": []}
        elif artifact_id is not None and not isinstance(artifact_id, str):
            return {"valid": False, "read_failure_count": 0,
                    "resolved_count": 0, "unresolved_count": 0,
                    "failures": [], "events": []}

        normalized.append(event)
        if kind == "read_failure":
            failures.append({
                "event": event,
                "resolved": False,
                "resolved_by_sequence": None,
                "same_request_retried_successfully": False,
            })
        else:
            artifact_id = event.get("artifact_id")
            if not isinstance(artifact_id, str) or not artifact_id:
                continue
            for failure in failures:
                failed_event = failure["event"]
                if failure["resolved"]:
                    continue
                if failed_event.get("artifact_id") != artifact_id:
                    continue
                failure["resolved"] = True
                failure["resolved_by_sequence"] = sequence
                request_fields = ("path", "offset", "limit", "max_bytes")
                failure["same_request_retried_successfully"] = all(
                    failed_event.get(field) == event.get(field)
                    for field in request_fields
                )

    unresolved = [
        item for item in failures
        if not item["resolved"]
        or not isinstance(item["event"].get("artifact_id"), str)
        or not item["event"].get("artifact_id")
    ]
    return {
        "valid": True,
        "read_failure_count": len(failures),
        "resolved_count": len(failures) - len(unresolved),
        "unresolved_count": len(unresolved),
        "failures": failures,
        "events": normalized,
    }


def _step_failure_audit(events, cumulative_failed):
    # Reject malformed counters rather than allowing arithmetic or bool coercion.
    if (
        isinstance(cumulative_failed, bool)
        or not isinstance(cumulative_failed, int)
        or cumulative_failed < 0
    ):
        return {
            "valid": False,
            "read_failure_count": 0,
            "resolved_count": 0,
            "unresolved_count": 0,
            "failures": [],
            "events": [],
            "non_read_failures": cumulative_failed,
            "safe_to_complete": False,
        }

    # Old steps with no read events and no recorded failures remain compatible.
    # Missing event history with any recorded failure remains fail-closed.
    if events is None and cumulative_failed == 0:
        summary = {
            "valid": True,
            "read_failure_count": 0,
            "resolved_count": 0,
            "unresolved_count": 0,
            "failures": [],
            "events": [],
        }
    else:
        summary = _summarize_artifact_read_events(events)

    if not summary["valid"]:
        return {**summary, "non_read_failures": cumulative_failed,
                "safe_to_complete": False}

    read_failures = summary["read_failure_count"]
    if read_failures > cumulative_failed:
        return {**summary, "non_read_failures": cumulative_failed,
                "safe_to_complete": False}

    non_read = cumulative_failed - read_failures
    safe = non_read == 0 and summary["unresolved_count"] == 0
    return {**summary, "non_read_failures": non_read,
            "safe_to_complete": safe}


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    status: str
    execution_status: str
    task_definition: Mapping[str, Any] | None
    plan: Mapping[str, Any] | None
    steps: tuple[Mapping[str, Any], ...]
    verification: Mapping[str, Any] | None
    replans: int
    tool_calls: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    clarification_questions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "execution_status": self.execution_status,
            "task_definition": (
                dict(self.task_definition)
                if self.task_definition is not None else None
            ),
            "plan": dict(self.plan) if self.plan is not None else None,
            "steps": [dict(item) for item in self.steps],
            "verification": (
                dict(self.verification)
                if self.verification is not None else None
            ),
            "replans": self.replans,
            "tool_calls": self.tool_calls,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "clarification_questions": list(self.clarification_questions),
        }


class ExecutionController:
    """Coordinates task understanding, planning and guarded tool execution.

    The controller does not own the MCP connection and does not persist state.
    Actual tool permissions remain enforced by ToolExecutionLoop.
    """

    def __init__(
        self,
        llm_client: Any,
        mcp_runtime: Any,
        tool_retriever: Any,
        task_understanding: Any,
        dynamic_planner: Any,
        task_verifier: Any = None,
        *,
        max_steps: int = 32,
        max_replans: int = 2,
        top_k: int = 8,
        max_rounds_per_step: int = 6,
        max_tool_calls_per_step: int = 12,
        max_artifact_read_bytes_per_step: int = 16384,
        allow_project_edits: bool = False,
        allow_destructive_actions: bool = False,
        temperature: float | None = 0.1,
        max_output_tokens: int | None = 1800,
        execution_loop_factory: Callable[..., Any] | None = None,
        task_state_store: TaskStateStore | None = None,
        handoff_store: Any = None,
        tool_result_store: ToolResultStore | None = None,
    ):
        if not callable(getattr(llm_client, "complete", None)):
            raise ExecutionControllerError("llm_client.complete is required.")
        if not callable(getattr(mcp_runtime, "list_tools", None)):
            raise ExecutionControllerError("mcp_runtime.list_tools is required.")
        if not callable(getattr(mcp_runtime, "get_tool", None)):
            raise ExecutionControllerError("mcp_runtime.get_tool is required.")
        if not callable(getattr(mcp_runtime, "call_tool", None)):
            raise ExecutionControllerError("mcp_runtime.call_tool is required.")
        if not callable(getattr(tool_retriever, "retrieve", None)):
            raise ExecutionControllerError("tool_retriever.retrieve is required.")
        if not callable(getattr(dynamic_planner, "plan", None)):
            raise ExecutionControllerError("dynamic_planner.plan is required.")
        if not callable(getattr(dynamic_planner, "replan", None)):
            raise ExecutionControllerError("dynamic_planner.replan is required.")
        if task_understanding is not None and not callable(
            getattr(task_understanding, "understand", None)
        ):
            raise ExecutionControllerError(
                "task_understanding.understand is required."
            )
        for name, value in (
            ("max_steps", max_steps),
            ("max_replans", max_replans),
            ("top_k", top_k),
            ("max_rounds_per_step", max_rounds_per_step),
            ("max_tool_calls_per_step", max_tool_calls_per_step),
            ("max_artifact_read_bytes_per_step", max_artifact_read_bytes_per_step),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ExecutionControllerError(f"{name} must be a positive integer.")
        if isinstance(max_replans, bool) or not isinstance(max_replans, int):
            raise ExecutionControllerError("max_replans must be an integer.")
        if max_replans < 0:
            raise ExecutionControllerError("max_replans cannot be negative.")
        if not isinstance(allow_project_edits, bool):
            raise ExecutionControllerError("allow_project_edits must be bool.")
        if not isinstance(allow_destructive_actions, bool):
            raise ExecutionControllerError("allow_destructive_actions must be bool.")

        self.llm_client = llm_client
        self.mcp_runtime = mcp_runtime
        self.tool_retriever = tool_retriever
        self.task_understanding = task_understanding
        self.dynamic_planner = dynamic_planner
        self.task_verifier = task_verifier
        self.max_steps = max_steps
        self.max_replans = max_replans
        self.top_k = top_k
        self.max_rounds_per_step = max_rounds_per_step
        self.max_tool_calls_per_step = max_tool_calls_per_step
        self.max_artifact_read_bytes_per_step = max_artifact_read_bytes_per_step
        self.allow_project_edits = allow_project_edits
        self.allow_destructive_actions = allow_destructive_actions
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.execution_loop_factory = execution_loop_factory or ToolExecutionLoop

        if task_state_store is not None:
            for method_name in (
                "create",
                "load",
                "transition_task",
                "transition_step",
                "record_step_progress",
                "apply_replan",
            ):
                if not callable(getattr(task_state_store, method_name, None)):
                    raise ExecutionControllerError(
                        f"task_state_store.{method_name} is required."
                    )

        self.task_state_store = task_state_store
        if tool_result_store is not None:
            if not callable(getattr(tool_result_store, "put", None)):
                raise ExecutionControllerError(
                    "tool_result_store.put is required."
                )
            if not callable(getattr(tool_result_store, "read", None)):
                raise ExecutionControllerError(
                    "tool_result_store.read is required."
                )
        elif task_state_store is not None:
            tool_result_store = ToolResultStore(
                Path(task_state_store.directory).parent / "tool_results"
            )
        self.tool_result_store = tool_result_store
        if handoff_store is not None:
            if task_state_store is None:
                raise ExecutionControllerError(
                    "handoff_store requires task_state_store."
                )
            if not callable(getattr(handoff_store, 'create', None)):
                raise ExecutionControllerError(
                    'handoff_store.create is required.'
                )
            for method_name in (
                "load_if_exists",
                "claim",
                "reclaim_expired",
            ):
                if not callable(getattr(handoff_store, method_name, None)):
                    raise ExecutionControllerError(
                        f"handoff_store.{method_name} is required."
                    )
        self.handoff_store = handoff_store

    @staticmethod
    def _task_dict(task: TaskDefinition) -> dict[str, Any]:
        value = task.to_dict()
        # Ensure the task definition can safely be included in prompts/state.
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value

    @staticmethod
    def _plan_dict(plan: ExecutionPlan) -> dict[str, Any]:
        value = plan.to_dict()
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value

    @staticmethod
    def _step_signature(step: Any) -> tuple[str, str]:
        return (step.step_id, step.objective)

    @staticmethod
    def _preserves_completed(old_plan, new_plan, completed_ids):
        old_steps = {step.step_id: step for step in old_plan.steps}
        new_steps = {step.step_id: step for step in new_plan.steps}
        for step_id in completed_ids:
            if step_id not in old_steps or step_id not in new_steps:
                return False
            if old_steps[step_id].to_dict() != new_steps[step_id].to_dict():
                return False
        return True

    def _available_tools_for_retrieval(self):
        """Return only locally authorized tools as model-visible candidates."""
        tools = self.mcp_runtime.list_tools()
        return [
            tool
            for tool in tools
            if isinstance(tool, dict)
            and is_tool_permitted(
                tool.get("name"),
                allow_project_edits=self.allow_project_edits,
                allow_destructive_actions=self.allow_destructive_actions,
            )
        ]

    def _planning_tool_capabilities(self):
        """Expose a bounded summary of locally authorized tool capabilities."""
        tools = self._available_tools_for_retrieval()
        return {
            "total_available": len(tools),
            "truncated": len(tools) > 24,
            "tools": [
                {
                    "name": item.get("name", ""),
                    "description": item.get("description", ""),
                }
                for item in tools[:24]
                if isinstance(item.get("name"), str)
            ],
        }

    @staticmethod
    async def _invoke_planner(method, *args, **kwargs):
        """Pass optional context only when supported by injected planners."""
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            kwargs = {}
        else:
            accepts_kwargs = any(
                item.kind == inspect.Parameter.VAR_KEYWORD
                for item in parameters.values()
            )
            if not accepts_kwargs:
                kwargs = {
                    key: value for key, value in kwargs.items()
                    if key in parameters
                }
        return await method(*args, **kwargs)

    def _retrieval_query(self, task, step) -> str:
        # A descriptive query helps the current keyword/profile retriever.
        return "\n".join((
            f"Task goal: {task.goal}",
            f"Step objective: {step.objective}",
            "Expected outputs: " + "; ".join(step.expected_outputs),
            "Verification criteria: " + "; ".join(step.verification_criteria),
        ))

    def _create_escalation_session(self):
        factory = getattr(self.llm_client, "create_escalation_session", None)
        if not callable(factory):
            return None
        return factory()

    def _make_loop(
        self,
        retrieval,
        event_callback=None,
        *,
        escalation_session=None,
        task_id=None,
        escalation_before_accept=None,
        step_id=None,
    ):
        options = {
            "llm_client": self.llm_client,
            "mcp_runtime": self.mcp_runtime,
            "retrieval": retrieval,
            "max_rounds": self.max_rounds_per_step,
            "max_tool_calls": self.max_tool_calls_per_step,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "allow_project_edits": self.allow_project_edits,
            "allow_destructive_actions": self.allow_destructive_actions,
        }
        if task_id is not None:
            options["task_id"] = task_id
        if self.tool_result_store is not None:
            options["tool_result_store"] = self.tool_result_store
            options["step_id"] = step_id
            options["max_artifact_read_bytes"] = self.max_artifact_read_bytes_per_step
        if event_callback is not None:
            options["event_callback"] = event_callback
        if escalation_session is not None:
            options["escalation_session"] = escalation_session
            options["task_id"] = task_id
        if escalation_before_accept is not None:
            options["escalation_before_accept"] = escalation_before_accept
        return self.execution_loop_factory(**options)

    @staticmethod
    def _completed_step_context(plan, step, reports):
        """Return completed reports for the current step's dependency closure."""
        steps_by_id = {
            item.step_id: item
            for item in plan.steps
        }

        required = set()
        pending = list(step.depends_on)

        while pending:
            dependency_id = pending.pop()
            if dependency_id in required:
                continue

            dependency = steps_by_id.get(dependency_id)
            if dependency is None:
                raise ExecutionControllerError(
                    "A plan dependency is missing while building step context."
                )

            required.add(dependency_id)
            pending.extend(dependency.depends_on)

        reports_by_id = {
            item.get("step_id"): item
            for item in reports
            if isinstance(item, Mapping)
            and item.get("status") == "completed"
        }

        # Preserve plan order and the original evidence references.
        # Unrelated completed steps remain in persistent storage and can
        # still be retrieved later through read_tool_result.
        return [
            {
                "step_id": candidate.step_id,
                "objective": reports_by_id[candidate.step_id].get(
                    "objective", candidate.objective
                ),
                "final_message": reports_by_id[candidate.step_id].get(
                    "final_message", ""
                ),
                "artifact_manifests": reports_by_id[candidate.step_id].get(
                    "artifact_manifests", []
                ),
            }
            for candidate in plan.steps
            if candidate.step_id in required
            and candidate.step_id in reports_by_id
        ]

    @staticmethod
    def _step_prompt(task, plan, step, completed_reports):
        context = {
            "task": task.to_dict(),
            "plan_revision": plan.revision,
            "step": step.to_dict(),
            "completed_steps": completed_reports,
        }
        return (
            "Execute only the current plan step using the supplied tools. "
            "Do not claim an operation succeeded unless a tool result supports it. "
            "Do not invent tool names or parameters. If blocked, explain the blocker. "
            "The completed_steps context contains only completed direct "
            "and transitive dependencies of the current step. "
            "Unrelated completed steps are intentionally omitted. "
            "When saved data is needed, call read_tool_result with the corresponding "
            "artifact_id and a specific field path. Paginate arrays instead of "
            "requesting the entire result. Do not repeat an MCP operation merely "
            "to recover data that is already stored. "
            "The controller will independently review execution evidence.\n\n"
            "Current execution context:\n"
            + json.dumps(context, ensure_ascii=False, allow_nan=False)
        )

    @staticmethod
    def _report(
        status,
        execution_status,
        task,
        plan,
        steps,
        verification,
        replans,
        tool_calls,
        errors,
        warnings,
        questions=(),
    ):
        return ExecutionReport(
            status=status,
            execution_status=execution_status,
            task_definition=task.to_dict() if task is not None else None,
            plan=plan.to_dict() if plan is not None else None,
            steps=tuple(dict(item) for item in steps),
            verification=verification,
            replans=replans,
            tool_calls=tool_calls,
            errors=tuple(errors),
            warnings=tuple(warnings),
            clarification_questions=tuple(questions),
        )


    def _restore_resume_handoff(
        self,
        *,
        task_id,
        plan,
        state,
        state_steps,
        escalation_session,
    ):
        """Load and claim at most one active handoff after resume authorization."""
        if self.handoff_store is None:
            return None

        candidates = []
        for step in plan.steps:
            record = self.handoff_store.load_if_exists(
                task_id=task_id,
                step_id=step.step_id,
                plan_revision=plan.revision,
            )
            if record is not None and record.status in {"pending", "claimed"}:
                candidates.append((step, record))

        if not candidates:
            return None

        if len(candidates) != 1:
            raise ExecutionControllerError(
                "Multiple active escalation handoffs exist for this task; recovery is blocked."
            )

        step, record = candidates[0]
        source_revision = record.source_task_revision
        if (
            isinstance(source_revision, bool)
            or not isinstance(source_revision, int)
            or source_revision < 0
            or source_revision > state.revision
        ):
            raise ExecutionControllerError(
                "Handoff source revision is inconsistent with the persisted task."
            )

        step_state = state_steps[step.step_id]

        # A previous worker may have durably completed the TaskState step
        # but failed before terminally completing the handoff record.
        # Reconcile that split outcome without restoring a model session,
        # creating an execution loop, or replaying MCP side effects.
        if step_state.get("status") == "completed":
            evidence = step_state.get("evidence")
            if not isinstance(evidence, dict):
                raise ExecutionControllerError(
                    "Completed step has no valid persisted completion evidence."
                )

            expected_evidence = {}
            for field in (
                "tool_calls",
                "tool_calls_succeeded",
                "tool_calls_failed",
            ):
                value = step_state.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    or evidence.get(field) != value
                ):
                    raise ExecutionControllerError(
                        "Completed step evidence does not match persisted counters."
                    )
                expected_evidence[field] = value

            claim_id = uuid.uuid4().hex
            common = {
                "task_id": task_id,
                "step_id": step.step_id,
                "plan_revision": plan.revision,
                "expected_revision": record.revision,
                "claim_id": claim_id,
            }

            if record.status == "pending":
                claimed = self.handoff_store.claim(**common)
            elif record.status == "claimed":
                if (
                    record.schema_version != "1.1"
                    or record.claim_expires_at is None
                ):
                    raise ExecutionControllerError(
                        "Legacy claimed handoff requires manual intervention."
                    )
                # The store rejects an unexpired lease and atomically
                # advances the fencing token when reclaiming an expired one.
                claimed = self.handoff_store.reclaim_expired(**common)
            else:
                return None

            self.handoff_store.complete(
                task_id=claimed.task_id,
                step_id=claimed.step_id,
                plan_revision=claimed.plan_revision,
                expected_revision=claimed.revision,
                claim_id=claimed.claim_id,
                fencing_token=claimed.fencing_token,
            )
            return None

        first_incomplete = next(
            (
                item for item in plan.steps
                if state_steps[item.step_id]["status"] != "completed"
            ),
            None,
        )
        if first_incomplete is None or first_incomplete.step_id != step.step_id:
            raise ExecutionControllerError(
                "Active escalation handoff does not match the first incomplete plan step."
            )

        if escalation_session is None:
            raise ExecutionControllerError(
                "An active handoff requires a real escalation session; no claim was taken."
            )

        validator = getattr(
            escalation_session, "validate_escalation_restore", None
        )
        restorer = getattr(
            escalation_session, "restore_escalation", None
        )
        if not callable(validator) or not callable(restorer):
            raise ExecutionControllerError(
                "Escalation session does not support safe persisted-handoff recovery."
            )

        # Validate policy and cloud availability before claiming the lease.
        validator()

        # Preserve the original constructor contract. Stores used only by
        # unauthorized-resume paths need not implement lease finalization.
        for method_name in ("renew_claim", "complete"):
            if not callable(getattr(self.handoff_store, method_name, None)):
                raise ExecutionControllerError(
                    f"Active handoff store requires {method_name}()."
                )

        claim_id = uuid.uuid4().hex
        common = {
            "task_id": task_id,
            "step_id": step.step_id,
            "plan_revision": plan.revision,
            "expected_revision": record.revision,
            "claim_id": claim_id,
        }

        if record.status == "pending":
            claimed = self.handoff_store.claim(**common)
        elif record.status == "claimed":
            if record.schema_version != "1.1" or record.claim_expires_at is None:
                raise ExecutionControllerError(
                    "Legacy claimed handoff requires manual intervention."
                )
            # The store checks expiry using its own clock and performs the
            # fencing-token increment atomically. An unexpired lease fails closed.
            claimed = self.handoff_store.reclaim_expired(**common)
        else:
            return None

        # If restoration fails after claiming, leave the lease to expire.
        # Do not abandon a potentially recoverable handoff.
        restorer(
            claimed.request,
            phase=claimed.phase,
            task_id=claimed.task_id,
            request_id=claimed.handoff_id,
        )
        return claimed

    async def _run_with_handoff_lease(
        self,
        *,
        loop,
        task,
        system_prompt,
        handoff,
    ):
        """Run a resumed step while maintaining its fenced lease."""
        lease_seconds = getattr(self.handoff_store, "lease_seconds", None)
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or lease_seconds < 5
        ):
            raise ExecutionControllerError(
                "Handoff store exposes an invalid lease duration."
            )

        revision = handoff.revision
        interval = float(lease_seconds) / 3.0
        execution = asyncio.create_task(
            loop.run(task=task, system_prompt=system_prompt)
        )

        def renew():
            nonlocal revision
            updated = self.handoff_store.renew_claim(
                task_id=handoff.task_id,
                step_id=handoff.step_id,
                plan_revision=handoff.plan_revision,
                expected_revision=revision,
                claim_id=handoff.claim_id,
                fencing_token=handoff.fencing_token,
            )
            revision = updated.revision

        try:
            while True:
                done, _ = await asyncio.wait(
                    {execution},
                    timeout=interval,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if done:
                    result = execution.result()
                    # Refresh once more immediately before TaskState
                    # completion and handoff terminalization.
                    try:
                        renew()
                    except Exception as exc:
                        raise ExecutionControllerError(
                            "Final handoff lease renewal failed."
                        ) from exc
                    return result, revision

                try:
                    renew()
                except Exception as exc:
                    execution.cancel()
                    await asyncio.gather(execution, return_exceptions=True)
                    raise ExecutionControllerError(
                        "Handoff lease renewal failed; resumed execution "
                        "was cancelled and the claim was left recoverable."
                    ) from exc
        finally:
            if not execution.done():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)

    async def _resume_unlocked(
        self,
        task_id: str,
        *,
        project_path: str | None = None,
        animation_name: str | None = None,
    ) -> ExecutionReport:
        """Resume a persisted task after explicit human authorization.

        This method never re-understands or replans the task. Completed steps
        are preserved, and only persisted ready/pending steps are considered.
        """
        if self.task_state_store is None:
            raise ExecutionControllerError(
                "resume requires a configured task_state_store."
            )

        if not isinstance(task_id, str) or not task_id.strip():
            raise ExecutionControllerError("task_id must be a non-empty string.")

        state = self.task_state_store.load(task_id)

        if (
            state.status != "executing"
            or state.execution_status != "manual_resume_authorized"
        ):
            raise ExecutionControllerError(
                "Task is not in the manually authorized resume state."
            )

        # Authorization is durable audit data, not an in-memory flag.
        # Recognized audit records are parsed strictly: malformed records
        # must never be silently ignored during an interrupted-task resume.
        resume_records = []
        retry_records = {}

        resume_prefix = "manual_resume_authorization:v1:"
        retry_prefix = "manual_retry_authorization:v1:"

        for warning in state.warnings:
            if not isinstance(warning, str):
                continue

            if warning.startswith(resume_prefix):
                raw = warning[len(resume_prefix):]
                try:
                    payload = json.loads(raw)
                except (TypeError, ValueError) as exc:
                    raise ExecutionControllerError(
                        "An authorization audit record contains invalid JSON."
                    ) from exc

                required = {
                    "source_revision",
                    "reviewer_rationale",
                    "acknowledge_possible_duplicate_side_effects",
                    "authorized_step_ids",
                }
                if not isinstance(payload, dict) or set(payload) != required:
                    raise ExecutionControllerError(
                        "A task-resume authorization audit record has invalid fields."
                    )

                source_revision = payload["source_revision"]
                rationale = payload["reviewer_rationale"]
                authorized = payload["authorized_step_ids"]

                if (
                    isinstance(source_revision, bool)
                    or not isinstance(source_revision, int)
                    or source_revision < 0
                    or not isinstance(rationale, str)
                    or not rationale.strip()
                    or payload["acknowledge_possible_duplicate_side_effects"] is not True
                    or not isinstance(authorized, list)
                    or any(not isinstance(item, str) or not item.strip() for item in authorized)
                    or len(authorized) != len(set(authorized))
                ):
                    raise ExecutionControllerError(
                        "A task-resume authorization audit record is invalid."
                    )

                resume_records.append(payload)

            elif warning.startswith(retry_prefix):
                raw = warning[len(retry_prefix):]
                try:
                    payload = json.loads(raw)
                except (TypeError, ValueError) as exc:
                    raise ExecutionControllerError(
                        "An authorization audit record contains invalid JSON."
                    ) from exc

                required = {
                    "step_id",
                    "source_revision",
                    "reviewer_rationale",
                    "acknowledge_possible_duplicate_side_effects",
                }
                if not isinstance(payload, dict) or set(payload) != required:
                    raise ExecutionControllerError(
                        "A step-retry authorization audit record has invalid fields."
                    )

                source_revision = payload["source_revision"]
                rationale = payload["reviewer_rationale"]
                step_id = payload["step_id"]

                if (
                    not isinstance(step_id, str)
                    or not step_id.strip()
                    or isinstance(source_revision, bool)
                    or not isinstance(source_revision, int)
                    or source_revision < 0
                    or not isinstance(rationale, str)
                    or not rationale.strip()
                    or payload["acknowledge_possible_duplicate_side_effects"] is not True
                ):
                    raise ExecutionControllerError(
                        "A step-retry authorization audit record is invalid."
                    )

                retry_records[step_id] = payload

        if not resume_records:
            raise ExecutionControllerError(
                "Missing manual task-resume authorization audit record."
            )

        authorization = resume_records[-1]
        authorization_source_revision = authorization["source_revision"]

        if authorization_source_revision >= state.revision:
            raise ExecutionControllerError(
                "Resume authorization source revision is not earlier than the current task revision."
            )

        definition_data = state.task_definition
        plan_data = state.plan

        if not isinstance(definition_data, Mapping):
            raise ExecutionControllerError("Persisted task definition is invalid.")
        if not isinstance(plan_data, Mapping):
            raise ExecutionControllerError("Persisted execution plan is invalid.")

        definition = TaskDefinition.from_dict(dict(definition_data))
        plan = ExecutionPlan.from_dict(
            dict(plan_data),
            expected_goal=definition.goal,
            expected_acceptance_criteria=definition.acceptance_criteria,
        )

        if plan.task_goal != definition.goal:
            raise ExecutionControllerError(
                "Persisted plan goal does not match the task definition."
            )

        state_steps = {
            item["step_id"]: item
            for item in state.steps
        }
        plan_ids = [step.step_id for step in plan.steps]

        if len(plan_ids) != len(set(plan_ids)):
            raise ExecutionControllerError("Persisted plan contains duplicate step IDs.")

        if set(state_steps) != set(plan_ids):
            raise ExecutionControllerError(
                "Persisted plan steps do not match TaskState steps."
            )

        # A task-level authorization must describe exactly the steps that
        # were ready or pending when authorization was recorded.
        resumable_ids = [
            step.step_id
            for step in plan.steps
            if state_steps[step.step_id]["status"] in {"ready", "pending"}
        ]

        authorized_ids = authorization.get("authorized_step_ids")
        if (
            not isinstance(authorized_ids, list)
            or any(not isinstance(item, str) or not item.strip() for item in authorized_ids)
            or len(authorized_ids) != len(set(authorized_ids))
            or set(authorized_ids) != set(resumable_ids)
        ):
            raise ExecutionControllerError(
                "Resume authorization step list does not match persisted resumable steps."
            )

        for step in plan.steps:
            record = state_steps[step.step_id]
            status = record["status"]

            if status in {"failed", "running"}:
                raise ExecutionControllerError(
                    f"Step {step.step_id!r} still requires individual retry authorization."
                )

            if status == "ready" and any(
                marker in str(error)
                for error in record.get("error", "").splitlines()
                for marker in ("Interrupted by process shutdown",)
            ):
                retry = retry_records.get(step.step_id)
                if (
                    not isinstance(retry, dict)
                    or retry.get("step_id") != step.step_id
                    or retry.get(
                        "acknowledge_possible_duplicate_side_effects"
                    ) is not True
                    or retry.get("source_revision", authorization_source_revision)
                    >= authorization_source_revision
                    or not isinstance(retry.get("reviewer_rationale"), str)
                    or not retry["reviewer_rationale"].strip()
                ):
                    raise ExecutionControllerError(
                        f"Interrupted step {step.step_id!r} lacks valid prior retry authorization."
                    )

            if status not in {"completed", "ready", "pending"}:
                raise ExecutionControllerError(
                    f"Step {step.step_id!r} has unsupported resume status {status!r}."
                )

        # Authorization checks have completed before session creation.
        escalation_session = self._create_escalation_session()
        restored_handoff = self._restore_resume_handoff(
            task_id=task_id,
            plan=plan,
            state=state,
            state_steps=state_steps,
            escalation_session=escalation_session,
        )

        reports = []
        completed = set()
        for step in plan.steps:
            record = state_steps[step.step_id]
            if record["status"] == "completed":
                latest_state = self.task_state_store.load(task_id)
                record = next(
                    item for item in latest_state.steps
                    if item["step_id"] == step.step_id
                )
                completed.add(step.step_id)
                persisted_evidence = record.get("evidence")
                persisted_manifests = (
                    persisted_evidence.get("artifact_manifests", [])
                    if isinstance(persisted_evidence, Mapping)
                    else []
                )
                persisted_reads = (
                    persisted_evidence.get("artifact_reads", [])
                    if isinstance(persisted_evidence, Mapping)
                    else []
                )
                persisted_read_failures = (
                    persisted_evidence.get("artifact_read_failures", [])
                    if isinstance(persisted_evidence, Mapping)
                    else []
                )
                persisted_read_events = (
                    persisted_evidence.get("artifact_read_events", [])
                    if isinstance(persisted_evidence, Mapping)
                    else []
                )
                persisted_verification = (
                    persisted_evidence.get("step_verification")
                    if isinstance(persisted_evidence, Mapping)
                    else None
                )
                persisted_verification = _build_step_verification(
                    step,
                    persisted_evidence,
                    tool_result_store=self.tool_result_store,
                    task_id=task_id,
                    step_id=step.step_id,
                )

                latest_state = self.task_state_store.update_completed_step_verification(
                    task_id,
                    step.step_id,
                    persisted_verification,
                    expected_revision=latest_state.revision,
                )
                state = latest_state
                record = next(
                    item for item in latest_state.steps
                    if item["step_id"] == step.step_id
                )
                persisted_evidence = record["evidence"]

                reports.append({
                    "step_id": step.step_id,
                    "objective": step.objective,
                    "plan_revision": plan.revision,
                    "status": "completed",
                    "verification": dict(persisted_verification),
                    "tool_calls": record["tool_calls"],
                    "tool_calls_succeeded": record["tool_calls_succeeded"],
                    "tool_calls_failed": record["tool_calls_failed"],
                    "final_message": record["final_message"],
                    "evidence": record["evidence"],
                    "artifact_manifests": list(persisted_manifests),
                    "artifact_reads": list(persisted_reads),
                    "artifact_read_failures": list(persisted_read_failures),
                    "artifact_read_events": list(persisted_read_events),
                })

        errors = []
        warnings = [
            item for item in state.warnings
            if isinstance(item, str)
            and not item.startswith("manual_resume_authorization:v1:")
            and not item.startswith("manual_retry_authorization:v1:")
        ]
        verification = None
        state_revision = state.revision
        executed_steps = 0

        def make_resume_report(status, execution_status, latest_state):
            return ExecutionReport(
                status=status,
                execution_status=execution_status,
                task_definition=dict(latest_state.task_definition),
                plan=dict(latest_state.plan),
                steps=tuple(dict(item) for item in reports),
                verification=(
                    dict(verification)
                    if isinstance(verification, Mapping)
                    else None
                ),
                replans=latest_state.replans,
                tool_calls=latest_state.tool_calls,
                errors=tuple(errors),
                warnings=tuple(warnings),
                clarification_questions=tuple(
                    definition.clarification_questions
                ),
            )

        for step in plan.steps:
            latest = self.task_state_store.load(task_id)
            record = next(
                item for item in latest.steps
                if item["step_id"] == step.step_id
            )

            if record["status"] == "completed":
                continue

            if step.step_id not in resumable_ids:
                raise ExecutionControllerError(
                    f"Step {step.step_id!r} was not authorized for resume."
                )

            if not set(step.depends_on).issubset(completed):
                errors.append(
                    f"Dependencies are not completed for step {step.step_id}."
                )
                latest = self.task_state_store.transition_task(
                    task_id,
                    "blocked",
                    execution_status="resume_dependency_blocked",
                    expected_revision=latest.revision,
                )
                return make_resume_report("blocked", "resume_dependency_blocked", latest)

            if executed_steps >= self.max_steps:
                errors.append("Maximum resume step execution limit reached.")
                latest = self.task_state_store.transition_task(
                    task_id,
                    "blocked",
                    execution_status="resume_limit_reached",
                    expected_revision=latest.revision,
                )
                return make_resume_report("blocked", "resume_limit_reached", latest)

            executed_steps += 1
            step_record = {
                "step_id": step.step_id,
                "objective": step.objective,
                "plan_revision": plan.revision,
                "status": "started",
                "tool_calls": 0,
                "tool_calls_succeeded": 0,
                "tool_calls_failed": 0,
                "final_message": "",
            }

            try:
                if record["status"] == "pending":
                    latest = self.task_state_store.transition_step(
                        task_id,
                        step.step_id,
                        "ready",
                        expected_revision=latest.revision,
                    )

                latest = self.task_state_store.transition_step(
                    task_id,
                    step.step_id,
                    "running",
                    expected_revision=latest.revision,
                )
                state_revision = latest.revision

                available_tools = self._available_tools_for_retrieval()
                retrieval_query = self._retrieval_query(definition, step)
                retrieval = self.tool_retriever.retrieve(
                    retrieval_query,
                    available_tools,
                    top_k=self.top_k,
                )

                selected = retrieval.get("selected")
                if not isinstance(selected, list) or not selected:
                    raise NoToolsRetrievedError(
                        "Tool retrieval returned no usable tools."
                    )

                async def event_callback(event, tool_call):
                    nonlocal state_revision
                    audit_event = None
                    if (
                        getattr(tool_call, "name", None) == "read_tool_result"
                        and event in {"succeeded", "failed"}
                    ):
                        arguments = getattr(tool_call, "arguments", {})
                        if not isinstance(arguments, Mapping):
                            arguments = {}
                        audit_event = {
                            "event_type": (
                                "read_success" if event == "succeeded"
                                else "read_failure"
                            ),
                            "tool_call_id": getattr(tool_call, "id", None),
                            "artifact_id": arguments.get("artifact_id"),
                            "path": arguments.get("path", ""),
                            "offset": arguments.get("offset", 0),
                            "limit": arguments.get("limit", 100),
                            "max_bytes": arguments.get("max_bytes", 8192),
                        }
                    kwargs = {"expected_revision": state_revision}
                    if audit_event is not None:
                        kwargs["audit_event"] = audit_event
                    updated = self.task_state_store.record_step_progress(
                        task_id, step.step_id, event, **kwargs
                    )
                    state_revision = updated.revision

                loop = self._make_loop(
                    retrieval,
                    event_callback=event_callback,
                    escalation_session=escalation_session,
                    task_id=task_id,
                    step_id=step.step_id,
                )

                completed_context = self._completed_step_context(
                    plan, step, reports
                )

                system_prompt = self._step_prompt(
                    definition,
                    plan,
                    step,
                    completed_context,
                )

                if (
                    restored_handoff is not None
                    and restored_handoff.step_id == step.step_id
                ):
                    request = restored_handoff.request
                    handoff_context = {
                        "handoff_id": restored_handoff.handoff_id,
                        "phase": restored_handoff.phase,
                        "reason": request.reason,
                        "unresolved_problem": request.unresolved_problem,
                        "attempted_approaches": list(
                            request.attempted_approaches
                        ),
                        "remaining_objective": request.remaining_objective,
                        "context_summary": request.context_summary,
                    }
                    system_prompt += (
                        "\\n\\nPersisted model-escalation handoff context "
                        "(validated structured summary; do not repeat completed "
                        "tool calls):\\n"
                        + json.dumps(
                            handoff_context,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    )

                handoff_revision = None
                if (
                    restored_handoff is not None
                    and restored_handoff.step_id == step.step_id
                ):
                    result, handoff_revision = (
                        await self._run_with_handoff_lease(
                            loop=loop,
                            task=step.objective,
                            system_prompt=system_prompt,
                            handoff=restored_handoff,
                        )
                    )
                else:
                    result = await loop.run(
                        task=step.objective,
                        system_prompt=system_prompt,
                    )

                latest = self.task_state_store.load(task_id)
                persisted_step = next(
                    item for item in latest.steps
                    if item["step_id"] == step.step_id
                )

                cumulative_calls = persisted_step["tool_calls"]
                cumulative_succeeded = persisted_step["tool_calls_succeeded"]
                cumulative_failed = persisted_step["tool_calls_failed"]
                persisted_evidence = persisted_step.get("evidence")
                persisted_events = (
                    persisted_evidence.get("artifact_read_events")
                    if isinstance(persisted_evidence, Mapping)
                    else None
                )
                failure_audit = _step_failure_audit(
                    persisted_events, cumulative_failed
                )
                step_verification = _build_step_verification(
                    step,
                    {
                        "tool_calls_succeeded": cumulative_succeeded,
                        "artifact_manifests": (
                            persisted_evidence.get("artifact_manifests", [])
                            if isinstance(persisted_evidence, Mapping)
                            else []
                        ),
                        "artifact_read_events": persisted_events,
                    },
                    tool_result_store=self.tool_result_store,
                    task_id=task_id,
                    step_id=step.step_id,
                )
                step_record["verification"] = step_verification

                step_record.update({
                    "status": result.status,
                    "tool_calls": cumulative_calls,
                    "tool_calls_succeeded": cumulative_succeeded,
                    "tool_calls_failed": cumulative_failed,
                    "final_message": result.final_message or "",
                    "finish_reason": result.finish_reason,
                    "artifact_manifests": [
                        dict(item)
                        for item in (getattr(result, "artifact_manifests", ()) or ())
                    ],
                    "artifact_reads": [
                        dict(item)
                        for item in (getattr(result, "artifact_reads", ()) or ())
                    ],
                    "artifact_read_failures": [
                        dict(item)
                        for item in (
                            getattr(result, "artifact_read_failures", ()) or ()
                        )
                    ],
                    "artifact_read_events": list(failure_audit.get("events", [])),
                    "artifact_read_failure_audit": failure_audit,
                })

                step_ok = (
                    result.status == "model_completed"
                    and cumulative_succeeded > 0
                    and failure_audit["safe_to_complete"]
                    and bool(result.final_message)
                )

                if step_ok:
                    evidence = {
                        "tool_calls": cumulative_calls,
                        "tool_calls_succeeded": cumulative_succeeded,
                        "tool_calls_failed": cumulative_failed,
                        "artifact_manifests": [
                            dict(item)
                            for item in (getattr(result, "artifact_manifests", ()) or ())
                        ],
                        "artifact_reads": [
                            dict(item)
                            for item in (getattr(result, "artifact_reads", ()) or ())
                        ],
                        "artifact_read_failures": [
                            dict(item)
                            for item in (
                                getattr(result, "artifact_read_failures", ()) or ()
                            )
                        ],
                        "artifact_read_events": list(failure_audit.get("events", [])),
                        "artifact_read_failure_audit": failure_audit,
                        "step_verification": step_verification,
                    }
                    latest = self.task_state_store.transition_step(
                        task_id,
                        step.step_id,
                        "completed",
                        evidence=evidence,
                        final_message=result.final_message,
                        tool_calls=cumulative_calls,
                        tool_calls_succeeded=cumulative_succeeded,
                        tool_calls_failed=cumulative_failed,
                        expected_revision=latest.revision,
                    )
                    state_revision = latest.revision

                    if (
                        restored_handoff is not None
                        and restored_handoff.step_id == step.step_id
                    ):
                        self.handoff_store.complete(
                            task_id=restored_handoff.task_id,
                            step_id=restored_handoff.step_id,
                            plan_revision=restored_handoff.plan_revision,
                            expected_revision=handoff_revision,
                            claim_id=restored_handoff.claim_id,
                            fencing_token=restored_handoff.fencing_token,
                        )
                        restored_handoff = None

                    step_record["status"] = "completed"
                    completed.add(step.step_id)
                    reports.append(step_record)
                    continue

                latest = self.task_state_store.transition_step(
                    task_id,
                    step.step_id,
                    "failed",
                    error=(
                        "Resumed step did not produce sufficient successful "
                        "tool execution evidence."
                    ),
                    expected_revision=latest.revision,
                )
                state_revision = latest.revision
                step_record["status"] = "failed"
                reports.append(step_record)
                errors.append(
                    f"Resumed step {step.step_id} did not produce sufficient evidence."
                )

                latest = self.task_state_store.transition_task(
                    task_id,
                    "blocked",
                    execution_status="resume_step_failed",
                    expected_revision=latest.revision,
                )
                return make_resume_report("blocked", "resume_step_failed", latest)

            except Exception as exc:
                errors.append(
                    f"Resume step {step.step_id}: {type(exc).__name__}: {exc}"
                )
                latest = self.task_state_store.load(task_id)
                current = next(
                    item for item in latest.steps
                    if item["step_id"] == step.step_id
                )

                if current["status"] in {"ready", "running"}:
                    latest = self.task_state_store.transition_step(
                        task_id,
                        step.step_id,
                        "failed",
                        error=f"{type(exc).__name__}: {exc}",
                        expected_revision=latest.revision,
                    )

                if latest.status == "executing":
                    latest = self.task_state_store.transition_task(
                        task_id,
                        "blocked",
                        execution_status=(
                            "interrupted_recovery_required"
                            if (
                                current["status"] == "completed"
                                and restored_handoff is not None
                                and restored_handoff.step_id == step.step_id
                            )
                            else "resume_step_failed"
                        ),
                        expected_revision=latest.revision,
                    )

                step_record["status"] = "failed"
                step_record["error"] = f"{type(exc).__name__}: {exc}"
                reports.append(step_record)
                return make_resume_report("blocked", "resume_step_failed", latest)

        latest = self.task_state_store.load(task_id)

        if any(item["status"] != "completed" for item in latest.steps):
            errors.append("Resume ended with one or more incomplete steps.")
            if latest.status == "executing":
                latest = self.task_state_store.transition_task(
                    task_id,
                    "blocked",
                    execution_status="resume_incomplete",
                    expected_revision=latest.revision,
                )
            return make_resume_report("blocked", "resume_incomplete", latest)

        if self.task_verifier is not None and project_path is not None:
            try:
                verification = await self.task_verifier.verify(
                    definition.original_request,
                    project_path,
                    acceptance_criteria=definition.acceptance_criteria,
                    animation_name=animation_name,
                )
                if not isinstance(verification, Mapping):
                    warnings.append(
                        "TaskVerifier returned a non-mapping result."
                    )
                    verification = None
            except Exception as exc:
                warnings.append(
                    f"Task verification failed: {type(exc).__name__}: {exc}"
                )


        if (
            isinstance(verification, Mapping)
            and verification.get("status") == "failed"
        ):
            errors.append("Task verification explicitly failed.")
            latest = self.task_state_store.transition_task(
                task_id,
                "failed",
                execution_status="task_verification_failed",
                expected_revision=latest.revision,
            )
            return make_resume_report(
                "failed", "task_verification_failed", latest
            )

        latest = self.task_state_store.transition_task(
            task_id,
            "needs_review",
            execution_status="execution_completed",
            expected_revision=latest.revision,
        )

        return make_resume_report("needs_review", "execution_completed", latest)


    async def resume(self, task_id: str, *, project_path=None, animation_name=None):
        if self.task_state_store is None:
            raise ExecutionControllerError("TaskStateStore is required to resume a task.")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ExecutionControllerError("task_id must be a non-empty string.")
        lock = _resume_lock_for(self.task_state_store, task_id)
        if not lock.acquire(blocking=False):
            raise ExecutionControllerError("A resume operation is already active for this task.")
        try:
            return await self._resume_unlocked(
                task_id,
                project_path=project_path,
                animation_name=animation_name,
            )
        finally:
            lock.release()

    async def run(
        self,
        task: str | TaskDefinition,
        *,
        project_path: str | None = None,
        animation_name: str | None = None,
        task_id: str | None = None,
    ) -> ExecutionReport:
        errors: list[str] = []
        warnings: list[str] = []
        reports: list[dict[str, Any]] = []
        verification = None
        total_tool_calls = 0
        replans = 0
        state_revision = None
        persisted = False

        def make_report(*args, **kwargs):
            nonlocal state_revision

            report = self._report(*args, **kwargs)

            if not persisted:
                return report

            target = {
                "needs_review": "needs_review",
                "blocked": "blocked",
                "failed": "failed",
            }.get(report.status)

            if target is not None:
                current = self.task_state_store.load(task_id)

                if current.status != target:
                    current = self.task_state_store.transition_task(
                        task_id,
                        target,
                        execution_status=report.execution_status,
                        expected_revision=current.revision,
                    )

                state_revision = current.revision

            return report

        try:
            # One escalation session per run invocation.
            escalation_session = self._create_escalation_session()
            if isinstance(task, TaskDefinition):
                definition = task
            elif isinstance(task, str) and task.strip():
                if self.task_understanding is None:
                    raise ExecutionControllerError(
                        "A TaskUnderstanding instance is required for string tasks."
                    )
                if escalation_session is None:
                    definition = await self.task_understanding.understand(task)
                else:
                    definition = await self.task_understanding.understand(
                        task,
                        escalation_session=escalation_session,
                        task_id=task_id,
                    )
            else:
                raise ExecutionControllerError(
                    "task must be a non-empty string or TaskDefinition."
                )

            if not isinstance(definition, TaskDefinition):
                raise ExecutionControllerError(
                    "TaskUnderstanding did not return TaskDefinition."
                )

            self._task_dict(definition)

            if definition.clarification_required:
                return make_report(
                    "clarification_required", "not_started", definition, None,
                    reports, None, 0, 0, errors, warnings,
                    definition.clarification_questions,
                )

            if self.task_state_store is not None:
                if (
                    not isinstance(task_id, str)
                    or not task_id.strip()
                ):
                    raise ExecutionControllerError(
                        "task_id is required when TaskStateStore is enabled."
                    )

            planning_capabilities = self._planning_tool_capabilities()
            planning_kwargs = {
                'tool_capabilities': planning_capabilities,
            }
            if escalation_session is not None:
                planning_kwargs.update({
                    'escalation_session': escalation_session,
                    'task_id': task_id,
                })
            plan = await self._invoke_planner(
                self.dynamic_planner.plan,
                definition,
                **planning_kwargs,
            )
            if not isinstance(plan, ExecutionPlan):
                raise ExecutionControllerError(
                    "DynamicPlanner.plan did not return ExecutionPlan."
                )
            if plan.task_goal != definition.goal:
                raise ExecutionControllerError("Initial plan goal does not match task.")
            self._plan_dict(plan)

            if self.task_state_store is not None:
                state = self.task_state_store.create(
                    task_id,
                    task_definition=self._task_dict(definition),
                    plan=self._plan_dict(plan),
                )
                state_revision = state.revision

                state = self.task_state_store.transition_task(
                    task_id,
                    "planning",
                    execution_status="planning",
                    expected_revision=state_revision,
                )
                state_revision = state.revision

                state = self.task_state_store.transition_task(
                    task_id,
                    "executing",
                    execution_status="executing",
                    expected_revision=state_revision,
                )
                state_revision = state.revision
                persisted = True

            completed: set[str] = set()
            failed_signatures: set[tuple[str, str]] = set()
            executed_steps = 0

            while True:
                pending = [
                    step for step in plan.steps
                    if step.step_id not in completed
                ]
                if not pending:
                    break
                if executed_steps >= self.max_steps:
                    errors.append("Maximum total step execution limit reached.")
                    return make_report(
                        "blocked", "limit_reached", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )

                ready = [
                    step for step in pending
                    if set(step.depends_on).issubset(completed)
                ]
                if not ready:
                    errors.append(
                        "No executable step is ready; dependency graph is blocked."
                    )
                    return make_report(
                        "blocked", "blocked", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )

                step = ready[0]
                signature = self._step_signature(step)
                if signature in failed_signatures:
                    errors.append(
                        f"Refusing to repeat previously failed step: {step.step_id}"
                    )
                    return make_report(
                        "blocked", "blocked", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )

                executed_steps += 1
                step_record = {
                    "step_id": step.step_id,
                    "objective": step.objective,
                    "plan_revision": plan.revision,
                    "status": "started",
                    "tool_calls": 0,
                    "tool_calls_succeeded": 0,
                    "tool_calls_failed": 0,
                    "final_message": "",
                }

                try:
                    if persisted:
                        state = self.task_state_store.transition_step(
                            task_id,
                            step.step_id,
                            "ready",
                            expected_revision=state_revision,
                        )
                        state_revision = state.revision

                        state = self.task_state_store.transition_step(
                            task_id,
                            step.step_id,
                            "running",
                            expected_revision=state_revision,
                        )
                        state_revision = state.revision

                    available_tools = self._available_tools_for_retrieval()
                    retrieval_query = self._retrieval_query(definition, step)
                    retrieval = self.tool_retriever.retrieve(
                        retrieval_query,
                        available_tools,
                        top_k=self.top_k,
                    )
                    selected = retrieval.get("selected")
                    if not isinstance(selected, list) or not selected:
                        raise NoToolsRetrievedError(
                            "Tool retrieval returned no usable tools."
                        )

                    event_callback = None

                    if persisted:
                        async def event_callback(event, tool_call):
                            nonlocal state_revision
                            audit_event = None
                            if (
                                getattr(tool_call, "name", None) == "read_tool_result"
                                and event in {"succeeded", "failed"}
                            ):
                                arguments = getattr(tool_call, "arguments", {})
                                if not isinstance(arguments, Mapping):
                                    arguments = {}
                                audit_event = {
                                    "event_type": (
                                        "read_success" if event == "succeeded"
                                        else "read_failure"
                                    ),
                                    "tool_call_id": getattr(tool_call, "id", None),
                                    "artifact_id": arguments.get("artifact_id"),
                                    "path": arguments.get("path", ""),
                                    "offset": arguments.get("offset", 0),
                                    "limit": arguments.get("limit", 100),
                                    "max_bytes": arguments.get("max_bytes", 8192),
                                }
                            kwargs = {"expected_revision": state_revision}
                            if audit_event is not None:
                                kwargs["audit_event"] = audit_event
                            state = self.task_state_store.record_step_progress(
                                task_id, step.step_id, event, **kwargs
                            )
                            state_revision = state.revision

                    escalation_before_accept = None
                    if self.handoff_store is not None:
                        if not persisted:
                            raise ExecutionControllerError(
                                'Durable escalation handoff requires persisted task state.'
                            )
                        def escalation_before_accept(request, phase):
                            self.handoff_store.create(
                                task_id=task_id,
                                step_id=step.step_id,
                                plan_revision=plan.revision,
                                source_task_revision=state_revision,
                                request=request,
                                phase=phase,
                            )
                    loop = self._make_loop(
                        retrieval,
                        event_callback=event_callback,
                               escalation_session=escalation_session,
                               task_id=task_id,
                               escalation_before_accept=escalation_before_accept,
                        step_id=step.step_id,
                    )
                    completed_context = self._completed_step_context(
                        plan, step, reports
                    )
                    system_prompt = self._step_prompt(
                        definition, plan, step, completed_context
                    )
                    result = await loop.run(
                        task=step.objective,
                        system_prompt=system_prompt,
                    )
                    step_record.update({
                        "status": result.status,
                        "tool_calls": result.tool_calls,
                        "tool_calls_succeeded": result.tool_calls_succeeded,
                        "tool_calls_failed": result.tool_calls_failed,
                        "final_message": result.final_message or "",
                        "finish_reason": result.finish_reason,
                        "artifact_manifests": [
                            dict(item) for item in (getattr(result, 'artifact_manifests', ()) or ())
                        ],
                        "artifact_reads": [
                            dict(item) for item in (getattr(result, 'artifact_reads', ()) or ())
                        ],
                        "artifact_read_failures": [
                            dict(item)
                            for item in (
                                getattr(result, 'artifact_read_failures', ()) or ()
                            )
                        ],
                        "artifact_read_events": [
                            dict(item) for item in (
                                getattr(result, "artifact_read_events", ()) or ()
                            )
                        ],
                    })
                    total_tool_calls += result.tool_calls

                    if persisted:
                        audit_state = self.task_state_store.load(task_id)
                        audit_step = next(
                            item for item in audit_state.steps
                            if item["step_id"] == step.step_id
                        )
                        audit_evidence = audit_step.get("evidence")
                        read_events = (
                            audit_evidence.get("artifact_read_events")
                            if isinstance(audit_evidence, Mapping)
                            else None
                        )
                    else:
                        read_events = [
                            dict(item) for item in (
                                getattr(result, "artifact_read_events", ()) or ()
                            )
                        ]

                    failure_audit = _step_failure_audit(
                        read_events, result.tool_calls_failed
                    )
                    step_record["artifact_read_events"] = list(
                        failure_audit.get("events", [])
                    )
                    step_record["artifact_read_failure_audit"] = failure_audit
                    step_verification = _build_step_verification(
                        step,
                        {
                            "tool_calls_succeeded": result.tool_calls_succeeded,
                            "artifact_manifests": (
                                getattr(result, "artifact_manifests", ()) or ()
                            ),
                            "artifact_read_events": failure_audit.get(
                                "events", []
                            ),
                        },
                        tool_result_store=self.tool_result_store,
                        task_id=task_id,
                        step_id=step.step_id,
                    )
                    step_record["verification"] = step_verification

                    # Keep raw failure counters unchanged. A read failure is
                    # non-blocking only when a later same-artifact read succeeds.
                    step_ok = (
                        result.status == "model_completed"
                        and result.tool_calls_succeeded > 0
                        and failure_audit["safe_to_complete"]
                        and bool(result.final_message)
                    )
                    if step_ok:
                        if persisted:
                            state = self.task_state_store.transition_step(
                                task_id,
                                step.step_id,
                                "completed",
                                evidence={
                                    "tool_calls": result.tool_calls,
                                    "tool_calls_succeeded": result.tool_calls_succeeded,
                                    "tool_calls_failed": result.tool_calls_failed,
                                    "artifact_manifests": [
                                        dict(item)
                                        for item in (getattr(result, 'artifact_manifests', ()) or ())
                                    ],
                                    "artifact_reads": [
                                        dict(item)
                                        for item in (getattr(result, 'artifact_reads', ()) or ())
                                    ],
                                    "artifact_read_failures": [
                                        dict(item)
                                        for item in (
                                            getattr(result, 'artifact_read_failures', ()) or ()
                                        )
                                    ],
                                    "artifact_read_events": list(
                                        failure_audit.get("events", [])
                                    ),
                                    "artifact_read_failure_audit": failure_audit,
                                    "step_verification": step_verification,
                                },
                                final_message=result.final_message,
                                tool_calls=result.tool_calls,
                                tool_calls_succeeded=result.tool_calls_succeeded,
                                tool_calls_failed=result.tool_calls_failed,
                                expected_revision=state_revision,
                            )
                            state_revision = state.revision

                        step_record["status"] = "completed"
                        completed.add(step.step_id)
                        reports.append(step_record)
                        continue

                    if persisted:
                        state = self.task_state_store.transition_step(
                            task_id,
                            step.step_id,
                            "failed",
                            error=(
                                "Step did not produce sufficient successful "
                                "tool execution evidence."
                            ),
                            expected_revision=state_revision,
                        )
                        state_revision = state.revision

                    step_record["status"] = "failed"
                    reports.append(step_record)
                    failed_signatures.add(signature)
                    errors.append(
                        f"Step {step.step_id} did not produce sufficient "
                        "successful tool execution evidence."
                    )

                except NoToolsRetrievedError as exc:
                    if persisted:
                        state = self.task_state_store.transition_step(
                            task_id,
                            step.step_id,
                            "failed",
                            error=f"{type(exc).__name__}: {exc}",
                            expected_revision=state_revision,
                        )
                        state_revision = state.revision

                    step_record["status"] = "failed"
                    step_record["error"] = f"{type(exc).__name__}: {exc}"
                    reports.append(step_record)
                    errors.append(
                        f"Step {step.step_id}: {type(exc).__name__}: {exc}"
                    )
                    return make_report(
                        "blocked", "step_failed", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )
                except ToolResultPersistenceError as exc:
                    persistence_error = (
                        f"Step {step.step_id}: {type(exc).__name__}: {exc}. "
                        "The MCP operation may already have executed, but its "
                        "result was not persisted. The outcome is unknown. "
                        "Automatic replay and replanning are prohibited; "
                        "manual inspection is required."
                    )

                    if persisted:
                        try:
                            latest = self.task_state_store.load(task_id)
                            current_step = next(
                                item for item in latest.steps
                                if item["step_id"] == step.step_id
                            )
                            step_record["tool_calls"] = current_step["tool_calls"]
                            step_record["tool_calls_succeeded"] = (
                                current_step["tool_calls_succeeded"]
                            )
                            step_record["tool_calls_failed"] = (
                                current_step["tool_calls_failed"]
                            )
                            total_tool_calls = max(
                                total_tool_calls,
                                sum(item["tool_calls"] for item in latest.steps),
                            )

                            if current_step["status"] in {"ready", "running"}:
                                self.task_state_store.transition_step(
                                    task_id,
                                    step.step_id,
                                    "blocked",
                                    error=persistence_error,
                                    expected_revision=latest.revision,
                                )
                        except Exception as state_exc:
                            warnings.append(
                                "Could not persist blocked step state after "
                                "tool-result persistence failure: "
                                f"{type(state_exc).__name__}: {state_exc}"
                            )

                        try:
                            latest = self.task_state_store.load(task_id)
                            if latest.status == "executing":
                                self.task_state_store.transition_task(
                                    task_id,
                                    "blocked",
                                    execution_status=(
                                        "tool_result_persistence_failed_unknown_outcome"
                                    ),
                                    expected_revision=latest.revision,
                                )
                        except Exception as state_exc:
                            warnings.append(
                                "Could not persist blocked task state after "
                                "tool-result persistence failure: "
                                f"{type(state_exc).__name__}: {state_exc}"
                            )

                    step_record["status"] = "blocked"
                    step_record["error"] = persistence_error
                    reports.append(step_record)
                    errors.append(persistence_error)

                    return make_report(
                        "blocked",
                        "tool_result_persistence_failed_unknown_outcome",
                        definition,
                        plan,
                        reports,
                        verification,
                        replans,
                        total_tool_calls,
                        errors,
                        warnings,
                    )
                except Exception as exc:
                    if persisted:
                        try:
                            latest = self.task_state_store.load(task_id)
                            current_step = next(
                                item for item in latest.steps
                                if item["step_id"] == step.step_id
                            )
                            step_record["tool_calls"] = current_step["tool_calls"]
                            step_record["tool_calls_succeeded"] = (
                                current_step["tool_calls_succeeded"]
                            )
                            step_record["tool_calls_failed"] = (
                                current_step["tool_calls_failed"]
                            )
                            total_tool_calls = max(
                                total_tool_calls,
                                sum(item["tool_calls"] for item in latest.steps),
                            )
                            if current_step["status"] in {"ready", "running"}:
                                state = self.task_state_store.transition_step(
                                    task_id,
                                    step.step_id,
                                    "failed",
                                    error=f"{type(exc).__name__}: {exc}",
                                    expected_revision=latest.revision,
                                )
                                state_revision = state.revision
                        except Exception:
                            # Preserve the original exception. A still-running
                            # state is safer than fabricating a completed result.
                            pass

                    step_record["status"] = "failed"
                    step_record["error"] = f"{type(exc).__name__}: {exc}"
                    reports.append(step_record)
                    failed_signatures.add(signature)
                    errors.append(
                        f"Step {step.step_id}: {type(exc).__name__}: {exc}"
                    )

                if replans >= self.max_replans:
                    return make_report(
                        "blocked", "step_failed", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )

                observed = (
                    step_record.get("error")
                    or step_record.get("final_message")
                    or "No diagnostic result was produced."
                )
                if not isinstance(observed, str):
                    observed = str(observed)

                feedback = (
                    f"Failed step: {step.step_id}. "
                    f"Objective: {step.objective[:300]}. "
                    f"Observed evidence: {observed[:600]}. "
                    "Preserve completed work. Revise only blocked work. "
                    "Do not claim unavailable evidence was obtained."
                )
                current_state = {
                    "completed_step_ids": sorted(completed),
                    "failed_step_id": step.step_id,
                    "failed_step_objective": step.objective,
                    "step_reports": reports[-3:],
                    "remaining_step_ids": [
                        item.step_id for item in plan.steps
                        if item.step_id not in completed
                    ],
                }
                try:
                    replan_kwargs = {
                        'current_state': current_state,
                        'tool_capabilities': self._planning_tool_capabilities(),
                    }
                    if escalation_session is not None:
                        replan_kwargs.update({
                            'escalation_session': escalation_session,
                            'task_id': task_id,
                        })
                    new_plan = await self._invoke_planner(
                        self.dynamic_planner.replan,
                        definition,
                        plan,
                        feedback,
                        **replan_kwargs,
                    )
                except Exception as exc:
                    errors.append(
                        f"Replanning failed: {type(exc).__name__}: {exc}"
                    )
                    return make_report(
                        "blocked", "replanning_failed", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )

                if not isinstance(new_plan, ExecutionPlan):
                    errors.append("Replanner returned an invalid plan object.")
                    return make_report(
                        "blocked", "replanning_failed", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )
                if new_plan.task_goal != definition.goal:
                    errors.append("Replanned goal differs from the original task.")
                    return make_report(
                        "blocked", "replanning_rejected", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )
                if new_plan.revision != plan.revision + 1:
                    errors.append("Replanned revision is not sequential.")
                    return make_report(
                        "blocked", "replanning_rejected", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )
                if not self._preserves_completed(plan, new_plan, completed):
                    errors.append(
                        "Replan attempted to remove or alter a completed step."
                    )
                    return make_report(
                        "blocked", "replanning_rejected", definition, plan,
                        reports, verification, replans, total_tool_calls,
                        errors, warnings,
                    )
                self._plan_dict(new_plan)

                if persisted:
                    try:
                        state = self.task_state_store.apply_replan(
                            task_id,
                            self._plan_dict(new_plan),
                            expected_revision=state_revision,
                        )
                        state_revision = state.revision
                    except Exception as exc:
                        errors.append(
                            "Replan persistence failed; in-memory plan was not "
                            f"changed: {type(exc).__name__}: {exc}"
                        )
                        return make_report(
                            "blocked", "replanning_persistence_failed",
                            definition, plan, reports, verification,
                            replans, total_tool_calls, errors, warnings,
                        )

                # Memory is updated only after durable persistence succeeds.
                plan = new_plan
                replans += 1

            if self.task_verifier is not None and project_path is not None:
                try:
                    verification = await self.task_verifier.verify(
                        definition.original_request,
                        project_path,
                        acceptance_criteria=definition.acceptance_criteria,
                        animation_name=animation_name,
                    )
                    if not isinstance(verification, Mapping):
                        warnings.append("TaskVerifier returned a non-mapping result.")
                        verification = None
                except Exception as exc:
                    warnings.append(
                        f"Task verification failed: {type(exc).__name__}: {exc}"
                    )

            if (
                isinstance(verification, Mapping)
                and verification.get("status") == "failed"
            ):
                errors.append("Task verification explicitly failed.")
                return make_report(
                    "failed", "task_verification_failed", definition, plan,
                    reports, verification, replans, total_tool_calls,
                    errors, warnings,
                )

            return make_report(
                "needs_review", "execution_completed", definition, plan,
                reports, verification, replans, total_tool_calls,
                errors, warnings,
            )

        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            return make_report(
                "failed", "not_completed", None, None,
                reports, verification, replans, total_tool_calls,
                errors, warnings,
            )
