
"""Bounded, in-memory orchestration for Rigby2D agent execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .task_understanding import TaskDefinition
from .dynamic_planner import ExecutionPlan
from .tool_execution_loop import ToolExecutionLoop
from .task_state import TaskStateStore


class ExecutionControllerError(RuntimeError):
    """Raised for invalid controller configuration or input."""


class NoToolsRetrievedError(ExecutionControllerError):
    """Raised when retrieval produces no executable tools."""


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
        allow_project_edits: bool = False,
        allow_destructive_actions: bool = False,
        temperature: float | None = 0.1,
        max_output_tokens: int | None = 1800,
        execution_loop_factory: Callable[..., Any] | None = None,
        task_state_store: TaskStateStore | None = None,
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
        self.allow_project_edits = allow_project_edits
        self.allow_destructive_actions = allow_destructive_actions
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.execution_loop_factory = execution_loop_factory or ToolExecutionLoop

        if task_state_store is not None:
            for method_name in (
                "create",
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

    def _retrieval_query(self, task, step) -> str:
        # A descriptive query helps the current keyword/profile retriever.
        return "\n".join((
            f"Task goal: {task.goal}",
            f"Step objective: {step.objective}",
            "Expected outputs: " + "; ".join(step.expected_outputs),
            "Verification criteria: " + "; ".join(step.verification_criteria),
        ))

    def _make_loop(self, retrieval, event_callback=None):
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

        # Do not alter legacy factory calls when persistence is disabled.
        if event_callback is not None:
            options["event_callback"] = event_callback

        return self.execution_loop_factory(**options)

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

        try:
            if isinstance(task, TaskDefinition):
                definition = task
            elif isinstance(task, str) and task.strip():
                if self.task_understanding is None:
                    raise ExecutionControllerError(
                        "A TaskUnderstanding instance is required for string tasks."
                    )
                definition = await self.task_understanding.understand(task)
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

            plan = await self.dynamic_planner.plan(definition)
            if not isinstance(plan, ExecutionPlan):
                raise ExecutionControllerError(
                    "DynamicPlanner.plan did not return ExecutionPlan."
                )
            if plan.task_goal != definition.goal:
                raise ExecutionControllerError("Initial plan goal does not match task.")
            self._plan_dict(plan)

            state_revision = None
            persisted = False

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

            def make_report(*args, **kwargs):
                nonlocal state_revision

                report = make_report(*args, **kwargs)

                if not persisted:
                    return report

                target = {
                    "needs_review": "needs_review",
                    "blocked": "blocked",
                    "failed": "failed",
                }.get(report.status)

                if target is not None:
                    current = self.task_state_store.transition_task(
                        task_id,
                        target,
                        execution_status=report.execution_status,
                        expected_revision=state_revision,
                    )
                    state_revision = current.revision

                return report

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

                    available_tools = self.mcp_runtime.list_tools()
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
                            state = self.task_state_store.record_step_progress(
                                task_id,
                                step.step_id,
                                event,
                                expected_revision=state_revision,
                            )
                            state_revision = state.revision

                    loop = self._make_loop(
                        retrieval,
                        event_callback=event_callback,
                    )
                    completed_context = [
                        {
                            "step_id": item["step_id"],
                            "objective": item["objective"],
                            "final_message": item["final_message"],
                        }
                        for item in reports
                        if item["status"] == "completed"
                    ]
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
                    })
                    total_tool_calls += result.tool_calls

                    # A model's final text alone is not execution evidence.
                    step_ok = (
                        result.status == "model_completed"
                        and result.tool_calls_succeeded > 0
                        and result.tool_calls_failed == 0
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
                except Exception as exc:
                    if persisted:
                        try:
                            latest = self.task_state_store.load(task_id)
                            current_step = next(
                                item for item in latest.steps
                                if item["step_id"] == step.step_id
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

                feedback = (
                    f"Step {step.step_id} failed. "
                    f"Objective: {step.objective}. "
                    f"Observed result: {step_record.get('error') or step_record.get('final_message')}. "
                    "Do not assume the step succeeded. Propose a revised plan."
                )
                current_state = {
                    "completed_step_ids": sorted(completed),
                    "failed_step_id": step.step_id,
                    "failed_step_objective": step.objective,
                    "step_reports": reports[-12:],
                    "remaining_step_ids": [
                        item.step_id for item in plan.steps
                        if item.step_id not in completed
                    ],
                }
                try:
                    new_plan = await self.dynamic_planner.replan(
                        definition,
                        plan,
                        feedback,
                        current_state=current_state,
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
                        animation_name=animation_name,
                    )
                    if not isinstance(verification, Mapping):
                        warnings.append("TaskVerifier returned a non-mapping result.")
                        verification = None
                except Exception as exc:
                    warnings.append(
                        f"Task verification failed: {type(exc).__name__}: {exc}"
                    )

            warnings.append(
                "Task-level acceptance remains unverified: the current "
                "TaskVerifier does not enforce TaskDefinition.acceptance_criteria."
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
