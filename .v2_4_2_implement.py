from pathlib import Path
from datetime import datetime
import ast
import shutil
import sys

ROOT = Path(__file__).resolve().parent

FILES = {
    "state": ROOT / "src/rigby2d_agent/task_state.py",
    "controller": ROOT / "src/rigby2d_agent/execution_controller.py",
    "loop": ROOT / "src/rigby2d_agent/tool_execution_loop.py",
}

def read(path):
    return path.read_text(encoding="utf-8-sig")

def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one anchor, found {count}"
        )
    return source.replace(old, new, 1)

original = {key: read(path) for key, path in FILES.items()}
updated = dict(original)

# ------------------------------------------------------------
# 1. TaskStateStore: dedicated atomic tool progress API.
# Ordinary save() remains unchanged.
# ------------------------------------------------------------

state_anchor = """    def transition_task(
        self,
        task_id: str,
        new_status: str,
"""

state_method = '''    def record_step_progress(
        self,
        task_id: str,
        step_id: str,
        event: str,
        *,
        expected_revision: int,
    ) -> TaskState:
        """Atomically persist one tool-call lifecycle event.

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

'''

updated["state"] = replace_once(
    updated["state"],
    state_anchor,
    state_method + state_anchor,
    "TaskStateStore.record_step_progress insertion",
)

# ------------------------------------------------------------
# 2. ToolExecutionLoop: optional event callback.
# Existing callers remain compatible.
# ------------------------------------------------------------

loop = updated["loop"]

loop = replace_once(
    loop,
    "import json\nfrom collections.abc import Mapping\n",
    "import json\nimport inspect\nfrom collections.abc import Mapping\n",
    "ToolExecutionLoop inspect import",
)

loop = replace_once(
    loop,
    "from typing import Any\n",
    "from typing import Any, Callable\n",
    "ToolExecutionLoop Callable import",
)

loop = replace_once(
    loop,
    """        allow_project_edits: bool = False,
        allow_destructive_actions: bool = False,
    ):
""",
    """        allow_project_edits: bool = False,
        allow_destructive_actions: bool = False,
        event_callback: Callable[..., Any] | None = None,
    ):
""",
    "ToolExecutionLoop constructor signature",
)

loop = replace_once(
    loop,
    """        self.allow_project_edits = allow_project_edits
        self.allow_destructive_actions = allow_destructive_actions

        self.tools = tuple(
""",
    """        self.allow_project_edits = allow_project_edits
        self.allow_destructive_actions = allow_destructive_actions
        if event_callback is not None and not callable(event_callback):
            raise TypeError("event_callback must be callable.")
        self.event_callback = event_callback

        self.tools = tuple(
""",
    "ToolExecutionLoop callback assignment",
)

loop = replace_once(
    loop,
    """    async def run(
        self,
        task: str,
""",
    """    async def _emit_event(self, event: str, tool_call) -> None:
        if self.event_callback is None:
            return

        result = self.event_callback(event, tool_call)
        if inspect.isawaitable(result):
            await result

    async def run(
        self,
        task: str,
""",
    "ToolExecutionLoop event emitter",
)

loop = replace_once(
    loop,
    """                calls += 1
                fingerprint = self._fingerprint(
""",
    """                calls += 1
                await self._emit_event("started", tool_call)
                fingerprint = self._fingerprint(
""",
    "ToolExecutionLoop start event",
)

loop = replace_once(
    loop,
    """                    failed += 1
                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload(
                                "repeated_failure",
""",
    """                    failed += 1
                    await self._emit_event("failed", tool_call)
                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload(
                                "repeated_failure",
""",
    "ToolExecutionLoop repeated failure event",
)

loop = replace_once(
    loop,
    """                    succeeded += 1

                except ToolPermissionError as exc:
""",
    """                    succeeded += 1
                    await self._emit_event("succeeded", tool_call)

                except ToolPermissionError as exc:
""",
    "ToolExecutionLoop success event",
)

loop = replace_once(
    loop,
    """                except ToolPermissionError as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    messages.append(
""",
    """                except ToolPermissionError as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    await self._emit_event("failed", tool_call)
                    messages.append(
""",
    "ToolExecutionLoop permission failure event",
)

loop = replace_once(
    loop,
    """                except ToolValidationError as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1

                    messages.append(
""",
    """                except ToolValidationError as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    await self._emit_event("failed", tool_call)

                    messages.append(
""",
    "ToolExecutionLoop validation failure event",
)

loop = replace_once(
    loop,
    """                except Exception as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1

                    error_type = (
""",
    """                except Exception as exc:
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    await self._emit_event("failed", tool_call)

                    error_type = (
""",
    "ToolExecutionLoop execution failure event",
)

updated["loop"] = loop

# ------------------------------------------------------------
# 3. ExecutionController: optional TaskStateStore integration.
# ------------------------------------------------------------

controller = updated["controller"]

controller = replace_once(
    controller,
    "from .tool_execution_loop import ToolExecutionLoop\n",
    "from .tool_execution_loop import ToolExecutionLoop\nfrom .task_state import TaskStateStore\n",
    "ExecutionController TaskStateStore import",
)

controller = replace_once(
    controller,
    """        execution_loop_factory: Callable[..., Any] | None = None,
    ):
""",
    """        execution_loop_factory: Callable[..., Any] | None = None,
        task_state_store: TaskStateStore | None = None,
    ):
""",
    "ExecutionController constructor signature",
)

controller = replace_once(
    controller,
    """        self.execution_loop_factory = execution_loop_factory or ToolExecutionLoop

    @staticmethod
""",
    """        self.execution_loop_factory = execution_loop_factory or ToolExecutionLoop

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
""",
    "ExecutionController store assignment",
)

controller = replace_once(
    controller,
    """    def _make_loop(self, retrieval):
        return self.execution_loop_factory(
            llm_client=self.llm_client,
            mcp_runtime=self.mcp_runtime,
            retrieval=retrieval,
            max_rounds=self.max_rounds_per_step,
            max_tool_calls=self.max_tool_calls_per_step,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            allow_project_edits=self.allow_project_edits,
            allow_destructive_actions=self.allow_destructive_actions,
        )
""",
    """    def _make_loop(self, retrieval, event_callback=None):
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
""",
    "ExecutionController loop factory",
)

controller = replace_once(
    controller,
    """        animation_name: str | None = None,
    ) -> ExecutionReport:
""",
    """        animation_name: str | None = None,
        task_id: str | None = None,
    ) -> ExecutionReport:
""",
    "ExecutionController run signature",
)

controller = replace_once(
    controller,
    """            plan = await self.dynamic_planner.plan(definition)
            if not isinstance(plan, ExecutionPlan):
""",
    """            if self.task_state_store is not None:
                if (
                    not isinstance(task_id, str)
                    or not task_id.strip()
                ):
                    raise ExecutionControllerError(
                        "task_id is required when TaskStateStore is enabled."
                    )

            plan = await self.dynamic_planner.plan(definition)
            if not isinstance(plan, ExecutionPlan):
""",
    "ExecutionController persistent task ID validation",
)

controller = replace_once(
    controller,
    """            self._plan_dict(plan)

            completed: set[str] = set()
""",
    """            self._plan_dict(plan)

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

                report = self._report(*args, **kwargs)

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
""",
    "ExecutionController persistent initialization",
)

# Replace report creation only in run(), leaving the static method intact.
run_marker = "    async def run(\n"
run_index = controller.index(run_marker)
controller = (
    controller[:run_index]
    + controller[run_index:].replace("self._report(", "make_report(")
)

# Step transitions: ready -> running before retrieval or tool execution.
controller = replace_once(
    controller,
    """                try:
                    available_tools = self.mcp_runtime.list_tools()
""",
    """                try:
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
""",
    "ExecutionController step start persistence",
)

# Create a per-step async event callback and pass it only in persistent mode.
controller = replace_once(
    controller,
    """                    loop = self._make_loop(retrieval)
                    completed_context = [
""",
    """                    event_callback = None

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
""",
    "ExecutionController per-step event callback",
)

# Persist successful step evidence before updating in-memory completion.
controller = replace_once(
    controller,
    """                    if step_ok:
                        step_record["status"] = "completed"
                        completed.add(step.step_id)
""",
    """                    if step_ok:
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
""",
    "ExecutionController completed step persistence",
)

# Persist ordinary failed step before replanning.
controller = replace_once(
    controller,
    """                    step_record["status"] = "failed"
                    reports.append(step_record)
                    failed_signatures.add(signature)
""",
    """                    if persisted:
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
""",
    "ExecutionController failed step persistence",
)

# NoToolsRetrievedError branch.
controller = replace_once(
    controller,
    """                except NoToolsRetrievedError as exc:
                    step_record["status"] = "failed"
""",
    """                except NoToolsRetrievedError as exc:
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
""",
    "ExecutionController no-tools persistence",
)

# General exception branch.
controller = replace_once(
    controller,
    """                except Exception as exc:
                    step_record["status"] = "failed"
                    step_record["error"] = f"{type(exc).__name__}: {exc}"
""",
    """                except Exception as exc:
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
""",
    "ExecutionController exception persistence",
)

# Replan must be written to disk before replacing the in-memory plan.
controller = replace_once(
    controller,
    """                self._plan_dict(new_plan)
                plan = new_plan
                replans += 1
""",
    """                self._plan_dict(new_plan)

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
""",
    "ExecutionController durable replan ordering",
)

updated["controller"] = controller

# ------------------------------------------------------------
# 4. Add focused tests for the new atomic progress API.
# ------------------------------------------------------------

test_path = ROOT / "tests/test_v242_persistence.py"

test_source = '''import pytest

from rigby2d_agent.task_state import TaskStateError, TaskStateStore


def make_plan():
    return {
        "schema_version": "1.0",
        "task_goal": "Inspect project.",
        "rationale": "Initial plan.",
        "steps": [
            {
                "step_id": "inspect",
                "objective": "Inspect project files.",
                "depends_on": [],
                "expected_outputs": ["Inspection result"],
                "verification_criteria": ["Evidence is recorded"],
                "risk_notes": [],
            }
        ],
        "replan_rationale": "",
        "revision": 1,
    }


def make_store(tmp_path):
    store = TaskStateStore(tmp_path)
    state = store.create(
        "progress-test",
        task_definition={"goal": "Inspect project."},
        plan=make_plan(),
    )
    state = store.transition_task(
        "progress-test", "planning",
        execution_status="planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        "progress-test", "executing",
        execution_status="executing",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "progress-test", "inspect", "ready",
        expected_revision=state.revision,
    )
    state = store.transition_step(
        "progress-test", "inspect", "running",
        expected_revision=state.revision,
    )
    return store, state


def test_tool_progress_is_persisted_incrementally(tmp_path):
    store, state = make_store(tmp_path)

    state = store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )
    assert state.tool_calls == 1
    assert state.steps[0]["tool_calls"] == 1
    assert state.steps[0]["tool_calls_succeeded"] == 0

    state = store.record_step_progress(
        "progress-test", "inspect", "succeeded",
        expected_revision=state.revision,
    )
    assert state.tool_calls == 1
    assert state.steps[0]["tool_calls_succeeded"] == 1
    assert state.revision == 7


def test_failed_tool_progress_is_persisted(tmp_path):
    store, state = make_store(tmp_path)

    state = store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )
    state = store.record_step_progress(
        "progress-test", "inspect", "failed",
        expected_revision=state.revision,
    )

    assert state.steps[0]["tool_calls"] == 1
    assert state.steps[0]["tool_calls_failed"] == 1
    assert state.tool_calls == 1


def test_progress_rejects_stale_revision(tmp_path):
    store, state = make_store(tmp_path)

    store.record_step_progress(
        "progress-test", "inspect", "started",
        expected_revision=state.revision,
    )

    with pytest.raises(TaskStateError, match="Stale"):
        store.record_step_progress(
            "progress-test", "inspect", "succeeded",
            expected_revision=state.revision,
        )


def test_progress_cannot_resolve_without_started_call(tmp_path):
    store, state = make_store(tmp_path)

    with pytest.raises(TaskStateError, match="outstanding"):
        store.record_step_progress(
            "progress-test", "inspect", "succeeded",
            expected_revision=state.revision,
        )


def test_progress_requires_running_step(tmp_path):
    store = TaskStateStore(tmp_path)
    state = store.create(
        "progress-test",
        task_definition={"goal": "Inspect project."},
        plan=make_plan(),
    )
    state = store.transition_task(
        "progress-test", "planning",
        execution_status="planning",
        expected_revision=state.revision,
    )
    state = store.transition_task(
        "progress-test", "executing",
        execution_status="executing",
        expected_revision=state.revision,
    )

    with pytest.raises(TaskStateError, match="running step"):
        store.record_step_progress(
            "progress-test", "inspect", "started",
            expected_revision=state.revision,
        )
'''

# ------------------------------------------------------------
# 5. Pre-write validation: parse every modified Python file.
# ------------------------------------------------------------

for key, content in updated.items():
    ast.parse(content, filename=str(FILES[key]))

ast.parse(test_source, filename=str(test_path))

if test_path.exists():
    raise RuntimeError(
        f"Refusing to overwrite existing test file: {test_path}"
    )

# Verify critical implementation markers before touching disk.
required_markers = {
    "state": ["def record_step_progress(", "self._write_atomic(path, candidate)"],
    "loop": ["async def _emit_event(", 'await self._emit_event("started", tool_call)'],
    "controller": [
        "task_state_store: TaskStateStore | None = None",
        "self.task_state_store.apply_replan(",
        "event_callback=event_callback",
    ],
}

for key, markers in required_markers.items():
    for marker in markers:
        if marker not in updated[key]:
            raise RuntimeError(f"Pre-write validation failed: {key}: {marker}")

# ------------------------------------------------------------
# 6. Backup, then write all files.
# ------------------------------------------------------------

backup_root = ROOT / "backups" / (
    "v2.4.2-execution-persistence-" +
    datetime.now().strftime("%Y%m%d-%H%M%S")
)
backup_root.mkdir(parents=True, exist_ok=False)

for key, path in FILES.items():
    destination = backup_root / path.relative_to(ROOT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)

print("BACKUP CREATED:", backup_root, flush=True)

written = []

try:
    for key, path in FILES.items():
        path.write_text(updated[key], encoding="utf-8", newline="\n")
        written.append(path)

    test_path.write_text(test_source, encoding="utf-8", newline="\n")
    written.append(test_path)

except Exception:
    print("WRITE FAILURE. Restoring modified source files.", flush=True)
    for key, path in FILES.items():
        backup_file = backup_root / path.relative_to(ROOT)
        if backup_file.exists():
            shutil.copy2(backup_file, path)

    if test_path.exists():
        test_path.unlink()

    raise

# Read-back and syntax validation.
for path in written:
    content = read(path)
    ast.parse(content, filename=str(path))

print("IMPLEMENTATION WRITE PASS", flush=True)
print("BACKUP:", backup_root, flush=True)
print("MODIFIED FILES:", flush=True)
for path in written:
    print(" -", path.relative_to(ROOT), flush=True)
