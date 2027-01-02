"""Multi-round execution loop for Rigby2D MCP tools."""

import json
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

from rigby2d_agent.openai_compatible import ToolArgumentsParseError
from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ToolSpec,
)
from rigby2d_agent.tool_permissions import is_tool_permitted
from rigby2d_agent.mcp_runtime import MCPRuntime, MCPRuntimeError
from rigby2d_agent.tool_validator import (
    ToolValidationError,
    ToolValidator,
)
from .model_escalation import (MODEL_ESCALATION_TOOL_NAME, ModelEscalationRequest, model_escalation_tool_spec)
from .model_escalation_session import ModelEscalationSession
from .tool_result_store import ToolResultStore


_RESULT_READ_TOOL = ToolSpec(
    name="read_tool_result",
    description=(
        "Read a previously stored MCP result by artifact_id. "
        "Use path to select only the fields needed; numeric path segments "
        "select array elements. Arrays are paginated with offset and limit. "
        "Each read is bounded by max_bytes. All reads share a cumulative "
        "per-step byte budget. If a read is rejected, narrow the path "
        "or request a smaller page; no partial data is returned. "
        "When has_more is true, continue "
        "from the returned next_offset. If an array item exceeds the byte "
        "budget, read its required nested fields using its numeric index. "
        "Do not treat partial reads as complete results. This does not "
        "execute an MCP operation."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "artifact_id": {"type": "string"},
            "path": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            "max_bytes": {"type": "integer", "minimum": 256, "maximum": 8192},
        },
        "required": ["artifact_id"],
        "additionalProperties": False,
    },
)


class ToolExecutionError(Exception):
    """Raised when the execution loop receives an invalid response."""


class ToolResultPersistenceError(ToolExecutionError):
    """MCP tool completed, but its result could not be persisted."""


class ToolPermissionError(ToolExecutionError):
    """Raised when a tool is blocked by the execution permission policy."""


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Final state of one execution-loop run."""

    status: str
    final_message: str | None
    messages: tuple[LLMMessage, ...]
    rounds: int
    tool_calls: int
    tool_calls_succeeded: int
    tool_calls_failed: int
    finish_reason: str | None = None
    artifact_manifests: tuple[Mapping[str, Any], ...] = ()
    artifact_reads: tuple[Mapping[str, Any], ...] = ()
    artifact_read_failures: tuple[Mapping[str, Any], ...] = ()
    artifact_read_events: tuple[Mapping[str, Any], ...] = ()

    @property
    def acceptance_required(self) -> bool:
        """Task-level verification is performed by a separate component."""
        return self.status == "model_completed"


class ToolExecutionLoop:
    """Run model responses and authorized MCP tools in sequential rounds."""

    def __init__(
        self,
        llm_client,
        mcp_runtime,
        retrieval: Mapping[str, Any],
        *,
        max_rounds: int = 8,
        max_tool_calls: int = 32,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        allow_project_edits: bool = False,
        allow_destructive_actions: bool = False,
        event_callback: Callable[..., Any] | None = None,
        escalation_session: ModelEscalationSession | None = None,
        task_id: str | None = None,
        escalation_before_accept: Callable[[ModelEscalationRequest, str], None] | None = None,
        tool_result_store: ToolResultStore | None = None,
        step_id: str | None = None,
        max_artifact_read_bytes: int = 16384,
    ):
        if not callable(getattr(llm_client, "complete", None)):
            raise TypeError("llm_client must implement complete().")

        if not callable(getattr(mcp_runtime, "call_tool", None)):
            raise TypeError("mcp_runtime must implement call_tool().")

        if not callable(getattr(mcp_runtime, "get_tool", None)):
            raise TypeError("mcp_runtime must implement get_tool().")

        if not isinstance(allow_project_edits, bool):
            raise TypeError("allow_project_edits must be a bool.")

        if not isinstance(allow_destructive_actions, bool):
            raise TypeError("allow_destructive_actions must be a bool.")

        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
            raise TypeError("max_rounds must be an integer.")

        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int):
            raise TypeError("max_tool_calls must be an integer.")

        if max_rounds <= 0:
            raise ValueError("max_rounds must be positive.")

        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive.")

        if (
            isinstance(max_artifact_read_bytes, bool)
            or not isinstance(max_artifact_read_bytes, int)
        ):
            raise TypeError("max_artifact_read_bytes must be an integer.")
        if max_artifact_read_bytes <= 0:
            raise ValueError("max_artifact_read_bytes must be positive.")

        self.llm_client = llm_client
        self.mcp_runtime = mcp_runtime
        self.validator = ToolValidator(retrieval)

        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls
        self.max_artifact_read_bytes = max_artifact_read_bytes
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.allow_project_edits = allow_project_edits
        self.allow_destructive_actions = allow_destructive_actions
        if event_callback is not None and not callable(event_callback):
            raise TypeError("event_callback must be callable.")
        self.event_callback = event_callback
        if escalation_session is not None and not (callable(getattr(escalation_session, 'complete', None)) and callable(getattr(escalation_session, 'request_escalation', None)) and isinstance(getattr(escalation_session, 'escalated', None), bool)):
            raise TypeError('escalation_session must be a ModelEscalationSession or None.')
        if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
            raise ValueError('task_id must be a non-empty string or None.')
        if escalation_before_accept is not None and not callable(escalation_before_accept):
            raise TypeError("escalation_before_accept must be callable or None.")
        self.escalation_session = escalation_session
        self.task_id = task_id
        self.escalation_before_accept = escalation_before_accept
        if tool_result_store is not None:
            if not callable(getattr(tool_result_store, "put", None)):
                raise TypeError("tool_result_store.put is required.")
            if not callable(getattr(tool_result_store, "read", None)):
                raise TypeError("tool_result_store.read is required.")
            if not self.task_id or not step_id:
                raise ValueError(
                    "tool_result_store requires task_id and step_id."
                )
        self.tool_result_store = tool_result_store
        self.step_id = step_id
        self._artifact_manifests = []
        self._artifact_reads = []
        self._artifact_read_failures = []
        self._artifact_read_events = []
        self._artifact_read_bytes = 0

        self.tools = tuple(
            ToolSpec(
                name=item["name"],
                description=item.get("description", ""),
                input_schema=item["inputSchema"],
            )
            for item in retrieval["selected"]
        )
        self._schemas_by_name = {
            item.name: item.input_schema for item in self.tools
        }

    @staticmethod
    def _permission_allowed(
        tool: Mapping[str, Any],
        *,
        allow_project_edits: bool,
        allow_destructive_actions: bool,
    ) -> bool:
        """Authorize from the trusted local tool inventory, not MCP annotations."""
        return is_tool_permitted(
            tool.get("name"),
            allow_project_edits=allow_project_edits,
            allow_destructive_actions=allow_destructive_actions,
        )

    @staticmethod
    def _fingerprint(tool_name: str, arguments: Any) -> str:
        """Build a stable key for detecting repeated failed calls."""
        try:
            encoded = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            encoded = repr(arguments)

        return f"{tool_name}:{encoded}"

    @staticmethod
    def _serialize(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        )

    @staticmethod
    def _tool_message(tool_call, payload: Mapping[str, Any]) -> LLMMessage:
        return LLMMessage(
            role="tool",
            name=tool_call.name,
            tool_call_id=tool_call.id,
            content=ToolExecutionLoop._serialize(payload),
        )

    @staticmethod
    def _error_payload(
        error_type: str,
        message: str,
        *,
        repeated: bool = False,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "error_type": error_type,
            "message": message,
            "repeated_failure_blocked": repeated,
        }

    def _record_artifact_read_failure(
        self,
        tool_call,
        error,
        *,
        repeated: bool = False,
    ) -> None:
        arguments = tool_call.arguments
        if not isinstance(arguments, Mapping):
            arguments = {}

        artifact_id = arguments.get("artifact_id")
        self._artifact_read_failures.append({
            "tool_call_id": tool_call.id,
            "artifact_id": artifact_id if isinstance(artifact_id, str) else None,
            "path": arguments.get("path", ""),
            "offset": arguments.get("offset", 0),
            "limit": arguments.get("limit", 100),
            "max_bytes": arguments.get("max_bytes", 8192),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "repeated_failure_blocked": repeated,
        })
        self._artifact_read_events.append({
            "audit_sequence": len(self._artifact_read_events) + 1,
            "event_type": "read_failure",
            "tool_call_id": tool_call.id,
            "artifact_id": artifact_id if isinstance(artifact_id, str) else None,
            "path": arguments.get("path", ""),
            "offset": arguments.get("offset", 0),
            "limit": arguments.get("limit", 100),
            "max_bytes": arguments.get("max_bytes", 8192),
            "repeated_failure_blocked": repeated,
        })

    def _artifact_reads_snapshot(self):
        records = [dict(item) for item in self._artifact_reads]
        groups = {}

        for index, record in enumerate(records):
            stored = record.get("stored_result")
            if not isinstance(stored, Mapping):
                record["collection_complete"] = None
                continue

            required = ("total", "offset", "returned", "has_more")
            present = [key in stored for key in required]

            if all(present):
                # Group all pages for the same artifact/path together.
                # A changed total must invalidate the whole collection.
                key = (
                    record.get("artifact_id"),
                    record.get("path"),
                )
                groups.setdefault(key, []).append(index)
                record["collection_complete"] = False
            elif any(present) or any(
                key in stored for key in ("next_offset", "limit")
            ):
                # Partial pagination metadata is malformed evidence.
                record["collection_complete"] = False
            else:
                # A successful non-array field read is not proof that an
                # entire collection or task-level requirement was verified.
                record["collection_complete"] = None

        for indexes in groups.values():
            pages = sorted(
                (
                    (records[index]["stored_result"], index, records[index])
                    for index in indexes
                ),
                key=lambda item: (
                    item[0].get("offset")
                    if isinstance(item[0].get("offset"), int)
                    and not isinstance(item[0].get("offset"), bool)
                    else -1
                ),
            )

            first = pages[0][0]
            total = first.get("total")
            cursor = 0
            valid = (
                isinstance(total, int)
                and not isinstance(total, bool)
                and total >= 0
            )

            for page, _, record in pages:
                offset = page.get("offset")
                returned = page.get("returned")
                has_more = page.get("has_more")
                next_offset = page.get("next_offset")
                requested_offset = record.get("offset")
                requested_limit = record.get("limit")

                if (
                    page.get("artifact_id") != record.get("artifact_id")
                    or page.get("path") != record.get("path")
                    or offset != requested_offset
                    or page.get("limit") != requested_limit
                    or not isinstance(offset, int)
                    or isinstance(offset, bool)
                    or not isinstance(returned, int)
                    or isinstance(returned, bool)
                    or returned < 0
                    or not isinstance(requested_limit, int)
                    or isinstance(requested_limit, bool)
                    or not 1 <= requested_limit <= 100
                    or returned > requested_limit
                    or offset != cursor
                    or page.get("total") != total
                    or not isinstance(page.get("total"), int)
                    or isinstance(page.get("total"), bool)
                    or not isinstance(has_more, bool)
                ):
                    valid = False
                    break

                items = page.get("items")
                serialized_bytes = page.get("serialized_bytes")
                max_bytes = record.get("max_bytes", 8192)

                try:
                    actual_serialized_bytes = (
                        len(json.dumps(
                            items,
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8"))
                        if isinstance(items, list)
                        else None
                    )
                except (TypeError, ValueError):
                    actual_serialized_bytes = None

                if (
                    not isinstance(items, list)
                    or len(items) != returned
                    or isinstance(serialized_bytes, bool)
                    or not isinstance(serialized_bytes, int)
                    or serialized_bytes != actual_serialized_bytes
                    or isinstance(max_bytes, bool)
                    or not isinstance(max_bytes, int)
                    or not 256 <= max_bytes <= 8192
                    or serialized_bytes > max_bytes
                ):
                    valid = False
                    break

                cursor = offset + returned

                if has_more:
                    if (
                        isinstance(next_offset, bool)
                        or not isinstance(next_offset, int)
                        or next_offset != cursor
                        or cursor >= total
                        or returned == 0
                    ):
                        valid = False
                        break
                elif next_offset is not None or cursor != total:
                    valid = False
                    break

            complete = valid and cursor == total
            for _, index, _ in pages:
                records[index]["collection_complete"] = complete

        return tuple(records)

    def _result(
        self,
        status: str,
        messages: list[LLMMessage],
        rounds: int,
        calls: int,
        succeeded: int,
        failed: int,
        final_message: str | None = None,
        finish_reason: str | None = None,
    ) -> ToolExecutionResult:
        return ToolExecutionResult(
            status=status,
            final_message=final_message,
            messages=tuple(messages),
            rounds=rounds,
            tool_calls=calls,
            tool_calls_succeeded=succeeded,
            tool_calls_failed=failed,
            finish_reason=finish_reason,
            artifact_manifests=tuple(
                dict(item) for item in self._artifact_manifests
            ),
            artifact_reads=self._artifact_reads_snapshot(),
            artifact_read_failures=tuple(
                dict(item) for item in self._artifact_read_failures
            ),
            artifact_read_events=tuple(
                dict(item) for item in self._artifact_read_events
            ),
        )

    async def _emit_event(
        self, event: str, tool_call, payload=None
    ) -> None:
        target = self.llm_client
        if self.escalation_session is not None:
            target = getattr(self.escalation_session, '_coordinator', target)
        observer = getattr(target, 'dialogue_observer', None)
        callback = getattr(observer, 'record_tool_event', None)
        if callable(callback):
            try:
                callback(
                    event=event,
                    task_id=self.task_id,
                    tool_call=tool_call,
                    payload=payload,
                )
            except Exception:
                pass
        if self.event_callback is None:
            return

        result = self.event_callback(event, tool_call)
        if inspect.isawaitable(result):
            await result

    async def run(
        self,
        task: str,
        system_prompt: str,
    ) -> ToolExecutionResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=task),
        ]

        self._artifact_manifests = []
        self._artifact_reads = []
        self._artifact_read_failures = []
        self._artifact_read_events = []
        self._artifact_read_bytes = 0
        rounds = 0
        calls = 0
        succeeded = 0
        failed = 0
        failed_non_read_calls = 0

        seen_ids = set()
        failed_fingerprints = set()
        escalation_attempted = False

        for _ in range(self.max_rounds):
            request_tools = self.tools
            if self.tool_result_store is not None:
                request_tools = request_tools + (_RESULT_READ_TOOL,)
            if (self.escalation_session is not None
                    and not escalation_attempted
                    and not self.escalation_session.escalated):
                request_tools = request_tools + (model_escalation_tool_spec(),)
            # Recover once from malformed or truncated tool-call JSON.
            # The failed response is never appended or dispatched.
            for parse_attempt in range(2):
                request = LLMRequest(
                    messages=tuple(messages),
                    tools=request_tools,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    phase='execution',
                    task_id=self.task_id,
                )

                try:
                    if self.escalation_session is None:
                        response = await self.llm_client.complete(request)
                    else:
                        response = await self.escalation_session.complete(request)
                except ToolArgumentsParseError as exc:
                    rounds += 1

                    if parse_attempt == 1:
                        diagnostic_parts = [
                            f"tool={getattr(exc, 'tool_name', 'unknown')}",
                            f"finish_reason={getattr(exc, 'finish_reason', None)}",
                            f"argument_length={getattr(exc, 'argument_length', None)}",
                            f"json_error_position={getattr(exc, 'json_error_position', None)}",
                        ]
                        return self._result(
                            "incomplete",
                            messages,
                            rounds,
                            calls,
                            succeeded,
                            failed,
                            "Tool-call arguments could not be parsed after one recovery attempt. "
                            + "; ".join(diagnostic_parts),
                            getattr(exc, "finish_reason", None),
                        )

                    messages.append(
                        LLMMessage(
                            role="user",
                            content=(
                                "Your previous tool-call arguments were incomplete or invalid JSON "
                                "and were not executed. Regenerate the complete tool call with "
                                "valid JSON arguments. Do not assume the previous operation ran. "
                                "Do not repeat any operation unless it is still required."
                            ),
                        )
                    )
                    continue

                rounds += 1
                break

            if not isinstance(response, LLMResponse):
                raise ToolExecutionError(
                    "LLM client must return an LLMResponse."
                )

            assistant_message = response.message

            if assistant_message.role != "assistant":
                raise ToolExecutionError(
                    "LLM response must contain an assistant message."
                )

            messages.append(assistant_message)

            # A truncated tool-call response is never dispatched.
            # A truncated final summary may be recovered only after successful
            # tool execution with no failed calls.
            if response.finish_reason == "length":
                if assistant_message.tool_calls:
                    return self._result(
                        "incomplete",
                        messages,
                        rounds,
                        calls,
                        succeeded,
                        failed,
                        assistant_message.content,
                        response.finish_reason,
                    )

                if succeeded <= 0 or failed_non_read_calls > 0:
                    return self._result(
                        "incomplete",
                        messages,
                        rounds,
                        calls,
                        succeeded,
                        failed,
                        assistant_message.content,
                        response.finish_reason,
                    )

                recovery_instruction = (
                    "Your previous final response was truncated. Complete the "
                    "task summary using only the tool results already present "
                    "in this conversation. Do not call tools, do not repeat "
                    "tool operations, and do not claim results that are not "
                    "supported by those results. Provide the complete final "
                    "answer now."
                )
                if failed > failed_non_read_calls:
                    recovery_instruction += (
                        " One or more read_tool_result attempts failed. "
                        "Use only successfully retrieved data. Explicitly "
                        "identify fields that remain unavailable or "
                        "unverified. A later successful read supersedes an "
                        "earlier failed read only for the fields it returned."
                    )

                final_message = assistant_message.content

                for recovery_attempt in range(2):
                    messages.append(
                        LLMMessage(
                            role="user",
                            content=(
                                recovery_instruction
                                if recovery_attempt == 0
                                else (
                                    "The previous recovery response was also "
                                    "truncated. Complete the final answer now, "
                                    "using only the existing conversation and "
                                    "tool results. Do not call tools."
                                )
                            ),
                        )
                    )

                    recovery_request = LLMRequest(
                        messages=tuple(messages),
                        tools=(),
                        temperature=request.temperature,
                        max_output_tokens=request.max_output_tokens,
                        response_format=request.response_format,
                        phase="execution",
                        task_id=self.task_id,
                    )

                    if self.escalation_session is None:
                        recovery_response = await self.llm_client.complete(
                            recovery_request
                        )
                    else:
                        recovery_response = (
                            await self.escalation_session.complete(
                                recovery_request
                            )
                        )

                    rounds += 1

                    if not isinstance(recovery_response, LLMResponse):
                        raise ToolExecutionError(
                            "LLM client must return an LLMResponse."
                        )

                    recovery_message = recovery_response.message

                    if recovery_message.role != "assistant":
                        raise ToolExecutionError(
                            "LLM response must contain an assistant message."
                        )

                    messages.append(recovery_message)
                    final_message = recovery_message.content

                    # Even if the model emits a tool call despite tools=(),
                    # never dispatch it during summary recovery.
                    if recovery_message.tool_calls:
                        return self._result(
                            "incomplete",
                            messages,
                            rounds,
                            calls,
                            succeeded,
                            failed,
                            final_message,
                            recovery_response.finish_reason,
                        )

                    if recovery_response.finish_reason == "length":
                        continue

                    if (
                        isinstance(final_message, str)
                        and final_message.strip()
                    ):
                        return self._result(
                            "model_completed",
                            messages,
                            rounds,
                            calls,
                            succeeded,
                            failed,
                            final_message,
                            recovery_response.finish_reason,
                        )

                    return self._result(
                        "incomplete",
                        messages,
                        rounds,
                        calls,
                        succeeded,
                        failed,
                        final_message,
                        recovery_response.finish_reason,
                    )

                return self._result(
                    "incomplete",
                    messages,
                    rounds,
                    calls,
                    succeeded,
                    failed,
                    final_message,
                    "length",
                )

            tool_calls = assistant_message.tool_calls

            if not tool_calls:
                return self._result(
                    "model_completed",
                    messages,
                    rounds,
                    calls,
                    succeeded,
                    failed,
                    assistant_message.content,
                    response.finish_reason,
                )

            current_ids = set()

            for tool_call in tool_calls:
                if tool_call.id in seen_ids or tool_call.id in current_ids:
                    raise ToolExecutionError(
                        f"Duplicate tool call ID: {tool_call.id}"
                    )
                current_ids.add(tool_call.id)

            seen_ids.update(current_ids)

            escalation_calls = [
                item for item in tool_calls
                if item.name == MODEL_ESCALATION_TOOL_NAME
            ]
            if escalation_calls:
                if self.escalation_session is None:
                    raise ToolExecutionError(
                        'Model escalation is unavailable without a task session.'
                    )
                if len(tool_calls) != 1:
                    raise ToolExecutionError(
                        'Escalation must be the only call in its response batch.'
                    )
                if escalation_attempted:
                    raise ToolExecutionError(
                        'Only one escalation request is allowed per execution loop.'
                    )
                escalation_call = escalation_calls[0]
                try:
                    escalation_request = ModelEscalationRequest.from_tool_call(
                        escalation_call
                    )
                    escalation_options = {
                        'phase': 'execution',
                        'task_id': self.task_id,
                    }
                    if self.escalation_before_accept is not None:
                        escalation_options['before_accept'] = self.escalation_before_accept
                    accepted = self.escalation_session.request_escalation(
                        escalation_request,
                        **escalation_options,
                    )
                except Exception as exc:
                    raise ToolExecutionError(
                        f'Invalid model escalation request: {type(exc).__name__}: {exc}'
                    ) from exc
                messages.append(
                    self._tool_message(
                        escalation_call,
                        {
                            'ok': bool(accepted),
                            'status': 'accepted' if accepted else 'rejected',
                            'continue': True,
                        },
                    )
                )
                escalation_attempted = True
                continue

            for index, tool_call in enumerate(tool_calls):
                if calls >= self.max_tool_calls:
                    for remaining in tool_calls[index:]:
                        messages.append(
                            self._tool_message(
                                remaining,
                                self._error_payload(
                                    "tool_call_limit",
                                    "Maximum tool call count reached. "
                                    "This call was not executed.",
                                ),
                            )
                        )

                    return self._result(
                        "max_tool_calls",
                        messages,
                        rounds,
                        calls,
                        succeeded,
                        failed,
                    )

                calls += 1
                await self._emit_event("started", tool_call)
                fingerprint = self._fingerprint(
                    tool_call.name,
                    tool_call.arguments,
                )

                if fingerprint in failed_fingerprints:
                    if tool_call.name == "read_tool_result":
                        self._record_artifact_read_failure(
                            tool_call,
                            RuntimeError("Repeated read request was blocked."),
                            repeated=True,
                        )
                    failed += 1
                    if tool_call.name != "read_tool_result":
                        failed_non_read_calls += 1
                    await self._emit_event("failed", tool_call)
                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload(
                                "repeated_failure",
                                "The same tool and arguments have already "
                                "failed. Repeating this call is blocked. "
                                "Change the arguments or choose another "
                                "recovery strategy.",
                                repeated=True,
                            ),
                        )
                    )
                    continue

                try:
                    if tool_call.name == "read_tool_result":
                        if self.tool_result_store is None:
                            raise ToolExecutionError(
                                "Stored-result retrieval is unavailable."
                            )
                        arguments = tool_call.arguments
                        if not isinstance(arguments, Mapping):
                            raise ToolExecutionError(
                                "read_tool_result arguments must be an object."
                            )
                        arguments = dict(arguments)
                        artifact_id = arguments.get("artifact_id")
                        if not isinstance(artifact_id, str) or not artifact_id:
                            raise ToolExecutionError(
                                "read_tool_result requires artifact_id."
                            )
                        read_path = arguments.get("path", "")
                        read_offset = arguments.get("offset", 0)
                        read_limit = arguments.get("limit", 100)
                        read_max_bytes = arguments.get("max_bytes", 8192)

                        stored_result = self.tool_result_store.read(
                            self.task_id,
                            artifact_id,
                            path=read_path,
                            offset=read_offset,
                            limit=read_limit,
                            max_bytes=read_max_bytes,
                        )

                        payload = {
                            "ok": True,
                            "stored_result": stored_result,
                        }
                        read_payload_bytes = len(
                            self._serialize(payload).encode("utf-8")
                        )
                        remaining_bytes = (
                            self.max_artifact_read_bytes
                            - self._artifact_read_bytes
                        )
                        if read_payload_bytes > remaining_bytes:
                            raise ToolExecutionError(
                                "Step artifact-read byte budget exceeded: "
                                "requested {} bytes; {} bytes remain. "
                                "No data was returned. Narrow the field "
                                "path or request a smaller page.".format(
                                    read_payload_bytes,
                                    remaining_bytes,
                                )
                            )
                        self._artifact_read_bytes += read_payload_bytes

                        self._artifact_reads.append({
                            "tool_call_id": tool_call.id,
                            "artifact_id": artifact_id,
                            "path": read_path,
                            "offset": read_offset,
                            "limit": read_limit,
                            "max_bytes": read_max_bytes,
                            "stored_result": (
                                dict(stored_result)
                                if isinstance(stored_result, Mapping)
                                else {"value": stored_result}
                            ),
                        })
                        self._artifact_read_events.append({
                            "audit_sequence": len(self._artifact_read_events) + 1,
                            "event_type": "read_success",
                            "tool_call_id": tool_call.id,
                            "artifact_id": artifact_id,
                            "path": read_path,
                            "offset": read_offset,
                            "limit": read_limit,
                            "max_bytes": read_max_bytes,
                        })

                    else:
                        self.validator.validate_call(tool_call)

                        # Use the authoritative current runtime definition.
                        try:
                            runtime_tool = self.mcp_runtime.get_tool(tool_call.name)
                        except Exception as exc:
                            raise ToolPermissionError(
                                f"Unable to verify permissions for {tool_call.name!r}: "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc

                        if not isinstance(runtime_tool, Mapping):
                            raise ToolPermissionError("Runtime tool definition is not a mapping.")
                        if runtime_tool.get("name") != tool_call.name:
                            raise ToolPermissionError("Runtime tool definition name mismatch.")

                        expected_schema = self._schemas_by_name.get(tool_call.name)
                        runtime_schema = runtime_tool.get("inputSchema")
                        if (
                            not isinstance(expected_schema, Mapping)
                            or not isinstance(runtime_schema, Mapping)
                            or runtime_schema != expected_schema
                        ):
                            raise ToolExecutionError(
                                f"Runtime schema missing or drift detected for "
                                f"{tool_call.name!r}; tool execution was blocked."
                            )

                        if not self._permission_allowed(
                            runtime_tool,
                            allow_project_edits=self.allow_project_edits,
                            allow_destructive_actions=self.allow_destructive_actions,
                        ):
                            raise ToolPermissionError(
                                f"Permission denied for tool {tool_call.name!r}: "
                                "tool is not trusted by the local permission policy or required permissions are disabled."
                            )

                        if isinstance(self.mcp_runtime, MCPRuntime):
                            result = await self.mcp_runtime.call_tool(
                                tool_call.name,
                                dict(tool_call.arguments),
                                expected_schema=expected_schema,
                            )
                        else:
                            result = await self.mcp_runtime.call_tool(
                                tool_call.name,
                                dict(tool_call.arguments),
                            )

                        if not isinstance(result, Mapping):
                            raise ToolExecutionError(
                                "MCP call_tool() must return a mapping."
                            )

                        if result.get("isError"):
                            raise MCPRuntimeError(
                                self._serialize(result)
                            )

                        if self.tool_result_store is not None:
                            try:
                                manifest = self.tool_result_store.put(
                                    task_id=self.task_id,
                                    step_id=self.step_id,
                                    tool_call_id=tool_call.id,
                                    tool_name=tool_call.name,
                                    result=result,
                                )
                            except Exception as exc:
                                raise ToolResultPersistenceError(
                                    f"MCP tool {tool_call.name!r} "
                                    f"(call_id={tool_call.id!r}) completed, "
                                    f"but result persistence failed: "
                                    f"{type(exc).__name__}: {exc}"
                                ) from exc

                            self._artifact_manifests.append(manifest)
                            payload = {
                                "ok": True,
                                "stored_result": manifest,
                                "retrieval_tool": "read_tool_result",
                                "retrieval_hint": (
                                    "The complete original result is saved; it has not been "
                                    "truncated. Retrieve only the fields needed "
                                    "using read_tool_result. For arrays, inspect "
                                    "total, has_more and next_offset; when "
                                    "has_more is true, continue from exactly "
                                    "next_offset. If one array item exceeds the "
                                    "byte budget, use its numeric index in path "
                                    "to read smaller nested fields. Do not assume "
                                    "an unread portion, failed read, or partial "
                                    "page is complete. Do not invent missing "
                                    "values; report incomplete evidence when "
                                    "required data cannot be retrieved."
                                ),
                            }
                        else:
                            payload = {
                                "ok": True,
                                "result": result,
                            }

                    messages.append(
                        self._tool_message(tool_call, payload)
                    )
                    succeeded += 1

                except ToolResultPersistenceError:
                    # The MCP operation may already have succeeded.
                    # Do not classify it as a normal tool failure or retry it.
                    raise

                except ToolPermissionError as exc:
                    if tool_call.name == "read_tool_result":
                        self._record_artifact_read_failure(tool_call, exc)
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    if tool_call.name != "read_tool_result":
                        failed_non_read_calls += 1
                    await self._emit_event("failed", tool_call)
                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload("permission_denied", str(exc)),
                        )
                    )

                except ToolValidationError as exc:
                    if tool_call.name == "read_tool_result":
                        self._record_artifact_read_failure(tool_call, exc)
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    if tool_call.name != "read_tool_result":
                        failed_non_read_calls += 1
                    await self._emit_event("failed", tool_call)

                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload(
                                "validation_error",
                                str(exc),
                            ),
                        )
                    )

                except Exception as exc:
                    if tool_call.name == "read_tool_result":
                        self._record_artifact_read_failure(tool_call, exc)
                    failed_fingerprints.add(fingerprint)
                    failed += 1
                    if tool_call.name != "read_tool_result":
                        failed_non_read_calls += 1
                    await self._emit_event("failed", tool_call)

                    error_type = (
                        "mcp_error"
                        if isinstance(exc, MCPRuntimeError)
                        else "execution_error"
                    )

                    messages.append(
                        self._tool_message(
                            tool_call,
                            self._error_payload(
                                error_type,
                                f"{type(exc).__name__}: {exc}",
                            ),
                        )
                    )

                else:
                    await self._emit_event(
                        "succeeded", tool_call, payload=payload
                    )

        return self._result(
            "max_rounds",
            messages,
            rounds,
            calls,
            succeeded,
            failed,
        )