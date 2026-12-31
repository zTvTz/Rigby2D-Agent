"""Platform-independent LLM request and response contracts."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable


MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A normalized model-generated tool call."""

    id: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Tool call id must not be empty.")

        if not self.name.strip():
            raise ValueError("Tool call name must not be empty.")

        if not isinstance(self.arguments, Mapping):
            raise TypeError("Tool call arguments must be a mapping.")


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """A normalized conversation message."""

    role: MessageRole
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        allowed_roles = {"system", "user", "assistant", "tool"}

        if self.role not in allowed_roles:
            raise ValueError(f"Unsupported message role: {self.role}")

        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("Message content must be a string or None.")

        if self.role != "assistant" and self.tool_calls:
            raise ValueError("Only assistant messages may contain tool calls.")

        if self.role == "tool":
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("Tool messages require a tool_call_id.")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is only valid for tool messages.")

        if self.role == "assistant":
            if self.content is None and not self.tool_calls:
                raise ValueError(
                    "Assistant messages require content or tool calls."
                )


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A platform-independent tool definition."""

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tool name must not be empty.")

        if not isinstance(self.input_schema, Mapping):
            raise TypeError("Tool input_schema must be a mapping.")


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A normalized request sent to an LLM client."""

    messages: tuple[LLMMessage, ...]
    tools: tuple[ToolSpec, ...] = ()
    temperature: float | None = None
    max_output_tokens: int | None = None
    response_format: Mapping[str, Any] | None = None
    phase: str | None = None
    task_id: str | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLM request must contain at least one message.")

        if not all(isinstance(item, LLMMessage) for item in self.messages):
            raise TypeError("All messages must be LLMMessage instances.")

        if not all(isinstance(item, ToolSpec) for item in self.tools):
            raise TypeError("All tools must be ToolSpec instances.")

        tool_names = [tool.name for tool in self.tools]

        if len(tool_names) != len(set(tool_names)):
            raise ValueError("Tool names in a request must be unique.")

        if self.response_format is not None and not isinstance(self.response_format, Mapping):
            raise TypeError("response_format must be a mapping or None.")

        if self.max_output_tokens is not None:
            if self.max_output_tokens <= 0:
                raise ValueError("max_output_tokens must be positive.")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """A normalized response returned by an LLM client."""

    message: LLMMessage
    finish_reason: str | None = None
    usage: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.message, LLMMessage):
            raise TypeError("Response message must be an LLMMessage.")

        if self.message.role != "assistant":
            raise ValueError("LLM response message must have assistant role.")

        if self.usage is not None and not isinstance(self.usage, Mapping):
            raise TypeError("Response usage must be a mapping or None.")


@runtime_checkable
class LLMClient(Protocol):
    """Async interface implemented by model-provider clients."""

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Generate one response for the supplied conversation."""
        ...