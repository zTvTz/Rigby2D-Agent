"""Validate model tool calls against the current retrieval allowlist."""

import json
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator, SchemaError, ValidationError


class ToolValidationError(Exception):
    """Raised when a model-generated tool call is not authorized or valid."""


class ToolValidator:
    """Validate tool names and arguments against retrieved MCP tool schemas."""

    def __init__(self, retrieval: Mapping[str, Any]):
        if not isinstance(retrieval, Mapping):
            raise TypeError("retrieval must be a mapping.")

        selected = retrieval.get("selected")

        if not isinstance(selected, list) or not selected:
            raise ToolValidationError(
                "retrieval.selected must be a non-empty list."
            )

        self._tools = {}

        for item in selected:
            if not isinstance(item, Mapping):
                raise ToolValidationError(
                    "Every selected tool definition must be a mapping."
                )

            name = item.get("name")

            if not isinstance(name, str) or not name.strip():
                raise ToolValidationError(
                    "A selected tool has an invalid name."
                )

            name = name.strip()

            if name in self._tools:
                raise ToolValidationError(
                    f"Duplicate tool in allowlist: {name}"
                )

            schema = item.get("inputSchema")

            if not isinstance(schema, Mapping):
                raise ToolValidationError(
                    f"Tool '{name}' has no valid inputSchema mapping."
                )

            schema = dict(schema)

            schema_type = schema.get("type")

            if schema_type != "object":
                raise ToolValidationError(
                    f"Tool '{name}' inputSchema root type must be 'object'."
                )

            try:
                Draft202012Validator.check_schema(schema)
            except SchemaError as exc:
                raise ToolValidationError(
                    f"Tool '{name}' has an invalid JSON Schema: {exc.message}"
                ) from exc

            self._tools[name] = {
                "name": name,
                "description": item.get("description", ""),
                "schema": schema,
                "validator": Draft202012Validator(schema),
            }

        if not self._tools:
            raise ToolValidationError("The tool allowlist is empty.")

    @property
    def allowed_tool_names(self) -> tuple[str, ...]:
        """Return the names authorized for this task."""
        return tuple(self._tools)

    def validate(self, tool_name: str, arguments: Mapping[str, Any]) -> bool:
        """Validate authorization, JSON compatibility, and the full schema."""

        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolValidationError("Tool name must be a non-empty string.")

        tool_name = tool_name.strip()

        tool = self._tools.get(tool_name)

        if tool is None:
            raise ToolValidationError(
                f"Tool '{tool_name}' is not in the current task allowlist."
            )

        if not isinstance(arguments, Mapping):
            raise ToolValidationError(
                f"Arguments for '{tool_name}' must be a JSON object."
            )

        arguments = dict(arguments)

        try:
            json.dumps(
                arguments,
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ToolValidationError(
                f"Arguments for '{tool_name}' are not JSON-compatible: {exc}"
            ) from exc

        errors = sorted(
            tool["validator"].iter_errors(arguments),
            key=lambda error: (
                tuple(str(part) for part in error.absolute_path),
                error.message,
            ),
        )

        if errors:
            error = errors[0]
            location = "$"

            for part in error.absolute_path:
                if isinstance(part, int):
                    location += f"[{part}]"
                else:
                    location += f"[{part!r}]"

            raise ToolValidationError(
                f"Invalid arguments for '{tool_name}' at {location}: "
                f"{error.message}"
            )

        return True

    def validate_call(self, tool_call: Any) -> bool:
        """Validate a normalized ToolCall without depending on its class."""

        name = getattr(tool_call, "name", None)
        arguments = getattr(tool_call, "arguments", None)

        return self.validate(name, arguments)