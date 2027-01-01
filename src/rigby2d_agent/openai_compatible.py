"""OpenAI-compatible asynchronous chat completion adapter."""

import asyncio
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from rigby2d_agent.llm_client import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ToolCall,
)
from rigby2d_agent.model_router import ModelProviderError


class ToolArgumentsParseError(ValueError):
    """Tool arguments could not be decoded; includes safe parse diagnostics."""

    def __init__(
        self,
        *,
        tool_name: str,
        finish_reason: str | None,
        argument_length: int,
        json_error_position: int,
    ):
        self.tool_name = tool_name
        self.finish_reason = finish_reason
        self.argument_length = argument_length
        self.json_error_position = json_error_position
        super().__init__(
            f"Invalid JSON arguments for tool {tool_name!r} "
            f"(finish_reason={finish_reason!r}, "
            f"argument_length={argument_length}, "
            f"json_error_position={json_error_position})."
        )


class OpenAICompatibleClient:
    """Adapter for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        *,
        provider: str,
        api_model_id: str,
        canonical_model_id: str,
        api_key: str | None,
        base_url: str,
        timeout: float = 120.0,
    ):
        values = {
            "provider": provider,
            "api_model_id": api_model_id,
            "canonical_model_id": canonical_model_id,
            "base_url": base_url,
        }

        for name, value in values.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if api_key is not None:
            if not isinstance(api_key, str) or not api_key.strip():
                raise ValueError(
                    "api_key must be None or a non-empty string."
                )

        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise TypeError("timeout must be a number.")

        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        self.provider = provider.strip()
        self.api_model_id = api_model_id.strip()
        self.canonical_model_id = canonical_model_id.strip()
        self.api_key = api_key.strip() if api_key is not None else None
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    @staticmethod
    def _serialize_message(message: LLMMessage) -> dict[str, Any]:
        result = {"role": message.role}

        if message.content is not None:
            result["content"] = message.content

        if message.name is not None:
            result["name"] = message.name

        if message.tool_call_id is not None:
            result["tool_call_id"] = message.tool_call_id

        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": item.id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": json.dumps(
                            dict(item.arguments),
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ),
                    },
                }
                for item in message.tool_calls
            ]

        return result

    @staticmethod
    def _serialize_tool(tool) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": dict(tool.input_schema),
            },
        }

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload = {
            "model": self.api_model_id,
            "messages": [
                self._serialize_message(message)
                for message in request.messages
            ],
        }

        if request.tools:
            payload["tools"] = [
                self._serialize_tool(tool)
                for tool in request.tools
            ]

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_output_tokens is not None:
            payload["max_tokens"] = request.max_output_tokens

        if request.response_format is not None:
            payload["response_format"] = dict(request.response_format)

        return payload

    def _provider_error(
        self,
        message: str,
        status_code: int,
    ) -> ModelProviderError:
        return ModelProviderError(
            message,
            provider=self.provider,
            model_id=self.canonical_model_id,
            status_code=status_code,
        )

    def _post_sync(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                raw = response.read()

        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = str(exc)

            raise self._provider_error(
                f"HTTP {exc.code}: {detail[:2000]}",
                exc.code,
            ) from exc

        except urllib.error.URLError as exc:
            reason = exc.reason

            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise TimeoutError(
                    f"{self.provider} request timed out: {reason}"
                ) from exc

            raise ConnectionError(
                f"{self.provider} connection failed: {reason}"
            ) from exc

        except socket.timeout as exc:
            raise TimeoutError(
                f"{self.provider} request timed out."
            ) from exc

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{self.provider} returned invalid JSON."
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"{self.provider} response must be a JSON object."
            )

        return data

    def _parse_response(self, data: Mapping[str, Any]) -> LLMResponse:
        choices = data.get("choices")

        if not isinstance(choices, list) or not choices:
            raise ValueError(
                f"{self.provider} response has no choices."
            )

        choice = choices[0]

        if not isinstance(choice, Mapping):
            raise ValueError("Response choice must be an object.")

        raw_message = choice.get("message")

        if not isinstance(raw_message, Mapping):
            raise ValueError("Response message must be an object.")


        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(
            finish_reason, str
        ):
            raise ValueError("finish_reason must be a string or None.")

        content = raw_message.get("content")

        if content is not None and not isinstance(content, str):
            raise ValueError(
                "Only text or null assistant content is supported."
            )


        raw_calls = raw_message.get("tool_calls", [])
        if raw_calls is None:
            raw_calls = []

        if not isinstance(raw_calls, list):
            raise ValueError("tool_calls must be a list.")

        tool_calls = []

        for raw_call in raw_calls:
            if not isinstance(raw_call, Mapping):
                raise ValueError("Tool call must be an object.")

            function = raw_call.get("function")
            if not isinstance(function, Mapping):
                raise ValueError("Tool call function must be an object.")

            call_id = raw_call.get("id")
            name = function.get("name")
            arguments = function.get("arguments")

            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError("Tool call ID is missing.")

            if not isinstance(name, str) or not name.strip():
                raise ValueError("Tool function name is missing.")

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ToolArgumentsParseError(
                        tool_name=name,
                        finish_reason=finish_reason,
                        argument_length=len(arguments),
                        json_error_position=exc.pos,
                    ) from exc

            if not isinstance(arguments, Mapping):
                raise ValueError(
                    f"Arguments for tool {name!r} must be a JSON object."
                )

            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=dict(arguments),
                )
            )

        message = LLMMessage(
            role="assistant",
            content=content,
            tool_calls=tuple(tool_calls),
        )

        usage = data.get("usage")
        if usage is not None and not isinstance(usage, Mapping):
            usage = None

        return LLMResponse(
            message=message,
            finish_reason=finish_reason,
            usage=dict(usage) if usage is not None else None,
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        payload = self._build_payload(request)
        data = await asyncio.to_thread(self._post_sync, payload)
        return self._parse_response(data)