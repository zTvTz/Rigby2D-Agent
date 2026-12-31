"""Local llama.cpp server provider."""

import asyncio
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rigby2d_agent.llm_client import LLMRequest, LLMResponse
from rigby2d_agent.local_model_provider import (
    LocalModelConfig,
    LocalModelProvider,
)
from rigby2d_agent.openai_compatible import OpenAICompatibleClient


class LlamaCppProvider:
    """LLMClient implementation backed by llama-server."""

    def __init__(self, config: LocalModelConfig | None = None):
        self._config = config or LocalModelConfig()

        if not isinstance(self._config, LocalModelConfig):
            raise TypeError("config must be a LocalModelConfig.")

        self._client = OpenAICompatibleClient(
            provider="llama.cpp",
            api_model_id=self._config.model_id,
            canonical_model_id=self._config.model_id,
            api_key=self._config.api_key,
            base_url=self._config.base_url,
            timeout=self._config.timeout,
        )

    @property
    def config(self) -> LocalModelConfig:
        return self._config

    @staticmethod
    def _decode_json(raw: bytes, endpoint: str) -> dict[str, Any]:
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"llama-server returned invalid JSON from {endpoint}."
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"llama-server response from {endpoint} must be an object."
            )

        return data

    def _server_root(self) -> str:
        parsed = urlsplit(self._config.base_url)
        path = parsed.path.rstrip("/")

        if path.endswith("/v1"):
            path = path[:-3]

        return urlunsplit(
            (parsed.scheme, parsed.netloc, path, "", "")
        ).rstrip("/")

    def _get_sync(self, url: str) -> dict[str, Any]:
        headers = {"Accept": "application/json"}

        if self._config.api_key is not None:
            headers["Authorization"] = (
                f"Bearer {self._config.api_key}"
            )

        request = urllib.request.Request(
            url=url,
            headers=headers,
            method="GET",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self._config.timeout,
            ) as response:
                raw = response.read()

        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = str(exc)

            raise RuntimeError(
                f"llama-server HTTP {exc.code}: {detail[:1000]}"
            ) from exc

        except urllib.error.URLError as exc:
            reason = exc.reason

            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise TimeoutError(
                    f"llama-server request timed out: {reason}"
                ) from exc

            raise ConnectionError(
                f"Cannot connect to llama-server: {reason}"
            ) from exc

        except socket.timeout as exc:
            raise TimeoutError(
                "llama-server request timed out."
            ) from exc

        return self._decode_json(raw, url)

    def _health_check_sync(self) -> bool:
        url = f"{self._server_root()}/health"
        request = urllib.request.Request(
            url=url,
            headers={"Accept": "application/json"},
            method="GET",
        )

        if self._config.api_key is not None:
            request.add_header(
                "Authorization",
                f"Bearer {self._config.api_key}",
            )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self._config.timeout,
            ) as response:
                if response.status != 200:
                    return False

                data = self._decode_json(response.read(), url)
                return data.get("status") == "ok"

        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                return False
            return False

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
        ):
            return False

    async def health_check(self) -> bool:
        return await asyncio.to_thread(self._health_check_sync)

    def _model_info_sync(self) -> Mapping[str, object]:
        url = f"{self._config.base_url}/models"
        data = self._get_sync(url)

        models = data.get("data")
        if not isinstance(models, list):
            raise ValueError(
                "llama-server /v1/models response has no data list."
            )

        # Normalize runtime capabilities without changing the raw response.
        # n_ctx is the active server context, not n_ctx_train.
        first_model = models[0] if models else {}
        if not isinstance(first_model, dict):
            first_model = {}

        meta = first_model.get("meta", {})
        if not isinstance(meta, dict):
            meta = {}

        def positive_int(value):
            if isinstance(value, bool):
                return None
            try:
                parsed = int(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return parsed if parsed > 0 else None

        context_tokens = positive_int(meta.get("n_ctx"))
        training_context_tokens = positive_int(meta.get("n_ctx_train"))

        normalized = dict(data)
        normalized["model_id"] = first_model.get("id")
        normalized["context_tokens"] = context_tokens
        normalized["training_context_tokens"] = training_context_tokens
        normalized["max_output_tokens"] = context_tokens
        normalized["capabilities_source"] = "llama_cpp_v1_models"
        return normalized

    async def model_info(self) -> Mapping[str, object]:
        return await asyncio.to_thread(self._model_info_sync)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        return await self._client.complete(request)


__all__ = [
    "LocalModelConfig",
    "LocalModelProvider",
    "LlamaCppProvider",
]