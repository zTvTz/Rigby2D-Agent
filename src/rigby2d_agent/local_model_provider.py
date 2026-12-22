"""Contracts for local LLM providers."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from rigby2d_agent.llm_client import (
    LLMClient,
)


@dataclass(frozen=True, slots=True)
class LocalModelConfig:
    """Configuration shared by local model providers."""

    base_url: str = "http://127.0.0.1:8080/v1"
    model_id: str = "local-model"
    timeout: float = 120.0
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if (
            not isinstance(self.timeout, (int, float))
            or isinstance(self.timeout, bool)
        ):
            raise TypeError("timeout must be a number.")

        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")

        if self.api_key is not None:
            if not isinstance(self.api_key, str) or not self.api_key.strip():
                raise ValueError("api_key must be None or a non-empty string.")

        normalized_url = self.base_url.strip().rstrip("/")
        parsed = urlsplit(normalized_url)

        if parsed.scheme not in {"http", "https"}:
            raise ValueError("base_url must use HTTP or HTTPS.")

        if not parsed.hostname:
            raise ValueError("base_url must contain a hostname.")

        if parsed.username or parsed.password:
            raise ValueError("Credentials must not be embedded in base_url.")

        if parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain a query or fragment.")

        object.__setattr__(self, "base_url", normalized_url)
        object.__setattr__(self, "model_id", self.model_id.strip())
        object.__setattr__(self, "timeout", float(self.timeout))

        if self.api_key is not None:
            object.__setattr__(self, "api_key", self.api_key.strip())


@runtime_checkable
class LocalModelProvider(LLMClient, Protocol):
    """Extended LLM client contract for a local inference server."""

    @property
    def config(self) -> LocalModelConfig:
        """Return the provider configuration."""
        ...

    async def health_check(self) -> bool:
        """Return whether the local inference server is reachable."""
        ...

    async def model_info(self) -> Mapping[str, object]:
        """Return model/server information when supported."""
        ...