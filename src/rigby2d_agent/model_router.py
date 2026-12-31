"""Model routing with strict model-identity-preserving failover."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rigby2d_agent.llm_client import (
    LLMClient,
    LLMRequest,
    LLMResponse,
)


class ModelRouterError(RuntimeError):
    """Raised when model routing cannot produce a valid response.

    retryable indicates whether an outer model-tier coordinator may
    safely attempt another model tier.
    cause preserves the underlying failure.
    """

    def __init__(
        self,
        message: str,
        attempts: Sequence[str] = (),
        *,
        retryable: bool = False,
        cause: BaseException | None = None,
    ):
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be bool.")
        if cause is not None and not isinstance(cause, BaseException):
            raise TypeError("cause must be an exception or None.")

        super().__init__(message)
        self.attempts = tuple(attempts)
        self.retryable = retryable
        self.cause = cause


class ModelProviderError(RuntimeError):
    """Normalized provider error used by provider adapters."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model_id: str,
        status_code: int | None = None,
        retryable: bool | None = None,
    ):
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if status_code is not None:
            if (
                not isinstance(status_code, int)
                or isinstance(status_code, bool)
                or not 100 <= status_code <= 599
            ):
                raise ValueError("status_code must be an HTTP status code.")

        if retryable is not None and not isinstance(retryable, bool):
            raise TypeError("retryable must be bool or None.")

        super().__init__(message)

        self.provider = provider.strip()
        self.model_id = model_id.strip()
        self.status_code = status_code

        if retryable is None:
            self.retryable = (
                status_code in {408, 425, 429}
                or (
                    status_code is not None
                    and 500 <= status_code <= 599
                )
            )
        else:
            self.retryable = retryable


@dataclass(frozen=True, slots=True)
class ModelEndpoint:
    """One provider endpoint configured for a canonical model identity."""

    provider: str
    model_id: str
    client: LLMClient
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if not callable(getattr(self.client, "complete", None)):
            raise TypeError("client must implement complete(request).")

        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool.")


class ModelRouter:
    """Route requests across providers without changing model identity.

    Failover is permitted only when:
    - The endpoint is enabled.
    - Its model_id exactly matches the primary model_id.
    - The preceding failure is explicitly retryable.
    """

    def __init__(
        self,
        primary: ModelEndpoint,
        fallbacks: Sequence[ModelEndpoint] = (),
        *,
        request_timeout: float | None = 120.0,
    ):
        if not isinstance(primary, ModelEndpoint):
            raise TypeError("primary must be a ModelEndpoint.")

        if isinstance(fallbacks, (str, bytes)) or not isinstance(
            fallbacks, Sequence
        ):
            raise TypeError("fallbacks must be a sequence of ModelEndpoint.")

        if request_timeout is not None:
            if (
                not isinstance(request_timeout, (int, float))
                or isinstance(request_timeout, bool)
                or request_timeout <= 0
            ):
                raise ValueError("request_timeout must be positive or None.")

        endpoints = (primary, *fallbacks)

        if not all(isinstance(item, ModelEndpoint) for item in endpoints):
            raise TypeError("Every endpoint must be a ModelEndpoint.")

        canonical_model_id = primary.model_id
        providers = set()

        for endpoint in endpoints:
            if endpoint.model_id != canonical_model_id:
                raise ValueError(
                    "All endpoints must use the exact same model_id. "
                    f"Expected {canonical_model_id!r}, "
                    f"received {endpoint.model_id!r} "
                    f"from {endpoint.provider!r}."
                )

            if endpoint.provider in providers:
                raise ValueError(
                    f"Provider {endpoint.provider!r} is configured more than once."
                )

            providers.add(endpoint.provider)

        self.model_id = canonical_model_id
        self.endpoints = tuple(
            endpoint for endpoint in endpoints if endpoint.enabled
        )
        self.request_timeout = (
            float(request_timeout)
            if request_timeout is not None
            else None
        )

        if not self.endpoints:
            raise ValueError("At least one enabled endpoint is required.")

    @staticmethod
    def _attempt_description(endpoint: ModelEndpoint, error: Exception) -> str:
        status = getattr(error, "status_code", None)
        suffix = f", HTTP {status}" if status is not None else ""

        return (
            f"{endpoint.provider} ({endpoint.model_id}): "
            f"{type(error).__name__}{suffix}"
        )

    async def _call_endpoint(
        self,
        endpoint: ModelEndpoint,
        request: LLMRequest,
    ) -> LLMResponse:
        operation = endpoint.client.complete(request)

        if self.request_timeout is None:
            response = await operation
        else:
            response = await asyncio.wait_for(
                operation,
                timeout=self.request_timeout,
            )

        if not isinstance(response, LLMResponse):
            raise TypeError(
                f"Provider {endpoint.provider!r} returned "
                "a value that is not LLMResponse."
            )

        return response

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        attempts = []
        last_error: BaseException | None = None

        for index, endpoint in enumerate(self.endpoints):
            try:
                return await self._call_endpoint(endpoint, request)

            except ModelProviderError as exc:
                if (
                    exc.provider != endpoint.provider
                    or exc.model_id != endpoint.model_id
                ):
                    raise ModelRouterError(
                        "Provider error identity does not match "
                        f"the configured endpoint {endpoint.provider!r}.",
                        retryable=False,
                        cause=exc,
                    ) from exc

                last_error = exc
                attempts.append(
                    self._attempt_description(endpoint, exc)
                )

                if not exc.retryable:
                    raise ModelRouterError(
                        "Non-retryable provider error; failover stopped. "
                        + attempts[-1],
                        attempts,
                        retryable=False,
                        cause=exc,
                    ) from exc

            except (TimeoutError, ConnectionError) as exc:
                last_error = exc
                attempts.append(
                    self._attempt_description(endpoint, exc)
                )

            except Exception:
                # Authentication, request validation, programming errors,
                # and malformed responses must not trigger blind failover.
                raise

            if index == len(self.endpoints) - 1:
                break

        raise ModelRouterError(
            "All configured endpoints for model "
            f"{self.model_id!r} failed. "
            + "; ".join(attempts),
            attempts,
            retryable=True,
            cause=last_error,
        )
