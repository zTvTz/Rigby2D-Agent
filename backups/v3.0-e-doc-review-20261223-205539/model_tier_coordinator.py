"""Coordinate model requests across local and cloud model tiers."""

from __future__ import annotations
import inspect
import threading

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from rigby2d_agent.llm_client import LLMClient, LLMRequest, LLMResponse
from rigby2d_agent.model_router import (
    ModelProviderError,
    ModelRouter,
)


class ModelTier(Enum):
    """Supported model execution tiers."""

    LOCAL = "local"
    CLOUD = "cloud"


class ModelUsagePolicy(Enum):
    """Runtime policy controlling which model tiers may serve requests."""

    LOCAL_ONLY = "local_only"
    CLOUD_ONLY = "cloud_only"
    AUTO = "auto"


class ModelTierError(RuntimeError):
    """Base exception for model-tier coordination errors."""


class ModelTierConfigurationError(ModelTierError):
    """Raised when the configured model tiers cannot serve a request."""


class ModelTierUnavailableError(ModelTierError):
    """Raised when no permitted tier is available after a retryable failure."""

    def __init__(
        self,
        message: str,
        *,
        cause: BaseException | None = None,
    ):
        super().__init__(message)
        self.cause = cause


@dataclass(frozen=True, slots=True)
class ModelTierEndpoint:
    """An immutable client configuration for one model tier."""

    tier: ModelTier
    model_id: str
    client: LLMClient
    provider: str | None = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.tier, ModelTier):
            raise TypeError("tier must be a ModelTier.")

        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        object.__setattr__(self, "model_id", self.model_id.strip())

        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool.")

        if not isinstance(self.client, LLMClient):
            raise TypeError("client must implement the LLMClient protocol.")

        if self.provider is not None:
            if not isinstance(self.provider, str) or not self.provider.strip():
                raise ValueError("provider must be a non-empty string or None.")
            object.__setattr__(self, "provider", self.provider.strip())

        if self.tier is ModelTier.LOCAL:
            if self.provider is None:
                raise ValueError("A LOCAL endpoint requires an explicit provider.")

            if isinstance(self.client, ModelRouter):
                raise TypeError(
                    "A LOCAL endpoint must use a direct LLMClient, not ModelRouter."
                )

        if self.tier is ModelTier.CLOUD:
            if not isinstance(self.client, ModelRouter):
                raise TypeError("A CLOUD endpoint must use ModelRouter.")

            if self.client.model_id != self.model_id:
                raise ValueError(
                    "CLOUD endpoint model_id must match ModelRouter.model_id."
                )


@dataclass(frozen=True, slots=True)
class ModelTierEvent:
    """Immutable audit event emitted for one tier attempt."""

    tier: ModelTier
    model_id: str
    provider: str | None
    outcome: str
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tier, ModelTier):
            raise TypeError("tier must be a ModelTier.")

        if not isinstance(self.model_id, str):
            raise TypeError("model_id must be a string.")
        model_id = self.model_id.strip()
        if not model_id:
            raise ValueError("model_id must not be empty.")
        object.__setattr__(self, "model_id", model_id)

        if self.provider is not None:
            if not isinstance(self.provider, str):
                raise TypeError("provider must be a string or None.")
            provider = self.provider.strip()
            if not provider:
                raise ValueError("provider must not be empty.")
            object.__setattr__(self, "provider", provider)

        if not isinstance(self.outcome, str):
            raise TypeError("outcome must be a string.")
        if self.outcome not in {"success", "failure"}:
            raise ValueError("outcome must be 'success' or 'failure'.")

        if self.fallback_reason is not None:
            if not isinstance(self.fallback_reason, str):
                raise TypeError("fallback_reason must be a string or None.")
            fallback_reason = self.fallback_reason.strip()
            if not fallback_reason:
                raise ValueError("fallback_reason must not be empty.")
            object.__setattr__(self, "fallback_reason", fallback_reason)


EventCallback = Callable[[ModelTierEvent], None]


class ModelTierCoordinator:
    """Local-first LLM client with controlled cloud fallback.

    Same-model endpoint retries belong to ModelRouter.
    Cross-model tier fallback belongs to this coordinator.

    This initial implementation uses local-first behavior. Runtime usage
    policy switching is introduced in the subsequent policy phase.
    """

    def __init__(
        self,
        local: ModelTierEndpoint | None = None,
        cloud: ModelTierEndpoint | None = None,
        *,
        event_callback: EventCallback | None = None,
        usage_policy: ModelUsagePolicy = ModelUsagePolicy.AUTO,
    ):
        if local is not None:
            if not isinstance(local, ModelTierEndpoint):
                raise TypeError("local must be a ModelTierEndpoint or None.")
            if local.tier is not ModelTier.LOCAL:
                raise ValueError("local endpoint must have tier LOCAL.")

        if cloud is not None:
            if not isinstance(cloud, ModelTierEndpoint):
                raise TypeError("cloud must be a ModelTierEndpoint or None.")
            if cloud.tier is not ModelTier.CLOUD:
                raise ValueError("cloud endpoint must have tier CLOUD.")

        if event_callback is not None and not callable(event_callback):
            raise TypeError("event_callback must be callable or None.")

        if event_callback is not None and (
            inspect.iscoroutinefunction(event_callback)
            or inspect.iscoroutinefunction(
                getattr(event_callback, "__call__", None)
            )
        ):
            raise TypeError("event_callback must be synchronous.")

        if not isinstance(usage_policy, ModelUsagePolicy):
            raise TypeError("usage_policy must be a ModelUsagePolicy."
            )

        self._local = local
        self._cloud = cloud
        self._event_callback = event_callback
        self._policy_lock = threading.Lock()
        self._usage_policy = usage_policy

    @property
    def local_endpoint(self) -> ModelTierEndpoint | None:
        return self._local

    @property
    def cloud_endpoint(self) -> ModelTierEndpoint | None:
        return self._cloud

    @property
    def usage_policy(self) -> ModelUsagePolicy:
        """Return the current usage policy."""
        with self._policy_lock:
            return self._usage_policy

    def set_usage_policy(self, policy: ModelUsagePolicy) -> None:
        """Atomically change the policy for requests not yet started."""
        if not isinstance(policy, ModelUsagePolicy):
            raise TypeError("policy must be a ModelUsagePolicy.")

        with self._policy_lock:
            self._usage_policy = policy

    def _get_policy_snapshot(self) -> ModelUsagePolicy:
        """Read one policy snapshot without holding the lock over I/O."""
        with self._policy_lock:
            return self._usage_policy

    def _emit(self, event: ModelTierEvent) -> None:
        """Emit a synchronous audit event without affecting model semantics."""
        if self._event_callback is None:
            return

        try:
            result = self._event_callback(event)
            if inspect.isawaitable(result):
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                raise TypeError(
                    "event_callback must be synchronous and return None."
                )
        except Exception:
            # Audit callback failures must not alter model-call outcomes.
            return

    async def _call_cloud(
        self,
        request: LLMRequest,
        *,
        fallback_reason: str | None,
    ) -> LLMResponse:
        endpoint = self._cloud

        if endpoint is None or not endpoint.enabled:
            raise ModelTierConfigurationError(
                "Cloud tier is not configured or is disabled."
            )

        try:
            response = await endpoint.client.complete(request)

            if not isinstance(response, LLMResponse):
                raise TypeError("Cloud client returned a non-LLMResponse value.")

        except Exception:
            self._emit(
                ModelTierEvent(
                    tier=ModelTier.CLOUD,
                    model_id=endpoint.model_id,
                    provider=endpoint.provider,
                    outcome="failure",
                    fallback_reason=fallback_reason,
                )
            )
            raise

        self._emit(
            ModelTierEvent(
                tier=ModelTier.CLOUD,
                model_id=endpoint.model_id,
                provider=endpoint.provider,
                outcome="success",
                fallback_reason=fallback_reason,
            )
        )
        return response

    async def complete(self, request: LLMRequest) -> LLMResponse:
        # Snapshot exactly once. Never hold the policy lock across an await.
        policy = self._get_policy_snapshot()

        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        local = self._local
        cloud = self._cloud

        if policy is ModelUsagePolicy.LOCAL_ONLY:
            if local is None or not local.enabled:
                raise ModelTierConfigurationError(
                    "LOCAL_ONLY requires an enabled local tier."
                )

        elif policy is ModelUsagePolicy.CLOUD_ONLY:
            if cloud is None or not cloud.enabled:
                raise ModelTierConfigurationError(
                    "CLOUD_ONLY requires an enabled cloud tier."
                )
            return await self._call_cloud(
                request,
                fallback_reason=None,
            )

        elif policy is ModelUsagePolicy.AUTO:
            if local is None or not local.enabled:
                if cloud is None or not cloud.enabled:
                    raise ModelTierConfigurationError(
                        "AUTO requires at least one enabled model tier."
                    )
                return await self._call_cloud(
                    request,
                    fallback_reason="local_tier_unavailable",
                )

        else:
            raise ModelTierConfigurationError(
                "Unsupported model usage policy."
            )

        try:
            response = await local.client.complete(request)

            if not isinstance(response, LLMResponse):
                raise TypeError("Local client returned a non-LLMResponse value.")

        except ModelProviderError as exc:
            identity_matches = (
                exc.provider == local.provider
                and exc.model_id == local.model_id
            )

            if not identity_matches or not exc.retryable:
                self._emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    )
                )
                raise

            fallback_reason = (
                f"local_retryable_provider_error:{exc.status_code}"
            )

            if policy is ModelUsagePolicy.LOCAL_ONLY:
                self._emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    )
                )
                raise

            self._emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                    fallback_reason=fallback_reason,
                )
            )

            if cloud is None or not cloud.enabled:
                raise ModelTierUnavailableError(
                    "Local tier failed with a retryable provider error, "
                    "but cloud fallback is unavailable.",
                    cause=exc,
                ) from exc

            return await self._call_cloud(
                request,
                fallback_reason=fallback_reason,
            )

        except (TimeoutError, ConnectionError) as exc:
            fallback_reason = f"local_network_failure:{type(exc).__name__}"

            if policy is ModelUsagePolicy.LOCAL_ONLY:
                self._emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    )
                )
                raise

            self._emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                    fallback_reason=fallback_reason,
                )
            )

            if cloud is None or not cloud.enabled:
                raise ModelTierUnavailableError(
                    "Local tier failed with a retryable network error, "
                    "but cloud fallback is unavailable.",
                    cause=exc,
                ) from exc

            return await self._call_cloud(
                request,
                fallback_reason=fallback_reason,
            )

        except Exception:
            self._emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                )
            )
            raise

        self._emit(
            ModelTierEvent(
                tier=ModelTier.LOCAL,
                model_id=local.model_id,
                provider=local.provider,
                outcome="success",
            )
        )
        return response
