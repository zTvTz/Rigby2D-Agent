"""Coordinate model requests across local and cloud model tiers."""

from __future__ import annotations
import asyncio
import inspect
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from rigby2d_agent.llm_client import LLMClient, LLMRequest, LLMResponse
from rigby2d_agent.dynamic_budget import DynamicBudgetManager, ModelCapabilities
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


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class ModelTierEvent:
    """Immutable audit event emitted for one tier attempt."""

    tier: ModelTier
    model_id: str
    provider: str | None
    outcome: str
    fallback_reason: str | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=_utc_timestamp)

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

        if not isinstance(self.request_id, str):
            raise TypeError("request_id must be a string.")
        request_id = self.request_id.strip()
        if not request_id:
            raise ValueError("request_id must not be empty.")
        object.__setattr__(self, "request_id", request_id)

        if not isinstance(self.timestamp, str):
            raise TypeError("timestamp must be a string.")
        timestamp = self.timestamp.strip()
        if not timestamp:
            raise ValueError("timestamp must not be empty.")
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be a valid ISO-8601 value.") from exc
        if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() != timedelta(0):
            raise ValueError("timestamp must use UTC.")
        object.__setattr__(self, "timestamp", timestamp)

    def to_dict(self) -> dict[str, str | None]:
        """Return the allowlisted audit representation."""
        return {
            "schema_version": "1.0",
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "tier": self.tier.value,
            "model_id": self.model_id,
            "provider": self.provider,
            "outcome": self.outcome,
            "fallback_reason": self.fallback_reason,
        }


EventCallback = Callable[[ModelTierEvent], None]


class ModelTierCoordinator:
    """Local-first LLM client with controlled cloud fallback.

    Same-model endpoint retries belong to ModelRouter.
    Cross-model tier fallback belongs to this coordinator.

    Runtime usage policy supports LOCAL_ONLY, CLOUD_ONLY, and AUTO.
    Each request snapshots its policy before making a model call.
    """

    def __init__(
        self,
        local: ModelTierEndpoint | None = None,
        cloud: ModelTierEndpoint | None = None,
        *,
        event_callback: EventCallback | None = None,
        usage_policy: ModelUsagePolicy = ModelUsagePolicy.AUTO,
        dialogue_observer=None,
        budget_manager: DynamicBudgetManager | None = None,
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
        if dialogue_observer is not None and not callable(
            getattr(dialogue_observer, 'record_model_request', None)
        ):
            raise TypeError('dialogue_observer must provide record_model_request().')
        self._dialogue_observer = dialogue_observer
        if budget_manager is not None and not isinstance(budget_manager, DynamicBudgetManager):
            raise TypeError('budget_manager must be a DynamicBudgetManager or None.')
        self._budget_manager = budget_manager or DynamicBudgetManager.from_environment()
        self._local_capabilities_lock = asyncio.Lock()
        self._local_capabilities_loaded = False
        self._policy_lock = threading.Lock()
        self._usage_policy = usage_policy

    @property
    def local_endpoint(self) -> ModelTierEndpoint | None:
        return self._local

    @property
    def cloud_endpoint(self) -> ModelTierEndpoint | None:
        return self._cloud

    def create_escalation_session(self, *, event_callback=None):
        """Create an isolated task-scoped semantic escalation session."""
        from rigby2d_agent.model_escalation_session import (
            ModelEscalationSession,
        )

        return ModelEscalationSession(
            self,
            policy_snapshot=self._get_policy_snapshot(),
            event_callback=event_callback,
        )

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

    def _emit(
        self,
        event: ModelTierEvent,
        *,
        observer: Callable[[ModelTierEvent], None] | None = None,
    ) -> None:
        """Emit audit and request-scoped events without changing semantics."""
        for callback in (self._event_callback, observer):
            if callback is None:
                continue

            try:
                result = callback(event)
                if inspect.isawaitable(result):
                    close = getattr(result, "close", None)
                    if callable(close):
                        close()
                    raise TypeError(
                        "event callbacks must be synchronous and return None."
                    )
            except Exception:
                # Observability failures must not affect model execution.
                continue

    @property
    def dialogue_observer(self):
        return self._dialogue_observer

    def _observe_dialogue(self, method: str, **fields) -> None:
        observer = self._dialogue_observer
        callback = getattr(observer, method, None) if observer is not None else None
        if not callable(callback):
            return
        try:
            callback(**fields)
        except Exception:
            # Logging must never affect model routing or task execution.
            pass

    async def _complete_observed(
        self,
        endpoint: ModelTierEndpoint,
        request: LLMRequest,
        *,
        request_id: str,
        fallback_reason: str | None,
    ) -> LLMResponse:
        started = time.monotonic()
        metadata = {
            "request_id": request_id,
            "phase": request.phase or "unspecified",
            "task_id": request.task_id,
            "tier": endpoint.tier.value,
            "provider": endpoint.provider,
            "model_id": endpoint.model_id,
        }
        self._observe_dialogue(
            "record_model_request",
            **metadata,
            fallback_reason=fallback_reason,
            request=request,
        )
        try:
            response = await endpoint.client.complete(request)
            if not isinstance(response, LLMResponse):
                raise TypeError("Model endpoint returned a non-LLMResponse value.")
        except Exception as exc:
            self._observe_dialogue(
                "record_model_error",
                **metadata,
                duration_ms=round((time.monotonic() - started) * 1000),
                error=exc,
            )
            raise

        self._observe_dialogue(
            "record_model_response",
            **metadata,
            duration_ms=round((time.monotonic() - started) * 1000),
            response=response,
        )
        return response

    async def _prepare_local_request(self, request: LLMRequest) -> LLMRequest:
        # Discover local runtime limits once, then apply a request-specific budget.
        async with self._local_capabilities_lock:
            if not self._local_capabilities_loaded:
                try:
                    endpoint = self._local
                    client = getattr(endpoint, "client", None)
                    model_info = getattr(client, "model_info", None)

                    if callable(model_info):
                        info = model_info()
                        if inspect.isawaitable(info):
                            info = await info

                        if isinstance(info, dict):
                            context_tokens = info.get("context_tokens")
                            max_output_tokens = info.get(
                                "max_output_tokens",
                                context_tokens,
                            )
                            if (
                                type(context_tokens) is int
                                and type(max_output_tokens) is int
                                and context_tokens >= 256
                                and max_output_tokens >= 128
                            ):
                                self._budget_manager.update_capabilities(
                                    ModelCapabilities(
                                        context_tokens=context_tokens,
                                        max_output_tokens=max_output_tokens,
                                    )
                                )
                except Exception:
                    # Provider metadata is advisory; retain configured safe limits.
                    pass
                finally:
                    self._local_capabilities_loaded = True

        prepared, _decision = self._budget_manager.apply(request)
        return prepared

    async def _call_cloud(
        self,
        request: LLMRequest,
        *,
        fallback_reason: str | None,
        request_id: str,
    ) -> LLMResponse:
        endpoint = self._cloud

        if endpoint is None or not endpoint.enabled:
            raise ModelTierConfigurationError(
                "Cloud tier is not configured or is disabled."
            )

        try:
            response = await self._complete_observed(
                endpoint, request, request_id=request_id,
                fallback_reason=fallback_reason,
            )

            if not isinstance(response, LLMResponse):
                raise TypeError("Cloud client returned a non-LLMResponse value.")

        except Exception:
            self._emit(
                ModelTierEvent(
                    tier=ModelTier.CLOUD,
                    model_id=endpoint.model_id,
                    provider=endpoint.provider,
                    outcome="failure",
                    request_id=request_id,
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
                request_id=request_id,
                fallback_reason=fallback_reason,
            )
        )
        return response

    async def _complete_session_request(
        self,
        request: LLMRequest,
        *,
        policy_snapshot: ModelUsagePolicy,
        escalated: bool,
        event_observer: Callable[[ModelTierEvent], None] | None = None,
    ) -> LLMResponse:
        """Execute one request under a task-scoped policy snapshot."""
        return await self.complete(
            request,
            _policy_snapshot=policy_snapshot,
            _escalated=escalated,
            _event_observer=event_observer,
        )

    async def complete(
        self,
        request: LLMRequest,
        *,
        _policy_snapshot: ModelUsagePolicy | None = None,
        _escalated: bool = False,
        _event_observer: Callable[[ModelTierEvent], None] | None = None,
    ) -> LLMResponse:
        # A session supplies its immutable policy snapshot. Ordinary
        # callers snapshot the current coordinator policy exactly once.
        policy = (
            self._get_policy_snapshot()
            if _policy_snapshot is None
            else _policy_snapshot
        )

        if not isinstance(policy, ModelUsagePolicy):
            raise TypeError("policy snapshot must be a ModelUsagePolicy.")

        if not isinstance(_escalated, bool):
            raise TypeError("_escalated must be bool.")

        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        request_id = uuid.uuid4().hex

        def emit(event: ModelTierEvent) -> None:
            self._emit(event, observer=_event_observer)

        local = self._local
        cloud = self._cloud

        if _escalated:
            if policy is not ModelUsagePolicy.AUTO:
                raise ModelTierConfigurationError(
                    "Semantic escalation requires the AUTO policy."
                )

            return await self._call_cloud(
                request,
                request_id=request_id,
                fallback_reason="semantic_model_escalation",
            )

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
                request_id=request_id,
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
                    request_id=request_id,
                    fallback_reason="local_tier_unavailable",
                )

        else:
            raise ModelTierConfigurationError(
                "Unsupported model usage policy."
            )

        local_request = await self._prepare_local_request(request)

        try:
            response = await self._complete_observed(
                local, local_request, request_id=request_id,
                fallback_reason=None,
            )

            if not isinstance(response, LLMResponse):
                raise TypeError("Local client returned a non-LLMResponse value.")

        except ModelProviderError as exc:
            identity_matches = (
                exc.provider == local.provider
                and exc.model_id == local.model_id
            )

            if not identity_matches or not exc.retryable:
                emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    request_id=request_id,
                    )
                )
                raise

            fallback_reason = (
                f"local_retryable_provider_error:{exc.status_code}"
            )

            if policy is ModelUsagePolicy.LOCAL_ONLY:
                emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    request_id=request_id,
                    )
                )
                raise

            emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                    request_id=request_id,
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
                request_id=request_id,
                fallback_reason=fallback_reason,
            )

        except (TimeoutError, ConnectionError) as exc:
            fallback_reason = f"local_network_failure:{type(exc).__name__}"

            if policy is ModelUsagePolicy.LOCAL_ONLY:
                emit(
                    ModelTierEvent(
                        tier=ModelTier.LOCAL,
                        model_id=local.model_id,
                        provider=local.provider,
                        outcome="failure",
                    request_id=request_id,
                    )
                )
                raise

            emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                    request_id=request_id,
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
                request_id=request_id,
                fallback_reason=fallback_reason,
            )

        except Exception:
            emit(
                ModelTierEvent(
                    tier=ModelTier.LOCAL,
                    model_id=local.model_id,
                    provider=local.provider,
                    outcome="failure",
                    request_id=request_id,
                )
            )
            raise

        emit(
            ModelTierEvent(
                tier=ModelTier.LOCAL,
                model_id=local.model_id,
                provider=local.provider,
                outcome="success",
                request_id=request_id,
            )
        )
        return response

