"""Unified runtime configuration and composition for model tiers."""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from rigby2d_agent.model_audit import JsonlModelAuditSink
from rigby2d_agent.dialogue_observer import DialogueObserver

from rigby2d_agent.llama_cpp_provider import LlamaCppProvider
from rigby2d_agent.local_model_provider import LocalModelConfig
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelTierCoordinator,
    ModelTierEndpoint,
    ModelUsagePolicy,
)
from rigby2d_agent.provider_factory import (
    PROVIDER_DEFAULTS,
    build_model_router_from_env,
)


class ModelRuntimeConfigurationError(ValueError):
    """Raised when unified runtime configuration is invalid."""


@dataclass(frozen=True, slots=True, repr=False)
class ModelRuntimeConfig:
    """Validated configuration for local and cloud model tiers.

    The nested LocalModelConfig may contain an API key. The representation
    intentionally excludes it.
    """

    local_config: LocalModelConfig = field(default_factory=LocalModelConfig)
    local_enabled: bool = True
    cloud_enabled: bool = True
    cloud_request_timeout: float = 120.0
    usage_policy: ModelUsagePolicy = ModelUsagePolicy.AUTO
    audit_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.local_config, LocalModelConfig):
            raise TypeError("local_config must be a LocalModelConfig.")

        if not isinstance(self.local_enabled, bool):
            raise TypeError("local_enabled must be bool.")

        if not isinstance(self.cloud_enabled, bool):
            raise TypeError("cloud_enabled must be bool.")

        timeout = self.cloud_request_timeout
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise TypeError("cloud_request_timeout must be a number.")

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                "cloud_request_timeout must be a finite positive number."
            )

        object.__setattr__(self, "cloud_request_timeout", float(timeout))

        if not isinstance(self.usage_policy, ModelUsagePolicy):
            raise TypeError("usage_policy must be a ModelUsagePolicy.")

        if self.audit_path is not None:
            if not isinstance(self.audit_path, str):
                raise TypeError("audit_path must be a string or None.")
            normalized_path = self.audit_path.strip()
            if not normalized_path:
                raise ValueError("audit_path must not be empty.")
            object.__setattr__(self, "audit_path", normalized_path)

    def __repr__(self) -> str:
        return (
            "ModelRuntimeConfig("
            f"local_enabled={self.local_enabled!r}, "
            f"cloud_enabled={self.cloud_enabled!r}, "
            f"cloud_request_timeout={self.cloud_request_timeout!r}, "
            f"usage_policy={self.usage_policy!r}, "
            f"audit_path={self.audit_path!r}, "
            "local_config=<redacted>)"
        )


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ModelRuntimeConfigurationError(
        f"{name} must be one of true/false, 1/0, yes/no, or on/off."
    )


def _parse_timeout(value: str, name: str) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelRuntimeConfigurationError(
            f"{name} must be a number."
        ) from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise ModelRuntimeConfigurationError(
            f"{name} must be a finite positive number."
        )
    return timeout


def load_model_runtime_config(
    environ: Mapping[str, str] | None = None,
) -> ModelRuntimeConfig:
    """Load and validate unified configuration from environment variables."""

    environment = os.environ if environ is None else environ

    local_base_url = environment.get(
        "RIGBY_LOCAL_BASE_URL",
        "http://127.0.0.1:8080/v1",
    )
    local_model_id = environment.get(
        "RIGBY_LOCAL_MODEL_ID",
        "local-model",
    )
    local_timeout = _parse_timeout(
        environment.get("RIGBY_LOCAL_TIMEOUT", "120"),
        "RIGBY_LOCAL_TIMEOUT",
    )
    local_api_key = environment.get("RIGBY_LOCAL_API_KEY") or None

    try:
        local_config = LocalModelConfig(
            base_url=local_base_url,
            model_id=local_model_id,
            timeout=local_timeout,
            api_key=local_api_key,
        )
    except (TypeError, ValueError) as exc:
        raise ModelRuntimeConfigurationError(
            f"Invalid local model configuration: {exc}"
        ) from exc

    local_enabled = _parse_bool(
        environment.get("RIGBY_LOCAL_ENABLED", "true"),
        "RIGBY_LOCAL_ENABLED",
    )
    cloud_enabled = _parse_bool(
        environment.get("RIGBY_CLOUD_ENABLED", "true"),
        "RIGBY_CLOUD_ENABLED",
    )
    cloud_timeout = _parse_timeout(
        environment.get("RIGBY_CLOUD_REQUEST_TIMEOUT", "120"),
        "RIGBY_CLOUD_REQUEST_TIMEOUT",
    )

    policy_value = environment.get(
        "RIGBY_MODEL_USAGE_POLICY",
        ModelUsagePolicy.AUTO.value,
    ).strip().lower()

    try:
        policy = ModelUsagePolicy(policy_value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ModelUsagePolicy)
        raise ModelRuntimeConfigurationError(
            f"RIGBY_MODEL_USAGE_POLICY must be one of: {allowed}."
        ) from exc

    audit_path = environment.get("RIGBY_MODEL_AUDIT_PATH")
    if audit_path is not None:
        if not isinstance(audit_path, str) or not audit_path.strip():
            raise ModelRuntimeConfigurationError(
                "RIGBY_MODEL_AUDIT_PATH must be a non-empty path."
            )
        audit_path = audit_path.strip()

    return ModelRuntimeConfig(
        local_config=local_config,
        local_enabled=local_enabled,
        cloud_enabled=cloud_enabled,
        cloud_request_timeout=cloud_timeout,
        usage_policy=policy,
        audit_path=audit_path,
    )


def _has_cloud_credentials(environ: Mapping[str, str]) -> bool:
    """Check configured provider key names without exposing their values."""

    for provider_config in PROVIDER_DEFAULTS.values():
        for key_name in provider_config["key_names"]:
            value = environ.get(key_name)
            if isinstance(value, str) and value.strip():
                return True
    return False


def _combine_event_callbacks(audit_sink, event_callback):
    """Combine audit persistence and user callbacks independently."""
    if audit_sink is None:
        return event_callback
    if event_callback is None:
        return audit_sink

    if not callable(event_callback):
        raise TypeError("event_callback must be callable.")
    if (
        inspect.iscoroutinefunction(event_callback)
        or inspect.iscoroutinefunction(
            getattr(event_callback, "__call__", None)
        )
    ):
        raise TypeError("event_callback must be synchronous.")

    def dispatch(event):
        for callback in (event_callback, audit_sink):
            try:
                result = callback(event)
                if inspect.isawaitable(result):
                    close = getattr(result, "close", None)
                    if callable(close):
                        close()
            except Exception:
                continue

    return dispatch


def build_model_tier_coordinator_from_env(
    environ: Mapping[str, str] | None = None,
    *,
    event_callback=None,
) -> ModelTierCoordinator:
    """Build the local-first coordinator using unified environment config.

    Missing cloud credentials mean that the optional cloud tier is absent.
    Once credentials are supplied, malformed cloud configuration is surfaced
    by the existing Provider Factory rather than silently ignored.
    """

    environment = os.environ if environ is None else environ
    config = load_model_runtime_config(environment)

    local_endpoint = None
    if config.local_enabled:
        local_provider = LlamaCppProvider(config.local_config)
        local_endpoint = ModelTierEndpoint(
            tier=ModelTier.LOCAL,
            model_id=config.local_config.model_id,
            provider="llama.cpp",
            client=local_provider,
        )

    cloud_endpoint = None
    if config.cloud_enabled and _has_cloud_credentials(environment):
        cloud_router = build_model_router_from_env(
            environment,
            request_timeout=config.cloud_request_timeout,
        )
        cloud_endpoint = ModelTierEndpoint(
            tier=ModelTier.CLOUD,
            model_id=cloud_router.model_id,
            client=cloud_router,
        )

    if (
        config.usage_policy is ModelUsagePolicy.CLOUD_ONLY
        and cloud_endpoint is None
    ):
        raise ModelRuntimeConfigurationError(
            "CLOUD_ONLY requires an enabled cloud tier with valid credentials."
        )

    if (
        config.usage_policy is ModelUsagePolicy.LOCAL_ONLY
        and local_endpoint is None
    ):
        raise ModelRuntimeConfigurationError(
            "LOCAL_ONLY requires RIGBY_LOCAL_ENABLED=true."
        )

    if local_endpoint is None and cloud_endpoint is None:
        raise ModelRuntimeConfigurationError(
            "No model tier is enabled and configured."
        )

    audit_sink = (
        JsonlModelAuditSink(config.audit_path)
        if config.audit_path is not None
        else None
    )
    combined_callback = _combine_event_callbacks(
        audit_sink,
        event_callback,
    )
    dialogue_log_path = environment.get('RIGBY_DIALOGUE_LOG_PATH')
    if dialogue_log_path is not None:
        if not isinstance(dialogue_log_path, str) or not dialogue_log_path.strip():
            raise ModelRuntimeConfigurationError(
                'RIGBY_DIALOGUE_LOG_PATH must be a non-empty path.'
            )
        dialogue_log_path = dialogue_log_path.strip()
    dialogue_console = _parse_bool(
        environment.get('RIGBY_DIALOGUE_CONSOLE', 'false'),
        'RIGBY_DIALOGUE_CONSOLE',
    )
    dialogue_observer = (
        DialogueObserver(log_path=dialogue_log_path, console=dialogue_console)
        if dialogue_log_path is not None or dialogue_console
        else None
    )

    return ModelTierCoordinator(
        local=local_endpoint,
        cloud=cloud_endpoint,
        event_callback=combined_callback,
        usage_policy=config.usage_policy,
        dialogue_observer=dialogue_observer,
    )
