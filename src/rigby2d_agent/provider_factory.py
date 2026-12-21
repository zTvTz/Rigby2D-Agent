"""Environment-based provider configuration and router factory."""

import os
from collections.abc import Mapping

from rigby2d_agent.model_router import ModelEndpoint, ModelRouter
from rigby2d_agent.openai_compatible import OpenAICompatibleClient


PROVIDER_DEFAULTS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_names": ("OPENROUTER_API_KEY",),
        "model_env": "RIGBY_OPENROUTER_MODEL",
        "base_env": "RIGBY_OPENROUTER_BASE_URL",
    },
    "modelscope": {
        "base_url": "https://api-inference.modelscope.cn/v1",
        "key_names": (
            "MODELSCOPE_API_TOKEN",
            "MODELSCOPE_API_KEY",
        ),
        "model_env": "RIGBY_MODELSCOPE_MODEL",
        "base_env": "RIGBY_MODELSCOPE_BASE_URL",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_names": ("GROQ_API_KEY",),
        "model_env": "RIGBY_GROQ_MODEL",
        "base_env": "RIGBY_GROQ_BASE_URL",
    },
    "cloudflare": {
        "base_url_prefix": (
            "https://api.cloudflare.com/client/v4/accounts"
        ),
        "key_names": ("CLOUDFLARE_API_TOKEN",),
        "model_env": "RIGBY_CLOUDFLARE_MODEL",
        "base_env": "RIGBY_CLOUDFLARE_BASE_URL",
        "account_id_env": "CLOUDFLARE_ACCOUNT_ID",
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.com/v1",
        "key_names": ("SILICONFLOW_API_KEY",),
        "model_env": "RIGBY_SILICONFLOW_MODEL",
        "base_env": "RIGBY_SILICONFLOW_BASE_URL",
    },
}

DEFAULT_PROVIDER_ORDER = (
    "openrouter",
    "modelscope",
    "groq",
    "cloudflare",
    "siliconflow",
)


class ProviderConfigurationError(ValueError):
    """Raised when provider configuration is incomplete or invalid."""


def _first_value(environment, names):
    for name in names:
        value = environment.get(name)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _resolve_base_url(name, config, environment):
    override = environment.get(config["base_env"])

    if isinstance(override, str) and override.strip():
        return override.strip()

    account_id_env = config.get("account_id_env")

    if account_id_env:
        account_id = environment.get(account_id_env)

        if not isinstance(account_id, str) or not account_id.strip():
            raise ProviderConfigurationError(
                f"{account_id_env} is required when the "
                f"{name} provider is configured."
            )

        account_id = account_id.strip()

        if (
            len(account_id) != 32
            or not all(
                character in "0123456789abcdefABCDEF"
                for character in account_id
            )
        ):
            raise ProviderConfigurationError(
                f"{account_id_env} must be a 32-character "
                "hexadecimal Cloudflare account ID."
            )

        return (
            f"{config['base_url_prefix']}/"
            f"{account_id}/ai/v1"
        )

    return config["base_url"]


def build_model_router_from_env(
    environ: Mapping[str, str] | None = None,
    *,
    request_timeout: float = 120.0,
) -> ModelRouter:
    """Build a same-model router from explicitly configured providers.

    RIGBY_MODEL_ID is the canonical model identity.
    Each RIGBY_<PROVIDER>_MODEL is that provider's native API model ID.
    """

    environment = os.environ if environ is None else environ

    canonical_model_id = environment.get("RIGBY_MODEL_ID")

    if not isinstance(canonical_model_id, str) or not canonical_model_id.strip():
        raise ProviderConfigurationError(
            "RIGBY_MODEL_ID must identify the canonical model version."
        )

    canonical_model_id = canonical_model_id.strip()

    order_value = environment.get("RIGBY_PROVIDER_ORDER")

    if order_value:
        provider_order = tuple(
            item.strip().lower()
            for item in order_value.split(",")
            if item.strip()
        )
    else:
        provider_order = DEFAULT_PROVIDER_ORDER

    if not provider_order:
        raise ProviderConfigurationError(
            "Provider order must contain at least one provider."
        )

    if len(provider_order) != len(set(provider_order)):
        raise ProviderConfigurationError(
            "Provider order contains duplicate providers."
        )

    unknown = [
        name for name in provider_order
        if name not in PROVIDER_DEFAULTS
    ]

    if unknown:
        raise ProviderConfigurationError(
            f"Unknown providers: {unknown}"
        )

    endpoints = []

    for name in provider_order:
        config = PROVIDER_DEFAULTS[name]

        api_key = _first_value(
            environment,
            config["key_names"],
        )

        if api_key is None:
            continue

        api_model_id = environment.get(config["model_env"])

        if not isinstance(api_model_id, str) or not api_model_id.strip():
            raise ProviderConfigurationError(
                f"{config['model_env']} is required when "
                f"{config['key_names'][0]} is configured."
            )

        base_url = _resolve_base_url(
            name,
            config,
            environment,
        )

        client = OpenAICompatibleClient(
            provider=name,
            api_model_id=api_model_id.strip(),
            canonical_model_id=canonical_model_id,
            api_key=api_key,
            base_url=base_url,
            timeout=request_timeout,
        )

        endpoints.append(
            ModelEndpoint(
                provider=name,
                model_id=canonical_model_id,
                client=client,
            )
        )

    if not endpoints:
        raise ProviderConfigurationError(
            "No provider is configured. Set an API key and its "
            "RIGBY_<PROVIDER>_MODEL variable."
        )

    return ModelRouter(
        primary=endpoints[0],
        fallbacks=endpoints[1:],
        request_timeout=request_timeout,
    )