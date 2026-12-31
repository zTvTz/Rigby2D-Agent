import pytest

from rigby2d_agent.model_runtime_config import (
    ModelRuntimeConfig,
    ModelRuntimeConfigurationError,
    build_model_tier_coordinator_from_env,
    load_model_runtime_config,
)
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelUsagePolicy,
)


def test_default_config_is_local_first_auto():
    config = load_model_runtime_config({})

    assert config.local_enabled is True
    assert config.cloud_enabled is True
    assert config.usage_policy is ModelUsagePolicy.AUTO
    assert config.local_config.model_id == "local-model"
    assert config.cloud_request_timeout == 120.0


def test_local_configuration_uses_existing_config_contract():
    config = load_model_runtime_config({
        "RIGBY_LOCAL_BASE_URL": "http://127.0.0.1:9000/v1",
        "RIGBY_LOCAL_MODEL_ID": "qwen-local",
        "RIGBY_LOCAL_TIMEOUT": "45",
        "RIGBY_LOCAL_API_KEY": "local-secret",
    })

    assert config.local_config.base_url == "http://127.0.0.1:9000/v1"
    assert config.local_config.model_id == "qwen-local"
    assert config.local_config.timeout == 45.0
    assert config.local_config.api_key == "local-secret"


def test_runtime_config_repr_redacts_local_api_key():
    config = load_model_runtime_config({
        "RIGBY_LOCAL_API_KEY": "do-not-print-this",
    })

    assert "do-not-print-this" not in repr(config)
    assert "<redacted>" in repr(config)


@pytest.mark.parametrize(
    "value",
    ["true", "1", "yes", "on", "TRUE"],
)
def test_boolean_true_values(value):
    config = load_model_runtime_config({"RIGBY_LOCAL_ENABLED": value})
    assert config.local_enabled is True


@pytest.mark.parametrize(
    "value",
    ["false", "0", "no", "off", "FALSE"],
)
def test_boolean_false_values(value):
    config = load_model_runtime_config({"RIGBY_LOCAL_ENABLED": value})
    assert config.local_enabled is False


def test_invalid_boolean_is_rejected():
    with pytest.raises(ModelRuntimeConfigurationError, match="RIGBY_LOCAL_ENABLED"):
        load_model_runtime_config({"RIGBY_LOCAL_ENABLED": "sometimes"})


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_local_timeout_is_rejected(value):
    with pytest.raises(ModelRuntimeConfigurationError):
        load_model_runtime_config({"RIGBY_LOCAL_TIMEOUT": value})


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_cloud_timeout_is_rejected(value):
    with pytest.raises(ModelRuntimeConfigurationError):
        load_model_runtime_config({"RIGBY_CLOUD_REQUEST_TIMEOUT": value})


def test_invalid_policy_is_rejected():
    with pytest.raises(
        ModelRuntimeConfigurationError,
        match="RIGBY_MODEL_USAGE_POLICY",
    ):
        load_model_runtime_config({"RIGBY_MODEL_USAGE_POLICY": "unknown"})


def test_config_rejects_non_boolean_enable_flags():
    with pytest.raises(TypeError, match="local_enabled"):
        ModelRuntimeConfig(local_enabled="yes")


def test_builder_uses_local_and_skips_missing_cloud_credentials():
    coordinator = build_model_tier_coordinator_from_env({})

    assert coordinator.local_endpoint is not None
    assert coordinator.local_endpoint.tier is ModelTier.LOCAL
    assert coordinator.local_endpoint.provider == "llama.cpp"
    assert coordinator.cloud_endpoint is None
    assert coordinator.usage_policy is ModelUsagePolicy.AUTO


def test_builder_supports_local_only_policy_without_cloud():
    coordinator = build_model_tier_coordinator_from_env({
        "RIGBY_MODEL_USAGE_POLICY": "local_only",
    })

    assert coordinator.local_endpoint is not None
    assert coordinator.cloud_endpoint is None
    assert coordinator.usage_policy is ModelUsagePolicy.LOCAL_ONLY


def test_builder_rejects_cloud_only_when_credentials_are_missing():
    with pytest.raises(
        ModelRuntimeConfigurationError,
        match="CLOUD_ONLY requires",
    ):
        build_model_tier_coordinator_from_env({
            "RIGBY_MODEL_USAGE_POLICY": "cloud_only",
        })


def test_builder_rejects_local_only_when_local_is_disabled():
    with pytest.raises(
        ModelRuntimeConfigurationError,
        match="LOCAL_ONLY requires",
    ):
        build_model_tier_coordinator_from_env({
            "RIGBY_LOCAL_ENABLED": "false",
            "RIGBY_MODEL_USAGE_POLICY": "local_only",
        })


def test_builder_rejects_when_both_tiers_are_unavailable():
    with pytest.raises(
        ModelRuntimeConfigurationError,
        match="No model tier",
    ):
        build_model_tier_coordinator_from_env({
            "RIGBY_LOCAL_ENABLED": "false",
            "RIGBY_CLOUD_ENABLED": "false",
        })


def test_explicit_cloud_disable_ignores_available_credentials():
    coordinator = build_model_tier_coordinator_from_env({
        "RIGBY_CLOUD_ENABLED": "false",
        "RIGBY_MODEL_ID": "canonical-cloud-model",
        "OPENROUTER_API_KEY": "test-key",
        "RIGBY_OPENROUTER_MODEL": "provider/model",
        "RIGBY_PROVIDER_ORDER": "openrouter",
    })

    assert coordinator.local_endpoint is not None
    assert coordinator.cloud_endpoint is None


def test_builder_constructs_cloud_router_when_credentials_exist():
    coordinator = build_model_tier_coordinator_from_env({
        "RIGBY_MODEL_ID": "canonical-cloud-model",
        "OPENROUTER_API_KEY": "test-key",
        "RIGBY_OPENROUTER_MODEL": "provider/model",
        "RIGBY_PROVIDER_ORDER": "openrouter",
        "RIGBY_CLOUD_REQUEST_TIMEOUT": "37",
    })

    assert coordinator.local_endpoint is not None
    assert coordinator.cloud_endpoint is not None
    assert coordinator.cloud_endpoint.tier is ModelTier.CLOUD
    assert coordinator.cloud_endpoint.model_id == "canonical-cloud-model"
    assert coordinator.cloud_endpoint.client.request_timeout == 37.0


def test_configured_cloud_credentials_with_missing_model_id_are_rejected():
    with pytest.raises(Exception, match="RIGBY_MODEL_ID"):
        build_model_tier_coordinator_from_env({
            "OPENROUTER_API_KEY": "test-key",
            "RIGBY_OPENROUTER_MODEL": "provider/model",
            "RIGBY_PROVIDER_ORDER": "openrouter",
        })


def test_configured_cloud_credentials_with_missing_native_model_are_rejected():
    with pytest.raises(Exception, match="RIGBY_OPENROUTER_MODEL"):
        build_model_tier_coordinator_from_env({
            "RIGBY_MODEL_ID": "canonical-cloud-model",
            "OPENROUTER_API_KEY": "test-key",
            "RIGBY_PROVIDER_ORDER": "openrouter",
        })