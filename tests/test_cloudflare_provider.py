import pytest

from rigby2d_agent.provider_factory import (
    ProviderConfigurationError,
    build_model_router_from_env,
)


ACCOUNT_ID = "a" * 32
MODEL_ID = "Qwen3.8-27B"
CLOUDFLARE_MODEL = "@cf/qwen/qwen3.8-27b"


def test_cloudflare_provider_uses_account_scoped_endpoint():
    router = build_model_router_from_env({
        "RIGBY_MODEL_ID": MODEL_ID,
        "CLOUDFLARE_API_TOKEN": "test-token",
        "CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID,
        "RIGBY_CLOUDFLARE_MODEL": CLOUDFLARE_MODEL,
        "RIGBY_PROVIDER_ORDER": "cloudflare",
    })

    assert len(router.endpoints) == 1

    endpoint = router.endpoints[0]
    client = endpoint.client

    assert endpoint.provider == "cloudflare"
    assert endpoint.model_id == MODEL_ID
    assert client.provider == "cloudflare"
    assert client.api_model_id == CLOUDFLARE_MODEL
    assert client.canonical_model_id == MODEL_ID
    assert client.api_key == "test-token"
    assert client.base_url == (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{ACCOUNT_ID}/ai/v1"
    )


def test_cloudflare_requires_account_id_without_base_override():
    with pytest.raises(
        ProviderConfigurationError,
        match="CLOUDFLARE_ACCOUNT_ID",
    ):
        build_model_router_from_env({
            "RIGBY_MODEL_ID": MODEL_ID,
            "CLOUDFLARE_API_TOKEN": "test-token",
            "RIGBY_CLOUDFLARE_MODEL": CLOUDFLARE_MODEL,
            "RIGBY_PROVIDER_ORDER": "cloudflare",
        })


def test_cloudflare_rejects_invalid_account_id():
    with pytest.raises(
        ProviderConfigurationError,
        match="32-character hexadecimal",
    ):
        build_model_router_from_env({
            "RIGBY_MODEL_ID": MODEL_ID,
            "CLOUDFLARE_API_TOKEN": "test-token",
            "CLOUDFLARE_ACCOUNT_ID": "invalid-account",
            "RIGBY_CLOUDFLARE_MODEL": CLOUDFLARE_MODEL,
            "RIGBY_PROVIDER_ORDER": "cloudflare",
        })


def test_cloudflare_accepts_explicit_base_url_override():
    custom_url = "https://example.invalid/custom/v1"

    router = build_model_router_from_env({
        "RIGBY_MODEL_ID": MODEL_ID,
        "CLOUDFLARE_API_TOKEN": "test-token",
        "RIGBY_CLOUDFLARE_MODEL": CLOUDFLARE_MODEL,
        "RIGBY_CLOUDFLARE_BASE_URL": custom_url,
        "RIGBY_PROVIDER_ORDER": "cloudflare",
    })

    assert router.endpoints[0].client.base_url == custom_url


def test_default_provider_order_places_free_candidates_first():
    from rigby2d_agent.provider_factory import DEFAULT_PROVIDER_ORDER

    assert DEFAULT_PROVIDER_ORDER == (
        "openrouter",
        "modelscope",
        "groq",
        "cloudflare",
        "siliconflow",
    )