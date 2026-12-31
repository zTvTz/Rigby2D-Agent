import pytest

from rigby2d_agent.dynamic_budget import (
    BudgetPolicy,
    DynamicBudgetManager,
    ModelCapabilities,
)
from rigby2d_agent.llm_client import LLMMessage, LLMRequest, ToolSpec


def manager(context=4096, model_max=4096, policy_max=4096):
    return DynamicBudgetManager(
        ModelCapabilities(context, model_max),
        BudgetPolicy(
            max_output_tokens=policy_max,
            safety_margin_tokens=256,
            next_turn_reserve_tokens=128,
        ),
    )


def request(phase="planning", prompt="Do the task.", tools=(), maximum=1000):
    return LLMRequest(
        messages=(LLMMessage(role="user", content=prompt),),
        tools=tuple(tools),
        max_output_tokens=maximum,
        phase=phase,
    )


def test_complexity_increases_budget_without_exceeding_hard_limit():
    tool = ToolSpec(
        name="inspect_project",
        description="Inspect project structure and files.",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    simple = manager().decide(request())
    complex_decision = manager().decide(
        request(
            phase="replan",
            prompt="Analyze and recover the interrupted multi-step project task. " * 30,
            tools=(tool, tool.__class__(
                name="validate_project",
                description="Validate project output.",
                input_schema={"type": "object"},
            )),
        )
    )
    assert complex_decision.requested_output_tokens > simple.requested_output_tokens
    assert complex_decision.final_output_tokens <= 4096


def test_context_window_is_a_hard_limit():
    decision = manager(context=2048).decide(
        request(prompt="Long prompt " * 200, maximum=3000)
    )
    assert (
        decision.estimated_prompt_tokens
        + decision.final_output_tokens
        + 256
        + 128
        <= 2048
    )


def test_model_output_limit_is_respected():
    decision = manager(model_max=7000, policy_max=1800).decide(
        request(maximum=3500)
    )
    assert decision.final_output_tokens <= 1800


def test_apply_does_not_mutate_original_request():
    original = request(maximum=700)
    updated, decision = manager().apply(original)
    assert original.max_output_tokens == 700
    assert updated.max_output_tokens == decision.final_output_tokens


def test_insufficient_context_fails_closed():
    small = DynamicBudgetManager(
        ModelCapabilities(512, 512),
        BudgetPolicy(
            max_output_tokens=512,
            safety_margin_tokens=256,
            next_turn_reserve_tokens=128,
        ),
    )
    with pytest.raises(ValueError, match="Insufficient context"):
        small.decide(request(prompt="x" * 2000))


def test_tool_schema_contributes_to_prompt_estimate():
    tool = ToolSpec(
        name="large_tool",
        description="A detailed tool. " * 100,
        input_schema={"type": "object", "description": "schema " * 100},
    )
    plain = manager().estimate_prompt_tokens(request(tools=()))
    with_tool = manager().estimate_prompt_tokens(request(tools=(tool,)))
    assert with_tool > plain


def test_environment_configuration(monkeypatch):
    monkeypatch.setenv("RIGBY_MODEL_CONTEXT_TOKENS", "8192")
    monkeypatch.setenv("RIGBY_MODEL_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("RIGBY_BUDGET_MAX_OUTPUT_TOKENS", "3000")
    configured = DynamicBudgetManager.from_environment()
    assert configured.capabilities.context_tokens == 8192
    assert configured.capabilities.max_output_tokens == 4096
    assert configured.policy.max_output_tokens == 3000


def test_invalid_environment_value_is_rejected(monkeypatch):
    monkeypatch.setenv("RIGBY_MODEL_CONTEXT_TOKENS", "not-a-number")
    with pytest.raises(ValueError, match="must be an integer"):
        DynamicBudgetManager.from_environment()



def test_runtime_capabilities_can_be_updated():
    configured = manager(context=4096, model_max=4096, policy_max=4096)
    configured.update_capabilities(ModelCapabilities(8192, 6144))

    assert configured.capabilities.context_tokens == 8192
    assert configured.capabilities.max_output_tokens == 6144


def test_runtime_capability_update_rejects_invalid_type():
    configured = manager()
    with pytest.raises(TypeError, match="ModelCapabilities"):
        configured.update_capabilities({"context_tokens": 8192})
