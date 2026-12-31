"""Adaptive output-token budgeting for model requests."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from typing import Any

from rigby2d_agent.llm_client import LLMRequest


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    context_tokens: int
    max_output_tokens: int

    def __post_init__(self):
        if self.context_tokens < 256:
            raise ValueError("context_tokens must be at least 256.")
        if self.max_output_tokens < 128:
            raise ValueError("max_output_tokens must be at least 128.")


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    max_output_tokens: int
    safety_margin_tokens: int = 256
    next_turn_reserve_tokens: int = 128
    minimum_output_tokens: int = 128
    chars_per_token: float = 3.2

    def __post_init__(self):
        if self.max_output_tokens < self.minimum_output_tokens:
            raise ValueError("max_output_tokens is below minimum_output_tokens.")
        if self.safety_margin_tokens < 0 or self.next_turn_reserve_tokens < 0:
            raise ValueError("Token reserves cannot be negative.")
        if self.minimum_output_tokens < 1 or self.chars_per_token <= 0:
            raise ValueError("Invalid minimum output or chars_per_token.")


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    phase: str
    estimated_prompt_tokens: int
    baseline_output_tokens: int
    requested_output_tokens: int
    available_output_tokens: int
    final_output_tokens: int
    complexity_factor: float


class DynamicBudgetManager:
    """Compute a request-specific output budget within hard model limits."""

    _PHASE_BASELINES = {
        "planning": 1600,
        "execution": 1400,
        "replan": 1800,
        "task_understanding": 1200,
        "final_response": 1000,
        "unspecified": 1200,
    }

    _PHASE_FACTORS = {
        "planning": 1.30,
        "execution": 1.25,
        "replan": 1.50,
        "task_understanding": 1.20,
        "final_response": 1.00,
        "unspecified": 1.10,
    }

    def __init__(
        self,
        capabilities: ModelCapabilities,
        policy: BudgetPolicy,
    ):
        if not isinstance(capabilities, ModelCapabilities):
            raise TypeError("capabilities must be ModelCapabilities.")
        if not isinstance(policy, BudgetPolicy):
            raise TypeError("policy must be BudgetPolicy.")
        self.capabilities = capabilities
        self.policy = policy

    def update_capabilities(
        self,
        capabilities: ModelCapabilities,
    ) -> None:
        """Replace runtime model capabilities after provider discovery."""
        if not isinstance(capabilities, ModelCapabilities):
            raise TypeError("capabilities must be ModelCapabilities.")
        self.capabilities = capabilities

        # Runtime discovery may expand the default context limit. Explicit
        # environment caps remain authoritative.
        effective_limit = capabilities.max_output_tokens
        for name in (
            "RIGBY_MODEL_MAX_OUTPUT_TOKENS",
            "RIGBY_BUDGET_MAX_OUTPUT_TOKENS",
        ):
            raw = os.getenv(name)
            if raw is not None and raw.strip():
                try:
                    configured_limit = int(raw)
                except ValueError as exc:
                    raise ValueError(f"{name} must be an integer.") from exc
                if configured_limit <= 0:
                    raise ValueError(f"{name} must be positive.")
                effective_limit = min(effective_limit, configured_limit)

        self.policy = replace(
            self.policy,
            max_output_tokens=max(
                self.policy.minimum_output_tokens,
                effective_limit,
            ),
        )

    @classmethod
    def from_environment(cls):
        def read_int(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None or not raw.strip():
                return default
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer.") from exc
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
            return value

        context = read_int("RIGBY_MODEL_CONTEXT_TOKENS", 4096)
        model_output = read_int("RIGBY_MODEL_MAX_OUTPUT_TOKENS", context)
        policy_max = read_int("RIGBY_BUDGET_MAX_OUTPUT_TOKENS", model_output)
        safety = read_int("RIGBY_BUDGET_SAFETY_MARGIN", 256)
        reserve = read_int("RIGBY_BUDGET_NEXT_TURN_RESERVE", 128)

        return cls(
            ModelCapabilities(
                context_tokens=context,
                max_output_tokens=min(model_output, context),
            ),
            BudgetPolicy(
                max_output_tokens=min(policy_max, model_output, context),
                safety_margin_tokens=safety,
                next_turn_reserve_tokens=reserve,
            ),
        )

    def estimate_prompt_tokens(self, request: LLMRequest) -> int:
        payload: dict[str, Any] = {
            "messages": [
                {
                    "role": item.role,
                    "content": item.content,
                    "name": item.name,
                    "tool_call_id": item.tool_call_id,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": dict(call.arguments),
                        }
                        for call in item.tool_calls
                    ],
                }
                for item in request.messages
            ],
            "tools": [
                {
                    "name": item.name,
                    "description": item.description,
                    "schema": item.input_schema,
                }
                for item in request.tools
            ],
            "response_format": request.response_format,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
        return math.ceil(len(encoded) / self.policy.chars_per_token)

    def decide(self, request: LLMRequest) -> BudgetDecision:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest.")

        phase = (request.phase or "unspecified").strip().lower()
        phase = phase if phase in self._PHASE_BASELINES else "unspecified"

        baseline = request.max_output_tokens or self._PHASE_BASELINES[phase]
        factor = self._PHASE_FACTORS[phase]

        prompt_tokens = self.estimate_prompt_tokens(request)
        factor += min(0.25, max(0, len(request.messages) - 2) * 0.025)
        factor += min(0.35, len(request.tools) * 0.035)
        factor += min(0.20, prompt_tokens / 8000 * 0.20)

        desired = max(baseline, math.ceil(baseline * factor))
        hard_limit = min(
            self.capabilities.max_output_tokens,
            self.policy.max_output_tokens,
        )
        available = min(
            hard_limit,
            self.capabilities.context_tokens
            - prompt_tokens
            - self.policy.safety_margin_tokens
            - self.policy.next_turn_reserve_tokens,
        )

        if available < self.policy.minimum_output_tokens:
            raise ValueError(
                "Insufficient context for a safe model response: "
                f"estimated_prompt_tokens={prompt_tokens}, "
                f"available_output_tokens={available}."
            )

        final = min(desired, available, hard_limit)
        return BudgetDecision(
            phase=phase,
            estimated_prompt_tokens=prompt_tokens,
            baseline_output_tokens=baseline,
            requested_output_tokens=desired,
            available_output_tokens=available,
            final_output_tokens=final,
            complexity_factor=round(factor, 4),
        )

    def apply(self, request: LLMRequest):
        decision = self.decide(request)
        return (
            replace(request, max_output_tokens=decision.final_output_tokens),
            decision,
        )
