"""Regression coverage for Claude 5 model routing.

Fable/Mythos use Anthropic's adaptive-thinking/output_config contract and
support Hermes' `xhigh` reasoning effort. This catches future model-table
regressions where Claude 5 families would silently fall back to manual thinking
or downgrade xhigh→max.
"""

import pytest


def _minimal_messages():
    return [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("model", ["claude-fable-5", "claude-mythos-5"])
def test_claude_5_uses_adaptive_thinking_and_preserves_xhigh_effort(model):
    from agent.anthropic_adapter import build_anthropic_kwargs

    kwargs = build_anthropic_kwargs(
        model=model,
        messages=_minimal_messages(),
        tools=None,
        max_tokens=None,
        reasoning_config={"enabled": True, "effort": "xhigh"},
    )

    assert kwargs["model"] == model
    assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kwargs["output_config"] == {"effort": "xhigh"}
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert "top_k" not in kwargs


@pytest.mark.parametrize("model", ["claude-fable-5", "claude-mythos-5"])
def test_claude_5_inherits_current_high_output_budget_default(model):
    from agent.anthropic_adapter import build_anthropic_kwargs

    kwargs = build_anthropic_kwargs(
        model=model,
        messages=_minimal_messages(),
        tools=None,
        max_tokens=None,
        reasoning_config=None,
    )

    assert kwargs["max_tokens"] == 128_000
