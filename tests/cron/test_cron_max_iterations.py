"""Regression coverage for cron max-iteration config parsing."""

from __future__ import annotations

import sys
import types

import pytest


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"agent": {"max_turns": 0}}, 0),
        ({"agent": {"max_turns": "0"}}, 0),
        ({"agent": {"max_turns": -1}}, -1),
        ({"max_turns": 0}, 0),
        ({"max_turns": "0"}, 0),
        ({"agent": {"max_turns": False}}, 90),
        ({"agent": {"max_turns": True}}, 90),
        ({"agent": {"max_turns": 0.5}}, 90),
        ({"agent": {"max_turns": "0.5"}}, 90),
        ({"agent": {"max_turns": "inf"}}, 90),
        ({"max_turns": False}, 90),
    ],
)
def test_resolve_cron_max_iterations_rejects_accidental_unlimited_values(
    config, expected
):
    """Only explicit integral 0/negative caps should make cron runs unlimited."""
    from cron.scheduler import _resolve_cron_max_iterations

    assert _resolve_cron_max_iterations(config, default=90) == expected


def test_run_job_impl_uses_loaded_config_dict_for_agent_constructor(tmp_path, monkeypatch):
    """Cron's live LLM path must not reference an undefined config variable."""
    from cron import scheduler
    import hermes_cli.runtime_provider as runtime_provider

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        """
model:
  default: fake-model
agent:
  max_turns: 3
  disabled_toolsets: [terminal]
openrouter:
  min_coding_score: 42
""".strip()
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(scheduler, "_hermes_home", hermes_home)
    monkeypatch.setenv("HERMES_CRON_TIMEOUT", "0")
    monkeypatch.setattr(scheduler, "_build_job_prompt", lambda job, prerun_script=None: "cron prompt")
    monkeypatch.setattr(scheduler, "_resolve_delivery_target", lambda job: None)
    monkeypatch.setattr(
        runtime_provider,
        "resolve_runtime_provider",
        lambda **kwargs: {
            "provider": "fake-provider",
            "api_key": "fake-key",
            "base_url": "https://example.invalid/v1",
            "api_mode": "openai",
        },
    )
    monkeypatch.setattr(runtime_provider, "format_runtime_provider_error", lambda exc: str(exc))

    captured: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run_conversation(self, prompt):
            assert prompt == "cron prompt"
            return {"final_response": "done", "completed": True}

        def close(self):
            pass

    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = FakeAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    success, _doc, final_response, error = scheduler._run_job_impl(
        {"id": "job-live-config", "prompt": "hello", "schedule_display": "once"}
    )

    assert success is True
    assert final_response == "done"
    assert error is None
    assert captured["max_iterations"] == 3
    assert captured["openrouter_min_coding_score"] == 42
    assert captured["disabled_toolsets"] == ["cronjob", "messaging", "clarify", "terminal"]
