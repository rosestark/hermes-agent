"""Regression tests for gateway per-turn env reload preserving config authority.

Issue #19158: startup bridges config.yaml agent.max_turns into
HERMES_MAX_ITERATIONS, but a later per-turn load_dotenv(..., override=True)
can restore a stale .env HERMES_MAX_ITERATIONS value before the next turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gateway import run as gateway_run
from gateway.config import Platform
from gateway.session import SessionSource


def test_reload_runtime_env_preserves_config_max_turns(tmp_path: Path, monkeypatch) -> None:
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 9000}}),
        encoding="utf-8",
    )
    (hermes_home / ".env").write_text(
        "HERMES_MAX_ITERATIONS=90\nHERMES_ROUTE_TEST_VALUE=fresh-value\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    monkeypatch.setenv("HERMES_MAX_ITERATIONS", "9000")
    monkeypatch.delenv("HERMES_ROUTE_TEST_VALUE", raising=False)

    gateway_run._reload_runtime_env_preserving_config_authority()

    assert os.environ["HERMES_ROUTE_TEST_VALUE"] == "fresh-value"
    assert os.environ["HERMES_MAX_ITERATIONS"] == "9000"


def test_reload_runtime_env_keeps_env_max_iterations_when_config_omits_key(
    tmp_path: Path, monkeypatch
) -> None:
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(yaml.safe_dump({"agent": {}}), encoding="utf-8")
    (hermes_home / ".env").write_text("HERMES_MAX_ITERATIONS=123\n", encoding="utf-8")

    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)

    gateway_run._reload_runtime_env_preserving_config_authority()

    assert os.environ["HERMES_MAX_ITERATIONS"] == "123"


@pytest.mark.parametrize(
    ("config", "env_value", "expected"),
    [
        ({"agent": {"max_turns": 0}}, "77", 0),
        ({"agent": {"max_turns": -1}}, "77", -1),
        ({"agent": {"max_turns": "0"}}, "77", 0),
        ({"agent": {"max_turns": False}}, "77", 77),
        ({"agent": {"max_turns": True}}, "77", 77),
        ({"agent": {"max_turns": 0.5}}, "77", 77),
        ({"agent": {"max_turns": "0.5"}}, "77", 77),
        ({}, "0", 0),
        ({}, "false", 77),
        ({}, "0.5", 77),
    ],
)
def test_resolve_gateway_max_iterations_rejects_accidental_unlimited_values(
    config, env_value, expected, monkeypatch
) -> None:
    """Only explicit integral 0/negative values should produce unlimited runs."""
    if env_value is None:
        monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)
    else:
        monkeypatch.setenv("HERMES_MAX_ITERATIONS", env_value)

    assert gateway_run._resolve_gateway_max_iterations(config, default=77) == expected


def test_reload_runtime_env_uses_context_override_profile_home(tmp_path: Path, monkeypatch) -> None:
    root_home = tmp_path / "root"
    profile_home = tmp_path / "profile"
    root_home.mkdir()
    profile_home.mkdir()
    (root_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 90}}),
        encoding="utf-8",
    )
    (root_home / ".env").write_text("HERMES_ROUTE_TEST_VALUE=root-value\n", encoding="utf-8")
    (profile_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 0}}),
        encoding="utf-8",
    )
    (profile_home / ".env").write_text("HERMES_ROUTE_TEST_VALUE=profile-value\n", encoding="utf-8")

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setattr(gateway_run, "_hermes_home", root_home)
    monkeypatch.delenv("HERMES_ROUTE_TEST_VALUE", raising=False)
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)

    token = set_hermes_home_override(profile_home)
    try:
        gateway_run._reload_runtime_env_preserving_config_authority()
    finally:
        reset_hermes_home_override(token)

    assert os.environ["HERMES_ROUTE_TEST_VALUE"] == "profile-value"
    assert os.environ["HERMES_MAX_ITERATIONS"] == "0"


def test_resolve_gateway_max_iterations_prefers_routed_config_and_preserves_zero(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_MAX_ITERATIONS", "90")

    assert gateway_run._resolve_gateway_max_iterations({"agent": {"max_turns": 0}}) == 0
    assert gateway_run._resolve_gateway_max_iterations({"max_turns": 7}) == 7
    assert gateway_run._resolve_gateway_max_iterations({"agent": {}}) == 90


def test_provider_routing_and_fallback_helpers_use_routed_config() -> None:
    cfg = {
        "provider_routing": {"order": ["a"], "ignore": ["b"]},
        "fallback_providers": [{"provider": "openrouter", "model": "fallback-model"}],
    }

    assert gateway_run._provider_routing_from_config(cfg) == {"order": ["a"], "ignore": ["b"]}
    assert gateway_run._fallback_chain_from_config(cfg) == [
        {"provider": "openrouter", "model": "fallback-model"}
    ]


def test_agent_cache_signature_keys_include_routed_runtime_constructor_config() -> None:
    cfg = {
        "agent": {"max_turns": 0},
        "max_turns": 17,
        "provider_routing": {"order": ["a"]},
        "fallback_providers": [{"provider": "openrouter", "model": "fallback-model"}],
    }

    keys = gateway_run.GatewayRunner._extract_cache_busting_config(cfg)

    assert keys["agent.max_turns"] == 0
    assert keys["max_turns"] == 17
    assert keys["provider_routing"] == {"order": ["a"]}
    assert keys["fallback_providers"] == [{"provider": "openrouter", "model": "fallback-model"}]


def test_scoped_runtime_env_reload_restores_process_environment(tmp_path: Path, monkeypatch) -> None:
    profile_home = tmp_path / "profile"
    profile_home.mkdir()
    (profile_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 0}}),
        encoding="utf-8",
    )
    (profile_home / ".env").write_text("HERMES_ROUTE_TEST_VALUE=profile-value\n", encoding="utf-8")

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("HERMES_ROUTE_TEST_VALUE", "original-value")
    monkeypatch.setenv("HERMES_MAX_ITERATIONS", "90")

    token = set_hermes_home_override(profile_home)
    try:
        with gateway_run._scoped_runtime_env_reload():
            assert os.environ["HERMES_ROUTE_TEST_VALUE"] == "profile-value"
            assert os.environ["HERMES_MAX_ITERATIONS"] == "0"
    finally:
        reset_hermes_home_override(token)

    assert os.environ["HERMES_ROUTE_TEST_VALUE"] == "original-value"
    assert os.environ["HERMES_MAX_ITERATIONS"] == "90"


def test_agent_config_signature_changes_for_active_profile_and_resolved_max_iterations() -> None:
    runtime = {"provider": "openrouter", "api_key": "", "base_url": "", "api_mode": ""}
    base = gateway_run.GatewayRunner._agent_config_signature(
        "model",
        runtime,
        ["web"],
        "",
        cache_keys={"gateway.active_hermes_home": "/tmp/profile-a", "gateway.max_iterations": 90},
    )
    other_profile = gateway_run.GatewayRunner._agent_config_signature(
        "model",
        runtime,
        ["web"],
        "",
        cache_keys={"gateway.active_hermes_home": "/tmp/profile-b", "gateway.max_iterations": 90},
    )
    other_budget = gateway_run.GatewayRunner._agent_config_signature(
        "model",
        runtime,
        ["web"],
        "",
        cache_keys={"gateway.active_hermes_home": "/tmp/profile-a", "gateway.max_iterations": 0},
    )

    assert other_profile != base
    assert other_budget != base


def _make_discord_source(chat_id: str = "chan-1", chat_name: str = "routed") -> SessionSource:
    return SessionSource(
        platform=Platform.DISCORD,
        user_id="user-1",
        chat_id=chat_id,
        user_name="tester",
        chat_name=chat_name,
        chat_type="guild",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_value", ["0", "30"])
async def test_run_agent_executor_exception_returns_failed_result(
    monkeypatch, timeout_value: str
) -> None:
    """Executor/API exceptions must not escape the gateway poll loop.

    HERMES_AGENT_TIMEOUT=0 uses the unlimited branch; a positive value uses the
    inactivity-timeout branch.  Both used to call Task.result() directly.
    """

    cfg = {
        "display": {
            "tool_progress": "off",
            "interim_assistant_messages": False,
            "long_running_notifications": False,
        }
    }
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = object
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: cfg)
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", timeout_value)
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "0")
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0")
    monkeypatch.delenv("GATEWAY_PROXY_URL", raising=False)

    import hermes_cli.tools_config as tools_config

    monkeypatch.setattr(tools_config, "_get_platform_tools", lambda *_args, **_kwargs: set())

    async def fail_executor(_fn):
        raise RuntimeError("API call failed after retries fake-api-token")

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner.hooks = SimpleNamespace(loaded_hooks=False, emit=AsyncMock())
    runner._discord_profile_route_context = lambda *_args, **_kwargs: contextlib.nullcontext()
    runner._run_in_executor_with_context = fail_executor
    runner._draining = False
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._busy_ack_ts = {}

    result = await runner._run_agent(
        message="ping",
        context_prompt="",
        history=[],
        source=_make_discord_source(),
        session_id="session-1",
        session_key="agent:main:discord:guild:chan-1:user-1",
    )

    assert result["failed"] is True
    assert result["partial"] is True
    assert result["completed"] is False
    assert "API call failed after retries" in result["error"]


def test_discord_profile_route_context_uses_routed_profile_home(tmp_path: Path, monkeypatch) -> None:
    root_home = tmp_path / ".hermes"
    profile_home = root_home / "profiles" / "agentx"
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 0}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(root_home))

    runner = object.__new__(gateway_run.GatewayRunner)
    source = _make_discord_source(chat_id="123", chat_name="agentx")
    # YAML can load unquoted route IDs as integers; route lookup must normalize
    # configured keys before comparing to Discord's string chat_id.
    cfg = {"discord": {"profile_routes": {123: "AgentX"}}}

    route = runner._resolve_discord_profile_route(source, cfg)
    assert route == ("agentx", profile_home.resolve())

    with runner._discord_profile_route_context(source, cfg):
        assert gateway_run._active_gateway_hermes_home() == profile_home.resolve()
        assert gateway_run._load_gateway_config()["agent"]["max_turns"] == 0


@pytest.mark.asyncio
async def test_profile_slash_dispatch_runs_under_discord_profile_route(tmp_path: Path, monkeypatch) -> None:
    root_home = tmp_path / ".hermes"
    profile_home = root_home / "profiles" / "agentx"
    root_home.mkdir()
    profile_home.mkdir(parents=True)
    (root_home / "config.yaml").write_text(
        yaml.safe_dump({"discord": {"profile_routes": {"chan-1": "agentx"}}}),
        encoding="utf-8",
    )
    (profile_home / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(root_home))
    monkeypatch.setattr(gateway_run, "_hermes_home", root_home)

    runner = object.__new__(gateway_run.GatewayRunner)
    event = SimpleNamespace(source=_make_discord_source(), get_command_args=lambda: "")

    result = await runner._run_with_discord_profile_route(
        event.source,
        lambda: runner._handle_profile_command(event),
        {"discord": {"profile_routes": {"chan-1": "agentx"}}},
    )

    assert "**Profile:** `agentx`" in result
    assert ".hermes/profiles/agentx`" in result
    assert gateway_run._active_gateway_hermes_home() == root_home


@pytest.mark.asyncio
async def test_background_task_uses_routed_config_for_constructor_kwargs(tmp_path: Path, monkeypatch) -> None:
    root_home = tmp_path / ".hermes"
    profile_home = root_home / "profiles" / "agentx"
    root_home.mkdir()
    profile_home.mkdir(parents=True)
    (root_home / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    routed_cfg = {
        "agent": {"max_turns": 0},
        "provider_routing": {"order": ["routed-provider"], "ignore": ["root-provider"]},
        "fallback_providers": [
            {"provider": "openrouter", "model": "routed-fallback", "key_env": "ROUTED_FALLBACK_KEY"}
        ],
    }
    (profile_home / "config.yaml").write_text(yaml.safe_dump(routed_cfg), encoding="utf-8")
    (profile_home / ".env").write_text("ROUTED_FALLBACK_KEY=profile-fallback-secret\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(root_home))
    monkeypatch.delenv("ROUTED_FALLBACK_KEY", raising=False)
    monkeypatch.setattr(gateway_run, "_hermes_home", root_home)
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: routed_cfg)

    captured: dict = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run_conversation(self, **kwargs):
            return {"final_response": "done"}

    import run_agent

    monkeypatch.setattr(run_agent, "AIAgent", FakeAgent)

    runner = object.__new__(gateway_run.GatewayRunner)
    adapter = SimpleNamespace(
        send=AsyncMock(),
        extract_media=lambda response: ([], response),
        extract_images=lambda response: ([], response),
    )
    runner.adapters = {Platform.DISCORD: adapter}
    runner._session_db = None
    runner._reasoning_config = {}
    runner._service_tier = None
    runner._thread_metadata_for_source = lambda *args, **kwargs: {}
    runner._resolve_session_agent_runtime = lambda **kwargs: (
        "root-model",
        {"api_key": "fake", "provider": "openrouter"},
    )
    runner._resolve_session_reasoning_config = lambda **kwargs: {}
    runner._load_service_tier = lambda: None
    runner._resolve_turn_agent_config = lambda prompt, model, runtime: {
        "model": model,
        "runtime": runtime,
        "request_overrides": None,
    }
    runner._run_in_executor_with_context = lambda fn: asyncio.sleep(0, result=fn())
    runner._cleanup_agent_resources = lambda agent: None

    source = _make_discord_source()
    with runner._discord_profile_route_context(
        source,
        {"discord": {"profile_routes": {"chan-1": "agentx"}}},
    ):
        await runner._run_background_task("do it", source, "task-1")

    assert captured["max_iterations"] == 0
    assert captured["providers_order"] == ["routed-provider"]
    assert captured["providers_ignored"] == ["root-provider"]
    assert captured["fallback_model"] == [
        {
            "provider": "openrouter",
            "model": "routed-fallback",
            "key_env": "ROUTED_FALLBACK_KEY",
            "api_key": "profile-fallback-secret",
        }
    ]
    assert os.getenv("ROUTED_FALLBACK_KEY") is None


def _make_minimal_event(source: SessionSource, text: str = "ping") -> SimpleNamespace:
    return SimpleNamespace(
        source=source,
        text=text,
        internal=True,
        message_type=None,
        message_id="msg-1",
        channel_prompt=None,
        get_command=lambda: None,
        get_command_args=lambda: "",
    )


class _TinySessionStore:
    def __init__(self) -> None:
        self.entry = SimpleNamespace(session_id="session-1", session_key="key-1")

    def get_or_create_session(self, source, *args, **kwargs):
        return self.entry


@pytest.mark.asyncio
async def test_handle_message_runs_full_claimed_turn_under_discord_profile_route(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root_home = tmp_path / ".hermes"
    profile_home = root_home / "profiles" / "agentx"
    root_home.mkdir()
    profile_home.mkdir(parents=True)
    (root_home / "config.yaml").write_text(
        yaml.safe_dump({"discord": {"profile_routes": {"chan-1": "agentx"}}}),
        encoding="utf-8",
    )
    (profile_home / "config.yaml").write_text(
        yaml.safe_dump({"agent": {"max_turns": 0}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(root_home))
    monkeypatch.setattr(gateway_run, "_hermes_home", root_home)

    runner = object.__new__(gateway_run.GatewayRunner)
    source = _make_discord_source()
    event = _make_minimal_event(source)
    store = _TinySessionStore()
    calls: list[str] = []

    runner.session_store = store
    runner._session_key_for_source = lambda _source: "key-1"
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._busy_ack_ts = {}
    runner._begin_session_run_generation = lambda _key: 1
    runner._release_running_agent_state = lambda key, run_generation=None: runner._running_agents.pop(key, None)
    runner._is_telegram_topic_root_lobby = lambda _source: False
    runner._draining = False
    runner.config = SimpleNamespace(quick_commands={})

    async def fake_handle_message_with_agent(_event, _source, _quick_key, _run_generation):
        calls.append("agent")
        assert gateway_run._active_gateway_hermes_home() == profile_home.resolve()
        assert gateway_run._load_gateway_config()["agent"]["max_turns"] == 0
        return {"final_response": "done"}

    async def fake_goal_continuation(*, session_entry, source, final_response):
        calls.append("goal")
        assert session_entry is store.entry
        assert final_response == "done"
        assert gateway_run._active_gateway_hermes_home() == profile_home.resolve()

    runner._handle_message_with_agent = fake_handle_message_with_agent
    runner._post_turn_goal_continuation = fake_goal_continuation

    result = await runner._handle_message(event)

    assert result == {"final_response": "done"}
    assert calls == ["agent", "goal"]
    assert gateway_run._active_gateway_hermes_home() == root_home


@pytest.mark.asyncio
async def test_handle_message_exits_discord_profile_route_when_turn_setup_fails() -> None:
    """A full-turn setup failure must not leak profile overrides or fall back."""

    events: list[object] = []

    class RecordingRouteContext:
        def __enter__(self):
            events.append("enter")
            return None

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", exc_type))
            return False

    runner = object.__new__(gateway_run.GatewayRunner)
    source = _make_discord_source()
    event = _make_minimal_event(source)
    runner.session_store = _TinySessionStore()
    runner._discord_profile_route_context = lambda source, user_config=None: RecordingRouteContext()
    runner._session_key_for_source = lambda _source: "key-1"
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._busy_ack_ts = {}
    runner._begin_session_run_generation = lambda _key: 1
    runner._release_running_agent_state = lambda key, run_generation=None: runner._running_agents.pop(key, None)
    runner._is_telegram_topic_root_lobby = lambda _source: False
    runner._draining = False
    runner.config = SimpleNamespace(quick_commands={})

    async def fail_before_agent(_event, _source, _quick_key, _run_generation):
        raise RuntimeError("setup boom")

    runner._handle_message_with_agent = fail_before_agent
    runner._post_turn_goal_continuation = AsyncMock()

    with pytest.raises(RuntimeError, match="setup boom"):
        await runner._handle_message(event)

    assert events[0] == "enter"
    assert events[-1] == ("exit", RuntimeError)
