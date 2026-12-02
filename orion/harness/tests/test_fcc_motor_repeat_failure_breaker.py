"""fcc_motor installs the repeat-failing-call breaker and logs when it fires."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from orion.fcc.repeat_failure_breaker import BLOCK_MARKER
from orion.harness import fcc_motor as motor
from orion.harness.tests.test_fcc_motor_mcp import _FakeProc, _fake_fcc_env


async def _run(monkeypatch: pytest.MonkeyPatch, lines: list[str], *, reading_only: bool = False) -> list:
    captured: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured.extend(args)
        return _FakeProc(lines)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    async for _ in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-breaker",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
        reading_only=reading_only,
    ):
        pass
    return captured


def _hooks(argv: list) -> list:
    return json.loads(argv[argv.index("--settings") + 1])["hooks"]["PreToolUse"]


def _breaker_entries(argv: list) -> list:
    """The breaker's own entries; the mesh-edge hook (issue #3409) is always installed beside it."""
    return [e for e in _hooks(argv) if "repeat_failure_breaker.py" in e["hooks"][0]["command"]]


def _hook_command(argv: list) -> str:
    (entry,) = _breaker_entries(argv)
    assert entry["matcher"] == "*"
    return entry["hooks"][0]["command"]


def _only_mesh_edge_hook(argv: list) -> bool:
    hooks = _hooks(argv)
    return len(hooks) == 1 and "mesh_edge_hook.py" in hooks[0]["hooks"][0]["command"]


_DONE = ['{"type":"result","result":"Done.","session_id":"s1"}']


@pytest.mark.asyncio
@pytest.mark.parametrize("reading_only", [False, True])
async def test_breaker_hook_installed_with_default_threshold(monkeypatch, reading_only) -> None:
    monkeypatch.delenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", raising=False)
    monkeypatch.delenv("HARNESS_FCC_READING_REFETCH_LIMIT", raising=False)
    monkeypatch.delenv("HARNESS_FCC_READING_TOOL_WINDOW_FRACTION", raising=False)
    argv = await _run(monkeypatch, _DONE, reading_only=reading_only)
    cmd = _hook_command(argv)
    assert "repeat_failure_breaker.py" in cmd and "--threshold 3" in cmd
    assert Path(cmd.split()[1]).is_file()  # the script path the hook runs exists
    # Reading-only turns also get the refetch + tool-window rules (seed c31227dc).
    reading_rules = "--refetch-limit 1 --tool-window-fraction 0.5"
    assert (reading_rules in cmd) is reading_only
    if not reading_only:
        assert cmd.endswith("--threshold 3")


@pytest.mark.asyncio
async def test_reading_rules_survive_repeat_breaker_disabled(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "0")
    monkeypatch.setenv("HARNESS_FCC_READING_REFETCH_LIMIT", "2")
    monkeypatch.setenv("HARNESS_FCC_READING_TOOL_WINDOW_FRACTION", "0.6")
    cmd = _hook_command(await _run(monkeypatch, _DONE, reading_only=True))
    assert "--threshold 0 --refetch-limit 2 --tool-window-fraction 0.6" in cmd


@pytest.mark.asyncio
async def test_reading_rules_all_off_installs_only_the_mesh_edge_hook(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "0")
    monkeypatch.setenv("HARNESS_FCC_READING_REFETCH_LIMIT", "0")
    monkeypatch.setenv("HARNESS_FCC_READING_TOOL_WINDOW_FRACTION", "0")
    assert _only_mesh_edge_hook(await _run(monkeypatch, _DONE, reading_only=True))


def test_invalid_reading_knobs_fall_back_to_defaults(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_READING_REFETCH_LIMIT", "many")
    monkeypatch.setenv("HARNESS_FCC_READING_TOOL_WINDOW_FRACTION", "half")
    assert motor.reading_refetch_limit() == 1
    assert motor.reading_tool_window_fraction() == 0.5


@pytest.mark.asyncio
async def test_breaker_threshold_from_env(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "5")
    assert _hook_command(await _run(monkeypatch, _DONE)).endswith("--threshold 5")


@pytest.mark.asyncio
async def test_breaker_disabled_at_zero_leaves_the_mesh_edge_hook(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "0")
    assert _only_mesh_edge_hook(await _run(monkeypatch, _DONE))


def test_invalid_threshold_falls_back_to_default(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "lots")
    assert motor.repeat_failure_threshold() == 3


@pytest.mark.asyncio
async def test_breaker_fire_is_logged_with_corr_id(monkeypatch, caplog) -> None:
    blocked = {
        "type": "user",
        "message": {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "t9", "is_error": True,
            "content": f"PreToolUse:mcp__firecrawl__firecrawl_scrape hook error: {BLOCK_MARKER} Blocked: ...",
        }]},
    }
    plain_error = {
        "type": "user",
        "message": {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "t8", "is_error": True, "content": "DNS resolution failed",
        }]},
    }
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        await _run(monkeypatch, [json.dumps(plain_error), json.dumps(blocked), *_DONE])
    fired = [r.getMessage() for r in caplog.records if "fcc_repeat_failure_breaker_fired" in r.getMessage()]
    assert len(fired) == 1
    assert "corr=corr-breaker" in fired[0]



# --- round-up turns: the mesh-edge hook gets --gh-read-only (#4141) ----------------------------

def _mesh_edge_command(argv: list) -> str:
    (entry,) = [e for e in _hooks(argv) if "mesh_edge_hook.py" in e["hooks"][0]["command"]]
    return entry["hooks"][0]["command"]


@pytest.mark.parametrize("gh_read_only", [False, True])
def test_build_claude_argv_flags_the_mesh_edge_hook_only_when_read_only(gh_read_only) -> None:
    from orion.fcc.mesh_edge_hook import READ_ONLY_FLAG

    for kwargs in ({}, {"resume_session_id": "s1"}):
        argv = motor.build_claude_argv(claude_bin="claude", model_id="m", prompt="p", correlation_id="c",
                                       gh_read_only=gh_read_only, **kwargs)
        assert (READ_ONLY_FLAG in _mesh_edge_command(argv)) is gh_read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("gh_read_only", [False, True])
async def test_run_fcc_turn_passes_read_only_to_the_spawned_argv(monkeypatch, gh_read_only) -> None:
    from orion.fcc.mesh_edge_hook import READ_ONLY_FLAG

    captured: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured.extend(args)
        return _FakeProc(_DONE)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    async for _ in motor.run_fcc_turn(
        prompt="hello", fcc_model_label="MODEL_HAIKU", correlation_id="corr-ro", workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude", timeout_sec=30.0,
        gh_read_only=gh_read_only,
    ):
        pass
    assert (READ_ONLY_FLAG in _mesh_edge_command(captured)) is gh_read_only


@pytest.mark.asyncio
async def test_a_read_only_turn_never_tries_the_warm_pool(monkeypatch, caplog) -> None:
    # A warm slot's hooks are fixed at spawn without the flag, so a read-only turn must spawn.
    from orion.harness import fcc_warm_pool

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return _FakeProc(_DONE)

    async def no_warm(**_: Any):
        raise AssertionError("a read-only turn must not acquire a warm slot")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.setattr(fcc_warm_pool, "get_warm_pool", lambda: object())
    monkeypatch.setattr(motor, "_acquire_warm_turn", no_warm)
    caplog.set_level(logging.INFO, logger=motor.logger.name)
    async for _ in motor.run_fcc_turn(
        prompt="hello", fcc_model_label="MODEL_HAIKU", correlation_id="corr-ro-warm", workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude", timeout_sec=30.0,
        chat_reply=True, gh_read_only=True,
    ):
        pass
    assert "decision=spawn:gh_read_only" in caplog.text
