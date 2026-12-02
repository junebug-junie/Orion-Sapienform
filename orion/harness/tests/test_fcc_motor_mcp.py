from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, List

import pytest

from orion.harness import fcc_motor as motor


class _FakeStream:
    def __init__(self, lines: List[bytes]) -> None:
        self._lines = list(lines)
        self._idx = 0

    async def readline(self) -> bytes:
        if self._idx >= len(self._lines):
            return b""
        line = self._lines[self._idx]
        self._idx += 1
        await asyncio.sleep(0)
        return line


class _BlockingAfterLinesStream(_FakeStream):
    async def readline(self) -> bytes:
        if self._idx >= len(self._lines):
            await asyncio.sleep(3600)
            return b""
        return await super().readline()


class _FakeProc:
    def __init__(
        self,
        stdout_lines: List[str],
        returncode: int = 0,
        *,
        block_after_stdout: bool = False,
    ) -> None:
        stream_cls = _BlockingAfterLinesStream if block_after_stdout else _FakeStream
        self.stdout = stream_cls([ln.encode("utf-8") + b"\n" for ln in stdout_lines])
        self.stderr = _FakeStream([])
        self.returncode = returncode
        self.killed = False

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode


def _fake_fcc_env(_path: Any) -> dict[str, str]:
    return {"MODEL_HAIKU": "claude-haiku-test"}


def test_stream_stall_timeout_defaults_below_turn_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", raising=False)
    assert motor._stream_stall_timeout_sec(900.0) == motor.DEFAULT_STREAM_STALL_TIMEOUT_SEC


def test_stream_stall_timeout_can_be_disabled_to_turn_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "0")
    assert motor._stream_stall_timeout_sec(900.0) == 900.0


@pytest.mark.asyncio
async def test_run_fcc_turn_fails_fast_on_stalled_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message that never completes must not hang for the whole turn budget.

    Reproduces the live incident (corr=59915360, 2026-07-12): a two-word
    greeting streamed 540KB from the upstream model with zero stream-json
    output before the whole-turn timeout would have fired. Before this cap,
    readline() waited up to `timeout_sec` *per line*, so this looked identical
    to a healthy turn until the full 900s budget ran out.
    """
    proc = _FakeProc(
        ['{"type":"system","subtype":"init"}'],
        block_after_stdout=True,
    )

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "0.01")

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-stall",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        events.append(ev)

    assert [ev["type"] for ev in events] == ["step", "error"]
    assert events[-1]["error_code"] == "fcc_stream_stalled"
    assert events[-1]["steps_seen"] == 1
    assert proc.killed is True


@pytest.mark.asyncio
async def test_run_fcc_turn_fails_fast_on_draft_length_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft that keeps streaming text without ever finishing the turn must be

    killed once accumulated chars cross the context ceiling, instead of being
    allowed to run away (live incident: an FCC draft narrated a fabricated
    multi-turn dialogue instead of stopping after one bounded reply — it
    completed and was caught downstream by finalize, but a worse case could
    burn far more compute before finishing). This mirrors the existing
    stream-stall-timeout safety valve above, but caps total draft size rather
    than per-line silence.
    """
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "20")
    monkeypatch.setenv("ORION_FCC_CHARS_PER_TOKEN", "1")
    # ceiling_chars = 20 * 1 = 20

    proc = _FakeProc(
        [
            '{"type":"assistant","message":{"content":[{"type":"text","text":"0123456789"}]}}',
            '{"type":"assistant","message":{"content":[{"type":"text","text":"9876543210"}]}}',
        ],
    )

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hi",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-draft-ceiling",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        events.append(ev)

    assert events[-1]["type"] == "error"
    assert events[-1]["error_code"] == "fcc_context_ceiling_exceeded"
    assert proc.killed is True


@pytest.mark.asyncio
async def test_run_fcc_turn_normal_turn_unaffected_by_draft_length_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal, well-under-budget turn must not trip the new hard ceiling."""

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return _FakeProc(
            [
                '{"type":"assistant","message":{"content":[{"type":"text","text":"Hi there."}]}}',
                '{"type":"result","result":"Hi there.","session_id":"s1"}',
            ],
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.delenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", raising=False)
    monkeypatch.delenv("ORION_FCC_CHARS_PER_TOKEN", raising=False)

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-draft-ceiling-ok",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        events.append(ev)

    assert [ev["type"] for ev in events] == ["step", "step", "final"]
    assert all(ev["type"] != "error" for ev in events)
    assert all(ev.get("error_code") != "fcc_context_ceiling_exceeded" for ev in events)


@pytest.mark.asyncio
async def test_run_fcc_turn_does_not_kill_on_terminal_result_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A "result" event is the CLI's own signal the turn already finished --

    it must never be treated as ceiling-exceeding runaway, even though
    measure_step_payload_chars has no result-specific branch and falls back
    to json.dumps(raw) for it (re-measuring text already counted via the
    preceding assistant deltas, which alone can push budget_chars over a
    tight ceiling on the very event that completes the turn). Regression
    test for a review finding on this same patch: before the fix, this
    scenario killed an already-finished process and discarded its answer as
    fcc_context_ceiling_exceeded instead of yielding it.
    """
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "30")
    monkeypatch.setenv("ORION_FCC_CHARS_PER_TOKEN", "1")
    # ceiling_chars = 30; prompt "hi" (2 chars) + assistant delta (17 chars)
    # = budget_chars 19, still under ceiling. The result event's own
    # json.dumps(raw) fallback size (well over 11 chars of headroom, since
    # it restates the answer text plus JSON structure/session_id) is what
    # used to push budget_chars over 30 on the completing event.
    proc = _FakeProc(
        [
            '{"type":"assistant","message":{"content":[{"type":"text","text":"0123456789012345"}]}}',
            '{"type":"result","result":"0123456789012345","session_id":"s1"}',
        ],
    )

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hi",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-draft-ceiling-result-guard",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        events.append(ev)

    assert all(ev["type"] != "error" for ev in events)
    assert events[-1]["type"] == "final"
    assert events[-1]["llm_response"] == "0123456789012345"
    assert proc.killed is False


@pytest.mark.asyncio
async def test_run_fcc_turn_whole_turn_timeout_wins_near_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Near the whole-turn deadline, fcc_timeout fires, not fcc_stream_stalled."""
    proc = _FakeProc([], block_after_stdout=True)

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    # Stall cap far larger than the turn budget: the turn deadline must win.
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "3600")

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-turn-timeout",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=0.01,
    ):
        events.append(ev)

    assert [ev["type"] for ev in events] == ["error"]
    assert events[-1]["error_code"] == "fcc_timeout"
    assert proc.killed is True


@pytest.mark.asyncio
async def test_run_fcc_turn_adds_mcp_config_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_argv: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured_argv.extend(args)
        return _FakeProc([
            '{"type":"result","result":"Done.","session_id":"s1"}',
        ])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: Path("/tmp/fake-mcp.json"))
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    fake_cfg = Path("/tmp/fake-mcp.json")
    fake_cfg.write_text(
        '{"mcpServers":{"github":{},"firecrawl":{}}}',
        encoding="utf-8",
    )

    async for _ in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-mcp",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        pass

    assert "--mcp-config" in captured_argv
    assert "/tmp/fake-mcp.json" in [str(x) for x in captured_argv]
    assert "--allowedTools" in captured_argv
    idx = captured_argv.index("--allowedTools")
    assert captured_argv[idx + 1] == "mcp__github"
    assert captured_argv[idx + 2] == "mcp__firecrawl"
    # No --disallowedTools: `Bash(gh *)` used to be denied here, which beat
    # bypassPermissions and left Orion with no way to run `gh pr create`
    # (the github MCP server is read-only, so no create_pull_request either).
    # See extend_mcp_argv()'s docstring.
    assert "--disallowedTools" not in captured_argv
    ss_idx = captured_argv.index("--setting-sources")
    assert captured_argv[ss_idx + 1] == "user,local"


@pytest.mark.asyncio
async def test_run_fcc_turn_omits_mcp_config_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_argv: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured_argv.extend(args)
        return _FakeProc([
            '{"type":"result","result":"Done.","session_id":"s1"}',
        ])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)

    async for _ in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-no-mcp",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        pass

    assert "--mcp-config" not in captured_argv
    assert "--allowedTools" not in captured_argv


@pytest.mark.asyncio
async def test_run_fcc_turn_hook_mode_allows_context_mode_plugin_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_argv: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured_argv.extend(args)
        return _FakeProc([
            '{"type":"result","result":"Done.","session_id":"s1"}',
        ])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    fake_cfg = tmp_path / "hooks-mcp.json"
    fake_cfg.write_text(
        '{"mcpServers":{"github":{},"firecrawl":{}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: fake_cfg)

    async for _ in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-hooks-argv",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        pass

    assert "--allowedTools" in captured_argv
    idx = captured_argv.index("--allowedTools")
    assert captured_argv[idx + 1] == "mcp__github"
    assert captured_argv[idx + 2] == "mcp__firecrawl"
    assert captured_argv[idx + 3] == "mcp__plugin_context-mode_context-mode"


@pytest.mark.asyncio
async def test_run_fcc_turn_surfaces_mcp_preflight_error_code(monkeypatch: pytest.MonkeyPatch) -> None:
    from orion.fcc.mcp_config import McpPreflightError

    def _raise_preflight(**_kwargs: Any) -> Path:
        raise McpPreflightError(error_code="fcc_mcp_github_missing", message="Missing GITHUB_PAT in FCC env")

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        raise AssertionError("should not spawn")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", _raise_preflight)
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-preflight",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        events.append(ev)

    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["error_code"] == "fcc_mcp_github_missing"


def test_maybe_render_mcp_config_returns_none_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)
    assert motor._maybe_render_mcp_config(correlation_id="corr-off") is None


def test_maybe_render_mcp_config_wires_orion_fcc_render(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {"GITHUB_PAT": "ghp_motor_int", "FIRECRAWL_API_KEY": "fc_motor_int"},
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-motor-render")
    try:
        assert path is not None
        assert path.name == "corr-motor-render.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["mcpServers"]["github"]["env"]["GITHUB_PERSONAL_ACCESS_TOKEN"] == "ghp_motor_int"
        assert data["mcpServers"]["firecrawl"]["env"]["FIRECRAWL_API_KEY"] == "fc_motor_int"
        assert "orion-aitown" not in data["mcpServers"]
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_maybe_render_mcp_config_passes_github_toolsets_from_fcc_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {
            "GITHUB_PAT": "ghp_motor_ts",
            "FIRECRAWL_API_KEY": "fc_motor_ts",
            "GITHUB_TOOLSETS": "repos,pull_requests,issues",
            "GITHUB_READ_ONLY": "0",
        },
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-motor-toolsets")
    try:
        assert path is not None
        github_env = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["github"]["env"]
        assert github_env["GITHUB_TOOLSETS"] == "repos,pull_requests,issues"
        assert github_env["GITHUB_READ_ONLY"] == "0"
    finally:
        mcp_config.cleanup_mcp_config(path)
    # A session round-up turn (#4141): the GitHub MCP server is read-only whatever ~/.fcc/.env says.
    path = motor._maybe_render_mcp_config(correlation_id="corr-motor-ro", github_read_only=True)
    try:
        github_env = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["github"]["env"]
        assert github_env["GITHUB_READ_ONLY"] == "1"
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_maybe_render_mcp_config_defaults_github_toolsets_when_env_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {"GITHUB_PAT": "ghp_motor_def", "FIRECRAWL_API_KEY": "fc_motor_def"},
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-motor-toolset-default")
    try:
        assert path is not None
        github_env = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["github"]["env"]
        assert github_env["GITHUB_TOOLSETS"] == "repos,pull_requests"
        assert github_env["GITHUB_READ_ONLY"] == "1"
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_maybe_render_mcp_config_wires_self_index_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_GITNEXUS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_DIR", str(tmp_path / "ctx-data"))
    monkeypatch.setenv("HARNESS_FCC_WORKSPACE", "/mnt/scripts/Orion-Sapienform")
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {"GITHUB_PAT": "ghp_selfidx", "FIRECRAWL_API_KEY": "fc_selfidx"},
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-self-index")
    try:
        assert path is not None
        servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
        assert servers["gitnexus"] == {"type": "stdio", "command": "gitnexus", "args": ["mcp"]}
        cm_env = servers["context-mode"]["env"]
        assert cm_env["CONTEXT_MODE_PROJECT_DIR"] == "/mnt/scripts/Orion-Sapienform"
        assert cm_env["CONTEXT_MODE_DIR"] == str(tmp_path / "ctx-data")
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_maybe_render_mcp_config_hook_mode_skips_standalone_context_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_GITNEXUS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_DIR", str(tmp_path / "ctx-data"))
    monkeypatch.setenv("HARNESS_FCC_WORKSPACE", "/mnt/scripts/Orion-Sapienform")
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {"GITHUB_PAT": "ghp_hooks", "FIRECRAWL_API_KEY": "fc_hooks"},
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-hooks-mode")
    try:
        assert path is not None
        servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
        assert "context-mode" not in servers
        assert "gitnexus" in servers
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_maybe_render_mcp_config_self_index_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import orion.fcc.mcp_config as mcp_config

    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_AITOWN_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.setattr(
        motor,
        "load_fcc_env",
        lambda _p: {"GITHUB_PAT": "ghp_defaults", "FIRECRAWL_API_KEY": "fc_defaults"},
    )
    monkeypatch.setattr(motor, "expand_env_path", lambda _p: Path("/fake/.fcc/.env"))
    monkeypatch.setattr(mcp_config.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    path = motor._maybe_render_mcp_config(correlation_id="corr-self-index-off")
    try:
        assert path is not None
        servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
        assert "gitnexus" not in servers
        assert "context-mode" not in servers
    finally:
        mcp_config.cleanup_mcp_config(path)


def test_harness_aitown_env_overrides_convex_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_AITOWN_CONVEX_URL", "http://host.docker.internal:3210")
    base = {"AITOWN_CONVEX_URL": "http://127.0.0.1:3210", "AITOWN_ADMIN_KEY": "k"}
    merged = motor._harness_aitown_env(base)
    assert merged["AITOWN_CONVEX_URL"] == "http://host.docker.internal:3210"
    assert merged["AITOWN_ADMIN_KEY"] == "k"


def test_build_subprocess_env_sets_context_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "65536")
    monkeypatch.setenv("HARNESS_FCC_FILE_READ_MAX_TOKENS", "8192")
    monkeypatch.setenv("HARNESS_FCC_AUTOCOMPACT_PCT_OVERRIDE", "70")
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    assert env["CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"] == "8192"
    assert env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "70"


def test_build_subprocess_env_hook_mode_sets_context_mode_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_WORKSPACE", "/mnt/scripts/Orion-Sapienform")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_DIR", str(tmp_path / "ctx-data"))
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert env["CONTEXT_MODE_PLATFORM"] == "claude-code"
    assert env["CONTEXT_MODE_PROJECT_DIR"] == "/mnt/scripts/Orion-Sapienform"
    assert env["CONTEXT_MODE_DIR"] == str(tmp_path / "ctx-data")


def test_build_subprocess_env_hook_mode_uses_fallback_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    monkeypatch.delenv("HARNESS_FCC_WORKSPACE", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_DIR", raising=False)
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert env["CONTEXT_MODE_PLATFORM"] == "claude-code"
    assert env["CONTEXT_MODE_PROJECT_DIR"] == motor.os.getcwd()
    assert env["CONTEXT_MODE_DIR"] == "/var/lib/orion/context-mode"


def test_build_subprocess_env_no_context_mode_keys_without_hook_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", raising=False)
    monkeypatch.delenv("CONTEXT_MODE_PLATFORM", raising=False)
    monkeypatch.delenv("CONTEXT_MODE_PROJECT_DIR", raising=False)
    monkeypatch.delenv("CONTEXT_MODE_DIR", raising=False)
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert "CONTEXT_MODE_PLATFORM" not in env
    assert "CONTEXT_MODE_PROJECT_DIR" not in env
    assert "CONTEXT_MODE_DIR" not in env


def test_build_subprocess_env_enables_tool_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENABLE_TOOL_SEARCH", raising=False)
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert env["ENABLE_TOOL_SEARCH"] == "true"


def test_build_subprocess_env_preserves_tool_search_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_TOOL_SEARCH", "false")
    env = motor._build_subprocess_env(fcc_server_url="http://127.0.0.1:8082", auth_token="tok")
    assert env["ENABLE_TOOL_SEARCH"] == "false"


@pytest.mark.asyncio
async def test_run_fcc_turn_root_uses_bypass_permissions_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_argv: list = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured_argv.extend(args)
        return _FakeProc([
            '{"type":"result","result":"Done.","session_id":"s1"}',
        ])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor.os, "geteuid", lambda: 0)
    monkeypatch.setenv("HARNESS_FCC_SKIP_PERMISSIONS", "true")

    async for _ in motor.run_fcc_turn(
        prompt="hello",
        fcc_model_label="MODEL_HAIKU",
        correlation_id="corr-dontask",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=30.0,
    ):
        pass

    assert "--permission-mode" in captured_argv
    assert "bypassPermissions" in captured_argv
    assert "--dangerously-skip-permissions" not in captured_argv


def test_should_skip_claude_permissions_env_false_overrides_non_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(motor.os, "geteuid", lambda: 1000)
    monkeypatch.setenv("HARNESS_FCC_SKIP_PERMISSIONS", "false")
    assert motor._should_skip_claude_permissions() is False



def test_build_subprocess_env_stamps_the_turn_deadline() -> None:
    """The sandbox has no other way to learn its own budget: the value lives in
    the harness-governor's `HARNESS_FCC_TIMEOUT_SEC` and the prompt is built by
    a different service. Stamping it here makes the only number Orion can read
    the same one the timeout loop enforces."""
    from orion.harness import fcc_motor as motor

    env = motor._build_subprocess_env(
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        turn_budget_sec=1600.0,
        turn_deadline_epoch=1_800_000_123.7,
        turn_step_stall_sec=180.0,
    )
    assert env["ORION_TURN_BUDGET_SEC"] == "1600"
    # Integer seconds, because the consumer is `date +%s` in a shell.
    assert env["ORION_TURN_DEADLINE_EPOCH"] == "1800000123"
    assert env["ORION_TURN_STEP_STALL_SEC"] == "180"


def test_build_subprocess_env_omits_the_deadline_when_it_is_not_known() -> None:
    """A stale value inherited from the parent env would be worse than absence:
    the prompt tells Orion to subtract it from `date +%s`, so a wrong epoch
    reads as a confident, specific, wrong amount of time remaining."""
    from orion.harness import fcc_motor as motor

    env = motor._build_subprocess_env(
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok"
    )
    assert "ORION_TURN_BUDGET_SEC" not in env
    assert "ORION_TURN_DEADLINE_EPOCH" not in env
    assert "ORION_TURN_STEP_STALL_SEC" not in env


def test_build_subprocess_env_clears_a_deadline_inherited_from_the_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`os.environ.copy()` would carry an enclosing turn's deadline into a turn
    that has none of its own. That does not read as unknown -- the prompt
    subtracts it from `date +%s`, so it reads as a specific (probably negative)
    amount of time remaining."""
    from orion.harness import fcc_motor as motor

    monkeypatch.setenv("ORION_TURN_BUDGET_SEC", "900")
    monkeypatch.setenv("ORION_TURN_DEADLINE_EPOCH", "1")
    monkeypatch.setenv("ORION_TURN_STEP_STALL_SEC", "60")
    env = motor._build_subprocess_env(
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok"
    )
    assert "ORION_TURN_BUDGET_SEC" not in env
    assert "ORION_TURN_DEADLINE_EPOCH" not in env
    assert "ORION_TURN_STEP_STALL_SEC" not in env


@pytest.mark.asyncio
async def test_reading_motor_can_only_fetch_and_search(monkeypatch, tmp_path):
    """Inspect actual spawn argv/env: article text cannot reach shell or graphs."""
    captured = {}
    proc = _FakeProc(['{"type":"result","result":"source candidate","is_error":false}'])
    async def fake_exec(*args, **kwargs):
        captured.update(argv=list(args), env=kwargs["env"])
        return proc
    async def no_probe(*args, **kwargs):
        return None, None
    def config(**kwargs):
        assert kwargs["reading_only"] is True
        path = tmp_path / "reader.json"
        path.write_text('{"mcpServers":{}}')
        return path
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "probe_route_runtime", no_probe)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", lambda _: {"MODEL_HAIKU": "claude-haiku-test", "ORION_CURIOSITY_PG_DSN": "private-dsn"})
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", config)
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    events = [event async for event in motor.run_fcc_turn(
        prompt="Read this source", correlation_id="reader-test", fcc_model_label="MODEL_HAIKU",
        workspace=str(tmp_path), fcc_server_url="http://127.0.0.1:8082", auth_token="test",
        claude_bin="claude", timeout_sec=1, reading_only=True,
    )]
    argv = captured["argv"]
    assert argv[argv.index("--tools") + 1] == "WebFetch,WebSearch"
    assert "--strict-mcp-config" in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert "mcp__plugin_context-mode_context-mode" not in argv
    assert "ORION_CURIOSITY_PG_DSN" not in captured["env"]
    assert events[-1]["type"] == "final"


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_size,should_fail", [(20, False), (500, True)])
async def test_thinking_progress_is_not_draft_or_grammar(
    monkeypatch: pytest.MonkeyPatch, thinking_size: int, should_fail: bool
) -> None:
    import json

    progress = json.dumps({"type": "system", "subtype": "thinking_tokens",
        "estimated_tokens": 1, "estimated_tokens_delta": 1,
        "session_id": "session", "uuid": "progress-event"})
    proc = _FakeProc([progress] * 2500 + [
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": "x" * thinking_size}]}}),
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "text", "text": "Evidence verified."}]}}),
        json.dumps({"type": "result", "result": "Evidence verified."}),
    ])

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "200")
    monkeypatch.setenv("ORION_FCC_CHARS_PER_TOKEN", "1")
    events = [ev async for ev in motor.run_fcc_turn(
        prompt="inspect", fcc_model_label="MODEL_HAIKU", correlation_id="progress-budget",
        workspace="/tmp", fcc_server_url="http://127.0.0.1:8082", auth_token="tok",
        claude_bin="claude", timeout_sec=30.0,
    )]
    assert proc.killed is should_fail
    if should_fail:
        assert events[-1]["error_code"] == "fcc_context_ceiling_exceeded"
    else:
        assert events[-1]["type"] == "final"
        assert events[-1]["llm_response"] == "Evidence verified."
        assert len([ev for ev in events if ev["type"] == "step"]) == 3
