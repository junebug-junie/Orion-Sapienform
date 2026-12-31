"""Warm FCC chat pool (spec L5): per-turn values, context isolation, lifecycle, fallback.

Every model call goes to a local stub HTTP server. The ``claude`` binary is
``fake_claude_stream.py``, which speaks the stream-json shapes the real CLI
2.1.291 produced (PR report). Real processes, a real relay, a real stub.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest
import pytest_asyncio

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")

from orion.harness import fcc_motor as motor  # noqa: E402
from orion.harness import fcc_warm_pool as wp  # noqa: E402
from orion.harness.fcc_warm_relay import CORRELATION_HEADER  # noqa: E402
from orion.llm.resource_lease import GPU_LEASE_HEADER, decode_gpu_lease_header  # noqa: E402

FAKE = Path(__file__).with_name("fake_claude_stream.py")


def _lease(lease_id: str) -> Dict[str, Any]:
    return {"lease_id": lease_id, "generation": 1, "role": "chat-gpu0", "holder": "test"}


class _Stub:
    """Records every upstream request; answers like a minimal Messages API."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # noqa: D401
                pass

            def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _record(self, body: Any) -> None:
                with stub.lock:
                    stub.requests.append(
                        {"method": self.command, "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
                    )

            def do_GET(self):
                self._record(None)
                if self.path.endswith("/health"):
                    return self._send(200, b'{"ok":true}')
                return self._send(200, b'{"data":[],"has_more":false}')

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else None
                self._record(body)
                if "/sse/" in self.path:
                    payload = b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                    return self._send(200, payload, "text/event-stream")
                msgs = (body or {}).get("messages") or []
                last = str(msgs[-1]["content"]) if msgs else ""
                if "SLOW" in last:
                    time.sleep(0.8)
                text = f"echo:{last[:60]}"
                out = {"id": "m", "type": "message", "role": "assistant", "model": "stub-model",
                       "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                       "usage": {"input_tokens": 1, "output_tokens": 1}}
                return self._send(200, json.dumps(out).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def messages_requests(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [r for r in self.requests if r["method"] == "POST" and r["path"].endswith("/v1/messages")]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    s = _Stub()
    yield s
    s.close()


@pytest.fixture
def env_setup(tmp_path, monkeypatch, stub):
    fcc_env = tmp_path / "fcc.env"
    fcc_env.write_text("MODEL_SONNET=llamacpp/chat\nMODEL_AGENT=llamacpp/agent\n", encoding="utf-8")
    wrapper = tmp_path / "claude"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    spawn_log = tmp_path / "spawns.jsonl"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("HARNESS_FCC_ENV_PATH", str(fcc_env))
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "false")
    monkeypatch.setenv("HARNESS_FCC_REPEAT_FAILURE_THRESHOLD", "0")
    monkeypatch.setenv("HARNESS_FCC_SKIP_PERMISSIONS", "false")
    monkeypatch.setenv("HARNESS_LLM_GATEWAY_URL", stub.base + "/gw")
    monkeypatch.setenv("FAKE_CLAUDE_SPAWN_LOG", str(spawn_log))
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_CUSTOM_HEADERS", *motor.TURN_CLOCK_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)
    return {"wrapper": str(wrapper), "spawn_log": spawn_log, "workspace": str(workspace), "tmp": tmp_path}


def _spawns(env_setup) -> List[Dict[str, Any]]:
    path = env_setup["spawn_log"]
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def _start_pool(env_setup, stub, **overrides) -> wp.WarmPool:
    cfg = dict(
        size=1,
        relay_port=0,
        claude_bin=env_setup["wrapper"],
        workspace=env_setup["workspace"],
        fcc_server_url=stub.base + "/fcc",
        auth_token="fcc-token",
        state_dir=str(env_setup["tmp"] / "state"),
        health_interval_sec=3600.0,
        spawn_timeout_sec=20.0,
        clear_timeout_sec=5.0,
    )
    cfg.update(overrides)
    pool = await wp.start_warm_pool(wp.WarmPoolConfig(**cfg))
    await _wait_idle(pool, cfg["size"])
    return pool


async def _wait_idle(pool: wp.WarmPool, n: int, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if sum(1 for s in pool._slots if s.state == "idle") >= n:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"pool never reached {n} idle slot(s): {pool.status()}")


async def _turn(env_setup, stub, prompt: str, corr: str, **kw) -> List[Dict[str, Any]]:
    kwargs = dict(
        prompt=prompt,
        correlation_id=corr,
        fcc_model_label="MODEL_SONNET",
        workspace=env_setup["workspace"],
        fcc_server_url=stub.base + "/fcc",
        auth_token="fcc-token",
        claude_bin=env_setup["wrapper"],
        timeout_sec=15.0,
        chat_reply=True,
    )
    kwargs.update(kw)
    return [frame async for frame in motor.run_fcc_turn(**kwargs)]


def _terminal(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    return [f for f in frames if f["type"] in ("final", "error")][-1]


def _docker_header(cfg_dir: Path) -> Any:
    data = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    return (data.get("HttpHeaders") or {}).get("X-Orion-Turn")


def _pid(pool: wp.WarmPool, idx: int = 0):
    return getattr(pool._slots[idx].proc, "pid", None)


@pytest_asyncio.fixture
async def pool_cleanup():
    yield
    await wp.stop_warm_pool()


# ---------------------------------------------------------------- per-turn values


@pytest.mark.asyncio
async def test_lease_header_and_upstream_follow_the_current_turn(env_setup, stub, pool_cleanup, caplog):
    caplog.set_level(logging.INFO)
    pool = await _start_pool(env_setup, stub)
    pid = _pid(pool)

    a = _terminal(await _turn(env_setup, stub, "turn A", "corr-A", gpu_lease=_lease("lease-A")))
    b = _terminal(await _turn(env_setup, stub, "turn B", "corr-B"))
    c = _terminal(await _turn(env_setup, stub, "turn C", "corr-C", gpu_lease=_lease("lease-C")))

    for frame, text in ((a, "turn A"), (b, "turn B"), (c, "turn C")):
        assert frame["type"] == "final", frame
        assert frame["llm_response"] == f"echo:{text}"
        assert frame["metadata"]["fcc_spawn_mode"] == "warm"
        assert isinstance(frame["metadata"]["fcc_spawn_or_acquire_ms"], int)
        assert isinstance(frame["metadata"]["fcc_first_event_ms"], int)

    reqs = {r["headers"][CORRELATION_HEADER.lower()]: r for r in stub.messages_requests()}
    assert set(reqs) == {"corr-A", "corr-B", "corr-C"}
    # Leased turns go to the gateway with THEIR lease; the unleased one to FCC with none.
    assert reqs["corr-A"]["path"].startswith("/gw/")
    assert decode_gpu_lease_header(reqs["corr-A"]["headers"][GPU_LEASE_HEADER.lower()]).lease_id == "lease-A"
    assert reqs["corr-A"]["headers"]["authorization"] == "Bearer orion-resource-lease"
    assert reqs["corr-B"]["path"].startswith("/fcc/")
    assert GPU_LEASE_HEADER.lower() not in reqs["corr-B"]["headers"]
    assert reqs["corr-B"]["headers"]["authorization"] == "Bearer fcc-token"
    assert decode_gpu_lease_header(reqs["corr-C"]["headers"][GPU_LEASE_HEADER.lower()]).lease_id == "lease-C"

    # One process served all three, and it was never respawned.
    assert [s for s in _spawns(env_setup) if s["streaming"]] == [{"pid": pid, "streaming": True, "model": "llamacpp/chat"}]
    assert not [s for s in _spawns(env_setup) if not s["streaming"]]
    assert _pid(pool) == pid
    # Telemetry line per turn, with the correlation id.
    timing = [r.getMessage() for r in caplog.records if "fcc_turn_start_timing" in r.getMessage()]
    assert any("corr=corr-B mode=warm spawn_or_acquire_ms=" in m for m in timing)
    # The relay is unbound between turns.
    assert pool.registry.binding(pool._slots[0].slot_id) is None


@pytest.mark.asyncio
async def test_clear_isolates_context_between_turns(env_setup, stub, pool_cleanup):
    await _start_pool(env_setup, stub)
    first = _terminal(await _turn(env_setup, stub, "SECRET_ALPHA remember this", "corr-1"))
    second = _terminal(await _turn(env_setup, stub, "what did I say?", "corr-2"))
    assert first["type"] == second["type"] == "final"
    reqs = {r["headers"][CORRELATION_HEADER.lower()]: r for r in stub.messages_requests()}
    second_body = json.dumps(reqs["corr-2"]["body"])
    assert "SECRET_ALPHA" not in second_body
    assert reqs["corr-2"]["body"]["messages"] == [{"role": "user", "content": "what did I say?"}]
    assert first["metadata"]["claude_session_id"] != second["metadata"]["claude_session_id"]


def test_fake_cli_would_leak_without_clear(env_setup, stub, monkeypatch):
    """Control: without /clear the fake sends the previous prompt upstream, so the
    isolation test above can actually fail."""
    import subprocess

    env = dict(os.environ, ANTHROPIC_BASE_URL=stub.base + "/fcc", ANTHROPIC_AUTH_TOKEN="t")
    lines = "".join(
        json.dumps({"type": "user", "message": {"role": "user", "content": t}}) + "\n"
        for t in ("SECRET_ALPHA one", "two")
    )
    subprocess.run([env_setup["wrapper"], "-p", "--input-format", "stream-json"], input=lines,
                   text=True, env=env, capture_output=True, timeout=30, check=True)
    assert "SECRET_ALPHA" in json.dumps(stub.messages_requests()[-1]["body"])


@pytest.mark.asyncio
async def test_turn_clock_reaches_bash_through_env_file_not_process_env(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub)
    before = time.time()
    one = _terminal(await _turn(env_setup, stub, "ENVFILE", "corr-1", timeout_sec=111.0))
    two = _terminal(await _turn(env_setup, stub, "ENVFILE", "corr-2", timeout_sec=222.0))
    seen1 = json.loads(one["llm_response"].removeprefix("CLOCK "))
    seen2 = json.loads(two["llm_response"].removeprefix("CLOCK "))
    assert seen1["ORION_TURN_BUDGET_SEC"] == "111"
    assert seen2["ORION_TURN_BUDGET_SEC"] == "222"
    assert abs(int(seen2["ORION_TURN_DEADLINE_EPOCH"]) - (before + 222)) < 5
    assert seen2["ORION_TURN_STEP_STALL_SEC"] == "222"  # stall cap clamps to the turn budget
    # The turn's own id reaches Bash the same way (dig look stamps its act with it), per turn.
    assert (seen1["ORION_TURN_CORRELATION_ID"], seen2["ORION_TURN_CORRELATION_ID"]) == ("corr-1", "corr-2")
    # Frozen process env never carries a turn's clock.
    environ = Path(f"/proc/{_pid(pool)}/environ")
    if environ.exists():
        raw = environ.read_bytes().decode(errors="replace")
        assert "ORION_TURN_DEADLINE_EPOCH" not in raw
        assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY=1" in raw
        assert GPU_LEASE_HEADER not in raw


@pytest.mark.asyncio
async def test_warm_slot_docker_config_reaches_mcp_subprocesses_and_clears_between_turns(
    env_setup, stub, pool_cleanup, monkeypatch
):
    """Issue #5574: long-lived MCP servers (e.g. context-mode) inherit process env, not CLAUDE_ENV_FILE."""
    pool = await _start_pool(env_setup, stub)
    slot = pool._slots[0]
    one = _terminal(await _turn(env_setup, stub, "DOCKERCFG", "corr-mcp-1"))
    two = _terminal(await _turn(env_setup, stub, "DOCKERCFG", "corr-mcp-2"))
    assert one["metadata"]["fcc_spawn_mode"] == "warm"
    assert two["metadata"]["fcc_spawn_mode"] == "warm"
    seen1 = json.loads(one["llm_response"].removeprefix("DOCKERCFG "))
    seen2 = json.loads(two["llm_response"].removeprefix("DOCKERCFG "))
    assert seen1["docker_config"] and seen1["docker_config"] == seen2["docker_config"]
    assert seen1["x_orion_turn"] == "corr-mcp-1"
    assert seen2["x_orion_turn"] == "corr-mcp-2"
    # After turn release (idle), X-Orion-Turn is cleared so no prior turn id lingers.
    await _wait_idle(pool, 1)
    idle_cfg = json.loads((Path(seen2["docker_config"]) / "config.json").read_text(encoding="utf-8"))
    assert "X-Orion-Turn" not in (idle_cfg.get("HttpHeaders") or {})
    assert slot.docker_config_dir == Path(seen2["docker_config"])

    # A turn with an empty correlation_id must not inherit any prior turn's X-Orion-Turn.
    three = _terminal(await _turn(env_setup, stub, "DOCKERCFG", ""))
    assert three["metadata"]["fcc_spawn_mode"] == "warm"
    seen3 = json.loads(three["llm_response"].removeprefix("DOCKERCFG "))
    assert seen3["x_orion_turn"] == ""

    # If acquire() fails during _clear() after writing config.json, acquire() itself clears
    # X-Orion-Turn synchronously (before _respawn runs). Stub _schedule_respawn to prove it
    # directly on the still-present config.json, for both RuntimeError and CancelledError.
    from orion.harness.fcc_warm_relay import RelayTurnBinding, RelayUpstream

    await _wait_idle(pool, 1)
    gen1_dir = slot.docker_config_dir
    respawn_calls: list[str] = []
    monkeypatch.setattr(pool, "_schedule_respawn", lambda _s, *, reason, graceful=False: respawn_calls.append(reason))
    binding = RelayTurnBinding(
        correlation_id="corr-failed-acquire",
        upstream=RelayUpstream(base_url=stub.base + "/fcc", auth_token="fcc-token"),
        gpu_lease_header=None,
    )

    async def boom(*_a, **_kw):
        raise RuntimeError("clear boom")

    monkeypatch.setattr(pool, "_clear", boom)
    turn_res, miss_reason = await pool.acquire(
        model_id="llamacpp/chat",
        n_ctx=None,
        correlation_id="corr-failed-acquire",
        binding=binding,
        turn_env={},
    )
    assert turn_res is None and miss_reason == "clear_failed:RuntimeError"
    assert respawn_calls == ["clear_failed"]
    assert (gen1_dir / "config.json").is_file()
    after_err = json.loads((gen1_dir / "config.json").read_text(encoding="utf-8"))
    assert "X-Orion-Turn" not in (after_err.get("HttpHeaders") or {})

    slot.state = "idle"

    async def cancelled(*_a, **_kw):
        raise asyncio.CancelledError()

    monkeypatch.setattr(pool, "_clear", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await pool.acquire(
            model_id="llamacpp/chat",
            n_ctx=None,
            correlation_id="corr-cancelled-acquire",
            binding=binding,
            turn_env={},
        )
    assert respawn_calls == ["clear_failed", "acquire_cancelled"]
    assert (gen1_dir / "config.json").is_file()
    after_cancel = json.loads((gen1_dir / "config.json").read_text(encoding="utf-8"))
    assert "X-Orion-Turn" not in (after_cancel.get("HttpHeaders") or {})


@pytest.mark.asyncio
async def test_pool_stop_clears_a_lingering_slot_docker_header(env_setup, stub, pool_cleanup):
    """Orion review on PR #5576 Q4: a stop mid-turn must not leave the last turn's header on disk."""
    from orion.harness.turn_docker_config import write_turn_docker_config

    pool = await _start_pool(env_setup, stub)
    slot = pool._slots[0]
    docker_dir = slot.docker_config_dir
    # Stand in for a turn still busy when the pool stops: release() never ran.
    write_turn_docker_config(docker_dir, "corr-busy-at-stop")
    await pool.stop()
    assert not (docker_dir / "config.json").exists()


@pytest.mark.asyncio
async def test_context_mode_background_recycles_slot_and_rotates_docker_config_dir(env_setup, stub, pool_cleanup):
    """Orion review round 2 Q2: detached context-mode background children trigger recycle and
    never share a docker_config_dir with the next generation."""
    from orion.harness import turn_docker_config as tdc

    pool = await _start_pool(env_setup, stub)
    slot = pool._slots[0]
    gen1_pid = _pid(pool)
    gen1_dir = slot.docker_config_dir

    # Non-background ctx_execute (background=False) must NOT recycle the warm process.
    fg = _terminal(await _turn(env_setup, stub, "CTXBG_FALSE", "corr-ctx-fg"))
    assert fg["type"] == "final" and fg["metadata"]["fcc_spawn_mode"] == "warm"
    assert _pid(pool) == gen1_pid
    assert slot.docker_config_dir == gen1_dir
    assert pool.counters["respawn:recycle_background_shell"] == 0

    # background=True recycles the process and creates a new dir for gen2. The detached child survives
    # the group kill, so gen1's dir keeps the id of the turn that started it (Orion round 3 Q4): its
    # late docker calls name that turn instead of firing no_header_while_turn.
    bg = _terminal(await _turn(env_setup, stub, "CTXBG", "corr-ctx-bg"))
    assert bg["type"] == "final" and bg["metadata"]["fcc_spawn_mode"] == "warm"
    await _wait_idle(pool, 1)
    assert _pid(pool) != gen1_pid
    assert pool.counters["respawn:recycle_background_shell"] == 1
    assert _docker_header(gen1_dir) == "corr-ctx-bg"
    assert slot.docker_config_dir != gen1_dir
    assert _docker_header(slot.docker_config_dir) is None

    # Next turn writes its header into gen2's dir, leaving gen1's id alone.
    after = _terminal(await _turn(env_setup, stub, "DOCKERCFG", "corr-gen2"))
    assert after["metadata"]["fcc_spawn_mode"] == "warm"
    seen = json.loads(after["llm_response"].removeprefix("DOCKERCFG "))
    assert seen["x_orion_turn"] == "corr-gen2"
    assert Path(seen["docker_config"]) == slot.docker_config_dir
    assert _docker_header(gen1_dir) == "corr-ctx-bg"

    # The kept dir is swept at a later spawn once it is older than the TTL; the live dir never is.
    old = time.time() - tdc.DOCKER_CONFIG_TTL_SEC - 60
    os.utime(gen1_dir, (old, old))
    gen2_dir = slot.docker_config_dir
    pool._schedule_respawn(slot, reason="recycle_max_turns", graceful=True)
    await _wait_idle(pool, 1)
    assert not gen1_dir.exists()
    # gen2 started no background child, so its dir went at once: the keep flag did not carry over.
    assert not gen2_dir.exists()


@pytest.mark.asyncio
async def test_kept_docker_config_survives_a_failed_respawn_and_a_reclaim(env_setup, stub, pool_cleanup, monkeypatch):
    """A failed spawn retires the slot a second time, and a reclaim clears it before the retire.
    Neither may remove the id a background child still reads."""
    pool = await _start_pool(env_setup, stub, respawn_backoff_sec=0.0)
    slot = pool._slots[0]
    gen1_dir = slot.docker_config_dir
    real_env, calls = motor._build_subprocess_env, []

    def fail_once(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("env boom")
        return real_env(**kwargs)

    monkeypatch.setattr(motor, "_build_subprocess_env", fail_once)
    await _turn(env_setup, stub, "CTXBG", "corr-bg-1")
    end = time.monotonic() + 10
    while slot.state != "dead" and time.monotonic() < end:
        await asyncio.sleep(0.02)
    assert slot.state == "dead" and calls == [1]
    assert _docker_header(gen1_dir) == "corr-bg-1"

    await pool.health_tick()
    await _wait_idle(pool, 1)
    # Reclaimed while busy: release() never ran for this turn.
    gen_dir = slot.docker_config_dir
    turn = wp.WarmTurn(pool, slot, "corr-bg-2")
    slot.state, slot.busy_since = "busy", time.monotonic() - pool.config.busy_reclaim_sec - 1
    bg_line = json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": "sleep 60", "run_in_background": True}}]}})
    from orion.harness.turn_docker_config import write_turn_docker_config

    write_turn_docker_config(gen_dir, "corr-bg-2")

    async def one_line():
        return bg_line.encode() + b"\n"

    monkeypatch.setattr(slot.proc.stdout, "readline", one_line)
    await turn.readline()
    await pool.health_tick()
    await _wait_idle(pool, 1)
    assert pool.counters["respawn:busy_reclaimed"] == 1
    assert _docker_header(gen_dir) == "corr-bg-2"
    assert slot.docker_config_dir != gen_dir


def test_cleanup_stale_docker_configs_keeps_live_warm_dirs(tmp_path: Path):
    from orion.harness import turn_docker_config as tdc

    live, retired = tmp_path / "s0.g2.docker_config", tmp_path / "s0.g1.docker_config"
    other = tmp_path / "s0.turn_env.sh"
    other.write_text("")
    for d in (live, retired):
        tdc.write_turn_docker_config(d, "corr")
        os.utime(d, (1, 1))
    assert tdc.cleanup_stale_docker_configs(tmp_path, pattern="*.docker_config", keep={live}) == 1
    assert live.is_dir() and not retired.exists() and other.exists()


@pytest.mark.asyncio
async def test_failed_docker_config_write_at_spawn_falls_back_to_cold_path(env_setup, stub, pool_cleanup, monkeypatch):
    """Orion review round 2 Q3: an OSError writing docker_config during _spawn marks the slot
    dead (never crashes the pool), falls back to the cold spawn path, and recovers once writable."""
    from orion.harness import turn_docker_config as tdc

    state_dir = env_setup["tmp"] / "state-readonly"
    real_write = tdc.write_turn_docker_config
    fail_warm = {"enabled": True}

    def flaky_write(turn_dir: Path, correlation_id: str, **kwargs):
        if fail_warm["enabled"] and str(turn_dir).startswith(str(state_dir)):
            turn_dir.mkdir(parents=True, exist_ok=True)
            raise OSError("No space left on device")
        return real_write(turn_dir, correlation_id, **kwargs)

    monkeypatch.setattr(tdc, "write_turn_docker_config", flaky_write)
    pool = await wp.start_warm_pool(
        wp.WarmPoolConfig(
            size=1,
            relay_port=0,
            claude_bin=env_setup["wrapper"],
            workspace=env_setup["workspace"],
            fcc_server_url=stub.base + "/fcc",
            auth_token="fcc-token",
            state_dir=str(state_dir),
            health_interval_sec=3600.0,
            spawn_timeout_sec=20.0,
            clear_timeout_sec=5.0,
            respawn_backoff_sec=60.0,
        )
    )
    slot = pool._slots[0]
    end = time.monotonic() + 10.0
    while time.monotonic() < end and slot.state != "dead":
        await asyncio.sleep(0.02)
    assert slot.state == "dead"
    assert slot.proc is None
    assert (slot.last_error or "").startswith("spawn_failed:OSError:")
    assert not list(state_dir.glob("*.docker_config"))

    # While the warm slot is dead, chat turns fall back cleanly to the cold spawn path.
    cold = _terminal(await _turn(env_setup, stub, "hello cold", "corr-cold-fallback"))
    assert cold["type"] == "final"
    assert cold["metadata"]["fcc_spawn_mode"] == "spawn"

    # Once the state dir is writable again, the health loop respawns the slot cleanly.
    fail_warm["enabled"] = False
    slot.next_retry = 0.0
    await pool.health_tick()
    await _wait_idle(pool, 1)
    warm = _terminal(await _turn(env_setup, stub, "DOCKERCFG", "corr-recovered"))
    assert warm["type"] == "final" and warm["metadata"]["fcc_spawn_mode"] == "warm"
    seen = json.loads(warm["llm_response"].removeprefix("DOCKERCFG "))
    assert seen["x_orion_turn"] == "corr-recovered"


@pytest.mark.asyncio
async def test_stop_during_acquire_does_not_resurrect_docker_config_dir(env_setup, stub, pool_cleanup, monkeypatch):
    """Code review #1: pool.stop() retiring the slot during acquire() must not leave a
    recreated docker_config_dir or leak a WarmTurn."""
    from orion.harness.fcc_warm_relay import RelayTurnBinding, RelayUpstream

    pool = await _start_pool(env_setup, stub)
    slot = pool._slots[0]
    gen1_dir = slot.docker_config_dir
    entered = asyncio.Event()
    release_clear = asyncio.Event()

    async def blocking_clear(*_a, **_kw):
        entered.set()
        await release_clear.wait()
        raise RuntimeError("warm process exited during /clear")

    monkeypatch.setattr(pool, "_clear", blocking_clear)
    binding = RelayTurnBinding(
        correlation_id="corr-stop-race",
        upstream=RelayUpstream(base_url=stub.base + "/fcc", auth_token="fcc-token"),
        gpu_lease_header=None,
    )
    acquire_task = asyncio.create_task(
        pool.acquire(
            model_id="llamacpp/chat",
            n_ctx=None,
            correlation_id="corr-stop-race",
            binding=binding,
            turn_env={},
        )
    )
    await entered.wait()
    await pool.stop()
    assert not gen1_dir.exists()
    release_clear.set()
    turn_res, reason = await acquire_task
    assert turn_res is None and reason == "clear_failed:RuntimeError"
    assert not gen1_dir.exists()


def test_clear_slot_docker_config_unlinks_stale_file_on_enospc(tmp_path: Path, monkeypatch):
    """Code review #4: if writing cleared config.json raises OSError (e.g. ENOSPC),
    unlink the stale config.json so the prior turn's header cannot remain on disk."""
    from orion.harness import turn_docker_config as tdc

    slot = wp._Slot(0, tmp_path)
    tdc.write_turn_docker_config(slot.docker_config_dir, "corr-stale")
    assert (slot.docker_config_dir / "config.json").is_file()

    def enospc(*_a, **_kw):
        raise OSError("No space left on device")

    monkeypatch.setattr(tdc, "write_turn_docker_config", enospc)
    wp.clear_slot_docker_config(slot, remove=False)
    assert not (slot.docker_config_dir / "config.json").exists()


def test_tool_use_starts_background_cases():
    """Code review #8: lock in _tool_use_starts_background for Bash, context-mode, and non-matching payloads."""
    def line(obj: dict) -> bytes:
        return (json.dumps(obj) + "\n").encode("utf-8")

    assert wp._tool_use_starts_background(
        line({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "sleep 5", "run_in_background": True}}
        ]}})
    )
    assert not wp._tool_use_starts_background(
        line({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "echo hi", "run_in_background": False}}
        ]}})
    )
    assert wp._tool_use_starts_background(
        line({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "input": {"language": "shell", "code": "sleep 5", "background": True}}
        ]}})
    )
    assert not wp._tool_use_starts_background(
        line({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "theme_tool", "input": {"background": "dark"}}
        ]}})
    )
    assert not wp._tool_use_starts_background(
        line({"type": "user", "message": {"content": [
            {"type": "tool_result", "content": '{"type":"tool_use","background":true}'}
        ]}})
    )


# ---------------------------------------------------------------- lifecycle


@pytest.mark.asyncio
async def test_deadline_overrun_kills_and_respawns(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub)
    old_pid = _pid(pool)
    frames = await _turn(env_setup, stub, "HANG forever", "corr-hang", timeout_sec=1.5)
    assert _terminal(frames)["error_code"] == "fcc_timeout"
    await _wait_idle(pool, 1)
    assert _pid(pool) != old_pid
    assert pool.counters["respawn:killed"] == 1
    after = _terminal(await _turn(env_setup, stub, "still alive", "corr-next"))
    assert after["type"] == "final" and after["metadata"]["fcc_spawn_mode"] == "warm"


@pytest.mark.asyncio
async def test_idle_crash_falls_back_to_spawn_then_respawns(env_setup, stub, pool_cleanup, caplog):
    caplog.set_level(logging.INFO)
    pool = await _start_pool(env_setup, stub)
    old_pid = _pid(pool)
    os.kill(old_pid, signal.SIGKILL)
    for _ in range(100):
        if pool._slots[0].proc.returncode is not None:
            break
        await asyncio.sleep(0.02)
    frame = _terminal(await _turn(env_setup, stub, "after crash", "corr-fb"))
    assert frame["type"] == "final"
    assert frame["metadata"]["fcc_spawn_mode"] == "spawn"
    assert any("fcc_warm_pool_fallback corr=corr-fb" in r.getMessage() for r in caplog.records)
    assert [s for s in _spawns(env_setup) if not s["streaming"]], "fallback must spawn a per-turn process"
    await _wait_idle(pool, 1)
    assert _pid(pool) != old_pid
    assert _terminal(await _turn(env_setup, stub, "warm again", "corr-w"))["metadata"]["fcc_spawn_mode"] == "warm"


@pytest.mark.asyncio
async def test_crash_mid_turn_is_an_error_not_a_retry(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub)
    frame = _terminal(await _turn(env_setup, stub, "CRASH now", "corr-crash"))
    assert frame["type"] == "error" and frame["error_code"] == "fcc_nonzero_exit"
    # It had already spoken (init), so no silent re-run as a spawn.
    assert not [s for s in _spawns(env_setup) if not s["streaming"]]
    await _wait_idle(pool, 1)
    assert pool.counters["respawn:process_died"] == 1


@pytest.mark.asyncio
async def test_silent_death_after_prompt_retries_as_spawn(env_setup, stub, pool_cleanup, caplog):
    caplog.set_level(logging.INFO)
    await _start_pool(env_setup, stub)
    frame = _terminal(await _turn(env_setup, stub, "CRASH_SILENT", "corr-silent"))
    # The spawn retry gets the same prompt and dies too -- reported as a spawn error.
    assert frame["error_code"] == "fcc_nonzero_exit"
    assert frame["metadata"]["fcc_spawn_mode"] == "spawn"
    assert any("reason=warm_process_died_before_first_event" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_recycle_after_max_turns(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub, max_turns=2)
    first_pid = _pid(pool)
    await _turn(env_setup, stub, "one", "c1")
    assert _pid(pool) == first_pid
    await _turn(env_setup, stub, "two", "c2")
    await _wait_idle(pool, 1)
    assert _pid(pool) != first_pid
    assert pool.counters["respawn:recycle_max_turns"] == 1
    assert pool._slots[0].turns == 0


@pytest.mark.asyncio
async def test_recycle_after_max_age_from_health_tick(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub, max_age_sec=60.0)
    first_pid = _pid(pool)
    pool._slots[0].spawned_at -= 120.0
    await pool.health_tick()
    await _wait_idle(pool, 1)
    assert _pid(pool) != first_pid
    assert pool.counters["respawn:recycle_max_age"] == 1


@pytest.mark.asyncio
async def test_two_concurrent_turns_use_two_processes(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub, size=2)
    pids = {_pid(pool, 0), _pid(pool, 1)}
    assert len(pids) == 2
    a, b = await asyncio.gather(
        _turn(env_setup, stub, "SLOW a", "corr-a", gpu_lease=_lease("lease-a")),
        _turn(env_setup, stub, "SLOW b", "corr-b", gpu_lease=_lease("lease-b")),
    )
    assert _terminal(a)["llm_response"] == "echo:SLOW a"
    assert _terminal(b)["llm_response"] == "echo:SLOW b"
    assert _terminal(a)["metadata"]["fcc_spawn_mode"] == _terminal(b)["metadata"]["fcc_spawn_mode"] == "warm"
    reqs = {r["headers"][CORRELATION_HEADER.lower()]: r for r in stub.messages_requests()}
    assert decode_gpu_lease_header(reqs["corr-a"]["headers"][GPU_LEASE_HEADER.lower()]).lease_id == "lease-a"
    assert decode_gpu_lease_header(reqs["corr-b"]["headers"][GPU_LEASE_HEADER.lower()]).lease_id == "lease-b"
    # Each turn ran in its own warm process.
    assert {int(reqs["corr-a"]["headers"]["x-fake-pid"]), int(reqs["corr-b"]["headers"]["x-fake-pid"])} == pids
    assert {_pid(pool, 0), _pid(pool, 1)} == pids


@pytest.mark.asyncio
async def test_model_change_falls_back_and_retargets_the_slot(env_setup, stub, pool_cleanup, caplog):
    caplog.set_level(logging.INFO)
    pool = await _start_pool(env_setup, stub)
    frame = _terminal(await _turn(env_setup, stub, "agent please", "corr-m1", fcc_model_label="MODEL_AGENT"))
    assert frame["metadata"]["fcc_spawn_mode"] == "spawn"
    assert any("reason=signature_mismatch" in r.getMessage() for r in caplog.records)
    await _wait_idle(pool, 1)
    assert pool._slots[0].model_id == "llamacpp/agent"
    again = _terminal(await _turn(env_setup, stub, "agent again", "corr-m2", fcc_model_label="MODEL_AGENT"))
    assert again["metadata"]["fcc_spawn_mode"] == "warm"


@pytest.mark.asyncio
async def test_investigation_turns_never_touch_the_pool(env_setup, stub, pool_cleanup, caplog):
    caplog.set_level(logging.INFO)
    pool = await _start_pool(env_setup, stub)
    frame = _terminal(await _turn(env_setup, stub, "curious", "corr-inv", chat_reply=False))
    assert frame["metadata"]["fcc_spawn_mode"] == "spawn"
    assert not any("fcc_warm_pool_fallback" in r.getMessage() for r in caplog.records)
    assert pool.counters["hit"] == 0


@pytest.mark.asyncio
async def test_no_pool_means_plain_spawn(env_setup, stub):
    assert wp.get_warm_pool() is None
    frame = _terminal(await _turn(env_setup, stub, "hello", "corr-nopool"))
    assert frame["type"] == "final" and frame["metadata"]["fcc_spawn_mode"] == "spawn"


@pytest.mark.asyncio
async def test_warm_turn_skips_the_startup_cost(env_setup, stub, pool_cleanup, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_BOOT_SEC", "1.0")
    await _start_pool(env_setup, stub)
    warm = _terminal(await _turn(env_setup, stub, "warm", "corr-warm"))
    cold = _terminal(await _turn(env_setup, stub, "cold", "corr-cold", chat_reply=False))
    assert warm["metadata"]["fcc_spawn_mode"] == "warm"
    assert cold["metadata"]["fcc_spawn_mode"] == "spawn"
    assert warm["metadata"]["fcc_spawn_or_acquire_ms"] < 500
    assert cold["metadata"]["fcc_spawn_or_acquire_ms"] >= 1000


# ---------------------------------------------------------------- relay


@pytest.mark.asyncio
async def test_relay_refuses_bad_secret_and_unbound_model_calls(env_setup, stub, pool_cleanup):
    pool = await _start_pool(env_setup, stub)
    slot_id = pool._slots[0].slot_id
    url = pool.relay.slot_base_url(slot_id)
    secret = pool.registry._secrets[slot_id]
    async with httpx.AsyncClient() as client:
        r = await client.post(url + "/v1/messages", json={"messages": []})
        assert r.status_code == 401
        r = await client.post(url + "/v1/messages", json={"messages": []}, headers={"authorization": "Bearer nope"})
        assert r.status_code == 401
        r = await client.post(url + "/v1/messages", json={"messages": []}, headers={"authorization": f"Bearer {secret}"})
        assert r.status_code == 409
        before = len(stub.requests)
        r = await client.get(url + "/v1/models", headers={"authorization": f"Bearer {secret}"})
        assert r.status_code == 200
        forwarded = stub.requests[before]
        assert forwarded["path"] == "/fcc/v1/models"
        assert forwarded["headers"]["authorization"] == "Bearer fcc-token"


@pytest.mark.asyncio
async def test_relay_streams_sse_and_strips_client_lease(env_setup, stub, pool_cleanup):
    from orion.harness.fcc_warm_relay import RelayTurnBinding, RelayUpstream

    pool = await _start_pool(env_setup, stub)
    slot_id = pool._slots[0].slot_id
    secret = pool.registry._secrets[slot_id]
    pool.registry.bind(
        slot_id,
        RelayTurnBinding(
            correlation_id="corr-sse",
            upstream=RelayUpstream(base_url=stub.base + "/sse", auth_token="gw-token"),
            gpu_lease_header=None,
        ),
    )
    async with httpx.AsyncClient() as client:
        r = await client.post(
            pool.relay.slot_base_url(slot_id) + "/v1/messages",
            json={"stream": True, "messages": []},
            headers={"authorization": f"Bearer {secret}", GPU_LEASE_HEADER: "forged"},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert b"message_stop" in r.content
    sent = stub.messages_requests()[-1]["headers"]
    assert GPU_LEASE_HEADER.lower() not in sent
    assert sent["authorization"] == "Bearer gw-token"
    assert sent.get("x-orion-caller") == "fcc"
    pool.registry.unbind(slot_id)


# ---------------------------------------------------------------- review regressions


@pytest.mark.asyncio
async def test_failure_before_drive_try_still_releases_the_slot(env_setup, stub, pool_cleanup, monkeypatch):
    """Review #1: a raise between acquire and the drive loop (stamper baseline)
    must not leave the slot busy with the turn's lease bound."""
    pool = await _start_pool(env_setup, stub)

    async def boom(*_a, **_k):
        raise RuntimeError("baseline failed")

    monkeypatch.setattr(motor, "_arm_write_stamper", boom)
    with pytest.raises(RuntimeError):
        await _turn(env_setup, stub, "x", "corr-boom", gpu_lease=_lease("lease-boom"))
    assert pool.registry.binding(pool._slots[0].slot_id) is None
    assert pool._slots[0].state != "busy"
    monkeypatch.undo()


@pytest.mark.asyncio
async def test_death_between_clear_and_prompt_falls_back(env_setup, stub, pool_cleanup, monkeypatch, caplog):
    """Review #2: the process dying after /clear but before the prompt is written
    retries as a spawn instead of failing the chat turn."""
    caplog.set_level(logging.INFO)
    pool = await _start_pool(env_setup, stub)
    real_arm = motor._arm_write_stamper
    fired = []

    async def kill_then_arm(*a, **k):
        if not fired:  # only the warm attempt; the fallback spawn arms normally
            fired.append(True)
            proc = pool._slots[0].proc
            os.kill(proc.pid, signal.SIGKILL)
            await proc.wait()
        return await real_arm(*a, **k)

    monkeypatch.setattr(motor, "_arm_write_stamper", kill_then_arm)
    frame = _terminal(await _turn(env_setup, stub, "after a race", "corr-race"))
    assert frame["type"] == "final" and frame["metadata"]["fcc_spawn_mode"] == "spawn"
    assert any("reason=warm_process_died_before_first_event" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_background_shell_turn_recycles_the_process(env_setup, stub, pool_cleanup):
    """Review #5: a turn that started a background shell never hands its process on."""
    pool = await _start_pool(env_setup, stub)
    old = _pid(pool)
    frame = _terminal(await _turn(env_setup, stub, "BGSHELL", "corr-bg"))
    assert frame["type"] == "final"
    await _wait_idle(pool, 1)
    assert _pid(pool) != old
    assert pool.counters["respawn:recycle_background_shell"] == 1


@pytest.mark.asyncio
async def test_relay_closes_upstream_when_client_disconnects():
    """Review #4: the upstream stream is closed by the body generator itself."""
    import inspect

    from orion.harness import fcc_warm_relay

    src = inspect.getsource(fcc_warm_relay.build_relay_app)
    assert "BackgroundTask" not in src and "await resp.aclose()" in src


@pytest.mark.asyncio
async def test_a_cancel_during_warm_acquire_is_honored_not_retried_as_a_spawn(env_setup, stub, pool_cleanup):
    # The pending cancel kills the warm process on register. That kill is not a "died before output"
    # (WarmTurn.died_unexpectedly), so no spawn retry, and the record says who stopped the turn.
    from orion.harness import fcc_motor as motor

    await _start_pool(env_setup, stub)
    motor.cancel_fcc_turn("corr-stop-warm", reason="user_stop")
    frame = _terminal(await _turn(env_setup, stub, "hello", "corr-stop-warm"))
    assert frame["type"] == "error" and frame["error_code"] == "fcc_nonzero_exit"
    assert frame["metadata"]["cancel_reason"] == "user_stop"
    assert frame["metadata"]["fcc_spawn_mode"] == "warm"
    assert not [s for s in _spawns(env_setup) if not s["streaming"]], "a cancelled turn must not respawn"
