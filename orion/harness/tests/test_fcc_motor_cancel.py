from __future__ import annotations

import asyncio
from typing import Any, List
from unittest.mock import AsyncMock

import pytest

from orion.harness import fcc_motor as motor


class _FakeStream:
    def __init__(self, lines: List[bytes], *, hang: bool = False) -> None:
        self._lines = list(lines)
        self._idx = 0
        self._hang = hang

    async def readline(self) -> bytes:
        if self._hang:
            await asyncio.sleep(3600)
            return b""
        if self._idx >= len(self._lines):
            return b""
        line = self._lines[self._idx]
        self._idx += 1
        await asyncio.sleep(0)
        return line

    async def read(self) -> bytes:
        return b""


class _FakeProc:
    def __init__(self, stdout_lines: List[str], *, hang: bool = False, returncode: int = -15) -> None:
        self.stdout = _FakeStream(
            [ln.encode("utf-8") + b"\n" for ln in stdout_lines],
            hang=hang,
        )
        self.stderr = _FakeStream([])
        self.returncode = returncode
        self.killed = False

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode


def test_cancel_fcc_turn_kills_registered_process() -> None:
    proc = _FakeProc([], hang=True)
    motor._register_process("corr-cancel-1", proc)  # type: ignore[arg-type]
    try:
        assert motor.cancel_fcc_turn("corr-cancel-1") is True
        assert proc.killed is True
        # Second cancel arms pending (no live proc) — still True.
        assert motor.cancel_fcc_turn("corr-cancel-1") is True
        assert "corr-cancel-1" in motor._PENDING_CANCEL
    finally:
        motor._unregister_process("corr-cancel-1")


def test_cancel_before_register_kills_on_spawn() -> None:
    assert motor.cancel_fcc_turn("corr-pending-1") is True
    assert "corr-pending-1" in motor._PENDING_CANCEL
    proc = _FakeProc([], hang=True)
    motor._register_process("corr-pending-1", proc)  # type: ignore[arg-type]
    assert proc.killed is True
    assert "corr-pending-1" not in motor._PENDING_CANCEL
    assert "corr-pending-1" not in {t["correlation_id"] for t in motor.active_fcc_turns()}


@pytest.mark.asyncio
async def test_run_fcc_turn_registers_and_unregisters_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _FakeProc(
        ['{"type":"result","result":"ok","session_id":"s1"}'],
        hang=False,
        returncode=0,
    )

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", lambda _p: {"MODEL_CHAT": "x"})
    monkeypatch.setattr(motor, "label_to_claude_model_id", lambda *_a, **_k: "llamacpp/chat")
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **_k: None)

    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hi",
        correlation_id="corr-reg-1",
        workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok",
        claude_bin="claude",
        timeout_sec=5.0,
    ):
        # Mid-turn the process must be registered.
        if not events:
            assert "corr-reg-1" in {t["correlation_id"] for t in motor.active_fcc_turns()}
        events.append(ev)

    assert events[-1]["type"] == "final"
    assert "corr-reg-1" not in {t["correlation_id"] for t in motor.active_fcc_turns()}


class _KillableProc(_FakeProc):
    """Streams nothing until killed, then ends the stream like a SIGKILLed CLI."""

    def __init__(self) -> None:
        super().__init__([], returncode=0)
        self._dead = asyncio.Event()
        self.stdout.readline = self._readline  # type: ignore[method-assign]

    async def _readline(self) -> bytes:
        await self._dead.wait()
        return b""

    def kill(self) -> None:
        super().kill()
        self._dead.set()


def _patch_spawn(monkeypatch: pytest.MonkeyPatch, proc: Any) -> None:
    async def fake_exec(*args: Any, **kwargs: Any) -> Any:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", lambda _p: {"MODEL_CHAT": "x"})
    monkeypatch.setattr(motor, "label_to_claude_model_id", lambda *_a, **_k: "llamacpp/chat")
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **_k: None)


async def _run(corr: str, *, on_first_poll=None) -> list[dict]:
    async def cancel_soon() -> None:
        while corr not in {t["correlation_id"] for t in motor.active_fcc_turns()}:
            await asyncio.sleep(0)
        if on_first_poll is not None:
            on_first_poll()

    task = asyncio.create_task(cancel_soon())
    events = [ev async for ev in motor.run_fcc_turn(
        prompt="hi", correlation_id=corr, workspace="/tmp", fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok", claude_bin="claude", timeout_sec=5.0,
    )]
    await task
    return events


@pytest.mark.asyncio
async def test_a_cancelled_turn_says_who_stopped_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # Live 2026-11-04: killed turns left only exit_code=-9; the GPU pool's recalls and Juniper's stop
    # button read as Orion failing.
    _patch_spawn(monkeypatch, _KillableProc())
    events = await _run("corr-why-1",
                        on_first_poll=lambda: motor.cancel_fcc_turn("corr-why-1", reason="durable_attempt_stopped"))
    err = events[-1]
    assert err["type"] == "error" and err["error_code"] == "fcc_nonzero_exit"
    assert err["metadata"]["exit_code"] == -9
    assert err["metadata"]["cancel_reason"] == "durable_attempt_stopped"
    assert "corr-why-1" not in motor._CANCEL_REASONS  # taken when the turn ended


@pytest.mark.asyncio
async def test_a_kill_with_no_cancel_carries_no_cancel_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _KillableProc()
    _patch_spawn(monkeypatch, proc)
    events = await _run("corr-why-2", on_first_poll=proc.kill)   # an OOM kill: nobody asked
    assert events[-1]["metadata"]["exit_code"] == -9
    assert "cancel_reason" not in events[-1]["metadata"]


def test_a_cancel_before_spawn_keeps_its_reason_until_the_turn_ends() -> None:
    try:
        motor.cancel_fcc_turn("corr-why-3", reason="user_stop")
        assert motor._CANCEL_REASONS["corr-why-3"] == "user_stop"
        assert motor._take_cancel_reason("corr-why-3") == "user_stop"
        assert motor._take_cancel_reason("corr-why-3") is None
    finally:
        motor._unregister_process("corr-why-3")


def test_cancel_reasons_for_turns_that_never_run_here_stay_bounded() -> None:
    try:
        for i in range(motor._CANCEL_REASONS_MAX + 10):
            motor.cancel_fcc_turn(f"corr-bound-{i}", reason="client_disconnect")
        assert len(motor._CANCEL_REASONS) <= motor._CANCEL_REASONS_MAX
        assert "corr-bound-0" not in motor._CANCEL_REASONS
    finally:
        for i in range(motor._CANCEL_REASONS_MAX + 10):
            motor._unregister_process(f"corr-bound-{i}")
        motor._CANCEL_REASONS.clear()


def test_a_kill_takes_the_cli_tool_children_with_it(tmp_path) -> None:
    # Review, PR #5364: a Bash tool's child outlived a plain proc.kill() and could keep writing to the
    # sandbox after the turn lock was released, also when the CLI itself had already exited.
    import os
    import subprocess
    import time
    from types import SimpleNamespace

    pidfile = tmp_path / "child.pid"
    leader = subprocess.Popen(["sh", "-c", f"sleep 60 & echo $! > {pidfile}"], start_new_session=True)
    leader.wait(timeout=5)   # the CLI exited and was reaped; its tool child runs on
    child = int(pidfile.read_text())

    def gone() -> bool:
        try:
            with open(f"/proc/{child}/stat") as fh:
                return fh.read().split(")")[-1].split()[0] == "Z"
        except FileNotFoundError:
            return True

    assert not gone()
    motor._kill_tree(SimpleNamespace(_orion_pgid=leader.pid, kill=lambda: None))
    deadline = time.monotonic() + 5
    while not gone() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gone(), "the tool child outlived the kill"


@pytest.mark.asyncio
async def test_the_real_cli_spawn_leads_its_own_process_group(tmp_path) -> None:
    # Orion's review round 2, PR #5364: without start_new_session the group kill falls through to a
    # plain proc.kill() and the tool children live on. This runs the cold-spawn path itself.
    import os

    io = motor._SpawnTurnIO(["sh", "-c", "sleep 30"], cwd=str(tmp_path), env=dict(os.environ),
                            limit=2**16, claude_bin="sh")
    proc = await io.start()
    try:
        assert os.getpgid(proc.pid) == proc.pid == proc._orion_pgid
    finally:
        motor._kill_tree(proc)
        await proc.wait()


@pytest.mark.asyncio
async def test_a_turn_cut_by_a_restart_kills_its_process(monkeypatch: pytest.MonkeyPatch) -> None:
    # The turn lock is released as the turn unwinds: a live CLI could still write to the sandbox.
    proc = _KillableProc()
    _patch_spawn(monkeypatch, proc)
    task = asyncio.create_task(_run("corr-restart-1"))
    while "corr-restart-1" not in {t["correlation_id"] for t in motor.active_fcc_turns()}:
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert proc.killed is True
