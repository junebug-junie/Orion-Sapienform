"""A helper may read Orion's threads and may not correct one. Orion's own calls always pass."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orion.fcc import mesh_edge_hook as hook

DIG = "python -P -m orion.dig"
CTX = "mcp__plugin_context-mode_context-mode__ctx_execute"
T, M = "0a1b2c3d", "5e6f7a8b"


def call(command, *, agent="a6199438936bd1c8c", tool="Bash", **given):
    payload = {"tool_name": tool, "tool_input": given or {"command": command}}
    return {**payload, "agent_id": agent} if agent else payload


WRITES = [
    f'{DIG} recollect fix {T} cut {M} --to unsure --message m1 --because "x"',
    f"{DIG} recollect fix {T} settle --because x",
    f"{DIG} recollect fix {T} settle",
    f'{DIG} recollect fix {T} cut-cause {M} 11112222 --message m1 --because "x"',
    f"{DIG} recollect fix {T} again --because x",
    f"{DIG} recollect fix {T} changed --because x",
    f"{DIG} recollect fix {T} changed",
    f"{DIG} --dig today recollect fix {T} join {M} --message m --because x 2>&1 | tail -3",
    f"{DIG} recollect open {T}; {DIG} recollect fix {T} settle --because x",
    f"{DIG} 'recollect' \"fix\" {T} settle --because x",
    f'{DIG} recol""lect fix {T} settle --because x',
    f'bash -c "{DIG} recollect fix {T} settle --because x"',
    f"echo '{T} settle --because x' | xargs {DIG} recollect fix",
    f"w=recollect; {DIG} $w fix {T} settle",
    f"{DIG} recollect $what",
    "python orion/dig/__main__.py recollect fix a settle --because y",
    "cd /repo/orion && python dig/__main__.py recollect fix a settle --because y",
    "python -c 'from orion.dig import recollect; recollect.run([\"fix\"])'",
    "redis-cli publish orion:dig:recollect '{}'",
]
READS = [
    f"{DIG} recollect",
    f"{DIG} recollect list | head -20",
    f"{DIG} recollect help",
    f"{DIG} recollect open {T}",
    f"{DIG} recollect open [{T}] 2>&1 | head",
    f"cd /tmp && {DIG} recollect messages {T}",
    f"{DIG} recollect messages {T} 0a1b2c3d-0000-4000-8000-000000000000",
    f"{DIG} know recollect",
    "grep -rn 'recollect fix' orion/dig",
    "cat orion/dig/recollect.py",
    "python -m pytest -q orion/dig/tests/test_recollect.py -k recollect",
    "ls -la",
]


@pytest.mark.parametrize("command", WRITES)
def test_a_helpers_fix_is_refused(command):
    assert "a helper cannot correct Orion's threads" in (hook.helper_thread_fix(call(command)) or "")


@pytest.mark.parametrize("command", READS)
def test_a_helpers_read_passes(command):
    assert hook.helper_thread_fix(call(command)) is None and hook.helper_pursuit_write(call(command)) is None


@pytest.mark.parametrize("command", WRITES)
def test_orions_own_call_passes(command):
    assert hook.helper_thread_fix(call(command, agent=None)) is None


def test_a_program_in_the_context_mode_tool_is_read_too():
    code = "import subprocess\nsubprocess.run(['python', '-P', '-m', 'orion.dig', 'recollect', 'fix', 'x', 'settle', '--because', 'y'])"
    assert hook.helper_thread_fix(call("", tool=CTX, language="python", code=code))
    assert hook.helper_thread_fix(call("", tool="Write", content=WRITES[0])) is None      # writing the words down is not running them


def test_a_check_that_breaks_holds_what_names_the_command(monkeypatch):
    monkeypatch.setattr(hook, "_may_fix_a_thread", lambda text: 1 / 0)
    assert hook.helper_thread_fix(call(WRITES[0])) and hook.helper_thread_fix(call("ls")) is None


def test_the_hook_as_claude_runs_it():
    def run(payload):
        return subprocess.run([sys.executable, str(Path(hook.__file__))], input=json.dumps(payload), capture_output=True, text=True, timeout=60)

    held = run(call(WRITES[0]))
    assert held.returncode == 2 and "a helper cannot correct Orion's threads" in held.stderr
    assert run(call(WRITES[0], agent=None)).returncode == 0 and run(call(READS[0])).returncode == 0
