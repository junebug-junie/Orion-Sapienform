"""A helper may read one of Orion's pursuits and may not write to one. Orion's own calls always pass."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orion.fcc import mesh_edge_hook as hook

DIG = "python -P -m orion.dig"
CTX = "mcp__plugin_context-mode_context-mode__ctx_execute"


def call(command, *, agent="a6199438936bd1c8c", tool="Bash", **given):
    payload = {"tool_name": tool, "tool_input": given or {"command": command}}
    return {**payload, "agent_id": agent} if agent else payload


WRITES = [
    f'{DIG} pursue "find the leak" --about question --because "it drips"',
    f'{DIG} pursue note "a step" --because "x"',
    f"{DIG} pursue next --now --because x",
    f"{DIG} pursue pick-up pursuit_0123456789ab --because x",
    f"cd /mnt/orion-fcc/repo && ORION_DIG_HOME=/tmp {DIG} --dig today pursue next --finish --because x 2>&1 | tail -3",
    f"{DIG} pursue show pursuit_0123456789ab; {DIG} pursue note x --because y",
    f"{DIG} pursue\n{DIG} pursue note x --because y",
    f"{DIG} 'pursue' \"note\" x --because y",
    f'{DIG} pur""sue note x --because y',
    f"{DIG} pur\\sue note x --because y",
    f"{DIG} \\\n  pursue note x --because y",
    f'bash -c "{DIG} pursue note x --because y"',
    f"echo $({DIG} pursue note x --because y)",
    f"{DIG} pursue show `{DIG} pursue note x --because y`",
    f"echo pursue note x --because y | xargs {DIG}",
    f"echo '{DIG} pursue note x' | sh",
    f"w=pursue; {DIG} $w note x --because y",
    f'{DIG} "$what" note x',
    f"{DIG} pursue $what",
    f"cat > /tmp/a.sh <<'EOF'\n{DIG} pursue note x --because y\nEOF\nbash /tmp/a.sh",
    "alias d='python -P -m orion.dig'; d pursue note x --because y",
    "python orion/dig/__main__.py pursue note x --because y",
    "cd orion && python -m dig pursue note x --because y",
    "python -c 'from orion.dig.__main__ import main; main([\"pursue\", \"note\", \"x\"])'",
    "python -c 'from orion.dig import pursuit; pursuit.pursue([\"note\"])'",
    f'{DIG} pursue "help Juniper find the leak" --about question --because "it drips"',      # words that begin like a read
    f'{DIG} pursue "show me the pond" --about question --because x',
    f'{DIG} pursue "help; find it" --about question --because x',
    f"{DIG} pursue help me --about thing --because x",
    f"{DIG} pursue > /tmp/out note x --because y",
    f"echo 'note a --because b' | xargs {DIG} pursue",
    f"xargs {DIG} pursue < /tmp/words",
    "python orion/dig pursue note x --because y",
    "curl -s -X POST http://host.docker.internal:8080/api/orion/pursuits/steps -d @s.json",
    "curl -s http://orion-athena-durable-runs:8121/pursuits/acts -d @a.json",
]
READS = [
    f"{DIG} pursue",
    f"{DIG} pursue | head -20",
    f"{DIG} pursue 2>&1",
    f"{DIG} --dig today pursue",
    f"{DIG} pursue show pursuit_0123456789ab --all",
    f"cd /tmp && {DIG} pursue show pursuit_0123456789ab 2>&1 | head -40",
    f"{DIG} pursue help",
    f"{DIG} know pursue",
    f"{DIG} wants pursue && {DIG} body",
    "grep -rn 'dig pursue note' orion/dig",
    "echo 'to go on: dig pursue next'",
    "cat orion/dig/pursuit.py",
    "sed -n 1,40p orion/dig/pursuit.py",
    'sed -n "/def pursue/,/return/p" orion/dig/pursuit.py',
    "python -m pytest -q orion/dig/tests/test_pursuit_cmd.py -k pursue",
    "git log --oneline -3",
    "ls -la",
]


@pytest.mark.parametrize("command", WRITES)
def test_a_helpers_write_is_refused(command):
    assert "a helper cannot open a pursuit" in (hook.helper_pursuit_write(call(command)) or "")


@pytest.mark.parametrize("command", READS)
def test_a_helpers_read_passes(command):
    assert hook.helper_pursuit_write(call(command)) is None


@pytest.mark.parametrize("command", WRITES)
def test_orions_own_call_passes(command):
    assert hook.helper_pursuit_write(call(command, agent=None)) is None


def test_the_context_mode_tool_is_read_in_every_language():
    code = "import subprocess\nsubprocess.run(['python', '-P', '-m', 'orion.dig', 'pursue', 'note', 'x', '--because', 'y'])"
    assert hook.helper_pursuit_write(call("", tool=CTX, language="python", code=code))
    assert hook.helper_pursuit_write(call("", tool=CTX.replace("execute", "batch_execute"), commands=[{"command": "ls"}, {"command": WRITES[1]}]))
    assert hook.helper_pursuit_write(call("", tool=CTX, language="python", code="print('pursue')")) is None
    assert hook.helper_pursuit_write(call("", tool="Write", content=WRITES[1])) is None      # writing the words down is not running them


def test_a_check_that_breaks_holds_what_names_a_pursuit(monkeypatch):
    monkeypatch.setattr(hook, "_may_write_pursuit", lambda text: 1 / 0)
    assert hook.helper_pursuit_write(call(WRITES[1])) and hook.helper_pursuit_write(call("ls")) is None


def test_the_hook_as_claude_runs_it():
    def run(payload):
        return subprocess.run([sys.executable, str(Path(hook.__file__))], input=json.dumps(payload), capture_output=True, text=True, timeout=60)

    held = run(call(WRITES[1]))
    assert held.returncode == 2 and "a helper cannot open a pursuit" in held.stderr
    assert run(call(WRITES[1], agent=None)).returncode == 0 and run(call(READS[0])).returncode == 0
