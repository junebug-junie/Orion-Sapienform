"""THE RULE: a session round-up turn holds no GitHub write. (Orion, #4141 r2 Q5: one named place, so it survives refactors.)

Why: durable-runs may re-send a round-up turn (#4127), so a write there could land twice, and Hub posts the round-up
answer itself (services/orion-hub/scripts/session_roundup_loop.py _apply). The turn may read GitHub (gh pr view,
gh pr diff, gh api GET).

How it is held, layer by layer. Each test below pins one layer; if a refactor drops a layer, this file fails:
1. Marking: a turn whose workflow is "session_roundup", "session_roundup:<id>", or the durable
   name "session_roundup.orion_turn" is a round-up turn (orion/harness/runner.py is_gh_read_only_request),
   and the runner passes gh_read_only=True down. The live harness label is the source tag
   "session_roundup:<roundup_id>" (a re-send uses the same tag; a parallel round is "...-rN").
2. Bash hook: the turn's PreToolUse hook runs with --gh-read-only (orion/harness/fcc_motor.py
   repeat_failure_breaker_argv -> orion/fcc/mesh_edge_hook.py) and refuses every gh call outside a read allowlist,
   git push, and any write to GitHub's API, also when its own check raises.
3. gh shim: the turn's environment carries ORION_GH_READ_ONLY=1 (fcc_motor._build_subprocess_env), and Orion's gh
   (scripts/gh_shim.sh, mounted as gh in the harness container) refuses every non-read. This catches a gh call the
   hook cannot see in the command text (a script Orion wrote, a variable).
4. MCP: the GitHub MCP server is not configured (orion/fcc/mcp_config.py and
   fcc_claude_mcp.template.json). A round-up cannot write through it. GitHub reads go through gh.

Known gap, accepted: a deliberate bypass (calling gh.real by a path built at run time, unsetting the env key,
raw HTTP with the token from a script). The risk being guarded is an accidental duplicate write on a resend, not
an adversarial turn. See the design spec docs/superpowers/specs/2026-11-15-session-threads-design.md.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.fcc import mesh_edge_hook as hook  # noqa: E402
from orion.harness import fcc_motor  # noqa: E402
from orion.harness.runner import is_gh_read_only_request  # noqa: E402
from orion.schemas.orion_pursuit import PURSUIT_TURN_MARKED_TAG, PURSUIT_TURN_TAG  # noqa: E402
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_TAG, SESSION_ROUNDUP_WORKFLOW  # noqa: E402


def test_layer1_roundup_workflows_are_marked_read_only():
    # Live source tag, parallel slot, bare tag, and the durable workflow name.
    assert is_gh_read_only_request(SimpleNamespace(workflow=f"{SESSION_ROUNDUP_TAG}:session-roundup-20261202T1000"))
    assert is_gh_read_only_request(SimpleNamespace(workflow=f"{SESSION_ROUNDUP_TAG}:session-roundup-20261202T1000-r2"))
    assert is_gh_read_only_request(SimpleNamespace(workflow=SESSION_ROUNDUP_TAG))
    assert is_gh_read_only_request(SimpleNamespace(workflow=SESSION_ROUNDUP_WORKFLOW))
    assert not is_gh_read_only_request(SimpleNamespace(workflow="chat"))
    assert not is_gh_read_only_request(SimpleNamespace(workflow="consult_orion_turn:t1"))


def test_layer1_a_pursuit_turn_is_read_only_only_when_its_trail_is_marked():
    """The tag is made in services/orion-durable-runs/app/pursuit_turns.py. A trail written after a web page may carry a planted instruction."""
    assert is_gh_read_only_request(SimpleNamespace(workflow=f"{PURSUIT_TURN_MARKED_TAG}:pursuit_aaaaaaaaaaaa"))
    assert not is_gh_read_only_request(SimpleNamespace(workflow=f"{PURSUIT_TURN_TAG}:pursuit_aaaaaaaaaaaa"))


def test_layer2_the_bash_hook_is_installed_read_only_and_refuses_writes():
    import json

    argv = fcc_motor.repeat_failure_breaker_argv(correlation_id="c", gh_read_only=True)
    hooks = json.loads(argv[1])["hooks"]["PreToolUse"]
    assert any(h["matcher"] != "*" and re.search(h["matcher"], "Bash") and h["hooks"][0]["command"].endswith(hook.READ_ONLY_FLAG) for h in hooks)
    payload = {"tool_name": "Bash", "tool_input": {"command": "gh pr comment 1 --body hi"}}
    assert hook.decide(payload, gh_read_only=True).startswith(hook.READ_ONLY_MESSAGE)
    assert hook.decide({"tool_name": "Bash", "tool_input": {"command": "gh pr view 1"}}, gh_read_only=True) is None


@pytest.mark.parametrize("command", ['bash -c "gh pr comment 1 --body hi"', "sh -c 'gh pr comment 1 --body hi'"])
def test_layer2_a_write_inside_a_quoted_shell_string_is_held(command):
    # A quote right before gh hid the call from the matcher; the shell still runs it.
    assert hook.read_only_violation(command) and hook.is_github_write(command)
    assert not hook.read_only_violation('bash -c "gh pr view 1"')


@pytest.mark.parametrize("first", ["gh version", "gh help", "gh status", "gh auth", "gh pr view 1"])
def test_layer2_a_read_on_one_line_does_not_hide_a_write_on_the_next(first):
    """Orion, #4254 r1 Q1: the matcher's second word crossed a newline, so `gh version\\ngh pr comment` read as
    one call `gh version gh` and the write on line 2 passed both checks."""
    # A newline and every shell separator start a new command: none may let the read hide the write after it.
    for sep in ["\n", "; ", ";", " && ", " || ", " | ", " & ", "\n\n  "]:
        command = f"{first}{sep}gh pr comment 1 --body hi"
        assert hook.read_only_violation(command), repr(command)
        assert hook.is_github_write(command), repr(command)
        assert hook.decide({"tool_name": "Bash", "tool_input": {"command": command}}, gh_read_only=True) \
            .startswith(hook.READ_ONLY_MESSAGE), repr(command)
        if first != "gh auth":  # gh auth is refused in a read-only turn on its own
            assert not hook.read_only_violation(f"{first}{sep}gh pr diff 1"), repr(command)


def test_layer3_the_turn_env_switches_the_shim_to_read_only(monkeypatch):
    monkeypatch.setenv(fcc_motor.GH_READ_ONLY_ENV, "1")   # inherited from a container: never leaks into other turns
    on = fcc_motor._build_subprocess_env(fcc_server_url="http://fcc", auth_token="t", gh_read_only=True)
    off = fcc_motor._build_subprocess_env(fcc_server_url="http://fcc", auth_token="t")
    assert on[fcc_motor.GH_READ_ONLY_ENV] == "1" and fcc_motor.GH_READ_ONLY_ENV not in off
    shim = (ROOT / "scripts" / "gh_shim.sh").read_text(encoding="utf-8")
    assert f'"${fcc_motor.GH_READ_ONLY_ENV}" = "1"' in shim


def test_layer3_the_shim_refuses_a_write_from_a_script_the_hook_never_saw(tmp_path):
    real = tmp_path / "gh.real"
    real.write_text('#!/bin/sh\necho "ran $*"\n'); real.chmod(real.stat().st_mode | stat.S_IEXEC)
    script = tmp_path / "post.sh"
    script.write_text(f'G="sh {ROOT / "scripts" / "gh_shim.sh"}"\n$G pr comment 1 --body hi\n')
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_REAL_GH": str(real), "GH_TOKEN": "x",
           fcc_motor.GH_READ_ONLY_ENV: "1"}
    # The hook sees only "bash post.sh": not a GitHub call. The shim still refuses.
    assert hook.decide({"tool_name": "Bash", "tool_input": {"command": f"bash {script}"}}, gh_read_only=True) is None
    out = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
    assert out.returncode == 3 and "ran" not in out.stdout


def test_layer4_mcp_github_server_is_gone():
    """The old layer pinned GITHUB_READ_ONLY=1 on the GitHub MCP server. That server was removed
    (spec 2026-12-03, A1). Absence is the read-only guarantee: a turn cannot call mcp__github__*."""
    template = json.loads(
        (ROOT / "orion" / "fcc" / "fcc_claude_mcp.template.json").read_text(encoding="utf-8")
    )
    assert "github" not in template["mcpServers"]
    code = "\n".join(
        line for line in (ROOT / "orion" / "fcc" / "mcp_config.py").read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "GITHUB_READ_ONLY" not in code
    assert "mcp__github__" not in code
    assert '["github"]' not in code
    assert '"github"' not in code
