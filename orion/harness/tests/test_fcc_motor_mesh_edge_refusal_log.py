"""fcc_motor logs every mesh-edge hook refusal with its rule and the turn's corr id (Orion, PR #4364 r2 Q5)."""

from __future__ import annotations

import logging

import pytest

from orion.fcc import mesh_edge_hook as hook
from orion.harness import fcc_motor as motor


def _step(text: str, *, is_error: bool = True) -> dict:
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": is_error, "content": text}]}}


def _refusal(command: str) -> str:
    msg = hook.decide({"tool_name": "Bash", "tool_input": {"command": command}}, gh_read_only=True,
                      guard_loader=lambda: None)
    assert msg is not None
    return f"PreToolUse:Bash hook error: [python /app/orion/fcc/mesh_edge_hook.py --gh-read-only]: {msg}\n"


@pytest.mark.parametrize("command, rule", [
    ("echo x > /usr/local/bin/gh", "write to a protected path"),
    ("gh pr merge 5", "non-allowlisted verb"),
    ("gh api repos/o/r/issues -f title=x", "api-tail scan"),
    ("git push origin HEAD", "git push"),
])
def test_refusal_is_logged_with_rule_and_corr(caplog, command, rule):
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_mesh_edge_refusals(_step(_refusal(command)), correlation_id="corr-x")
    lines = [r.getMessage() for r in caplog.records if "fcc_mesh_edge_refused" in r.getMessage()]
    assert len(lines) == 1 and "corr=corr-x" in lines[0] and f"rule={rule} " in lines[0], lines


def test_an_old_hook_message_without_a_rule_still_logs(caplog):
    old = f"PreToolUse:Bash hook error: [x]: {hook.READ_ONLY_MESSAGE}\n"
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_mesh_edge_refusals(_step(old), correlation_id="c")
    assert any("rule=read-only " in r.getMessage() for r in caplog.records)


def test_other_tool_errors_are_not_logged(caplog):
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_mesh_edge_refusals(_step("command not found"), correlation_id="c")
        motor._log_mesh_edge_refusals(_step(f"{hook.BLOCK_MARKER} text", is_error=False), correlation_id="c")
    assert not [r for r in caplog.records if "fcc_mesh_edge_refused" in r.getMessage()]
