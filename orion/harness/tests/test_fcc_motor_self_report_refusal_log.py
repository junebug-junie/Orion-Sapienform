"""fcc_motor logs every self-report hook refusal with the turn's corr id (Orion, PR #4533 r1 Q9)."""

from __future__ import annotations

import logging

import pytest

from orion.fcc import self_report_tool_hook as hook
from orion.harness import fcc_motor as motor


def _step(text: str, *, is_error: bool = True) -> dict:
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": is_error, "content": text}]}}


def _refusal(command: str) -> str:
    msg = hook.decide({"tool_name": "Bash", "tool_input": {"command": command}})
    assert msg is not None
    return f"PreToolUse:Bash hook error: [python /app/orion/fcc/self_report_tool_hook.py]: {msg}\n"


def test_refusal_is_logged_with_corr(caplog):
    command = 'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" > /tmp/canary.txt'
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_self_report_refusals(_step(_refusal(command)), correlation_id="corr-x")
    lines = [r.getMessage() for r in caplog.records if "fcc_self_report_refused" in r.getMessage()]
    assert len(lines) == 1 and "corr=corr-x" in lines[0] and hook.BLOCK_MARKER in lines[0], lines


def test_read_refusal_is_logged_with_corr(caplog):
    msg = hook.decide({"tool_name": "Read", "tool_input": {"file_path": "/mnt/orion-fcc/repo/CLAUDE.md"}})
    assert msg is not None
    text = f"PreToolUse:Read hook error: [python /app/orion/fcc/self_report_tool_hook.py]: {msg}\n"
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_self_report_refusals(_step(text), correlation_id="corr-read")
    lines = [r.getMessage() for r in caplog.records if "fcc_self_report_refused" in r.getMessage()]
    assert len(lines) == 1 and "corr=corr-read" in lines[0] and "PreToolUse:Read" in lines[0] and hook.BLOCK_MARKER in lines[0] and "/mnt/orion-fcc/repo/CLAUDE.md" in lines[0], lines


def test_other_tool_errors_are_not_logged(caplog):
    with caplog.at_level(logging.WARNING, logger=motor.logger.name):
        motor._log_self_report_refusals(_step("command not found"), correlation_id="c")
        motor._log_self_report_refusals(
            _step(f"{hook.BLOCK_MARKER} text", is_error=False), correlation_id="c",
        )
    assert not [r for r in caplog.records if "fcc_self_report_refused" in r.getMessage()]
