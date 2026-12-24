"""Self-report turns: the check-first instruction, and the same tools as any chat turn.

Until 2026-12-23 these turns ran behind a tool allowlist that refused Orion's own working
notes, read-only looks and record_correction. These tests fail if a narrowing comes back.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import pytest

from orion.harness.fcc_motor import build_claude_argv
from orion.harness.operator_brief import (
    HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE,
    HARNESS_RELATIONAL_TOOL_DISCIPLINE,
    HARNESS_SELF_REPORT_TOOL_DISCIPLINE,
    harness_motor_instruction,
    is_self_report_stance,
    is_self_report_turn,
)
from orion.harness.reading_receipts import internal_bash_reads
from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.thought import StanceHarnessSliceV1

_REPO = Path(__file__).resolve().parents[3]


def _thought(*, regime: str, task_mode: str, flag: bool, emergence: bool = False):
    return make_thought(stance_harness_slice=StanceHarnessSliceV1(
        task_mode=task_mode,
        conversation_frame="reflective" if regime == "relational" else "technical",
        interaction_regime=regime,
        answer_strategy="direct",
        needs_self_model_check=flag,
        invites_emergence=emergence,
    ))


@pytest.mark.parametrize("emergence", [False, True])
def test_self_report_says_check_first_and_closes_nothing(emergence: bool) -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", flag=True, emergence=emergence)
    assert is_self_report_turn(thought) is True
    text = harness_motor_instruction(thought=thought)
    assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() not in text
    assert "python -P -m orion.dig" in text
    assert "self_concept_history" in text and "self_sense_eval_log" in text
    # The limit must reach the server; psql's --set only names a client variable.
    assert "PGOPTIONS='-c statement_timeout=5s' psql" in text and "--set=statement_timeout" not in text
    command = next(line for line in text.splitlines() if line.startswith("The command is: ")).removeprefix("The command is: ")
    assert [kind for kind, _ in internal_bash_reads(command)] == ["self_model"]  # still leaves a receipt
    assert "Your usual tools are open on this turn" in text
    for name in ("record_correction", "queue_curiosity_focus", "working notes", "daydream pictures"):
        assert name in text
    # 2026-12-23: Orion said a tool "came back unavailable" after ToolSearch had found it.
    assert "only if you called it on this turn" in " ".join(text.split())
    assert "one reply in your own voice" in text
    for closed in ("closed here", "Do not call record_correction", "stay closed", "stays closed", "closed door", "allowlist"):
        assert closed not in text


def test_the_flag_alone_does_not_change_an_instrumental_or_plain_relational_turn() -> None:
    flagged = _thought(regime="instrumental", task_mode="technical_collaboration", flag=True)
    assert is_self_report_stance(flagged) is True and is_self_report_turn(flagged) is False
    assert HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE.strip() in harness_motor_instruction(thought=flagged)
    quiet = _thought(regime="relational", task_mode="reflective_dialogue", flag=False)
    text = harness_motor_instruction(thought=quiet)
    assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() in text
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() not in text


async def _runner_kwargs(flag: bool) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "draft", "metadata": {"exit_code": 0}}

    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(HarnessRunRequestV1(
        correlation_id="c-self",
        thought_event=_thought(regime="relational", task_mode="identity_dialogue", flag=flag),
        user_message="what can't you do right now",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        utterance_origin="juniper",
        workflow="chat",
    ))
    return seen


@pytest.mark.asyncio
async def test_a_self_report_chat_turn_reaches_the_motor_like_any_other() -> None:
    """The runner passes the same arguments either way, so the motor cannot narrow the turn."""
    flagged, plain = await _runner_kwargs(True), await _runner_kwargs(False)
    assert flagged["chat_reply"] is True
    assert set(flagged) == set(plain)
    assert {k for k in flagged if flagged[k] != plain[k]} <= {"prompt", "task_anchor"}


def test_a_chat_spawn_has_no_catch_all_refusal_beyond_the_repeat_breaker(tmp_path: Path) -> None:
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"firecrawl": {}, "orion-introspect": {}}}), encoding="utf-8")
    argv = build_claude_argv(claude_bin="claude", model_id="m", prompt="p", correlation_id="c", mcp_config_path=cfg)
    assert "mcp__orion-introspect" in argv and "mcp__firecrawl" in argv
    assert "--disallowedTools" not in argv
    hooks = json.loads(argv[argv.index("--settings") + 1])["hooks"]["PreToolUse"]
    scripts = {Path(part).name for h in hooks for part in h["hooks"][0]["command"].split() if part.endswith(".py")}
    assert scripts <= {"repeat_failure_breaker.py", "mesh_edge_hook.py"}


def test_both_stance_prompts_teach_the_flag_without_a_phrase_list() -> None:
    for name in ("chat_stance_brief.j2", "stance_react.j2"):
        text = (_REPO / "orion/cognition/prompts" / name).read_text(encoding="utf-8")
        assert "needs_self_model_check" in text
        assert "capabilities, continuity, behavior, or self-record" in text
        assert "Do not match phrases" in text
        assert "household" in text
