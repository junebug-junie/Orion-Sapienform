"""Epic 1: self-report discipline text plus the spawn allowlist.

Relational + needs_self_model_check gets the self-report instruction and a
narrow tool list. Relational without the flag stays on today's relational
instruction and today's tools. Instrumental text does not change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import pytest

from orion.fcc.self_report_tool_hook import (
    BLOCK_MARKER,
    decide,
    self_report_allowed_tools,
)
from orion.harness.fcc_motor import build_claude_argv
from orion.harness.operator_brief import (
    HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE,
    HARNESS_RELATIONAL_TOOL_DISCIPLINE,
    HARNESS_SELF_REPORT_TOOL_DISCIPLINE,
    harness_motor_instruction,
    is_self_report_stance,
)
from orion.harness.reading_receipts import SELF_MODEL_INTROSPECT_TOOLS, self_model_bash_only
from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.thought import StanceHarnessSliceV1

_PSQL = (
    'psql "$ORION_CURIOSITY_PG_DSN" -c '
    '"SELECT 1 FROM self_concept_history LIMIT 1"'
)
_REPO = Path(__file__).resolve().parents[3]


def _slice(*, regime: str, task_mode: str, flag: bool) -> StanceHarnessSliceV1:
    return StanceHarnessSliceV1(
        task_mode=task_mode,
        conversation_frame="reflective" if regime == "relational" else "technical",
        interaction_regime=regime,
        answer_strategy="direct",
        needs_self_model_check=flag,
    )


def _thought(*, regime: str, task_mode: str, flag: bool):
    return make_thought(
        stance_harness_slice=_slice(regime=regime, task_mode=task_mode, flag=flag),
    )


def _allowed(argv: list[str]) -> list[str]:
    if "--allowedTools" not in argv:
        return []
    start = argv.index("--allowedTools") + 1
    names: list[str] = []
    while start < len(argv) and not argv[start].startswith("--"):
        names.append(argv[start])
        start += 1
    return names


def _settings_hooks(argv: list[str]) -> list[dict]:
    raw = argv[argv.index("--settings") + 1]
    return json.loads(raw)["hooks"]["PreToolUse"]


def _mcp(tmp_path: Path) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({
            "mcpServers": {
                "firecrawl": {"type": "stdio"},
                "gitnexus": {"type": "stdio"},
                "orion-introspect": {"type": "stdio"},
            }
        }),
        encoding="utf-8",
    )
    return path


def test_relational_self_report_uses_the_third_discipline() -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", flag=True)
    assert is_self_report_stance(thought) is True
    instruction = harness_motor_instruction(thought=thought)
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() in instruction
    assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() not in instruction
    assert "do NOT use GitHub" not in instruction
    assert "self_concept_history" in instruction
    assert "self_sense_eval_log" in instruction
    assert "$ORION_CURIOSITY_PG_DSN" in instruction
    assert "one reply in your own voice" in instruction


def test_relational_without_the_flag_stays_relational() -> None:
    thought = _thought(regime="relational", task_mode="reflective_dialogue", flag=False)
    assert is_self_report_stance(thought) is False
    instruction = harness_motor_instruction(thought=thought)
    assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() in instruction
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() not in instruction


def test_instrumental_text_is_unchanged_with_or_without_the_flag() -> None:
    for flag in (False, True):
        thought = _thought(regime="instrumental", task_mode="technical_collaboration", flag=flag)
        instruction = harness_motor_instruction(thought=thought)
        assert HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE.strip() in instruction
        assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() not in instruction
        assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() not in instruction


def test_self_report_argv_allowlist_omits_firecrawl(tmp_path: Path) -> None:
    cfg = _mcp(tmp_path)
    scoped = build_claude_argv(
        claude_bin="claude", model_id="m", prompt="p", correlation_id="c",
        mcp_config_path=cfg, self_report_tool_scope=True,
    )
    allowed = _allowed(scoped)
    assert allowed == self_report_allowed_tools()
    assert "Bash" in allowed
    assert "ToolSearch" in allowed
    for name in SELF_MODEL_INTROSPECT_TOOLS:
        assert name in allowed
    for denied in ("firecrawl", "gitnexus", "github", "WebFetch", "Edit", "Write", "Agent"):
        assert all(denied not in token for token in allowed)
    hooks = _settings_hooks(scoped)
    assert any("self_report_tool_hook.py" in entry["hooks"][0]["command"] for entry in hooks)

    open_argv = build_claude_argv(
        claude_bin="claude", model_id="m", prompt="p", correlation_id="c",
        mcp_config_path=cfg, self_report_tool_scope=False,
    )
    open_allowed = _allowed(open_argv)
    assert "mcp__firecrawl" in open_allowed
    assert not any("self_report_tool_hook.py" in entry["hooks"][0]["command"] for entry in _settings_hooks(open_argv))


def test_self_report_hook_allows_psql_and_refuses_rg_and_firecrawl() -> None:
    assert self_model_bash_only(_PSQL) is True
    assert decide({"tool_name": "Bash", "tool_input": {"command": _PSQL}}) is None
    refused_rg = decide({"tool_name": "Bash", "tool_input": {"command": "rg needs_self_model_check orion"}})
    assert refused_rg is not None and BLOCK_MARKER in refused_rg
    compound = decide({
        "tool_name": "Bash",
        "tool_input": {"command": f"{_PSQL}; rg secret ."},
    })
    assert compound is not None and BLOCK_MARKER in compound
    refused_fc = decide({"tool_name": "mcp__firecrawl__scrape", "tool_input": {"url": "https://example.test"}})
    assert refused_fc is not None and "firecrawl" in refused_fc
    assert decide({"tool_name": "ToolSearch", "tool_input": {"query": "select:curiosity"}}) is None


def test_both_stance_prompts_teach_the_flag_without_a_phrase_list() -> None:
    brief = (_REPO / "orion/cognition/prompts/chat_stance_brief.j2").read_text(encoding="utf-8")
    react = (_REPO / "orion/cognition/prompts/stance_react.j2").read_text(encoding="utf-8")
    for text in (brief, react):
        assert "needs_self_model_check" in text
        assert "capabilities, continuity, behavior, or self-record" in text
        assert "Do not match phrases" in text
        assert "household" in text


@pytest.mark.asyncio
async def test_runner_forwards_self_report_scope_only_when_the_flag_is_set() -> None:
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "draft", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-scope",
        thought_event=_thought(regime="relational", task_mode="identity_dialogue", flag=True),
        user_message="what can't you do right now",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(request)
    assert seen.get("self_report_tool_scope") is True

    seen.clear()
    quiet = HarnessRunRequestV1(
        correlation_id="c-quiet",
        thought_event=_thought(regime="relational", task_mode="reflective_dialogue", flag=False),
        user_message="how are you",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(quiet)
    assert "self_report_tool_scope" not in seen
