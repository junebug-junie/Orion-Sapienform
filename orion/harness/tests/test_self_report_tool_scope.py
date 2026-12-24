"""Epic 1: self-report discipline text plus the spawn allowlist.

Relational + needs_self_model_check gets the self-report instruction and,
on a Juniper chat reply that is not a round-up, a narrow tool list.
Relational without the flag stays on today's relational instruction and
today's tools. Instrumental text does not change, and the flag alone does
not narrow tools.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock

import pytest

from orion.fcc.self_report_tool_hook import (
    BLOCK_MARKER,
    decide,
    main as hook_main,
    self_report_allowed_tools,
    self_report_read_allowed,
)
from orion.harness.fcc_motor import TURN_CORRELATION_ENV, build_claude_argv
from orion.harness.operator_brief import (
    HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE,
    HARNESS_RELATIONAL_TOOL_DISCIPLINE,
    HARNESS_SELF_REPORT_TOOL_DISCIPLINE,
    applies_self_report_tool_scope,
    harness_motor_instruction,
    is_self_report_stance,
)
from orion.harness.reading_receipts import (
    SELF_REPORT_INTROSPECT_TOOLS,
    self_model_bash_only,
)
from orion.introspect.brief import (
    DAYDREAM_PICTURES,
    INTROSPECT_READ_TOOLS,
    INTROSPECT_WRITE_TOOLS,
    QUEUE_CURIOSITY_FOCUS,
    READING_RESULTS,
    RECORD_CORRECTION,
)
from orion.harness.runner import (
    HarnessRunner,
    is_gh_read_only_request,
    self_report_artifact_fields,
    self_report_scope_applies,
)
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
    assert "--set=statement_timeout=5s" in instruction
    assert 'psql "$ORION_CURIOSITY_PG_DSN" -At --set=statement_timeout=5s -c \'SELECT ...\'' in instruction
    assert "$ORION_CURIOSITY_PG_DSN" in instruction
    assert "orion_readonly" in instruction
    assert "record_correction" in instruction
    assert "python -P -m orion.dig" in instruction
    assert "One dig per Bash call" in instruction
    assert "Nothing else on the line" in instruction
    assert "The whole kit is open" in instruction
    assert "commands that write" in instruction
    assert "shape miss" in instruction
    assert "does not open that" in instruction
    assert "A closed tool is a closed door" in instruction
    assert "quote that error" in instruction
    assert "came back empty" in instruction
    assert "there is no record" in instruction
    assert "open that printed path with Read" in instruction
    assert "$ORION_DIG_HOME/dig, look, or paint" in instruction
    assert "this turn's own attachments folder" in instruction
    assert "repo files" in instruction
    assert "Do not Read whole files over 200 lines — use Read offset/limit." in instruction
    assert "rg/Grep" not in instruction
    assert "I have no record" in instruction
    assert "dig history and dig open still reach GitHub" in instruction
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
        assert applies_self_report_tool_scope(thought) is False
    flagged = _thought(regime="instrumental", task_mode="technical_collaboration", flag=True)
    assert is_self_report_stance(flagged) is True


def test_self_report_argv_allowlist_omits_firecrawl(tmp_path: Path) -> None:
    cfg = _mcp(tmp_path)
    scoped = build_claude_argv(
        claude_bin="claude", model_id="m", prompt="p", correlation_id="c",
        mcp_config_path=cfg, self_report_tool_scope=True,
    )
    allowed = _allowed(scoped)
    assert allowed == self_report_allowed_tools()
    assert "Bash" in allowed
    assert "Read" in allowed
    assert "ToolSearch" in allowed
    for name in SELF_REPORT_INTROSPECT_TOOLS:
        assert name in allowed
    for denied in (
        "firecrawl", "gitnexus", "github", "WebFetch", "Edit", "Write", "Agent",
        RECORD_CORRECTION, QUEUE_CURIOSITY_FOCUS,
    ):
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


def test_the_door_opens_every_introspect_tool_except_the_two_writes() -> None:
    """Live 2026-12-23 (corr 1df644ec): "How are you? ... would you share an old daydream photo?" was scoped,
    and the door refused daydream_pictures and reading_results because nobody had added them to its list."""
    from orion.introspect.tools import IntrospectTools

    offered = {f"mcp__orion-introspect__{spec.name}" for spec in IntrospectTools(None, None).tool_specs()}
    # A tool added to the server fails here until its author lists it as one that reads or one that writes.
    assert sorted([*INTROSPECT_READ_TOOLS, *INTROSPECT_WRITE_TOOLS]) == sorted(offered)
    refused = {name for name in offered if decide({"tool_name": name, "tool_input": {}}) is not None}
    assert refused == {RECORD_CORRECTION, QUEUE_CURIOSITY_FOCUS}
    assert {DAYDREAM_PICTURES, READING_RESULTS} <= set(self_report_allowed_tools())
    assert decide({"tool_name": "mcp__orion-introspect__not_a_tool", "tool_input": {}}) is not None


def test_a_picture_the_tool_opened_can_be_read_through_the_door(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from orion.harness.attachment_staging import stage_picture_bytes

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv(TURN_CORRELATION_ENV, "1df644ec-8beb-460d-9c03-f318abcb0069")
    (tmp_path / "attachments").mkdir()
    png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (2).to_bytes(4, "big") * 2 + b"\x08\x02\x00\x00\x00"  # a 2x2 header
    staged = stage_picture_bytes(
        png, correlation_id="1df644ec-8beb-460d-9c03-f318abcb0069",
        root=tmp_path, write_root=tmp_path / "attachments",
    )
    assert staged is not None and Path(staged.path).is_file()
    call = {"tool_name": "Read", "tool_input": {"file_path": staged.path}}
    assert decide(call) is None
    # The same file, still there on a later turn because its cleanup was missed (Orion's review).
    monkeypatch.setenv(TURN_CORRELATION_ENV, "3cd24bed-0b4d-4b1e-9145-aca82d664922")
    assert Path(staged.path).is_file() and decide(call) is not None
    monkeypatch.delenv(TURN_CORRELATION_ENV)
    assert decide(call) is not None


@pytest.mark.parametrize("turn_id", ["", ".", "..", "../repo", "/", "a/b", "t1\n", "x" * 65])
def test_an_odd_turn_id_opens_no_attachments_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, turn_id: str) -> None:
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv(TURN_CORRELATION_ENV, turn_id)
    for rel in ("attachments/a.png", "attachments/t1/a.png", "repo/CLAUDE.md", "a.png"):
        assert self_report_read_allowed(str(tmp_path / rel)) is False


def test_the_door_reads_the_turn_id_the_spawn_sets() -> None:
    from orion.fcc.self_report_tool_hook import TURN_ID_ENV

    assert TURN_ID_ENV == TURN_CORRELATION_ENV


def test_the_default_staging_folder_is_one_the_door_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The picture tool's folder and the door's folder are set by two env keys in two modules."""
    from orion.harness.attachment_staging import staging_dir_for

    monkeypatch.delenv("ORION_DIG_HOME", raising=False)
    monkeypatch.delenv("HARNESS_ATTACHMENT_SANDBOX_ROOT", raising=False)
    monkeypatch.setenv(TURN_CORRELATION_ENV, "1df644ec")
    assert self_report_read_allowed(str(staging_dir_for("1df644ec") / "a.png")) is True


def test_self_report_hook_allows_psql_and_refuses_rg_and_firecrawl() -> None:
    assert self_model_bash_only(_PSQL) is True
    assert self_model_bash_only(
        "psql '$ORION_CURIOSITY_PG_DSN' -c 'SELECT 1 FROM self_concept_history LIMIT 1'"
    ) is True
    assert self_model_bash_only(
        'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1 FROM self_concept_history WHERE created_at > now()"'
    ) is True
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


@pytest.mark.parametrize("command", [
    "python -P -m orion.dig help",
    "python -P -m orion.dig digs 2026-12-18",
    "python -P -m orion.dig turn-steps 9c91d646-cbd0-4977-8cdd-d2c82045c7f9",
    'python -P -m orion.dig know "pronouns"',
    "python3 -P -m orion.dig days",
    'python -P -m orion.dig know "a > b"',
    "python -P -m orion.dig want 'I spent $5'",
    "python -P -m orion.dig help\n",
])
def test_hook_allows_a_direct_dig(command: str) -> None:
    assert decide({"tool_name": "Bash", "tool_input": {"command": command}}) is None


@pytest.mark.parametrize("command", [
    "python -P -m orion.dig help; rg secret .",
    "python -P -m orion.dig help; python -P -m orion.dig body",
    "python -P -m orion.dig help && python -P -m orion.dig days",
    "python -P -m orion.dig help | tee /tmp/canary.txt",
    "python -P -m orion.dig help > /tmp/canary.txt",
    "python -P -m orion.dig help $(id)",
    "python -P -m orion.dig know $HOME",
    "python -P -m orion.dig know $ORION_CURIOSITY_PG_DSN",
    'python -P -m orion.dig want "I spent $5"',
    'bash -c "python -P -m orion.dig help"',
    "python -m orion.dig help",
    "python3 -m orion.dig help",
    "python -Pm orion.dig help",
    "python -Pm  orion.dig help",
    "PGHOST=10.0.0.5 python -P -m orion.dig help",
])
def test_hook_refuses_dig_shape_miss(command: str) -> None:
    refused = decide({"tool_name": "Bash", "tool_input": {"command": command}})
    assert refused is not None and BLOCK_MARKER in refused
    assert "orion.dig" in refused
    assert "shape miss" in refused
    assert "not a closed record" in refused


@pytest.mark.parametrize("command", [
    "python -c 'import os'",
    'python -c "print(\'-m orion.dig\')"',
    'python -c "print(\'-Pm orion.dig\')"',
    "rg needs_self_model_check orion",
    "rg orion.dig orion",
    "rg -m orion.dig",
    "rg -Pm orion.dig",
    "echo orion.dig",
    "echo -m orion.dig",
    "echo -Pm orion.dig",
    "echo python -Pm orion.dig help",
])
def test_hook_closed_tool_is_not_a_shape_miss(command: str) -> None:
    refused = decide({"tool_name": "Bash", "tool_input": {"command": command}})
    assert refused is not None and BLOCK_MARKER in refused
    assert "shape miss" not in refused
    assert "may only run python -P -m orion.dig" in refused


@pytest.mark.parametrize("rel_path", [
    "dig/2026-12-19/days-1.json",
    "dig/2026-12-19/field-note-5494-docs.md",
    "look/2026-12-19/cam0-1734567890000.jpg",
    "paint/2026-12-19/abc123def456.png",
])
def test_hook_allows_read_of_dig_look_and_paint_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rel_path: str
) -> None:
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    target = tmp_path / rel_path
    assert self_report_read_allowed(str(target)) is True
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(target)}}) is None


@pytest.mark.parametrize("bad_path", [
    "",
    "   ",
    "dig/2026-12-19/days-1.json",
    "../repo/CLAUDE.md",
    "/mnt/scripts/Orion-Sapienform/CLAUDE.md",
    "/etc/passwd",
    "/mnt/orion-fcc/dig",
    "/mnt/orion-fcc/look",
    "/mnt/orion-fcc/paint",
    "/mnt/orion-fcc/repo/CLAUDE.md",
    "/mnt/orion-fcc/past/2026-12-18/CLAUDE.md",
    "/mnt/orion-fcc/projects/p1/app.py",
    "/mnt/orion-fcc/self/notes.jsonl",
    "/mnt/orion-fcc/dig/../repo/CLAUDE.md",
    "/mnt/orion-fcc/look/../../etc/passwd",
    "/mnt/orion-fcc/dig_evil/days-1.json",
    "/mnt/orion-fcc/lookout/cam0.jpg",
    "/mnt/orion-fcc/attachments",
    "/mnt/orion-fcc/attachments_evil/a.png",
    "/mnt/orion-fcc/attachments/t1/../../repo/CLAUDE.md",
    "/mnt/orion-fcc/dig/2026-12-19/days-1.json\x00.txt",
])
def test_hook_refuses_read_outside_dig_outputs(
    monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    monkeypatch.delenv("ORION_DIG_HOME", raising=False)
    assert self_report_read_allowed(bad_path) is False
    refused = decide({"tool_name": "Read", "tool_input": {"file_path": bad_path}})
    assert refused is not None and BLOCK_MARKER in refused
    assert "$ORION_DIG_HOME/dig, look, or paint" in refused


def test_hook_refuses_read_non_string_or_missing_path() -> None:
    assert self_report_read_allowed(None) is False
    assert self_report_read_allowed(123) is False
    for tool_input in ({}, {"file_path": None}, {"file_path": ["a"]}):
        refused = decide({"tool_name": "Read", "tool_input": tool_input})
        assert refused is not None and BLOCK_MARKER in refused


def test_hook_refuses_read_symlink_escapes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dig_home = tmp_path / "orion-fcc"
    (dig_home / "dig" / "2026-12-19").mkdir(parents=True)
    (dig_home / "repo").mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    repo_file = dig_home / "repo" / "CLAUDE.md"
    repo_file.write_text("repo", encoding="utf-8")

    file_link = dig_home / "dig" / "2026-12-19" / "escape.json"
    file_link.symlink_to(secret)
    dir_link = dig_home / "dig" / "repo-link"
    dir_link.symlink_to(dig_home / "repo")

    monkeypatch.setenv("ORION_DIG_HOME", str(dig_home))
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(file_link)}}) is not None
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(dir_link / "CLAUDE.md")}}) is not None


def test_hook_allows_real_dig_out_write_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from orion.dig import __main__ as dig_main

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    written = dig_main.Out("2026-12-19").write("days", {"rows": [1, 2, 3]})
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(written)}}) is None
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(written.parent)}}) is not None


def test_hook_allows_real_dig_look_and_paint_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from datetime import datetime, timezone
    from orion.dig import look as dig_look, paint as dig_paint

    dig_home = tmp_path / "orion-fcc"
    frames = tmp_path / "frames"
    frames.mkdir()
    now = datetime(2026, 12, 19, 7, 0, 0, tzinfo=timezone.utc)
    epoch_ms = int(now.timestamp() * 1000)
    (frames / f"office_cam0_{epoch_ms}_deadbeef.jpg").write_bytes(b"\xff\xd8\xff\xe0test\xff\xd9")

    monkeypatch.setenv("ORION_DIG_HOME", str(dig_home))
    _, rec = dig_look.look(
        "office",
        home=dig_home,
        directory=frames,
        now=now,
        publish=lambda _events: None,
        clock=lambda: now,
        records=lambda _s, _t: [],
    )
    assert decide({"tool_name": "Read", "tool_input": {"file_path": rec["path"]}}) is None

    saved_paint = dig_paint._save(dig_home, "abcdef012345", b"\x89PNG\r\n\x1a\npayload")
    assert decide({"tool_name": "Read", "tool_input": {"file_path": str(saved_paint)}}) is None


def test_hook_default_dig_home_matches_dig_and_refuses_worktrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orion.dig import __main__ as dig_main
    from orion.fcc.self_report_tool_hook import DEFAULT_DIG_HOME

    monkeypatch.delenv("ORION_DIG_HOME", raising=False)
    assert DEFAULT_DIG_HOME == dig_main.home() == Path("/mnt/orion-fcc")
    assert decide({"tool_name": "Read", "tool_input": {"file_path": "/mnt/orion-fcc/dig/2026-12-19/days-1.json"}}) is None
    assert decide({"tool_name": "Read", "tool_input": {"file_path": "/mnt/orion-fcc/look/2026-12-19/cam0-1.jpg"}}) is None
    assert decide({"tool_name": "Read", "tool_input": {"file_path": "/mnt/orion-fcc/repo/CLAUDE.md"}}) is not None
    assert decide({
        "tool_name": "Read",
        "tool_input": {"file_path": "/mnt/orion-fcc/Orion-Sapienform-self-report-dig-read/CLAUDE.md"},
    }) is not None


@pytest.mark.parametrize("command", [
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" `id`',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" $(id)',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT $(id)"',
    "psql \"$ORION_CURIOSITY_PG_DSN\" -c '\\! rm'",
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" > /tmp/canary.txt',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" >> /tmp/canary.txt',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" < /tmp/canary.txt',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1" | tee /tmp/canary.txt',
    'psql $ORION_CURIOSITY_PG_DSN -h 10.0.0.5 -d postgres -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -h10.0.0.5 --host=10.0.0.5 -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" --host 10.0.0.5 --port 5432 -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" --dbname postgres --username orion -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -H -U orion -p 5432 -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN_SUPERUSER" -c "SELECT 1"',
    'psql $ORION_CURIOSITY_PG_DSN_SUPERUSER -c "SELECT 1"',
    'PGHOST=10.0.0.5 psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -f /tmp/q.sql',
])
def test_hook_refuses_orion_adversarial_bash(command: str) -> None:
    assert self_model_bash_only(command) is False
    refused = decide({"tool_name": "Bash", "tool_input": {"command": command}})
    assert refused is not None and BLOCK_MARKER in refused


def test_hook_main_fails_closed_on_unreadable_stdin(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    assert hook_main() == 2
    assert BLOCK_MARKER in capsys.readouterr().err

    monkeypatch.setattr(sys, "stdin", io.StringIO("[1]"))
    assert hook_main() == 2
    assert BLOCK_MARKER in capsys.readouterr().err

    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert hook_main() == 2


_CANON = (
    'psql "$ORION_CURIOSITY_PG_DSN" -At --set=statement_timeout=5s -c '
    "'SELECT 1 FROM self_concept_history LIMIT 1'"
)


@pytest.mark.parametrize("command", [
    _CANON,
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT 1 FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -Atc "SELECT 1 FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -X -t -A -q -c "SELECT 1 FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT \'\\y\' FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT E\'\\n\' FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1;"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "select 1 from self_concept_history limit 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "WITH s AS (SELECT 1) SELECT * FROM s"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT \';\' FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" --command="SELECT 1 FROM self_concept_history LIMIT 1"',
    'psql "$ORION_CURIOSITY_PG_DSN" --command "SELECT 1 FROM self_concept_history LIMIT 1"',
])
def test_hook_allows_the_canonical_psql_and_readonly_sql(command: str) -> None:
    assert self_model_bash_only(command) is True
    assert decide({"tool_name": "Bash", "tool_input": {"command": command}}) is None


@pytest.mark.parametrize("command", [
    'psql "$ORION_CURIOSITY_PG_DSN" -c "DELETE FROM self_concept_history"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "DELETE FROM self_concept_history"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1; DELETE FROM self_concept_history"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1; SELECT 2"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT pg_sleep(1)"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT PG_SLEEP(1)"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT pg_cancel_backend(1)"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT pg_terminate_backend(1)"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT set_config(\'a\', \'b\', false)"',
    'psql "$ORION_CURIOSITY_PG_DSN" -c "UPDATE self_concept_history SET note = \'x\'"',
    'psql "$ORION_CURIOSITY_PG_DSN" \\y',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "WITH d AS (DELETE FROM self_concept_history RETURNING *) SELECT count(*) FROM d"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "WITH d AS (INSERT INTO self_concept_history DEFAULT VALUES RETURNING *) SELECT 1 FROM d"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT 1 INTO tmp_x"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT pg_read_file(\'/etc/passwd\')"',
    'psql "$ORION_CURIOSITY_PG_DSN" -At -c "SELECT lo_import(\'/etc/passwd\')"',
])
def test_hook_refuses_writes_multi_statement_and_session_control(command: str) -> None:
    assert self_model_bash_only(command) is False
    refused = decide({"tool_name": "Bash", "tool_input": {"command": command}})
    assert refused is not None and BLOCK_MARKER in refused


def test_hook_main_allows_the_exact_psql(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({
        "tool_name": "Bash",
        "tool_input": {"command": _PSQL},
    })))
    assert hook_main() == 0
    assert capsys.readouterr().err == ""


def test_both_stance_prompts_teach_the_flag_without_a_phrase_list() -> None:
    brief = (_REPO / "orion/cognition/prompts/chat_stance_brief.j2").read_text(encoding="utf-8")
    react = (_REPO / "orion/cognition/prompts/stance_react.j2").read_text(encoding="utf-8")
    for text in (brief, react):
        assert "needs_self_model_check" in text
        assert "capabilities, continuity, behavior, or self-record" in text
        assert "Do not match phrases" in text
        assert "household" in text


async def _scope_kwargs(request: HarnessRunRequestV1) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "draft", "metadata": {"exit_code": 0}}

    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(request)
    return seen


def _request(*, regime: str, task_mode: str, flag: bool, origin: str | None, workflow: str | None, message: str) -> HarnessRunRequestV1:
    return HarnessRunRequestV1(
        correlation_id="c-scope",
        thought_event=_thought(regime=regime, task_mode=task_mode, flag=flag),
        user_message=message,
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        utterance_origin=origin,
        workflow=workflow,
    )


@pytest.mark.asyncio
async def test_runner_forwards_self_report_scope_only_for_a_relational_chat_reply() -> None:
    seen = await _scope_kwargs(_request(
        regime="relational", task_mode="identity_dialogue", flag=True,
        origin="juniper", workflow="chat", message="what can't you do right now",
    ))
    assert seen.get("self_report_tool_scope") is True

    quiet = await _scope_kwargs(_request(
        regime="relational", task_mode="reflective_dialogue", flag=False,
        origin="juniper", workflow="chat", message="how are you",
    ))
    assert "self_report_tool_scope" not in quiet


@pytest.mark.asyncio
async def test_runner_does_not_scope_an_instrumental_turn_that_only_has_the_flag() -> None:
    seen = await _scope_kwargs(_request(
        regime="instrumental", task_mode="technical_collaboration", flag=True,
        origin="juniper", workflow="chat", message="what can't you do right now",
    ))
    assert "self_report_tool_scope" not in seen


@pytest.mark.asyncio
async def test_runner_does_not_scope_orion_origin_turns() -> None:
    """Curiosity, self-inquiry, and world pulse stay on today's tools."""
    seen = await _scope_kwargs(_request(
        regime="relational", task_mode="identity_dialogue", flag=True,
        origin="orion", workflow=None, message="what can't you do right now",
    ))
    assert "self_report_tool_scope" not in seen


@pytest.mark.asyncio
async def test_runner_session_roundup_with_the_flag_does_not_scope() -> None:
    # Real shapes: source tag from _session_roundup_step, a parallel slot, a
    # durable re-send (same tag), and the durable workflow name.
    for workflow in (
        "session_roundup:session-roundup-20261202T1000",
        "session_roundup:session-roundup-20261202T1000-r2",
        "session_roundup.orion_turn",
    ):
        seen = await _scope_kwargs(_request(
            regime="relational", task_mode="identity_dialogue", flag=True,
            origin="juniper", workflow=workflow, message="round up",
        ))
        assert "self_report_tool_scope" not in seen
        assert is_gh_read_only_request(SimpleNamespace(workflow=workflow)) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow,origin", [
    ("consult_orion_turn:t1", "orion"),
    ("pr_field_note", "orion"),
    ("orion_day_letter", "orion"),
    ("retro", "juniper"),
    ("consult_orion_turn:t1", "juniper"),
    ("pr_field_note", "juniper"),
    ("orion_day_letter", "juniper"),
])
async def test_runner_does_not_scope_non_chat_workflows(workflow: str, origin: str) -> None:
    seen = await _scope_kwargs(_request(
        regime="relational", task_mode="identity_dialogue", flag=True,
        origin=origin, workflow=workflow, message="what can't you do right now",
    ))
    assert "self_report_tool_scope" not in seen


@pytest.mark.asyncio
async def test_runner_scopes_an_unlabeled_chat_workflow() -> None:
    for workflow in (None, "", "chat"):
        seen = await _scope_kwargs(_request(
            regime="relational", task_mode="identity_dialogue", flag=True,
            origin="juniper", workflow=workflow, message="what can't you do right now",
        ))
        assert seen.get("self_report_tool_scope") is True


def test_artifact_fields_stamp_only_a_scoped_chat() -> None:
    scoped = _request(
        regime="relational", task_mode="identity_dialogue", flag=True,
        origin="juniper", workflow="chat", message="what can't you do right now",
    )
    fields = self_report_artifact_fields(scoped)
    assert fields["self_report_tool_scope"] is True
    assert fields["self_report_allowed_tool_count"] == len(self_report_allowed_tools())
    assert self_report_scope_applies(scoped) is True
    quiet = _request(
        regime="relational", task_mode="identity_dialogue", flag=True,
        origin="orion", workflow="orion_day_letter", message="letter",
    )
    assert self_report_artifact_fields(quiet) == {}
