"""`dig play`: Orion's own action-bet ledger, in ordinary words, with row ids."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

import orion.dig.__main__ as dig
from orion.dig import play
from orion.dig.brief import DIG_BRIEF_LINE

SKILLS = [
    {"skill": "hold", "successes": "76", "failures": "0", "last_settled": "2026-12-13 03:05:43+00",
     "example_bet_id": "retro:zelda:aaa:1:1"},
    {"skill": "traverse", "successes": "2372", "failures": "119", "last_settled": "2026-12-13 03:05:43+00",
     "example_bet_id": "retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26"},
]
MISSES = [
    {"bet_id": "retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26", "skill": "traverse",
     "place": "", "p": "0.42261562", "shadow": json.dumps({"p": 2.4e-05, "model": "transition_mlp"}),
     "settled_at": "2026-12-13 03:05:43+00", "session_id": "6721c530-e74a-4704-aaa9-4348d050a188"},
]
SHADOW = [{"n": "4064", "shadow_mse": "0.18", "served_mse": "0.11",
           "example_bet_id": "retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26"}]
STATUS = [{"open": "0", "never_settled": "0", "void": "0", "settled": "0",
           "last_placed": "2026-12-13 03:04:00+00"}]


def _csv(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


class Runner:
    def __init__(self, *, skills=SKILLS, misses=MISSES, shadow=SHADOW, status=STATUS, fail=None):
        self.skills, self.misses, self.shadow, self.status = skills, misses, shadow, status
        self.fail, self.seen = fail, []

    def run(self, sql, flags):
        self.seen.append(sql)
        if self.fail:
            return self.fail, 1
        if "FILTER (WHERE result = 'failure')" in sql and "GROUP BY skill" in sql:
            return _csv(self.skills, list(SKILLS[0])), 0
        if "result = 'failure'" in sql and "LIMIT" in sql:
            return _csv(self.misses, list(MISSES[0])), 0
        if "shadow_mse" in sql:
            return _csv(self.shadow, list(SHADOW[0])), 0
        if "never_settled" in sql:
            return _csv(self.status, list(STATUS[0])), 0
        raise AssertionError(f"unexpected sql: {sql}")


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))


def test_play_prints_skill_chances_as_rates_with_row_ids():
    text = dig.cmd_play(dig.Out("t"), runner=Runner())
    assert "one try per settled bet" in text
    assert "hold: worked 76 of 76 settled tries" in text
    assert "traverse: worked 2372 of 2491 settled tries" in text
    assert "prediction_action_bet:retro:zelda:aaa:1:1" in text
    assert "prediction_action_bet:retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26" in text


def test_play_prints_last_misses_with_bet_ids():
    text = dig.cmd_play(dig.Out("t"), runner=Runner())
    assert "last miss" in text.lower() or "Last misses" in text
    assert "traverse" in text
    assert "prediction_action_bet:retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26" in text
    assert "0.42" in text or "42" in text


def test_play_says_whether_the_shadow_is_beating_counts():
    text = dig.cmd_play(dig.Out("t"), runner=Runner())
    lower = text.lower()
    assert "shadow" in lower
    assert "4064" in text
    assert "counts" in lower or "served" in lower
    # served_mse 0.11 beats shadow_mse 0.18: the counts were closer.
    assert "not beating" in lower or "worse" in lower or "counts were closer" in lower
    assert "prediction_action_bet:retro:zelda:6721c530-e74a-4704-aaa9-4348d050a188:8:26" in text


def test_empty_ledger_is_not_a_zero_skill_chance():
    empty_status = [{"open": "0", "never_settled": "0", "void": "0", "settled": "0", "last_placed": ""}]
    text = dig.cmd_play(dig.Out("t"), runner=Runner(skills=[], misses=[], shadow=[{"n": "0", "shadow_mse": "",
                                                                                "served_mse": "", "example_bet_id": ""}],
                                                    status=empty_status))
    assert "no play bets" in text.lower()
    assert "worked 0 of 0" not in text


def test_missing_grant_names_the_grant_file_not_an_empty_answer():
    runner = Runner(fail="ERROR:  permission denied for table prediction_action_bet")
    with pytest.raises(dig.DigError, match="2026-12-25_grant_orion_readonly_prediction_action_bet"):
        dig.cmd_play(dig.Out("t"), runner=runner)


def test_failed_read_says_could_not_look():
    runner = Runner(fail="ERROR:  timeout")
    with pytest.raises(dig.DigError, match="could not"):
        dig.cmd_play(dig.Out("t"), runner=runner)


def test_sql_names_only_granted_columns_and_never_writes():
    runner = Runner()
    dig.cmd_play(dig.Out("t"), runner=runner)
    joined = "\n".join(runner.seen).lower()
    assert "insert" not in joined and "update" not in joined and "delete" not in joined
    for banned in (" action", " detail", "chosen_rank"):
        assert banned not in joined
    assert "prediction_action_bet" in joined
    for col in ("bet_id", "skill", "result", "p", "shadow"):
        assert col in joined
    assert set(play.READ_COLUMNS) <= {
        "bet_id", "domain", "body", "skill", "context", "place", "model", "p", "p_baseline",
        "level", "counts", "session_id", "placed_at", "settled_at", "result", "outcome", "shadow",
    }


def test_help_lists_play():
    assert "play" in dig.HELP
    assert "skill" in dig.HELP.lower() or "play ledger" in dig.HELP.lower()


def test_main_routes_play(monkeypatch):
    seen = {}
    monkeypatch.setattr(dig, "cmd_play", lambda out: seen.setdefault("ok", True) or "ok")
    assert dig.main(["play"]) == 0
    assert seen["ok"] is True


def test_brief_names_play():
    assert "`orion.dig play`" in DIG_BRIEF_LINE


def test_render_keeps_full_rows_in_the_file():
    text = dig.cmd_play(dig.Out("t"), runner=Runner())
    path = text.rsplit(": ", 1)[1].strip()
    payload = json.loads(Path(path).read_text())
    assert payload["skills"][0]["skill"] == "hold"
    assert payload["misses"][0]["bet_id"].startswith("retro:zelda:")
