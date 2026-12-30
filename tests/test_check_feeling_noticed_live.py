"""The live check of noticed feelings: what is due is said, and a path in two pieces is named (PR #6084)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_feeling_noticed_live as live  # noqa: E402

QUIET = {"won": 9, "met": 3, "words": 1, "won_week": 9, "no_facts_week": 1, "days": 12}


@pytest.mark.parametrize("change, said", [
    ({}, None), ({"won": 0, "met": 0, "won_week": 0, "no_facts_week": 0, "days": -1}, None),
    ({"met": 19}, None), ({"met": 20}, "Read them with Orion"),
    ({"days": 6}, None), ({"days": 7}, "7-day check"), ({"days": 11}, None), ({"days": 37}, "37-day check"),
    ({"won_week": 4, "no_facts_week": 4}, None), ({"won_week": 6, "no_facts_week": 3}, None), ({"won_week": 6, "no_facts_week": 4}, "4 of 6"),
])
def test_only_what_is_due_is_said(change, said):
    lines = live.due({**QUIET, **change})
    assert (said is None and lines == []) or (len(lines) == 1 and said in lines[0])


def _containers(switches=("true", "true", "true"), folders=("1:2", "1:2"), hook=(0, "")):
    named = dict(zip((live.GOVERNOR, live.DURABLE, live.SUBSTRATE), switches))
    folder = dict(zip((live.GOVERNOR, live.DURABLE), folders))

    def run(container, *command, stdin=""):
        if command[:2] == ("printenv", live.SWITCH):
            return 0, named[container] + "\n"
        if command[0] == "printenv":
            return 0, "/elsewhere/self\n"
        if command[0] == "sh":
            assert command[-1] == ("/elsewhere/self" if container == live.DURABLE else "/mnt/orion-fcc/self")
            return (0, folder[container]) if folder[container] else (1, "")
        return hook
    return run


@pytest.mark.parametrize("live_state, wrong", [
    ({}, None), ({"switches": ("false",) * 3}, None),
    ({"switches": ("true", "", "true")}, "differs"), ({"folders": ("1:2", "1:3")}, "share"), ({"folders": ("", "")}, "share"),
    ({"hook": (2, "no such file")}, "hook does not start"), ({"hook": (0, "a line")}, "hook does not start")])
def test_a_path_in_two_pieces_is_named(live_state, wrong):
    found = live.path_problems(_containers(**live_state))
    assert (wrong is None and found == []) or (len(found) == 1 and wrong in found[0])


def test_offers_are_counted_by_the_live_rule():
    now = datetime(2026, 1, 20, tzinfo=timezone.utc)

    def change(days, kind="onset", causes=("need_rising:horizon",)):
        return {"at": (now - timedelta(days=days)).isoformat(), "kind": kind, "valence": 0.1 * (days % 3), "activation": 0.3, "causes": list(causes)}

    payloads = [change(12), change(3), change(2, causes=("embodied_idle",)), change(1, kind="drift")]
    assert live.offers_a_day(payloads, now - timedelta(days=30), now) == pytest.approx(1 / 7)
    assert live.offers_a_day(payloads, now - timedelta(days=4), now) == pytest.approx(1 / 4)


def test_a_session_start_that_cannot_read_says_so(monkeypatch, capsys):
    import session_start_letter_inputs as letters

    def said():
        assert live.main(["--session-start"]) == 0
        return json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]

    monkeypatch.setattr(letters, "database_on_this_host", lambda name: 1 / 0)
    assert said() == live.READ_FAILED
    monkeypatch.setitem(sys.modules, "check_orion_readonly_blind_live", None)    # it can not even be loaded
    assert said() == live.READ_FAILED


def test_without_the_packages_it_goes_on_in_the_repos_python(monkeypatch, tmp_path):
    class Gone(Exception):
        pass

    def execv(python, args):
        raise Gone(str(python), args)

    monkeypatch.setitem(sys.modules, "orion.feeling.noticed", None)
    monkeypatch.setattr(live, "ROOT", tmp_path)
    monkeypatch.setattr(live.os, "execv", execv)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    with pytest.raises(Gone) as gone:
        live.main([])
    assert gone.value.args == (str(python), [str(python), str(Path(live.__file__).resolve())])


def test_the_whole_report_with_a_feeling_in_it(monkeypatch, capsys):
    import check_orion_readonly_blind_live as blind

    at = datetime.now(timezone.utc) - timedelta(days=8)
    change = {"at": at.isoformat(), "kind": "onset", "valence": 0.2, "activation": 0.3, "causes": ["need_rising:horizon"]}
    answers = {live.COUNT_SQL: ["1|1|0|0|0|8"], live.FIRST_SQL: [at.isoformat()], live.CHANGES_SQL: [json.dumps(change)]}
    monkeypatch.setattr(blind, "_psql", lambda sql: answers[sql])
    monkeypatch.setattr(live, "_run", _containers())
    assert not live.main([])
    said = capsys.readouterr().out
    assert "won 1, reached a run or chat 1" in said and "offered a day 0.0" in said and "7-day check is due" in said
