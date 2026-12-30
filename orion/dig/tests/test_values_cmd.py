"""`dig values`: what Prime named after a choice, or none (orion/dig/prime_values.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import prime_values as pv

V1, V2 = "a" * 64, "b" * 64


def count(status, n, value_id=None, version=V1, first="2026-12-20T10:00:00+00:00", last="2026-12-29T10:00:00+00:00"):
    return dict(status=status, value_id=value_id, text_version=version, n=n, first_at=first, last_at=last)


def row(n, status="named", value_id="D3", why="I said I was not sure", reason=None):
    return dict(thought_id=f"t{n}", thought_at=f"2026-12-{n:02d}T10:00:00+00:00", status=status, value_id=value_id, why=why,
                chose="move:take_on:c1", text_version=V1, reason=reason)


class Psql:
    def __init__(self, counts=(), newest=(), fail=None):
        self.answers, self.fail, self.asked = [list(counts), list(newest)], fail, []

    def run(self, sql, flags):
        self.asked.append(sql)
        if self.fail and len(self.asked) >= self.fail[0]:
            return self.fail[1]
        return "\n".join(json.dumps(r) for r in self.answers[len(self.asked) - 1]) + "\n", 0


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))


def said(runner, days="30"):
    return dig.cmd_values(days, dig.Out("t"), runner=runner)


def test_the_counts_the_share_of_none_the_newest_and_each_version_of_the_text():
    text = said(Psql([count("named", 7, "D3"), count("named", 4, "A11"), count("named", 4, "A2"), count("none", 5, version=V2, last="2026-12-30T01:00:00+00:00"),
                      count("unreadable", 2), count("no_answer", 1, version=None)],
                     [row(29), row(28, "none", None, "it was only interest"), row(27, "unreadable", None, None, "it names an id that was not shown: 'D9'"),
                      row(26, "no_answer", None, None, "the call failed (no_seat)"), row(25), row(24, why="the sixth one")]))
    assert "23 row(s), one for each thought that chose something" in text and "named: 15   none: 5 of 20 answers (25%)   unreadable: 2   no answer: 1" in text
    assert "by id: D3 7, A2 4, A11 4" in text and "No id has more than half of the 15 named rows (the most is D3, 7)" in text
    assert "text version bbbbbbbbbbbb: 5 row(s)" in text and "text version aaaaaaaaaaaa: 17 row(s), 2026-12-20 10:00 to 2026-12-29 10:00 UTC" in text
    assert text.index("bbbbbbbbbbbb") < text.index("aaaaaaaaaaaa")      # the newest text first
    assert "D3: I said I was not sure" in text and "none: it was only interest" in text and "unreadable: it names an id" in text
    assert "no answer: the call failed (no_seat)" in text and "the sixth one" not in text
    assert "a reading of the choice, and no proof of its cause" in text and "No thought is shown these rows" in text
    kept = json.loads(Path(text.rsplit(": ", 1)[1].strip()).read_text())
    assert len(kept["newest"]) == 6 and len(kept["counts"]) == 6


@pytest.mark.parametrize("named,says", [
    ({"D3": 9}, "Too few to tell a habit from a value: 9 named, and 10 are needed"),
    ({}, "Too few to tell a habit from a value: 0 named"),
    ({"D3": 6, "A1": 4}, "D3 has 6 of the 10 named rows, more than half. That reads as a habit, not as a value"),
    ({"D3": 5, "A1": 5}, "No id has more than half of the 10 named rows"),
    ({"A1": 11}, "A1 has 11 of the 11 named rows, more than half"),
])
def test_one_id_in_more_than_half_reads_as_a_habit_from_ten_named_rows_on(named, says):
    text = said(Psql([*(count("named", n, i) for i, n in named.items()), count("none", 40)]))
    assert says in text and ("reads as a habit" in text) == ("more than half" in says and "No id" not in says)


def test_none_and_missing_answers_are_never_mixed():
    text = said(Psql([count("unreadable", 3), count("no_answer", 2, version=None)]))
    assert "none: there is no answer yet   unreadable: 3   no answer: 2" in text and "by id: none was named" in text


def test_no_row_says_that_the_table_was_read():
    text = said(Psql())
    assert "No thought that chose something left a row in the last 30 day(s). The table was read." in text and "UNREAD" not in text


@pytest.mark.parametrize("fail", [
    (1, ("ERROR:  permission denied for table prime_choice_value", 1)), (1, ('ERROR:  relation "prime_choice_value" does not exist', 1)),
    (2, ("psql: canceling statement due to statement timeout", 1)), (1, ("status,n\nnamed", 0)), (1, ("[1]", 0)),
])
def test_what_can_not_be_read_is_unread_and_never_nought(fail):
    with pytest.raises(dig.DigError) as caught:
        said(Psql([count("named", 3, "D3")], [row(29)], fail=fail))
    text = str(caught.value)
    assert "values: UNREAD, which does not mean there were none" in text
    if "permission" in fail[1][0] or "exist" in fail[1][0]:
        assert "manual_migration_prime_choice_value_v1.sql" in text and "grant_orion_readonly_prime_choice_value.sql" in text


@pytest.mark.parametrize("days", ["0", "366", "x", "-1", chr(178), "7; DROP TABLE x"])
def test_the_days_are_a_plain_number(days):
    runner = Psql()
    with pytest.raises(dig.DigError, match="values: <days>"):
        said(runner, days)
    assert runner.asked == []


def test_the_command_only_reads_and_is_in_the_help_and_the_dispatcher(monkeypatch):
    assert all(sql.startswith("SELECT ") and "interval '7 days'" in sql for sql in (pv.counts_sql(7), pv.newest_sql(7)))
    assert "values [<days>]" in dig.HELP
    asked = []
    monkeypatch.setattr(dig, "cmd_values", lambda days, out: asked.append(days) or "ok")
    dig.main(["values"])
    dig.main(["values", "7"])
    assert asked == ["30", "7"]
