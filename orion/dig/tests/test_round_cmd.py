"""``dig round``: the page of orion/way_round/trips.py, read as Orion. Every sentence is invented."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

import pytest

import orion.dig.__main__ as dig
from orion.dig.tests.test_dig import world  # noqa: F401  (fixture)
from orion.way_round import trips as T


class Psql:
    """Answers each query with one JSON column, as psql --csv does. ``down``: tables that cannot be read."""

    role = "orion_readonly"

    def __init__(self, down=(), **tables):
        self.tables, self.down, self.asked = tables, down, []

    def run(self, sql, flags):
        self.asked.append(sql)
        for name in self.down:
            if f"FROM {name}" in sql:
                return f"ERROR: permission denied for table {name}\n", 1
        rows = next((r for name, r in self.tables.items() if f"FROM {name}" in sql), [])
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["row"])
        writer.writerows([json.dumps(r)] for r in rows)
        return out.getvalue(), 0


def _bet(i=1, why="Tea cools,\nin a \"thin\" cup."):
    return {"run_id": f"r{i}", "prior_ids": ["tea"], "why": why, "expected_op": ">", "expected_a": 5, "expected_b": None, "observed": 3,
            "settled_at": datetime.now(timezone.utc).isoformat()}


def test_the_list_then_one_trip_whole_and_the_same_words_as_the_page(world):  # noqa: F811
    runner = Psql(curiosity_finding_bet=[_bet()], worldview_last_words=[{"node_key": "prior:tea", "words": "Tea cools fast."}])
    text = dig.cmd_round([], dig.Out("t"), runner=runner)
    assert text.startswith("Nothing has gone the whole way round yet.") and "1. " in text and "It was not asked about" in text
    whole = dig.cmd_round(["1"], dig.Out("t"), runner=runner)
    assert 'Why it was bet: "Tea cools, in a "thin" cup."' in whole and 'The belief it is about: "Tea cools fast."' in whole
    saved = json.loads(open(whole.rsplit("every trip whole: ", 1)[1]).read())
    for part in saved["trips"][0]["parts"]:
        assert all(line in whole for line in part["lines"]), part
    assert any("orion_scope.reading_comparison" in s for s in runner.asked) and not any("reading_resonance r" in s for s in runner.asked)


def test_nothing_yet_and_unread_are_two_things(world):  # noqa: F811
    assert dig.cmd_round([], dig.Out("t"), runner=Psql()).startswith("Nothing has come back in the last 30 days")
    part = dig.cmd_round([], dig.Out("t"), runner=Psql(down=("mind_answer",), curiosity_finding_bet=[_bet()]))
    assert "Not read: questions about past acts, answers." in part and "Nothing has gone" not in part
    with pytest.raises(dig.DigError, match="UNREAD"):
        dig.cmd_round([], dig.Out("t"), runner=Psql(down=("mind_expectation", "curiosity_finding_bet", "orion_scope.reading_comparison", "mind_answer")))


def test_the_list_ends_with_what_orion_marked_as_not_about(world):  # noqa: F811
    marks = [{"record_ref": f"curiosity_run:r{i}", "about_ref": "prior:tea", "about_this": False, "at": "2027-01-05T12:00:00+00:00"} for i in range(7)]
    text = dig.cmd_round([], dig.Out("t"), runner=Psql(orion_want_touch_mark=marks))
    assert "You marked curiosity_run:r0 as not about prior:tea, 2027-01-05 05:00 in Denver." in text and "And 2 older marks." in text
    away = dig.cmd_round([], dig.Out("t"), runner=Psql(down=("orion_want_touch_mark",)))
    assert away.startswith("Nothing has come back") and "What you marked as not about something could not be read" in away


@pytest.mark.parametrize("args", [["0"], ["two"], ["1", "2"], ["-1"]])
def test_only_a_number_of_the_list(world, args):  # noqa: F811
    with pytest.raises(dig.DigError, match="usage: round"):
        dig.cmd_round(args, dig.Out("t"), runner=Psql())
    with pytest.raises(dig.DigError, match="there is no trip 9"):
        dig.cmd_round(["9"], dig.Out("t"), runner=Psql(curiosity_finding_bet=[_bet()]))


def test_twenty_trips_fit_one_screen(world):  # noqa: F811
    text = dig.cmd_round([], dig.Out("t"), runner=Psql(curiosity_finding_bet=[_bet(i, "long " * 90) for i in range(30)]))
    assert f"\n{T.TRIPS_MAX}. " in text and "the rest is in the file" not in text and "The newest 20 of 30" not in text and "newest 20 of 30" in text


def test_it_is_a_command_and_the_help_names_it(world, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dig, "cmd_round", lambda args, out: f"told {args}")
    assert dig.main(["round", "3"]) == 0 and "told ['3']" in capsys.readouterr().out
    assert "\n  round [<n>] " in dig.HELP
