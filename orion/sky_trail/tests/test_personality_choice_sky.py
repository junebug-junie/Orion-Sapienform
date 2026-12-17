"""dig sky personality_choice:<id>: what Orion picked, from which options (Orion's review of PR #5344, round 2)."""
from __future__ import annotations

from orion.sky_trail.hops import related_hops
from orion.sky_trail.refs import REF_KINDS
from orion.sky_trail.resolve import resolve
from orion.sky_trail.retention import RETENTION
from orion.sky_trail.tests.fakes import NOW, FakeDb, pk, rows

ROW = {"choice_id": "prime:1", "lane": "prime", "at": NOW, "declined_all": False,
       "chosen": {"key": "b", "text": "read a book"},
       "alternatives": [{"key": "b", "text": "read a book"}, {"key": "a", "text": "go outside"}]}


def _go(ref, *rules):
    db = FakeDb(list(rules))
    return resolve(ref, db, organ_of={}, organs=(), now=NOW), db


def test_the_ref_on_a_choice_event_opens_the_choice_and_its_options():
    ref = related_hops(["personality_choice:prime:1"])[0].ref
    assert ref == "personality_choice:prime:1"
    d, db = _go(ref, pk("choice_id"), ("AS at FROM orion_scope.personality_choice", rows(ROW)),
                ("SELECT * FROM orion_scope.personality_choice", rows({**ROW, "situation": {"x": 1}, "chosen_market_rank": 2})),
                ("source_kind = 'personality_choice'", rows({"event_id": "personality_choice:choice:prime:1"})))
    assert "from 2 options. Picked: read a book." in d.plain
    assert [f.value for f in d.facts if f.name == "option"] == ["go outside", "read a book"]
    assert not {"situation", "chosen_market_rank"} & set(d.row.fields)
    assert d.trail[0].ref == "experience:personality_choice:choice:prime:1"
    assert not any("public.personality_choice " in q for q in db.sql)


def test_a_declined_choice_of_another_lane_says_why_there_is_no_experience():
    row = {**ROW, "lane": "reading", "chosen": None, "declined_all": True}
    d, _ = _go("personality_choice:reading:1", pk("choice_id"),
               ("AS at FROM orion_scope.personality_choice", rows(row)), ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    assert "Declined every option" in d.plain
    assert any("this one is reading" in g for g in d.gaps)


def test_an_old_run_cite_lists_the_picks_of_that_run():
    d, _ = _go("personality_choice:curiosity_prior_selection:abc", ("split_part", rows({**ROW, "choice_id": "curiosity:abc:p1"})))
    assert [h.ref for h in d.trail] == ["personality_choice:curiosity:abc:p1"]


def test_a_missing_choice_is_said_plainly():
    d, _ = _go("personality_choice:prime:none", pk("choice_id"))
    assert "not found" in d.title and d.gaps


def test_every_ref_kind_can_say_why_a_row_is_missing():
    assert set(REF_KINDS) <= set(RETENTION)
