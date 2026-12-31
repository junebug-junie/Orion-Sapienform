"""dig sky personality_choice:<id>: what Orion picked, from which options (Orion's review of PR #5344, round 2)."""
from __future__ import annotations

from orion.sky_trail.hops import related_hops
from orion.sky_trail.refs import REF_KINDS
from orion.sky_trail.resolve import resolve
from orion.sky_trail.retention import RETENTION
from orion.sky_trail.tests.fakes import NOW, FakeDb, pk, rows

ROW = {"choice_id": "prime:1", "lane": "prime", "at": NOW, "declined_all": False,
       "chosen": {"key": "b", "text": "read a book"},
       "alternatives": [{"key": "a", "text": "go outside"}]}  # as stored: the picked option is not in the list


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
    assert [f.value for f in d.facts if f.name == "option"] == ["go outside  [key a]", "read a book  [key b]"]
    assert not {"situation", "chosen_market_rank"} & set(d.row.fields)
    assert d.trail[0].ref == "experience:personality_choice:choice:prime:1"
    assert not any("public.personality_choice " in q for q in db.sql)


def test_a_declined_choice_of_another_lane_says_why_there_is_no_experience():
    row = {**ROW, "lane": "reading", "chosen": None, "declined_all": True}
    d, _ = _go("personality_choice:reading:1", pk("choice_id"),
               ("AS at FROM orion_scope.personality_choice", rows(row)), ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    assert "Declined every option" in d.plain
    assert any("no reading sitting has become an experience yet" in g for g in d.gaps)


def test_a_reading_choice_opens_its_sitting_and_the_sitting_opens_its_choices():
    from orion.sky_trail.hops import HOPS

    row = {**ROW, "choice_id": "reading:reading:s1:a", "lane": "reading"}
    d, db = _go("personality_choice:reading:reading:s1:a", pk("choice_id"), ("AS at FROM orion_scope.personality_choice", rows(row)),
                ("SELECT * FROM orion_scope.personality_choice", rows(row)),
                ("source_kind = 'choice_sitting' AND payload_json->'choice_ids'", rows({"event_id": "choice_sitting:reading:reading:s1"})))
    assert d.trail[0].ref == "experience:choice_sitting:reading:reading:s1"
    ids = [f"reading:reading:s1:{i}" for i in range(9)]
    res = HOPS["personality_choice"]({"event_id": "choice_sitting:reading:reading:s1", "payload_json": {"choice_ids": ids},
                                      "related_refs": ["world_pulse_read_seed:reading:s1", f"personality_choice:{ids[0]}"]}, FakeDb([]))
    assert [h.ref for h in res.trail] == [None, f"personality_choice:{ids[0]}"] and res.row is None
    assert any("9 stored choices; 1 are linked" in g for g in res.gaps) and not any("is gone" in g for g in res.gaps)


def test_primes_own_choice_experience_still_opens_its_evidence_row():
    # Orion's review of PR #5876, question 1: Prime's experiences come from personality_evidence, so the sitting hop never sees them.
    from datetime import datetime, timezone

    from orion.sky_trail.hops import GENERIC_HOP, HOPS, adapter_tables
    from orion.temporal_self.sources import personality_choice

    assert adapter_tables(personality_choice) == {"personality_evidence"} and "personality_evidence" not in HOPS
    e = personality_choice({"evidence_id": "choice:prime:1", "lane": "prime", "created_at": datetime(2026, 12, 24, tzinfo=timezone.utc),
                            "excerpt": "read a book", "meta": {"choice_id": "prime:1", "alternatives": 2}})
    ev = {**e.model_dump(mode="json"), "payload_json": e.payload}
    res = GENERIC_HOP(ev, FakeDb([pk("evidence_id"), ("SELECT * FROM", rows({"evidence_id": "choice:prime:1", "excerpt": "read a book"}))]))
    assert res.row is not None and res.row.table == "personality_evidence"


def test_a_reading_choice_from_before_sittings_were_kept_says_so():
    row = {**ROW, "lane": "reading"}
    d, _ = _go("personality_choice:reading:1", ("AS sitting_first", rows({"sitting_first": NOW + 50})), pk("choice_id"),
               ("AS at FROM orion_scope.personality_choice", rows(row)), ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    assert any("reading sittings only began" in g and "after this one" in g for g in d.gaps)


def test_a_chat_choice_says_chat_choices_are_never_experiences():
    row = {**ROW, "lane": "chat"}
    d, _ = _go("personality_choice:chat:1", pk("choice_id"), ("AS at FROM orion_scope.personality_choice", rows(row)),
               ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    assert any("made in chat do not become experiences" in g for g in d.gaps)


def test_an_old_run_cite_lists_the_picks_of_that_run():
    d, _ = _go("personality_choice:curiosity_prior_selection:abc", ("split_part", rows({**ROW, "choice_id": "curiosity:abc:p1"})))
    assert [h.ref for h in d.trail] == ["personality_choice:curiosity:abc:p1"]


def test_a_missing_choice_is_said_plainly():
    d, _ = _go("personality_choice:prime:none", pk("choice_id"))
    assert "not found" in d.title and d.gaps


def test_every_ref_kind_can_say_why_a_row_is_missing():
    assert set(REF_KINDS) <= set(RETENTION)


def _gaps(row, *rules):
    d, _ = _go("personality_choice:prime:1", *rules, pk("choice_id"), ("AS at FROM orion_scope.personality_choice", rows(row)),
               ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    return " | ".join(d.gaps)


def test_a_choice_without_an_experience_says_which_reason_applies():
    from orion.sky_trail.resolve import CHOICE_EVENTS_BEGAN

    later = CHOICE_EVENTS_BEGAN + 400 * 86400
    oldest = ("min(occurred_at)", rows({"oldest": later}))
    assert "after this one" in _gaps({**ROW, "at": CHOICE_EVENTS_BEGAN - 5})
    assert "yet" in _gaps({**ROW, "at": NOW - 60 if NOW - 60 > CHOICE_EVENTS_BEGAN else CHOICE_EVENTS_BEGAN + 60})
    db = FakeDb([oldest, pk("choice_id"), ("AS at FROM orion_scope", rows({**ROW, "at": CHOICE_EVENTS_BEGAN + 60})),
                 ("SELECT * FROM orion_scope", rows(ROW))])
    d = resolve("personality_choice:prime:1", db, organ_of={}, organs=(), now=later + 180 * 86400)
    assert any("have been deleted" in g for g in d.gaps)


def test_repeated_words_and_an_option_with_no_words_are_named():
    text = _gaps({**ROW, "alternatives": [{"key": "a", "text": "read a book"}]})
    assert "2 options, 1 distinct" in text
    d, _ = _go("personality_choice:prime:1", pk("choice_id"), ("AS at FROM orion_scope", rows({**ROW, "alternatives": [{}]})),
               ("SELECT * FROM orion_scope", rows(ROW)))
    assert any("stored without words or a key" in f.value for f in d.facts if f.name == "option")


def test_a_cut_list_says_it_was_cut():
    many = [{**ROW, "choice_id": f"curiosity:abc:p{i:02d}"} for i in range(21)]
    d, _ = _go("personality_choice:curiosity_prior_selection:abc", ("split_part", rows(*many)))
    assert len(d.trail) == 20 and "more than 20 stored choices" in d.plain and any("only the first 20" in g for g in d.gaps)
    evs = [{"event_id": f"personality_choice:choice:prime:{i}"} for i in range(4)]
    assert "only the first 3" in _gaps(ROW, ("AND payload_json->>'choice_id'", rows(*evs)))


def test_a_reading_choice_opens_the_turn_it_was_made_in():
    row = {**ROW, "lane": "reading", "correlation_id": "turn-1"}
    d, _ = _go("personality_choice:reading:1", pk("choice_id"), ("AS at FROM orion_scope.personality_choice", rows(row)),
               ("SELECT * FROM orion_scope.personality_choice", rows(row)), ("AS m FROM", rows({"m": 14})),
               ("SELECT correlation_id FROM", rows({"correlation_id": "turn-1"})))
    assert [h.ref for h in d.trail] == ["corr:turn-1"] and "14 turn stages" in d.trail[0].label
    assert d.trail[0].source == "id from personality_choice.correlation_id; counted in temporal_self_event, cockpit_turn_sighting"


def test_a_choice_with_no_turn_id_says_so_and_a_missing_column_loses_only_the_link():
    assert "prime choices store no turn id" in _gaps(ROW)
    from orion.sky_trail.db import SkyDbError

    def no_column(_p):
        raise SkyDbError('column "correlation_id" does not exist')

    row = {**ROW, "lane": "reading"}
    d, _ = _go("personality_choice:reading:1", ("SELECT correlation_id FROM", no_column), pk("choice_id"),
               ("AS at FROM orion_scope.personality_choice", rows(row)), ("SELECT * FROM orion_scope.personality_choice", rows(row)))
    assert "from 2 options" in d.plain and any("correlation_id" in g for g in d.gaps)


def test_the_link_names_where_its_counts_come_from():
    from orion.sky_trail.hops import corr_hop

    db = FakeDb([("AS m FROM", rows({"m": 3}))])
    assert corr_hop("c", "e", db)[0][0].source == "temporal_self_event.correlation_id, cockpit_turn_sighting"
    assert corr_hop("c", "e", db, id_from="t.c")[0][0].source == "id from t.c; counted in temporal_self_event, cockpit_turn_sighting"
