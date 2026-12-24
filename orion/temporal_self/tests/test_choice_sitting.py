"""sources.choice_sitting: several stored picks, one experience (issue #5348)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.now import now_label
from orion.temporal_self.sources import choice_sitting

T = datetime(2026, 12, 23, 18, 38, tzinfo=timezone.utc)


def sitting(n=5, **kw):
    picks = [{"choice_id": f"reading:reading:s1:{i}", "text": f"page {i}"} for i in range(n)]
    return {"sitting": "reading:reading:s1", "lane": "reading", "occurred_at": T, "last_row_at": T + timedelta(seconds=3),
            "declined_all": False, "picks_expected": n, "correlation_id": "turn-1",
            "turned_down": 7, "picks": picks, **kw}


def test_five_picks_are_one_experience_with_the_turn_it_was_made_in():
    e = choice_sitting(sitting())
    assert e.event_id == "choice_sitting:reading:reading:s1" and e.correlation_id == "turn-1" and e.verdict == "chose"
    assert e.label == "chose 5 links to read next, passed on 7: page 0; page 1; page 2; and 2 more"
    assert e.related_refs[:2] == ["world_pulse_read_seed:reading:s1", "personality_choice:reading:reading:s1:0"]
    assert e.occurred_at == T and event_available_at(e) == T + timedelta(seconds=3)
    assert now_label(e.source_kind, e.label, e.verdict, e.payload).startswith("choice sitting: chose 5 links")


def test_a_sitting_short_of_a_row_waits_and_still_counts_what_was_picked():
    e = choice_sitting(sitting(n=2, picks_expected=3))
    assert e.payload["picked"] == 3 and e.label.endswith("page 0; page 1; and 1 more")
    assert event_available_at(e) == T + timedelta(minutes=10, seconds=3)


def test_curiosity_names_its_run_and_outreach_only_its_choice():
    c = choice_sitting(sitting(n=1, lane="curiosity", sitting="curiosity:ab12", correlation_id=None,
                               picks=json.dumps([{"choice_id": "curiosity:ab12:self:x", "text": "a claim"}])))
    assert c.label == "chose 1 claim to test, passed on 7: a claim" and c.correlation_id is None
    assert c.related_refs == ["curiosity_run:ab12", "personality_choice:curiosity:ab12:self:x"]
    o = choice_sitting(sitting(n=1, lane="outreach", sitting="outreach:w1", act_id="w1", picks=[{"choice_id": "outreach:w1", "text": "a thread"}]))
    assert o.related_refs == ["personality_choice:outreach:w1"] and o.privacy_class == "juniper_chat"
    assert o.label.startswith("chose 1 thing to tell Juniper")


def test_a_pass_on_everything_is_an_experience_too():
    e = choice_sitting(sitting(n=1, declined_all=True, turned_down=4, picks=[{"choice_id": "reading:reading:s1:none", "text": None}]))
    assert (e.verdict, e.label, e.payload["picked"]) == ("declined_all", "declined all 4 links to read next", 0)
    assert e.related_refs[-1] == "personality_choice:reading:reading:s1:none"


def test_prime_and_the_hidden_fields_never_come_through():
    assert choice_sitting(sitting(lane="prime")) is None
    e = choice_sitting(sitting(situation={"curiosity_arm": "SECRET"}, chosen_market_rank=99))
    assert not {"situation", "chosen_market_rank"} & set(e.payload) and "SECRET" not in e.model_dump_json()
    assert set(e.payload) == {"lane", "declined_all", "picked", "turned_down", "picks", "choice_ids", "available_at"}
