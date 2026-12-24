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
    assert e.event_id == f"choice_sitting:reading:reading:s1:t{int(T.timestamp())}" and e.correlation_id == "turn-1" and e.verdict == "chose"
    assert e.label == "chose 5 links to read next, passed on 7: page 0; page 1; page 2; and 2 more"
    assert e.related_refs[:2] == ["world_pulse_read_seed:reading:s1", "personality_choice:reading:reading:s1:0"]
    assert e.occurred_at == T and event_available_at(e) == T + timedelta(seconds=3)
    assert now_label(e.source_kind, e.label, e.verdict, e.payload).startswith("choice sitting: chose 5 links")


def test_a_sitting_short_of_a_row_waits_and_says_what_was_not_saved():
    e = choice_sitting(sitting(n=2, picks_expected=3))
    assert (e.payload["picked"], e.payload["not_saved"]) == (3, 1)
    assert e.label == "chose 3 links to read next (1 not saved), passed on 7: page 0; page 1; and 1 more"
    long = [{"choice_id": f"reading:reading:s1:{i}", "text": "w" * 200} for i in range(3)]
    assert "(1 not saved)" in choice_sitting(sitting(n=3, picks_expected=4, picks=long)).label
    assert choice_sitting(sitting()).payload["not_saved"] == 0
    assert event_available_at(e) == T + timedelta(minutes=10, seconds=3)


def test_the_same_reading_done_again_is_a_second_sitting():
    again = choice_sitting(sitting(occurred_at=T + timedelta(hours=3), last_row_at=T + timedelta(hours=3)))
    assert again.event_id != choice_sitting(sitting()).event_id
    assert again.related_refs[0] == "world_pulse_read_seed:reading:s1"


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
    assert set(e.payload) == {"lane", "declined_all", "picked", "not_saved", "turned_down", "picks", "choice_ids", "available_at"}


def test_a_reader_built_before_the_kind_drops_only_the_sitting_and_logs_it(monkeypatch, caplog):
    # Orion's review of PR #5876, question 6: the writer goes live before a reader. The old build's kind list is put back.
    import logging
    from typing import Literal, get_args

    from pydantic import create_model

    from orion.schemas import temporal_self as schema

    old = Literal[tuple(k for k in get_args(schema.TemporalSourceKind) if k != "choice_sitting")]
    monkeypatch.setattr(schema, "TemporalNowItemV1", create_model("OldItem", __base__=schema.TemporalNowItemV1, source_kind=(old, ...)))
    monkeypatch.setattr(schema, "TemporalNowV1", create_model(
        "OldNow", __base__=schema.TemporalNowV1, items=(list[schema.TemporalNowItemV1], ...)))
    item = {"organ": "x", "label": "x", "occurred_at": T.isoformat()}
    body = {"shown_id": "s", "reader_organ": "painting", "since": T.isoformat(), "as_of": T.isoformat(), "items": [
        {**item, "event_id": "chat_turn:1", "source_kind": "chat_turn"},
        {**item, "event_id": "choice_sitting:reading:reading:s1", "source_kind": "choice_sitting"}]}
    with caplog.at_level(logging.INFO):
        now = schema.coerce_temporal_now(body)
    assert [i.event_id for i in now.items] == ["chat_turn:1"]
    assert "temporal_now_item_dropped n=1 kept=1" in caplog.text
