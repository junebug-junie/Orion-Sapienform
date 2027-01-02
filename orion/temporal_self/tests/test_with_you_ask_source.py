"""One event of a with-you ask, as an experience (kind with_you_ask). Every id is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.temporal_self import catchup as C
from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.now import NOW_LABEL_MAX, now_label
from orion.temporal_self.sources import WITH_YOU_ACTS, with_you_ask

T = datetime(2027, 1, 5, 12, tzinfo=timezone.utc)


def row(**kw):
    return {
        "event_id": "withev_0123456789ab",
        "ask_id": "with_aaaaaaaaaaaa",
        "act": "replied",
        "decision": None,
        "words": "after dinner",
        "at": T,
        "want_id": "want_9b6f1ddff16a",
        "try_event_id": "wantev_bbbbbbbbbbbb",
        **kw,
    }


def test_it_is_one_event_of_the_ask_with_both_ids():
    e = with_you_ask(row())
    line = now_label(e.source_kind, e.label, e.verdict, e.payload)
    assert line == "with you ask: replied with_aaaaaaaaaaaa: after dinner"
    assert e.related_refs == ["with-you:with_aaaaaaaaaaaa", "want:want_9b6f1ddff16a"]
    assert e.privacy_class == "juniper_chat"
    assert e.subject_ref == "with_aaaaaaaaaaaa"
    assert e.source_table == "orion_with_you_event" and e.source_ref == "withev_0123456789ab"
    assert e.occurred_at == T and event_available_at(e) == T
    assert e.payload["want_id"] == "want_9b6f1ddff16a"


@pytest.mark.parametrize("act", sorted(WITH_YOU_ACTS))
def test_a_long_line_ends_at_a_word_and_fits(act):
    e = with_you_ask(row(act=act, words="word " * 200))
    assert e is not None
    assert len(now_label(e.source_kind, e.label, e.verdict, e.payload)) <= NOW_LABEL_MAX


@pytest.mark.parametrize("change", [{"act": "looked"}, {"ask_id": ""}, {"ask_id": "  "}])
def test_what_is_not_an_ask_event_makes_none(change):
    assert with_you_ask(row(**change)) is None


def test_an_event_with_no_words_still_names_the_ask():
    e = with_you_ask(row(act="pin_lost", words=None, want_id=None))
    line = now_label(e.source_kind, e.label, e.verdict, e.payload)
    assert "with_aaaaaaaaaaaa" in line and e.related_refs == ["with-you:with_aaaaaaaaaaaa"]


def test_a_withdrawn_event_with_no_words_does_not_reuse_the_ask():
    e = with_you_ask(row(act="withdrawn", words=None, ask_words="play the guessing game"))
    line = now_label(e.source_kind, e.label, e.verdict, e.payload)
    assert "withdrawn with_aaaaaaaaaaaa" in line
    assert "play the guessing game" not in line


def test_prime_gets_it_only_from_a_reader_that_knows_it():
    assert "with_you_ask" not in C.kinds_for(None) and "with_you_ask" in C.kinds_for("with_you_ask")


def test_a_later_stored_at_does_not_move_the_event():
    e = with_you_ask(row(stored_at=T + timedelta(seconds=3)))
    assert e.occurred_at == T
