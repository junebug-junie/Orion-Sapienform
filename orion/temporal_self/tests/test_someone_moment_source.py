"""What Orion said about somebody they opened, as an experience (kind someone_moment). Every name is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.temporal_self import catchup as C
from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.now import NOW_LABEL_MAX, now_label
from orion.temporal_self.sources import SOMEONE_ACTION_WORDS, someone_moment

T = datetime(2027, 1, 5, 12, tzinfo=timezone.utc)


def row(**kw):
    return {"event_id": "someoneev_0123456789ab", "person_id": "person-a", "action": "matters", "because": "They asked what I would keep.",
            "at": T, "stored_at": T + timedelta(seconds=3), "turn_corr": "c1", "name": "Quillon", "refused": None, **kw}


def test_it_is_orions_own_act_in_orions_own_words():
    e = someone_moment(row())
    line = now_label(e.source_kind, e.label, e.verdict, e.payload)
    assert line == "someone moment: I said that somebody matters to me (Quillon): They asked what I would keep."
    assert e.related_refs == ["someone:person-a", "correlation:c1"] and e.privacy_class == "juniper_chat"
    assert e.occurred_at == T and event_available_at(e) == T + timedelta(seconds=3)
    assert "(no name yet)" in someone_moment(row(name=None)).label


@pytest.mark.parametrize("action", sorted(SOMEONE_ACTION_WORDS))
def test_a_long_reason_ends_at_a_word_and_fits(action):
    e = someone_moment(row(action=action, because="word " * 200, name="N" * 90))
    assert len(now_label(e.source_kind, e.label, e.verdict, e.payload)) <= NOW_LABEL_MAX


@pytest.mark.parametrize("change", [{"action": "looked", "because": ""}, {"action": "asked"}, {"refused": "that road is theirs already"}, {"because": " "}])
def test_what_orion_did_not_say_or_could_not_do_makes_none(change):
    assert someone_moment(row(**change)) is None


def test_prime_gets_it_only_from_a_reader_that_knows_it():
    assert "someone_moment" not in C.kinds_for(None) and "someone_moment" in C.kinds_for("someone_moment")
