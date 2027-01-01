"""A line about somebody Orion opened, as Prime meets it: it wakes Prime, the rule stands only while it is there, and a turn opens them."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime.hunger import event_horizon_needs
from orion.prime.intention_sources.own_choice import how_to_open
from orion.prime.someone import shows_someone, someone_carry_words, someone_prompt, someone_ways
from orion.prime.state import PrimeStateV1
from orion.prime.thought import system_prompt

NOW = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
REF, UNKNOWN = "someone:person-sam:someoneoffer_0123456789ab", "someone:unknown:someoneoffer_0123456789ac"


def want(ref, label="Sam said something"):
    return {"event_ref": ref, "family": "someone.offer", "label": label, "decided_at": NOW - timedelta(minutes=5), "expires_at": NOW + timedelta(hours=23)}


def test_each_line_wakes_prime_at_once_and_is_quieted_apart():
    needs = event_horizon_needs(PrimeStateV1(), NOW, {"wants": [want(REF), want(UNKNOWN), want(REF[:-1] + "0", label="")]})
    assert [n[3] for n in needs] == [REF, UNKNOWN] and len({n[6] for n in needs}) == 2  # no words, no wake


def test_the_rule_is_in_the_prompt_only_with_a_line_and_the_take_on():
    assert someone_prompt() in system_prompt(None, take_on=True, someone=True)
    assert someone_prompt() not in system_prompt(None, take_on=True) and someone_prompt() not in system_prompt(None, someone=True)
    assert shows_someone([None, REF]) and not shows_someone(["want:want_0123456789ab:wantoffer_0123456789ab", None])


@pytest.mark.parametrize("take_on", [True, False])
def test_letting_it_go_is_always_a_way(take_on):
    assert someone_ways(take_on=take_on)[-1] == "let it go with why"


def test_the_turn_opens_somebody_on_record_and_only_those():
    assert "someone person-sam`" in how_to_open(REF)
    assert "someone exchanges`" in how_to_open(UNKNOWN)
    assert "someone exchanges" in someone_carry_words(None) and "someone person-sam" in someone_carry_words("person-sam")
