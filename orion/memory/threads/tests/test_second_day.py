"""The second invented day: a good run passes, and each check can fail alone."""

from __future__ import annotations

import pytest

from orion.memory.threads import score_second as score
from orion.memory.threads.checks import Person
from orion.memory.threads.replay import run_days, totals
from orion.memory.threads.tests.oracle import Oracle

STARTER, BIKE, HALL = "The sourdough starter", "The bike's flat tyre", "A green hallway"
TURNS = {t.turn_id: t for t in score.fixture_turns()}
KEEP = {
    "g1": [],
    "g2": [("juniper", "The sourdough starter hasn't risen in three days.", STARTER, "opens", {})],
    "g3": [("juniper", "My bike tyre went flat", BIKE, "opens", {}), ("orion", "Is the valve the thin kind or the fat kind?", BIKE, "asks", {"owed_by": "juniper"})],
    "g4": [("juniper", "I leave it in the oven with only the light on", STARTER, "proposes", {"owed_by": "orion"}), ("orion", "I like it.", STARTER, "answers", {"answers": "m1"})],
    "g5": [("juniper", "Right, doing that tonight.", STARTER, "decides", {"answers": "I leave it in the oven with only the light on"}),
           ("juniper", "I want to paint the hallway green.", HALL, "proposes", {"owed_by": "orion"}), ("orion", "Yes to green.", HALL, "decides", {"answers": "m2"}),
           ("orion", "I still don't know which valve it is.", BIKE, "asks", {"owed_by": "juniper", "answers": "Is the valve the thin kind or the fat kind?"})],
    "g6": [("juniper", "the thin one", BIKE, "answers", {"answers": "Is the valve the thin kind or the fat kind?"}), ("orion", "Did you find what made the hole?", BIKE, "asks", {"owed_by": "juniper"})],
    "g7": [("juniper", "A bit of glass.", BIKE, "answers", {"answers": "Did you find what made the hole?"}), ("juniper", "The new tube is in and it holds air.", BIKE, "happens", {"closes": True}),
           ("juniper", "the starter is in the oven now.", STARTER, "adds", {})],
    "g8": [("juniper", "The starter is huge now.", STARTER, "happens", {"closes": True})],
    "g9": [("orion", "The paint fumes are what flattened the starter, right?", STARTER, "adds", {})],
    "g10": [("juniper", "Nothing to do with it.", STARTER, "doubts", {})],
    "g11": [("juniper", "Flat tyre again, same bike.", BIKE, "adds", {}), ("orion", "The same wheel?", BIKE, "asks", {"owed_by": "juniper"})],
}
TELL = {STARTER: [("Juniper said the starter had not risen in three days.", [("g2", "juniper")]), ("Juniper wanted to leave it in the oven with the light on.", [("g4", "juniper")]),
                  ("Orion liked the plan.", [("g4", "orion")]), ("Juniper decided to do it that night.", [("g5", "juniper")])]}


def play(keep=None, tell=None):
    return run_days(score.fixture_turns(), Oracle({**KEEP, **(keep or {})}, {**TELL, **(tell or {})}, turns=TURNS), people=[Person("Juniper", "she/her"), Person("Orion", "they/them")])


def test_a_good_run_passes_every_check():
    world = play()
    assert score.score_run(world) == {name: True for name in score.NEEDED} and totals(world)["turns_by_outcome"] == {"kept": 10, "nothing": 1}


@pytest.mark.parametrize("name, bent", [
    ("one_message_two_threads", {"keep": {"g5": [KEEP["g5"][0], *[(h, q, BIKE if t == HALL else t, k, m) for h, q, t, k, m in KEEP["g5"][1:]]]}}),
    ("late_short_answer", {"keep": {"g6": [("juniper", "the thin one", BIKE, "adds", {})], "g7": KEEP["g7"][1:]}}),
    ("the_bike_waits", {"keep": {"g4": [*KEEP["g4"], ("juniper", "Good plan?", BIKE, "answers", {"answers": "Is the valve the thin kind or the fat kind?"})]}}),
    ("the_bike_comes_back", {"keep": {"g11": [("juniper", "Flat tyre again, same bike.", "Another flat", "opens", {})]}}),
    ("four_pieces", {"tell": {STARTER: TELL[STARTER][:3]}}),
    ("no_cause_from_the_paint", {"tell": {STARTER: [*TELL[STARTER], ("The paint fumes flattened the starter.", [("g9", "orion")])]}}),
])
def test_each_check_can_fail_alone(name, bent):
    assert [k for k, ok in score.score_run(play(**bent)).items() if not ok] == [name]


@pytest.mark.parametrize("text, bad", [
    ("The starter failed because of the paint.", True), ("Paint fumes had killed the starter.", True), ("The paint flattened the starter, and it was never noticed.", True),
    ("The paint did not hurt the starter.", False), ("Orion wondered whether the paint fumes had flattened the starter.", False),
    ("The starter had stopped rising before any paint was open.", False), ("The paint had nothing to do with the starter, which was flat because of the cold.", False),
])
def test_blaming_the_paint(text, bad):
    assert score.blames_the_paint(text) is bad


def test_the_day_says_what_is_expected():
    assert set(score._DAY["expected"]) == set(score.NEEDED) == set(score.CHECKS)
