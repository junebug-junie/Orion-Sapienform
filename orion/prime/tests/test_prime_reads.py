"""What Prime can read, by name (orion/prime/reads.py, issue #5334): data that comes and goes is no change, a switch or a section is."""
from __future__ import annotations

import re
from dataclasses import fields
from types import SimpleNamespace

import pytest

from orion.prime import reads
from orion.prime.reads import AMOUNTS, SWITCHES, header_name, possible_inputs
from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, frame_sections



def prime_reads(settings, shown=()):
    return reads.prime_reads(settings, PrimeStateV1(), shown)


ON = {k: True for k in (
    "PRIME_CONCERNS_FROM_EVENT_WANTS", "PRIME_REGULATE_ENABLED", "CURIOSITY_REPLICA_ENABLED", "CURIOSITY_REPLICA_ANSWERS_ENABLED",
    "PRIME_TURN_HANDBACK_ENABLED", "PRIME_INTENTION_TAKE_ON_ENABLED", "PRIME_CONCERN_CONTEST_ENABLED", "PRIME_PERSONALITY_LINE_ENABLED",
    "PRIME_CATCHUP_ENABLED", "PRIME_HUNGER_NEEDS_ENABLED", "PRIME_ATTENTION_SCHEMA_LINE_ENABLED", "PRIME_SITTING_WAKE_ENABLED",
    "PRIME_GATE_ENABLED", *SWITCHES.values())}
ALL = SimpleNamespace(**ON, **{k: 4 for k in AMOUNTS}, PRIME_EXPLORER_URL="http://x", PRIME_LLM_ROUTE="prime",
                      PRIME_STARVED_LLM_ROUTE="starved")

# Inputs that are only the words inside a section that has its own line in possible_inputs, or is always shown.
INSIDE = {"now", "body", "body_error", "temporal", "temporal_error", "pending_focus_read", "pending_focus", "pending_focus_error", "arc_ids",
          "events", "events_error", "bid_lane", "receptors_error", "regulation_effects", "energy", "energy_error", "organ_replies",
          "organ_replies_error", "evidence_clock", "standings", "no_take_on", "tending_error", "stretch", "stretch_error", "take_on",
          "woke_thread", "run_now", "decide", "act_track_ids"}
OPENS_A_SECTION = {"event_mode", "receptors", "organ_replies_on", "turns", "waiting", "intentions", "tending", "orion_now", "stretch_on",
                   "needs", "sitting_line", "attention_schema", "act_track_record", "processes", "told_juniper", "looked", "pursuits", "wants_menu",
                   "worth_doing"}
# The standing picture and Orion's own words are not lines of possible_inputs: their switches alone show nothing while an
# attention test is open, and which thought each was held back from is blind. orion-mind lists their headers for every thought
# they were offered to (services/orion-mind/tests/test_prime_picture.py, test_prime_self.py). The positions Orion lives by are the same,
# and a read of them that failed has a name of its own (test_prime_positions.py).
LISTED_BY_THE_RUNTIME = {"picture", "picture_offered", "self_words", "self_offered", "positions", "positions_offered", "positions_unread"}


def test_a_new_frame_input_must_be_placed():
    """A new input either opens a section (then add it to possible_inputs, or a section that comes and goes would stop the test)
    or is only words inside one."""
    assert {f.name for f in fields(FrameInputs)} == INSIDE | OPENS_A_SECTION | LISTED_BY_THE_RUNTIME


def test_every_section_is_named_once_and_a_name_holds_no_words_of_its_content():
    names = [header_name(s) for s in frame_sections(PrimeStateV1(), possible_inputs(ALL))]
    assert len(names) == len(set(names)) and {"YOUR CONCERNS", "WHAT YOUR PROCESSES ARE DOING", "WHAT HAPPENED, IN ORDER"} <= set(names)
    assert all(n and n == n.upper() and len(n) < 60 for n in names)


@pytest.mark.parametrize("shown", [
    {}, {"sitting_line": "someone plays"}, {"orion_now": {"shown_id": "s", "items": []}}, {"orion_now": None},
    {"body_error": "timeout"}, {"needs": []}, {"processes": ["could not be built"]}, {"woke_thread": "7792e6f40a194bbf"}])
def test_what_comes_and_goes_with_the_hour_is_not_a_change(shown):
    real = possible_inputs(ALL)
    for k, v in shown.items():
        setattr(real, k, v)
    assert prime_reads(ALL, frame_sections(PrimeStateV1(), real)) == prime_reads(ALL)


@pytest.mark.parametrize("switch", sorted(ON))
def test_every_switch_changes_the_list(switch):
    assert prime_reads(SimpleNamespace(**{**vars(ALL), switch: False})) != prime_reads(ALL)


@pytest.mark.parametrize("name", [*AMOUNTS, "PRIME_LLM_ROUTE", "PRIME_STARVED_LLM_ROUTE"])
def test_every_amount_and_route_changes_the_list_and_its_spelling_does_not(name):
    assert prime_reads(SimpleNamespace(**{**vars(ALL), name: "5"})) != prime_reads(ALL)
    if name in AMOUNTS:
        assert prime_reads(SimpleNamespace(**{**vars(ALL), name: "4.0"})) == prime_reads(ALL)


def test_every_switch_of_durable_runs_is_one_it_has():
    """A name that service does not have reads as "unset" there and "on" in the pull request check, and that stops the running test."""
    root = reads.TEST_FILE.parents[1] / "services/orion-durable-runs"
    settings, example = (root / "app/settings.py").read_text(), (root / ".env_example").read_text()
    for name, attribute, key in reads.SERVICE_SWITCHES:
        assert re.search(rf"^    {attribute}\b.*?{key}", settings, re.M | re.S), (name, attribute)
        assert re.search(rf"^{key}=", example, re.M), (name, key)
    assert "ORION_WANT_OFFERS_ENABLED" in [key for _, _, key in reads.SERVICE_SWITCHES]


def test_a_new_kind_of_move_changes_the_list(monkeypatch):
    before = prime_reads(ALL)
    monkeypatch.setattr(reads, "MOVE_KINDS", (*reads.MOVE_KINDS, "paint"))
    assert set(prime_reads(ALL)) - set(before) == {"move: paint"} and len(prime_reads(ALL)) < 80


def test_the_number_of_slots_changes_the_list(monkeypatch):
    before = prime_reads(ALL)
    monkeypatch.setattr(reads, "MAX_CONCERNS", 3)
    assert set(before) ^ set(prime_reads(ALL)) == {"MAX_CONCERNS=7", "MAX_CONCERNS=3"}


def test_a_new_thing_to_take_on_changes_the_list(monkeypatch):
    """An attention win became something Prime can take on (PR #5629's build). It opened no section and no move, so nothing named it."""
    now = set(prime_reads(ALL))
    assert {"take on: attention_win", "take on: own_choice"} <= now
    monkeypatch.delitem(reads.ADAPTERS, "attention_win:")
    assert now - set(prime_reads(ALL)) == {"take on: attention_win"}
    off = prime_reads(SimpleNamespace(**{**vars(ALL), "PRIME_INTENTION_TAKE_ON_ENABLED": False}))
    assert not [n for n in off if n.startswith("take on:")]


def test_stage_d_would_have_been_seen():
    """2026-12-17 04:58Z: the section about Orion's processes came in while the test ran. That is the fault in issue #5334."""
    before = prime_reads(SimpleNamespace(**{**vars(ALL), "PRIME_EXPLORER_URL": "", "AGENDA_WAKES": False}))
    assert set(prime_reads(ALL)) - set(before) == {"WHAT YOUR PROCESSES ARE DOING", "switch: a ripe thread wakes Prime"}


def test_a_section_nobody_listed_is_still_recorded():
    assert "A NEW THING" in prime_reads(ALL, ["A NEW THING (added today):\nx"])
