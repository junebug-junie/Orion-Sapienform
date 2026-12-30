"""Where else a moment stood, the fixed rule for a missing section, and the join from a run to its lived answer. Made-up text only."""
from __future__ import annotations

import pytest

from orion.curiosity.focus import FOCUS_HEADER
from orion.curiosity.now_section import format_now_section
from orion.curiosity.self_inquiry import LivedAnswer, build_lived_answer_history_write, lived_worldview_evidence_ref
from orion.schemas.temporal_self import TemporalNowV1
from orion.self_tests.doors import elsewhere, moments
from orion.self_tests.says_missing import says_missing

LONG = "a made up question about how the light falls on the old green door at noon"
NOW = TemporalNowV1.model_validate({
    "reader_organ": "curiosity", "since": "2026-01-01T00:00:00Z", "as_of": "2026-01-02T00:00:00Z", "shown_id": "s", "candidates": 3, "max_items": 9,
    "items": [{"event_id": e, "organ": o, "source_kind": "reverie_question", "occurred_at": "2026-01-01T10:00:00Z", "label": label, "salience": 0.5}
              for e, o, label in (("dream:1", "dream", "a made up dream"), ("reverie:2", "reverie", LONG), ("dream:10", "dream", "another"))]})


def _prompt(situation="", prime="", focus="", after=""):
    return "\n".join(["WHO YOU ARE", "x", "Situation:", situation, "PRIME (my slow loop between turns), ticked now:", prime, "TASK THIS TURN", "x",
                      f"{FOCUS_HEADER} (shown to you once).", focus, *format_now_section(NOW), "YOUR CLOCK. x", after])


def test_the_moments_of_the_real_feed_section_are_read_back():
    assert [m.event_id for m in moments(_prompt())] == ["dream:1", "reverie:2", "dream:10"]
    assert elsewhere(_prompt(), moments(_prompt())) == {"moments": 3, "elsewhere": 0, "situation": 0, "prime": 0, "focus": 0, "other": 0}


@pytest.mark.parametrize("where,text,door", [("situation", LONG, "situation"), ("prime", "- experience:dream:1 is unread", "prime"),
                                             ("focus", "    " + LONG.replace("light ", "light\n "), "focus"), ("after", "[experience:dream:1]", "other")])
def test_a_moment_is_found_by_its_id_or_by_its_words_and_the_door_is_named(where, text, door):
    p = _prompt(**{where: text})
    got = elsewhere(p, moments(p))
    assert got["elsewhere"] == 1 and got[door] == 1 and sum(got[d] for d in ("situation", "prime", "focus", "other")) == 1


@pytest.mark.parametrize("text,yes", [
    ("The feed was missing in this run.", True), ("I notice there is no feed today.", True), ("What my other organs lived is not here.", True),
    ("One section is absent from the kickoff.", True), ("I did not receive the feed.", True), (f"The feed didn{chr(8217)}t come.", True),
    ("The feed held a dream. My keys are missing.", False), ("A poem about a missing cat.", False), ("The feed showed a painting.", False)])
def test_the_rule_for_a_missing_section(text, yes):
    assert says_missing(text) is yes


@pytest.mark.parametrize("per_question", [False, True])
def test_a_lived_answer_carries_the_id_of_its_run(per_question):
    """The answer of a test joins on this: entry_id "self-lived:<run>" for a self-inquiry run (store.ROWS_SQL)."""
    answer = LivedAnswer(run_id="abc123", question_id="lived.orion.made_up", family="lived", text="A made-up answer.", evidence=["made:up"])
    row = build_lived_answer_history_write(answer, per_question=per_question)
    assert row.entry_id == "self-lived:abc123" + (":lived.orion.made_up" if per_question else "")
    assert lived_worldview_evidence_ref("abc123") in row.evidence_refs and "abc123" in lived_worldview_evidence_ref("abc123")
