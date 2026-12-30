from __future__ import annotations

from datetime import datetime, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from orion.schemas.registry import resolve
from orion.schemas.temporal_self import TemporalSourceKind
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingVersionV1
from orion.understanding.evidence import (
    ALLOWED_KINDS, EVIDENCE_RULES, EXCLUDED_KINDS, LABEL_DEPENDENT_KINDS, evidence_text, label_lost_by_kind,
)
from orion.vision import camera_switch

AT = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def ev(kind, label="", verdict=None, **payload):
    return {"event_id": f"{kind}:1", "source_kind": kind, "source_ref": "1", "occurred_at": AT, "label": label,
            "verdict": verdict, "payload_json": payload}


def test_understanding_kind_partition():
    assert ALLOWED_KINDS | EXCLUDED_KINDS == set(get_args(TemporalSourceKind))
    assert not ALLOWED_KINDS & EXCLUDED_KINDS
    assert (len(ALLOWED_KINDS), len(EXCLUDED_KINDS)) == (44, 21)


@pytest.mark.parametrize("kind", sorted(ALLOWED_KINDS))
def test_blank_row_of_every_allowed_kind_is_unreadable(kind):
    assert evidence_text(ev(kind)).readable is False


@pytest.mark.parametrize("kind", sorted(k for k, r in EVIDENCE_RULES.items() if r.source in ("none", "finding")))
def test_kinds_with_no_content_never_support_a_claim_even_with_a_label(kind):
    got = evidence_text(ev(kind, label="pressure"))
    assert (got.readable, got.reason) == (False, "no_content")


def test_a_finding_supports_a_claim_only_with_the_words_of_what_it_is_about():
    event = ev("exploration_finding", label="memory_episode:1 and want:2 are joined through referent:3")
    assert evidence_text(event).reason == "no_content"  # the label is ids: UNDERSTANDING_FINDINGS_ENABLED is off
    assert evidence_text(event, {"words": "", "why": "replaced: memory_episode:1"}).reason == "body_missing"
    got = evidence_text(event, {"words": 'the memory "a" replaced the memory "b"', "why": None})
    assert (got.readable, got.text) == (True, 'exploration finding: the memory "a" replaced the memory "b"')


@pytest.mark.parametrize("event, words", [
    (ev("vision_percept", entities=["chair", "door"]), "saw chair, door"),
    (ev("presence_transition", verdict="absent", from_state="present", to_state="absent"), "present -> absent"),
    (ev("rest_transition", host="hecate", to="awake", **{"from": "resting"}), "hecate resting -> awake"),
    (ev("orion_want", action="spoke", words="I want to see the footage"), "I want to see the footage"),
])
def test_template_kinds_read_their_fields_when_the_label_is_blank(event, words):
    got = evidence_text(event)
    assert got.readable and words in got.text


def test_chat_turn_carries_both_sides_cut_at_600():
    event = ev("chat_turn", speaker="juniper")
    got = evidence_text(event, {"prompt": "is the car charged?", "response": "y" * 900})
    assert got.readable and "is the car charged?" in got.text
    assert got.text.count("y") == 599 + "chat turn by juniper".count("y") + "reply".count("y")
    assert evidence_text(event, {"prompt": "", "response": None}).reason == "body_missing"


@pytest.mark.parametrize("event", [
    ev("rest_transition", host="hecate"), ev("rest_transition", to="awake"), ev("rest_transition", host="hecate", to="awake"),
    ev("presence_transition", from_state=None, to_state="absent"), ev("presence_transition", from_state="", to_state="absent"),
    ev("rest_transition", host="hecate", to="awake", **{"from": ""}), ev("vision_percept", entities=["None"]), ev("chore", verdict="done"),
    ev("presence_transition", from_state="null", to_state="absent"),
    # words in the label do not make up for a hole
    ev("presence_transition", label="room presence None -> home", from_state=None, to_state="home"),
    # not even when the words show no hole: which fields a kind needs does not depend on its label (Orion, 2026-12-23)
    ev("presence_transition", label="Juniper", verdict="present", from_state=None, to_state="present"),
    ev("vision_percept", label="a chair by the door"),
    ev("vision_percept", entities=["", " "]),
])
def test_a_template_kind_needs_every_one_of_its_fields(event):
    assert evidence_text(event).reason == "fields_missing"


@pytest.mark.parametrize("state", camera_switch.STATES)
@pytest.mark.parametrize("stream_id", [camera_switch.LAPTOP_STREAM_ID, "another"])
def test_the_camera_note_reads_as_hub_stores_it(stream_id, state):
    """The words come from the writer's own function. Hub's test_camera_switch_routes.py pins them word for word."""
    label = camera_switch.label(stream_id, state)
    got = evidence_text(ev("camera_switch", label=label, verdict=state, state=state, stream_id=stream_id))
    assert (got.readable, got.text) == (True, f"camera switch: {label}")
    for hole in ({"state": state}, {"stream_id": stream_id}):
        assert evidence_text(ev("camera_switch", label=label, verdict=state, **hole)).reason == "fields_missing"


def test_who_was_on_camera_reads_as_who_said_it_and_taken_back_it_supports_nothing():
    """The words come from the writers' own functions (orion/temporal_self/sources.py)."""
    from orion.temporal_self import sources

    seen = AT.replace(hour=2)
    told = sources.name_told({"visit_id": "v1", "said_label": "Ana", "last_seen_at": seen, "belief_id": "v1#0", "traced_at": AT, "told_at": AT,
                              "correlation_id": "c1", "stream_id": "doorbell", "top_clue": "face", "seq": 1})
    wrong = {"said_label": "Ana", "true_label": "Bo", "seen_at": seen, "corrected_at": AT, "correction_id": "k1", "stream_id": "doorbell"}
    who = {"told_id": "t1", "answer": "named", "names": ["Bo"], "other_people": False, "seen_at": seen, "told_at": AT, "stream_id": "doorbell"}

    def read(event):
        return evidence_text({"event_id": event.event_id, "source_kind": event.source_kind, "label": event.label, "verdict": event.verdict,
                              "payload_json": event.payload})

    for event, words in ((told, "Orion was told a name: Ana"), (sources.name_correction(wrong), "Juniper said a name the cameras gave was wrong"),
                         (sources.who_told(who), "Juniper said who somebody was")):
        got = read(event)
        assert got.readable and words in got.text
    for back in (sources.name_correction({**wrong, "withdrawn_at": AT}), sources.who_told({**who, "withdrawn_at": AT})):
        assert "took back" in back.label and read(back).reason == "no_content"


def test_the_word_none_in_a_real_label_is_not_a_hole():
    assert evidence_text(ev("finding_bet", label="None of the three fans will come this week")).readable


def test_memory_and_reading_words_are_cut_at_400_and_600():
    memory = evidence_text(ev("memory_episode"), {"statement": "z" * 900, "invalid_at": None})
    reading = evidence_text(ev("reading_turn", label="stage1_completed: https://example.org/a"), {"body": "q" * 900})
    assert memory.readable and reading.readable
    assert (memory.text.count("z"), reading.text.count("q")) == (399, 599)
    assert memory.text.endswith("…") and reading.text.endswith("…")


@pytest.mark.parametrize("kind, body", [
    ("memory_episode", {"statement": "12 / 31", "invalid_at": None}), ("chat_turn", {"prompt": "?", "response": "42"}),
    ("reading_turn", {"body": "2026-12-22"}),
])
def test_a_body_of_only_numbers_is_not_content(kind, body):
    assert evidence_text(ev(kind, label="stage1_completed: a title"), body).reason == "body_missing"


def test_invalidated_memory_is_unreadable():
    event = ev("memory_episode", purpose="happened")
    assert evidence_text(event, {"statement": "Juniper fixed the fan.", "invalid_at": None}).readable
    assert evidence_text(event, {"statement": "Juniper fixed the fan.", "invalid_at": AT}).reason == "body_missing"


def test_reading_needs_the_journal_words_not_only_a_url():
    event = ev("reading_turn", label="stage1_completed: https://example.org/a")
    assert evidence_text(event).reason == "body_missing"
    assert "coverage fell" in evidence_text(event, {"body": "The article says coverage fell."}).text


def test_a_reading_that_lost_its_label_is_unreadable_even_with_its_journal_words():
    got = evidence_text(ev("reading_turn"), {"body": "I liked the part about tides."})
    assert (got.readable, got.reason) == (False, "label_missing")


def test_curiosity_shows_priors_and_never_the_arm():
    event = ev("curiosity_run", arm="dream_seeded", n_tested=3, n_moved=1, n_formed=1)
    priors = [{"prior_id": "self:same", "before": 0.8, "after": 0.8}, {"prior_id": "self:new", "before": None, "after": 0.55},
              {"prior_id": "self:small", "before": 0.6, "after": 0.5}, {"prior_id": "self:big", "before": 0.7, "after": 0.35}]
    got = evidence_text(event, {"per_prior": priors})
    assert got.readable and "dream_seeded" not in got.text
    assert got.text.endswith("moved self:big from 0.70 to 0.35; moved self:small from 0.60 to 0.50; formed self:new at 0.55")
    assert evidence_text(event, {"per_prior": []}).reason == "body_missing"  # counts alone are not content


def test_faculty_change_names_the_faculty():
    got = evidence_text(ev("faculty_status_changed", label="unreliable", faculty="act.hub.retro_commentary.say"))
    assert got.readable and "faculty: act.hub.retro_commentary.say" in got.text
    assert evidence_text(ev("faculty_status_changed", label="unreliable")).reason == "fields_missing"


def test_a_label_of_only_numbers_is_not_content():
    assert evidence_text(ev("prediction_surprise", label="0.31 / 12")).reason == "numbers_only"
    assert evidence_text(ev("vision_percept", label="12")).reason == "fields_missing"  # a template kind too
    assert evidence_text(ev("vision_percept", label="12", entities=["chair"])).readable


@pytest.mark.parametrize("kind", sorted(LABEL_DEPENDENT_KINDS))
def test_first_blank_label_raises_the_alert(kind):
    assert label_lost_by_kind([ev(kind, label="words"), ev(kind), ev("vision_percept")]) == {kind: 1}


def test_label_dependent_kinds_cover_the_nineteen_of_the_spec():
    spec = set("""arousal_transition dream_day experiment_result faculty_status_changed goal_episode office_session
        prediction_surprise prime_thought reading_turn replica_thought retro_look retro_play reverie_question street_event
        finding_bet body_change_review personality_choice intention_close project_step""".split())
    assert LABEL_DEPENDENT_KINDS - spec == {"day_letter", "exploration_finding", "expectation_result", "way_moment",
                                           "name_told", "name_correction", "who_told"} and spec <= LABEL_DEPENDENT_KINDS


def test_contracts_refuse_empty_shells():
    cite = UnderstandingCitationV1(event_id="chat_turn:1", source_kind="chat_turn", occurred_at=AT, label="chat turn")
    claim = UnderstandingClaimV1(claim_id="c1", claim_text="Juniper is waiting on the car.", citations=[cite])
    base = dict(version_id="v1", created_at=AT, trigger_kind="chat_turn", trigger_ref="chat_turn:1", model_id="m",
                route="metacog_background", elapsed_ms=1.0)
    assert UnderstandingVersionV1(claims=[claim], **base).grade_status == "not_checked_yet"
    for bad in (dict(claims=[]), dict(claims=[claim], refused_claims_by_reason={"made_up": 1})):
        with pytest.raises(ValidationError):
            UnderstandingVersionV1(**bad, **base)
    with pytest.raises(ValidationError):
        UnderstandingClaimV1(claim_id="c1", claim_text="too short", citations=[cite])
    with pytest.raises(ValidationError):
        UnderstandingClaimV1(claim_id="c1", claim_text="Juniper is waiting on the car.", citations=[])


@pytest.mark.parametrize("name", ["UnderstandingVersionV1", "UnderstandingMissV1"])
def test_contracts_resolve_in_the_registry(name):
    assert resolve(name).__name__ == name
