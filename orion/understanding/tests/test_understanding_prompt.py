from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import Concern, UnderstandingReplyError, build_prompt, parse_reply
from orion.understanding.verify import verify

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
TEXT = "Juniper is waiting on the cabinet fan before the next run."


def shown_event(event_id, text="prime thought: the fan is late", hours=2):
    return GatheredEvent(event_id, "prime_thought", "prime", NOW - timedelta(hours=hours), text)


def old_claim(claim_id, event_id, text=TEXT, concern=None):
    cite = UnderstandingCitationV1(event_id=event_id, source_kind="prime_thought", occurred_at=NOW - timedelta(days=3), label="an older thought")
    return UnderstandingClaimV1(claim_id=claim_id, claim_text=text, citations=[cite], concern_id=concern)


SHOWN = build_prompt([shown_event("ev-a"), shown_event("ev-b", "dream day: a quiet workshop", 30)], as_of=NOW,
                     concerns=[Concern("k1", "is the fan\nlate?")], previous=[old_claim("uc_1", "ev-a", concern="k1"), old_claim("uc_2", "ev-old")],
                     situation=["Juniper is at work"])
ITEM = {"text": TEXT, "evidence": ["E1", "E2"], "concern": "C1", "replaces": None}


def parse(reply):
    return parse_reply(reply if isinstance(reply, str) else json.dumps(reply), SHOWN)


def test_the_prompt_shows_handles_and_never_a_stored_id():
    for stored in ("ev-a", "ev-b", "ev-old", "k1", "uc_1", "uc_2"):
        assert stored not in SHOWN.prompt
    assert SHOWN.events == {"E1": "ev-a", "E2": "ev-b", "E3": "ev-old"}
    for line in ("E1 (2 h ago) prime thought: the fan is late", "C1 is the fan late?", f"P1 {TEXT} (from E1; about C1)",
                 "E3 (3 days ago) an older thought", f"P2 {TEXT} (from E3)", "Juniper is at work"):
        assert line in SHOWN.prompt.splitlines()


def test_an_empty_run_says_none_and_not_a_blank():
    assert build_prompt([], as_of=NOW).prompt.count(":\nnone") == 5


@pytest.mark.parametrize("reply", [
    {"claims": [ITEM]}, {"semantic_synthesis": [ITEM]}, {"semantic_synthesis": {"claims": [ITEM]}},
    {"mind": {"semantic_synthesis": [ITEM]}}, {"claims": [], "semantic_synthesis": [ITEM]}, [ITEM], ITEM,
    "Here it is:\n```json\n" + json.dumps({"claims": [ITEM]}) + "\n```",
])
def test_every_known_shape_gives_the_same_claim(reply):
    (claim,) = parse(reply).candidates
    assert (claim.text, claim.event_ids, claim.concern_id, claim.carried_from_claim_id) == (TEXT, ("ev-a", "ev-b"), "k1", None)


@pytest.mark.parametrize("reply", ["", "I see no change.", {}, {"diagnostics": {"notes": ["x"]}}, {"mind": {}}, [], ["text"],
                                   {"thoughts": "x"}, {"claims": "none"},
                                   '{"claims": [{"text": "cut off', '[{"text": "a", "evidence": ["E1"]}, {"text"'])
def test_a_reply_with_no_answer_is_an_error(reply):
    with pytest.raises(UnderstandingReplyError):
        parse(reply)


def test_nothing_changed_is_not_the_same_as_no_claims():
    assert parse({"nothing_changed": True}).candidates is None
    assert parse({"nothing_changed": True, "keep": ["P1"], "claims": []}).candidates is None
    assert parse({"claims": []}).candidates == ()
    assert len(parse({"nothing_changed": True, "claims": [ITEM]}).candidates) == 1  # what it wrote wins


def test_kept_claims_come_back_word_for_word_and_a_replacement_wins():
    got = parse({"keep": ["P1", "P2", "P9"], "claims": [{**ITEM, "text": "The fan came and the run can start.", "replaces": "P1"}]})
    assert [(c.carried_from_claim_id, c.text) for c in got.candidates] == [
        ("uc_2", TEXT), ("uc_1", "The fan came and the run can start.")]
    assert got.candidates[0].event_ids == ("ev-old",)


def test_drops_keep_the_reason_the_model_gave():
    got = parse({"keep": ["P2"], "dropped": [{"claim": "P1", "reason": "Resolved", "detail": "the fan came"}, {"claim": "P7"}, "P2"]})
    assert [(d.claim_id, d.reason, d.detail) for d in got.drops] == [("uc_1", "resolved", "the fan came")]


@pytest.mark.parametrize("field, value, reason", [
    ("evidence", ["E1", "E77"], "unresolved_ref"), ("evidence", ["P1"], "unresolved_ref"), ("evidence", ["ev-b"], "unresolved_ref"),
    ("evidence", None, "unresolved_ref"), ("concern", "C9", "unknown_concern"), ("text", None, "empty_claim"),
])
def test_what_the_model_invents_is_refused_and_counted(field, value, reason):
    rows = {i: {"event_id": i, "source_kind": "prime_thought", "occurred_at": NOW, "label": "the fan is late", "verdict": None,
                "payload_json": {}} for i in ("ev-a", "ev-b")}
    got = verify(parse({"claims": [{**ITEM, field: value}]}).candidates, version_id="v", events=rows, bodies={},
                 concern_ids=["k1"], as_of=NOW)
    assert (got.outcome, got.refused_claims_by_reason) == ("no_valid_claims", {reason: 1})


def test_a_claim_that_is_not_an_object_is_counted_too():
    assert [c.text for c in parse({"claims": ["just words", ITEM]}).candidates] == ["", TEXT]


@pytest.mark.parametrize("value", ["E1, E2", "[E1] and [e2]", ["[E1]", "E2", "E1"]])
def test_handles_are_read_however_they_are_written(value):
    assert parse({"claims": [{**ITEM, "evidence": value}]}).candidates[0].event_ids == ("ev-a", "ev-b")
