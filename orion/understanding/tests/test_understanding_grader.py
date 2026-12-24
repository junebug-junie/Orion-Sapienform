"""Which event may stand beside a claim as a wrong pair, and what a judge's reply must hold."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding.grader import (
    MIN_PAIRS, GradeReplyError, build_grade_prompt, build_pool, grader_untrusted, make_sheet, parse_verdicts, unrelated, with_cited,
)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def ev(event_id, kind="prime_thought", label=None, hours=72.0, **extra):
    return {"event_id": event_id, "source_kind": kind, "occurred_at": NOW - timedelta(hours=hours), "label": label or f"words of {event_id}",
            "verdict": None, "payload_json": {}, "source_table": "t", "source_ref": event_id, "correlation_id": None, "subject_ref": None,
            "related_refs": [], **extra}


CITED = ev("cited", hours=0, correlation_id="corr", subject_ref="subject:fan", payload_json={"series_id": "s1"})


def claim(**more):
    cite = UnderstandingCitationV1(event_id="cited", source_kind="prime_thought", occurred_at=NOW, label="x")
    return UnderstandingClaimV1(claim_id="c", claim_text="I am waiting on the new fan.", citations=[cite], **more)


def free(other, arcs=(), concern_refs=(), **more):
    pool = build_pool([CITED, *other], {}, arcs)
    return {e.event_id for e in unrelated(claim(**more), [pool.by_id["cited"]], pool, concern_refs=concern_refs)}


@pytest.mark.parametrize("related", [
    ev("b", hours=23.9), ev("b", correlation_id="corr"), ev("b", related_refs=["cited"]), ev("b", subject_ref="subject:fan"),
    ev("b", payload_json={"series_id": "s1"}), ev("b", label=" ")])
def test_an_event_that_shares_anything_or_lies_close_is_no_wrong_pair(related):
    assert free([related, ev("far")]) == {"far"}


def test_an_event_of_the_same_arc_or_of_the_claims_concern_is_no_wrong_pair():
    arc = {"arc_id": "a", "kind": "topic", "subject_ref": "subject:order", "evidence_refs": ["t:cited", "t:b"]}
    assert free([ev("b"), ev("far")], [arc]) == {"far"}
    of_concern = {**arc, "evidence_refs": ["t:b"]}
    rows = [ev("b"), ev("subject", subject_ref="subject:order"), ev("far")]
    assert free(rows, [of_concern], ["arc:a"], concern_id="k") == {"far"}


def test_a_cited_event_the_pool_does_not_hold_still_brings_its_links():
    arc = {"arc_id": "a", "kind": "topic", "subject_ref": "x", "evidence_refs": ["t:cited", "t:b"]}
    rows = [ev("b"), ev("d", correlation_id="corr"), ev("e", payload_json={"series_id": "s1"}), ev("far", hours=99)]
    old = build_pool(rows, {}, [arc])
    for cited in (CITED, {**CITED, "label": " "}):  # too new for an old pool, or unreadable today
        assert "cited" not in old.by_id
        s = make_sheet("v1", [claim()], {"cited": "words"}, with_cited(old, [cited]))
        assert {p.event.event_id for p in s.pairs if p.event} == {"far"}


def test_repeated_words_are_left_out_whatever_their_case():
    assert free([ev("b", label="Saw a chair"), ev("d", label="saw  a chair"), ev("far")]) == {"far"}


def sheet(rows):
    pool = build_pool([CITED, *rows], {})
    return make_sheet("v1", [claim()], {"cited": "words of cited"}, pool)


def test_a_hard_pair_has_the_cited_kind_and_lies_24_to_48_hours_away():
    rows = [ev("near", hours=30), ev("old", hours=49), ev("other", "dream_day", hours=30), ev("d2", "dream_day", hours=99)]
    s = sheet(rows)
    assert [p.event.event_id for p in s.pairs if p.tier == "hard"] == ["near"]
    assert {p.event.kind for p in s.pairs if p.tier == "easy"} == {"dream_day"}, "another kind when there is one"
    assert s == sheet(rows), "asked again, the same pairs"
    text = build_grade_prompt(s)
    assert text.count("Claim: ") == 4 and not any(w in text for w in ("easy", "hard", "wrong pair"))


def test_a_wrong_pair_that_cannot_be_made_is_recorded_as_such():
    s = sheet([ev("one", "dream_day")])
    assert [(p.tier) for p in s.pairs].count("easy") == 1
    assert sorted(e.verdict for e in s.empty) == ["no_hard_event", "no_unrelated_event"]


def test_every_pair_needs_a_verdict_code_knows():
    assert parse_verdicts('{"verdicts": {"1": "Supported", "2": "restatement"}}', 2) == ["supported", "restatement"]
    assert parse_verdicts('{"verdicts": [{"pair": 2, "verdict": "supported"}, {"pair": 1, "verdict": "not_supported"}]}', 2) == ["not_supported", "supported"]
    for bad in ("fine", '{"verdicts": {"1": "supported"}}', json.dumps({"verdicts": {"1": "supported", "2": "maybe"}})):
        with pytest.raises(GradeReplyError):
            parse_verdicts(bad, 2)


def test_a_judge_is_only_thrown_out_on_enough_pairs():
    assert not grader_untrusted({"supported": MIN_PAIRS - 1}) and grader_untrusted({"supported": 5, "not_supported": 15})
    assert not grader_untrusted({"supported": 4, "not_supported": 16}) and not grader_untrusted({"no_unrelated_event": 50})
