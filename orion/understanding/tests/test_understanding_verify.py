from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.understanding import UnderstandingClaimV1
from orion.understanding.verify import CandidateClaim as C
from orion.understanding.verify import ModelDrop, claim_id_for, restates, verify

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
TEXT = "Juniper is waiting on the cabinet fan before the next run."


def ev(event_id, kind="prime_thought", label="the fan order is late again", age=timedelta(hours=1), **payload):
    return {"event_id": event_id, "source_kind": kind, "occurred_at": NOW - age, "label": label, "verdict": None,
            "payload_json": payload}


EVENTS = {e["event_id"]: e for e in [
    ev("a"), ev("b", "dream_day", "I dreamed of a quiet workshop"), ev("chat", "chat_turn", ""),
    ev("mem", "memory_episode", "", purpose="happened"), ev("gpu", "gpu_wait", "waited"), ev("new", "not_a_kind_yet"),
    ev("old", age=timedelta(days=181)), ev("count", "curiosity_run", "", n_tested=2), ev("blank", label=""),
]}
BODIES = {"chat": {"prompt": "is the fan here?", "response": "not yet"},
          "mem": {"statement": "Juniper ordered a fan.", "invalid_at": None}}


def run(candidates, previous=(), events=EVENTS, bodies=BODIES, concerns=("k1",), drops=(), version="v2"):
    return verify(candidates, version_id=version, events=events, bodies=bodies, concern_ids=concerns,
                  previous=previous, model_drops=drops, as_of=NOW)


def picture(*candidates, **kw):
    got = run(candidates, version="v1", **kw)
    assert got.outcome == "version"
    return got.claims


def test_a_good_claim_stores_code_written_labels():
    got = run([C(TEXT, ("a", "chat", "a"), concern_id="k1")])
    assert got.outcome == "version" and not got.refused_claims_by_reason
    claim = got.claims[0]
    assert [c.event_id for c in claim.citations] == ["a", "chat"]
    assert "is the fan here?" in claim.citations[1].label
    assert claim.claim_id == claim_id_for("v2", 0)


@pytest.mark.parametrize("candidate, reason, kind", [
    (C(TEXT, ("made_up",)), "unresolved_ref", "unknown"),
    (C(TEXT, ("a", "made_up")), "unresolved_ref", "unknown"),
    (C(TEXT, ("v1",)), "unresolved_ref", "unknown"),  # an earlier version is not evidence
    (C(TEXT), "unresolved_ref", None),
    (C(TEXT, ("a", "gpu")), "disallowed_kind", "gpu_wait"),
    (C(TEXT, ("new",)), "disallowed_kind", "not_a_kind_yet"),
    (C(TEXT, ("old",)), "evidence_expired", "prime_thought"),
    (C(TEXT, ("count",)), "unreadable_evidence", "curiosity_run"),
    (C(TEXT, ("blank",)), "unreadable_evidence", "prime_thought"),
    (C(TEXT, ("a",), concern_id="k9"), "unknown_concern", None),
    (C("too short", ("a",)), "empty_claim", None),
    (C("x" * 281, ("a",)), "empty_claim", None),
    (C("The fan order is late again.", ("a",)), "restatement_only", None),
    (C("The fan order is late again.", ("a", "blank")), "restatement_only", "prime_thought"),
])
def test_refusals(candidate, reason, kind):
    got = run([candidate])
    assert got.outcome == "no_valid_claims" and not got.claims
    assert got.refused_claims_by_reason == {reason: 1}
    assert got.refused_citations_by_kind == ({kind: 1} if kind else {})


def test_length_bounds_are_inclusive():
    assert len(run([C("x" * 12, ("a",)), C("y" * 280, ("a",))]).claims) == 2


def test_a_concern_or_a_second_readable_event_makes_it_more_than_a_restatement():
    text = "The fan order is late again."
    assert run([C(text, ("a",), concern_id="k1")]).outcome == "version"
    assert run([C(text, ("a", "b"))]).outcome == "version"


def test_restatement_threshold():
    evidence = " ".join(f"w{i}" for i in range(17))
    assert restates(evidence + " x1 x2 x3", evidence)  # 17 of 20
    assert not restates(evidence + " x1 x2 x3 x4", evidence)  # 17 of 21


def test_an_unreadable_citation_is_left_out_and_counted():
    got = run([C(TEXT, ("a", "count"))])
    assert [c.event_id for c in got.claims[0].citations] == ["a"]
    assert got.refused_citations_by_kind == {"curiosity_run": 1}


def test_wording_only_is_nothing_changed_even_when_the_carry_is_not_declared():
    prev = picture(C(TEXT, ("a", "b"), concern_id="k1"))
    for carried in (prev[0].claim_id, None):
        got = run([C("The cabinet fan is what Juniper still waits for.", ("b", "a"), "k1", None, carried)], prev)
        assert got.outcome == "nothing_changed" and not got.claims


def test_new_evidence_is_a_new_version_that_carries_the_claim():
    prev = picture(C(TEXT, ("a",)))
    got = run([C(TEXT, ("a", "b"), carried_from_claim_id=prev[0].claim_id)], prev)
    assert got.outcome == "version" and got.dropped == ()
    assert got.claims[0].carried_from_claim_id == prev[0].claim_id != got.claims[0].claim_id


def test_nothing_changed_reply_still_drops_what_lost_its_evidence():
    prev = picture(C(TEXT, ("a",)), C("Juniper chose the quieter fan model.", ("mem",)))
    assert run(None, prev).outcome == "nothing_changed"
    assert run(None).outcome == "nothing_changed"
    invalid = {**BODIES, "mem": {"statement": "Juniper ordered a fan.", "invalid_at": NOW}}
    got = run(None, prev, bodies=invalid)
    assert got.outcome == "version" and len(got.claims) == 1
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(prev[1].claim_id, "evidence_unreadable")]
    gone = {k: v for k, v in EVENTS.items() if k != "mem"}
    got = run(None, prev, events=gone)
    assert [d.reason for d in got.dropped] == ["evidence_expired"]
    assert got.refused_claims_by_reason == {"evidence_expired": 1}


def test_every_previous_claim_that_is_not_carried_says_why():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)), C("The fan talk is still open.", ("chat",)))
    ids = [c.claim_id for c in prev]
    got = run([C("A new link between fan and dream.", ("a", "b")), C("short", ("a",), carried_from_claim_id=ids[0])], prev,
              drops=[ModelDrop(ids[1], "resolved", "it was cleaned"), ModelDrop("nobody", "resolved")])
    assert [(d.claim_id, d.reason, d.detail) for d in got.dropped] == [
        (ids[0], "superseded", "its new version was refused: empty_claim"),
        (ids[1], "resolved", "it was cleaned"),
        (ids[2], "superseded", "the model did not return it"),
    ]


def test_the_model_cannot_claim_evidence_reasons():
    prev = picture(C(TEXT, ("a",)))
    got = run([C("Orion wants a calmer workshop.", ("b",))], prev, drops=[ModelDrop(prev[0].claim_id, "evidence_expired")])
    assert (got.dropped[0].reason, got.dropped[0].detail) == ("superseded", "the model did not return it")


def test_a_carried_claim_outlives_the_concern_but_loses_the_link():
    prev = picture(C(TEXT, ("a",), concern_id="k1"))
    got = run([C(TEXT, ("a",), "k1", None, prev[0].claim_id)], prev, concerns=())
    assert got.outcome == "version" and got.claims[0].concern_id is None


def test_two_claims_cannot_carry_the_same_one():
    prev = picture(C(TEXT, ("a",)))
    one = prev[0].claim_id
    got = run([C(TEXT, ("a",), carried_from_claim_id=one), C("Orion wants a calmer workshop.", ("b",), None, None, one)], prev)
    assert [c.carried_from_claim_id for c in got.claims] == [one, None]


def test_claims_fit_the_contract():
    for claim in run([C(TEXT, ("a", "b"))]).claims:
        UnderstandingClaimV1.model_validate(claim.model_dump())
