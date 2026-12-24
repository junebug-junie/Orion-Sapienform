from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.understanding import UnderstandingClaimV1
from orion.understanding.verify import CandidateClaim as C
from orion.understanding.verify import MERGED, NOT_RETURNED, ModelDrop, claim_id_for, restates, standing_text, verify
from orion.vision import camera_switch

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
    (C("x" * 281, ("a",)), "too_long", None),
    (C("The fan order is late again.", ("a",)), "restatement_only", None),
    (C("The fan order is late again.", ("a", "blank")), "restatement_only", "prime_thought"),
])
def test_refusals(candidate, reason, kind):
    got = run([candidate])
    assert got.outcome == "no_valid_claims" and not got.claims
    assert got.refused_claims_by_reason == {reason: 1}
    assert got.refused_citations_by_kind == ({kind: 1} if kind else {})


def test_a_camera_note_supports_a_claim_that_says_more_than_the_note():
    """The copy is refused, as for every kind. With a second event, or with words of its own, the claim stands."""
    note = ev("cam", camera_switch.KIND, camera_switch.label("carbon", "off"), stream_id="carbon", state="off")
    events = {**EVENTS, "cam": note}
    copy = "The laptop camera was turned off with Juniper's button in Hub."
    assert run([C(copy, ("cam",))], events=events).refused_claims_by_reason == {"restatement_only": 1}
    for claim in (C("The laptop camera was turned off, so I will not see the desk from there for now.", ("cam",)),
                  C("The laptop camera was turned off while I was still asking about the fan.", ("cam", "chat"))):
        got = run([claim], events=events)
        assert got.outcome == "version" and got.claims[0].citations[0].source_kind == camera_switch.KIND


def test_length_bounds_are_inclusive():
    assert len(run([C("x" * 12, ("a",)), C("y" * 280, ("b",))]).claims) == 2


def test_evidence_expires_after_180_days_and_not_at_180():
    for extra, outcome in ((timedelta(0), "version"), (timedelta(seconds=1), "no_valid_claims")):
        edge = {**EVENTS, "edge": ev("edge", age=timedelta(days=180) + extra)}
        assert run([C(TEXT, ("edge",))], events=edge).outcome == outcome


def test_long_evidence_and_a_long_drop_detail_are_cut_to_fit_the_contract():
    long_chat = {**BODIES, "chat": {"prompt": "is the fan here? " * 60, "response": "not yet"}}
    prev = picture(C(TEXT, ("a", "chat")), bodies=long_chat)
    assert len(prev[0].citations[1].label) == 280
    got = run([C("Orion wants a calmer workshop.", ("b",))], prev, bodies=long_chat,
              drops=[ModelDrop(prev[0].claim_id, "resolved", "the fan came " * 50)])
    assert len(got.dropped[0].detail) == 200


def test_a_second_claim_on_the_same_links_is_a_duplicate():
    got = run([C(TEXT, ("a", "b")), C(TEXT, ("b", "a")), C("The cabinet fan is what Juniper still waits for.", ("a", "b"))])
    assert len(got.claims) == 1 and got.refused_claims_by_reason == {"duplicate_claim": 2}
    prev = picture(C(TEXT, ("a", "b")))
    kept = C(TEXT, ("a", "b"), carried_from_claim_id=prev[0].claim_id)
    got = run([kept, C("The cabinet fan is what Juniper still waits for.", ("a", "b"))], prev)
    assert (got.outcome, got.refused_claims_by_reason) == ("nothing_changed", {"duplicate_claim": 1})


def test_a_refused_rewrite_leaves_the_old_claim_standing():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    one, two = (c.claim_id for c in prev)
    for bad in (C("short", ("a",), carried_from_claim_id=one), C(TEXT, ("made_up",), carried_from_claim_id=one)):
        got = run([bad, C("Orion wants a calmer workshop.", ("b",), carried_from_claim_id=two)], prev)
        assert got.outcome == "nothing_changed" and sum(got.refused_claims_by_reason.values()) == 1
        assert got.refused_carried_by_reason == {}
        assert run([bad], prev).dropped[0].claim_id == two  # the other claim was left out; the rewritten one stays
        assert [c.carried_from_claim_id for c in run([bad], prev).claims] == [one]


def test_a_claim_that_loses_its_concern_cannot_push_out_an_untouched_one():
    prev = picture(C(TEXT, ("a", "b"), concern_id="k1"), C("Orion wants a calmer workshop for Juniper.", ("a", "b")))
    with_concern, plain = (c.claim_id for c in prev)
    got = run(None, prev, concerns=())  # Prime let go of k1, and the model says nothing changed
    # without its concern the first claim has the second one's links: it is the one that leaves, not the untouched one
    assert got.outcome == "version" and [c.carried_from_claim_id for c in got.claims] == [plain]
    assert [(d.claim_id, d.reason, d.detail) for d in got.dropped] == [
        (with_concern, "superseded", "what is left of it did not pass: duplicate_claim")]
    # a rewrite that lands on the links of a kept claim is refused, and both old claims stand
    onto = C("The fan is what Juniper still waits for.", ("a", "b"), carried_from_claim_id=with_concern)
    got = run([onto, C("Orion wants a calmer workshop for Juniper.", ("a", "b"), carried_from_claim_id=plain)], prev)
    assert (got.outcome, got.refused_claims_by_reason) == ("nothing_changed", {"duplicate_claim": 1})


def test_a_drop_without_one_of_the_models_reasons_is_refused_and_the_claim_stands():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    fan, calm = (c.claim_id for c in prev)
    # evidence_expired is code's to give, never the model's
    got = run([], prev, drops=[ModelDrop(fan, ""), ModelDrop(calm, "evidence_expired", "it is old")])
    assert (got.outcome, got.dropped) == ("nothing_changed", ())
    assert got.refused_drops_by_reason == {"no_reason": 1, "bad_reason": 1}
    # a rewrite of the claim still takes its place, and lost evidence still takes it out
    new = C("The fan came, and Orion dreamt of it.", ("a", "b"), carried_from_claim_id=fan)
    assert [c.claim_text for c in run([new], prev, drops=[ModelDrop(fan, "")]).claims] == [new.text]
    gone = run([], prev[:1], events={}, drops=[ModelDrop(fan, "")])
    assert [d.reason for d in gone.dropped] == ["evidence_expired"]


def test_a_claim_that_replaces_two_supersedes_both_and_a_refused_one_loses_neither():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    one, two = (c.claim_id for c in prev)
    got = run([C("The late fan is why I want a calmer workshop.", ("a", "b"), None, None, one, (two,))], prev)
    assert [c.carried_from_claim_id for c in got.claims] == [one]
    assert [(d.claim_id, d.reason, d.detail) for d in got.dropped] == [(two, "superseded", MERGED)]
    got = run([C("short", ("a", "b"), None, None, one, (two,)), C("Juniper chose the quieter fan model.", ("mem",))], prev)
    assert sorted(c.carried_from_claim_id or "" for c in got.claims) == sorted(["", one, two]) and got.dropped == ()


def test_a_merge_is_told_by_its_own_field_and_not_by_the_drops_words():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    one, two = (c.claim_id for c in prev)
    both = C("The late fan is why I want a calmer workshop.", ("a", "mem"), None, None, one, (two,))

    def second(drops=(), events=EVENTS, claims=(both,)):
        (left,) = run(list(claims), prev, events=events, drops=drops).dropped
        assert left.claim_id == two
        return left.reason, left.merged

    assert second() == ("superseded", True)
    # merged, and the model also dropped it in its own words; or its own evidence is gone too
    assert second([ModelDrop(two, "superseded", "now part of the new claim")]) == ("superseded", True)
    assert second(events={k: v for k, v in EVENTS.items() if k != "b"}) == ("evidence_expired", True)
    # not merged: the model ended it, or only used the same words
    assert second([ModelDrop(two, "contradicted", MERGED)]) == ("contradicted", False)
    # "superseded" is no reason the model can give: with no claim that replaces it, the claim stands
    kept = C(prev[0].claim_text, ("a",), carried_from_claim_id=one)
    stands = run([kept], prev, drops=[ModelDrop(two, "superseded", MERGED)])
    assert (stands.outcome, stands.dropped, stands.refused_drops_by_reason) == ("nothing_changed", (), {"bad_reason": 1})


def test_a_released_concern_is_remembered_until_the_claim_gets_a_new_one():
    prev = picture(C(TEXT, ("a", "b"), concern_id="k1"))
    lost = run(None, prev, concerns=()).claims
    assert (lost[0].concern_id, lost[0].released_concern_id) == (None, "k1")
    undeclared = run([C(TEXT, ("a", "b")), C("Juniper chose the quieter fan model.", ("mem",))], lost, concerns=(), version="v3").claims
    assert undeclared[0].released_concern_id == "k1"
    again = run([C(TEXT, ("a", "b"), "k2", None, lost[0].claim_id)], lost, concerns=("k2",), version="v3")
    assert again.outcome == "version" and (again.claims[0].concern_id, again.claims[0].released_concern_id) == ("k2", None)


def test_a_restatement_that_passes_by_its_concern_is_counted_once():
    copy = C("The fan order is late again.", ("a",), concern_id="k1")
    got = run([copy])
    assert got.outcome == "version" and got.concern_restatements == 1
    assert run(None, got.claims).concern_restatements == 0  # kept as it stood: the model did not write it this time
    assert run([C(TEXT, ("a",), concern_id="k1")]).concern_restatements == 0


def test_an_invented_event_beside_a_bad_handle_reads_as_a_bad_handle():
    assert run([C(TEXT, ("not_shown:E77", "not_a_handle:foo"))]).refused_claims_by_reason == {"bad_handle": 1}


def test_a_miss_drops_only_what_code_can_stand_behind():
    prev = picture(C("Juniper chose the quieter fan model.", ("mem",)), C(TEXT, ("a",)))
    mem, fan = (c.claim_id for c in prev)
    invalid = {**BODIES, "mem": {"statement": "Juniper ordered a fan.", "invalid_at": NOW}}
    invented = [C("Orion wants a calmer workshop.", ("made_up",))]
    # the model left both claims out and wrote one that is refused: nothing leaves on its word alone
    got = run(invented, prev)
    assert (got.outcome, got.dropped) == ("no_valid_claims", ())
    # evidence gone, or the model said why: the claim leaves even though no version is stored
    got = run(invented, prev, bodies=invalid, drops=[ModelDrop(fan, "resolved", "the fan came")])
    assert got.outcome == "no_valid_claims"
    assert [(d.claim_id, d.reason, d.detail) for d in got.dropped] == [(mem, "evidence_unreadable", None), (fan, "resolved", "the fan came")]
    # the picture's last claim can leave: an empty reply with a drop, and "nothing changed" over an invalidated memory
    assert [d.reason for d in run([], prev[1:], drops=[ModelDrop(fan, "contradicted")]).dropped] == ["contradicted"]
    got = run(None, prev[:1], bodies=invalid)
    assert (got.outcome, [d.reason for d in got.dropped]) == ("no_valid_claims", ["evidence_unreadable"])
    assert got.refused_carried_by_reason == got.refused_claims_by_reason == {"unreadable_evidence": 1}


def test_a_claim_that_no_longer_passes_on_what_is_left_says_so():
    prev = picture(C("The fan order is late again.", ("a", "mem")))
    invalid = {**BODIES, "mem": {"statement": "Juniper ordered a fan.", "invalid_at": NOW}}
    got = run(None, prev, bodies=invalid)
    assert got.outcome == "no_valid_claims"
    assert [(d.reason, d.detail) for d in got.dropped] == [("evidence_unreadable", "what is left of it did not pass: restatement_only")]


def test_a_cited_event_whose_kind_left_the_allowlist_is_lost_not_invented():
    prev = picture(C(TEXT, ("a", "b")))
    moved = {**EVENTS, "b": {**EVENTS["b"], "source_kind": "gpu_wait"}}
    got = run(None, prev, events=moved)
    assert got.outcome == "version" and [c.event_id for c in got.claims[0].citations] == ["a"]
    assert run([C(TEXT, ("a", "gpu"))], prev).refused_claims_by_reason == {"disallowed_kind": 1}


def test_standing_text_is_what_cited_events_say_today():
    prev = picture(C(TEXT, ("a", "mem")), C("Orion wants a calmer workshop.", ("b", "old2")),
                   events={**EVENTS, "old2": ev("old2", age=timedelta(days=179))})
    assert set(standing_text(prev, events=EVENTS, bodies=BODIES, as_of=NOW)) == {"a", "mem", "b"}  # old2 is gone
    invalid = {**BODIES, "mem": {"statement": "Juniper ordered a fan.", "invalid_at": NOW}}
    got = standing_text(prev, events=EVENTS, bodies=invalid, as_of=NOW)
    assert set(got) == {"a", "b"} and got["a"] == "prime thought: the fan order is late again"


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
        (ids[1], "resolved", "it was cleaned"),
        (ids[2], NOT_RETURNED, None),
    ]
    assert [c.carried_from_claim_id for c in got.claims] == [ids[0], None]  # the refused rewrite changed nothing


def test_the_model_cannot_claim_evidence_reasons():
    prev = picture(C(TEXT, ("a",)))
    got = run([C("Orion wants a calmer workshop.", ("b",))], prev, drops=[ModelDrop(prev[0].claim_id, "evidence_expired")])
    assert got.dropped == () and len(got.claims) == 2 and got.refused_drops_by_reason == {"bad_reason": 1}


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


def test_a_rewrite_keeps_the_concern_that_was_let_go():
    prev = picture(C(TEXT, ("a", "b"), concern_id="k1"))
    one = prev[0].claim_id
    # the run that first sees the release; the prompt shows no handle for that concern, so the model writes none
    for new in (C("The fan and the dream are one plan now.", ("a", "b"), carried_from_claim_id=one),
                C("The fan and the dream are one plan now.", ("a", "b"))):  # the second does not say what it replaces
        got = run([new], prev, concerns=())
        assert [(c.carried_from_claim_id, c.concern_id, c.released_concern_id) for c in got.claims] == [(one, None, "k1")]
        assert got.dropped == ()
    # a concern still held that the model took off the claim is the model's choice, not a release
    got = run([C("The fan and the dream are one plan now.", ("a", "b"), carried_from_claim_id=one)], prev)
    assert got.claims[0].released_concern_id is None


@pytest.mark.parametrize("swap", [False, True])
def test_a_merge_keeps_the_released_concern_of_any_claim_it_replaces(swap):
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",), concern_id="k1"))
    first, second = sorted((c.claim_id for c in prev), key=lambda i: (i == prev[0].claim_id) == swap)
    for concern in (None, "k1"):  # "k1": it was let go between the prompt and this check
        got = run([C("The late fan is why I want a calmer workshop.", ("a", "b"), concern, None, first, (second,))], prev, concerns=())
        assert [(c.concern_id, c.released_concern_id) for c in got.claims] == [(None, "k1")]


@pytest.mark.parametrize("reason", ["contradicted", "resolved"])
def test_a_claim_the_model_says_no_longer_holds_leaves(reason):
    prev = picture(C(TEXT, ("a",)))
    one = prev[0].claim_id
    drop = [ModelDrop(one, reason)]
    new = "The fan came and nobody waits for it."
    # a new claim on the same links is not the old one in other words
    got = run([C(new, ("a",))], prev, drops=drop)
    assert got.outcome == "version" and [(c.claim_text, c.carried_from_claim_id) for c in got.claims] == [(new, None)]
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(one, reason)]
    # named as its rewrite, it is stored too, not thrown away as a change of wording
    got = run([C(new, ("a",), carried_from_claim_id=one)], prev, drops=drop)
    assert got.outcome == "version" and [(c.claim_text, c.carried_from_claim_id) for c in got.claims] == [(new, one)]
    # the drop stands on its own: a refused rewrite does not bring the claim back
    got = run([C("short", ("a",), carried_from_claim_id=one)], prev, drops=drop)
    assert got.outcome == "no_valid_claims" and [(d.claim_id, d.reason) for d in got.dropped] == [(one, reason)]


def test_superseded_by_a_claim_on_the_same_links_is_still_only_wording():
    prev = picture(C(TEXT, ("a",)))
    for text in ("The fan is what Juniper still waits for.", "short"):
        got = run([C(text, ("a",), carried_from_claim_id=prev[0].claim_id)], prev, drops=[ModelDrop(prev[0].claim_id, "superseded")])
        assert (got.outcome, got.dropped) == ("nothing_changed", ())


def test_no_new_claim_takes_the_place_of_one_whose_rewrite_was_refused():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    one, two = (c.claim_id for c in prev)
    bad = C("short", ("b",), None, None, one, (two,))
    onto = C("My two needs have become one plan now.", ("a",))
    for order in ([bad, onto], [onto, bad]):
        got = run(order, prev)
        assert (got.outcome, got.dropped, got.refused_carried_by_reason) == ("nothing_changed", (), {})
        assert got.refused_claims_by_reason == {"empty_claim": 1, "duplicate_claim": 1}


def test_two_rewrites_on_the_same_links_do_not_count_as_evidence_decaying():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    one, two = (c.claim_id for c in prev)
    # the first moves onto the second one's links, and the second one's own rewrite is then a duplicate
    got = run([C("The dream was about the fan.", ("b",), carried_from_claim_id=one),
               C("The dream was about a calmer day.", ("b",), carried_from_claim_id=two)], prev)
    assert [c.carried_from_claim_id for c in got.claims] == [one]
    assert [(d.claim_id, d.reason, d.detail) for d in got.dropped] == [(two, "superseded", MERGED)]
    assert (got.refused_claims_by_reason, got.refused_carried_by_reason) == ({"duplicate_claim": 1}, {})


def test_a_claim_that_loses_evidence_cannot_push_out_an_untouched_one():
    prev = picture(C(TEXT, ("a", "b")), C("Orion wants a calmer workshop.", ("b",)))
    half, whole = (c.claim_id for c in prev)
    left = {k: v for k, v in EVENTS.items() if k != "a"}
    got = run(None, prev, events=left)
    assert [c.carried_from_claim_id for c in got.claims] == [whole]
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(half, "evidence_expired")]


def test_that_order_also_holds_for_claims_put_back_after_a_duplicate():
    prev = picture(C("Juniper ordered it at last, I think.", ("mem", "chat")), C(TEXT, ("a", "b")),
                   C("Orion wants a calmer workshop.", ("b",)))
    fan, half, whole = (c.claim_id for c in prev)
    left = {k: v for k, v in EVENTS.items() if k != "a"}
    got = run([C("Juniper chose the quiet fan.", ("mem",), carried_from_claim_id=fan),
               C("The quiet fan was the right one.", ("mem",), carried_from_claim_id=half),
               C("I liked the quiet fan best.", ("mem",), carried_from_claim_id=whole)], prev, events=left)
    assert [c.carried_from_claim_id for c in got.claims] == [fan, whole]
    # the half that lost evidence counts as decay, not as merged
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(half, "evidence_expired")]
    assert got.refused_carried_by_reason == {"duplicate_claim": 1}


def test_a_claim_that_lost_its_concern_cannot_push_out_one_that_waited_for_its_rewrite():
    prev = picture(C(TEXT, ("a",)), C("Orion wants a calmer workshop.", ("b", "mem")),
                   C("The dream was about the fan order.", ("b", "mem"), concern_id="k1"))
    one, whole, lost = (c.claim_id for c in prev)
    got = run([C("The dream was about the fan order.", ("b", "mem"), "k1", None, lost),
               C("I chose the quiet fan.", ("chat",), carried_from_claim_id=one),
               C("I liked the quiet fan best.", ("chat",), carried_from_claim_id=whole)], prev, concerns=())
    assert [c.carried_from_claim_id for c in got.claims] == [one, whole]
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(lost, "superseded")]


def test_a_copied_claim_is_matched_to_the_exact_earlier_one_first():
    prev = picture(C(TEXT, ("a",), concern_id="k1"), C("Orion wants a calmer workshop.", ("a",)))
    lost, plain = (c.claim_id for c in prev)
    got = run([C("I still want a calm workshop to work in.", ("a",)), C("Juniper chose the quiet fan.", ("mem",))], prev, concerns=())
    assert [c.carried_from_claim_id for c in got.claims] == [plain, None]
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(lost, NOT_RETURNED)]


def test_a_second_rewrite_of_one_claim_keeps_the_released_concern_when_it_is_matched_to_another():
    prev = picture(C(TEXT, ("a",), concern_id="k1"), C("Orion wants a calmer workshop.", ("mem", "chat")))
    one, other = (c.claim_id for c in prev)
    got = run([C("The fan and the dream are one plan now.", ("a", "b"), carried_from_claim_id=one),
               C("The quiet fan is the one I wanted.", ("mem", "chat"), carried_from_claim_id=one)], prev, concerns=())
    assert [(c.carried_from_claim_id, c.released_concern_id) for c in got.claims] == [(one, "k1"), (other, "k1")]


def test_a_dropped_claim_written_again_word_for_word_is_dropped():
    prev = picture(C(TEXT, ("a",)))
    one = prev[0].claim_id
    got = run([C(TEXT, ("a",), carried_from_claim_id=one)], prev, drops=[ModelDrop(one, "resolved")])
    assert got.outcome == "no_valid_claims" and [(d.claim_id, d.reason) for d in got.dropped] == [(one, "resolved")]


def test_a_standing_claim_that_no_longer_passes_is_counted_once():
    prev = picture(C("Juniper found the quiet fan in a drawer.", ("a",)), C("Orion wants a calmer workshop.", ("b",)))
    now = {**EVENTS, "a": ev("a", label="Juniper found the quiet fan in a drawer")}  # today its words say the same
    got = run(None, prev, events=now)
    assert got.refused_claims_by_reason == got.refused_carried_by_reason == {"restatement_only": 1}
    assert [(d.claim_id, d.reason) for d in got.dropped] == [(prev[0].claim_id, "superseded")]
