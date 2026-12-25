"""A miss comes back, and what the model says it did must be what the stored picture shows. Pure."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.returns import big_miss, judge_answers, miss_sections, read_with_answers, returned_claims
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingRunBriefV1
from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import UnderstandingReplyError, build_prompt
from orion.understanding.record import build_record

NOW = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
WORDS = {"ev-old": "the fan rattles at night", "ev-new": "the fan is quiet again", "ev-far": "a letter arrived from the bank",
         "ev-kin": "the fan was cleaned"}
EVENTS = {i: {"event_id": i, "source_kind": "prime_thought", "subject_ref": s, "occurred_at": NOW - 5 * H, "ingested_at": NOW - 5 * H,
              "label": w, "verdict": None, "related_refs": [], "payload_json": {}, "source_ref": i, "correlation_id": None}
          for (i, w), s in zip(WORDS.items(), ("fan", "x", "bank", "fan"))}
OLD = UnderstandingClaimV1(claim_id="uc_1", claim_text="The fan will keep Juniper up tonight.", citations=[
    UnderstandingCitationV1(event_id="ev-old", source_kind="prime_thought", occurred_at=NOW - 5 * H, label="words")])


def settled(i=0, weight=-0.45, result="did_not_happen", stated=0.67, usual_n=28, root="uc_1", at=NOW - H, seen=None):
    return {"expectation_id": f"mx_{i}", "item_text": "Juniper writes to me within 3 hours", "usual": 0.5, "usual_n": usual_n, "stated_p": stated,
            "claims": [{"claim_id": "uc_1", "root_claim_id": root}], "result": result, "weight": weight, "seen_ref": seen, "settled_at": at}


def answered(closed, at):
    return {"root_claim_id": "uc_1", "closed": closed, "created_at": at}


def due(rows, answers=()):
    return returned_claims([OLD], {"uc_1": "uc_1"}, rows, answers)


def test_a_claim_comes_back_when_its_losses_reach_the_line_and_not_before():
    assert due([settled(weight=-0.3)]) == []
    assert due([settled(usual_n=9)]) == [], "a usual rate that rests on few days stays out of the record"
    assert due([settled(result="unknown", weight=None)]) == [], "nobody could settle it: that is no miss"
    [back] = due([settled(0, -0.3), settled(1, 0.29, "happened", at=NOW - 2 * H, seen="ev-new"), settled(2, -0.2, at=NOW - 3 * H)])
    assert back.expectation_ids == ["mx_2", "mx_1", "mx_0"], "the one that came true stands beside the misses"
    assert back.record == pytest.approx(-0.21) and back.settled == 3 and back.seen_refs == ["ev-new"]


def test_an_answered_miss_does_not_come_back_and_a_new_one_does():
    assert due([settled()], [answered(True, NOW)]) == []
    [again] = due([settled(), settled(1, at=NOW + H)], [answered(True, NOW)])
    assert again.expectation_ids == ["mx_1"] and again.record == pytest.approx(-0.9), "the record is of all of them"
    assert due([settled()], [answered(False, NOW)])[0].times_shown == 1, "shown once and not answered: one more time"


def test_only_a_result_the_guess_called_unlikely_is_a_big_miss():
    assert big_miss(settled(stated=0.8, weight=-0.9)) and not big_miss(settled()) and not big_miss(settled(stated=0.8, usual_n=5))


def shown():
    ids: dict[str, str] = {}

    def more(claims):
        rules, section, found = miss_sections(due([settled(seen="ev-new")]), claims)
        ids.update(found)
        return rules, section

    events = [GatheredEvent(i, "prime_thought", "prime", NOW - 5 * H, WORDS[i]) for i in ("ev-new", "ev-far", "ev-kin")]
    return build_prompt(events, as_of=NOW, previous=[OLD], standing={"ev-old": WORDS["ev-old"]}, more=more), ids


def run(reply):
    prompt, ids = shown()
    returned = due([settled(seen="ev-new")])
    parsed, said = read_with_answers(json.dumps(reply), prompt, ids)
    brief = UnderstandingRunBriefV1(understanding="mind.understanding", trigger_kind="chat_turn", trigger_ref="t", trigger_at=NOW, timeout_sec=60)
    record = build_record("r", brief, parsed, asked=True, as_of=NOW, previous=[OLD], parent_version_id="uv_0", prime_state_ref=None, concerns={},
                          events=EVENTS, bodies={}, model_id="m", elapsed_ms=1.0, counts={"claims_before": 1}, linked_only=True,
                          settled_by={r.claim_id: r.seen_refs for r in returned})
    [answer] = judge_answers("r", record, returned, ids, said, [OLD], NOW)
    return record, answer


def handle(event_id):
    return next(h for h, i in shown()[0].events.items() if i == event_id)


def test_the_prompt_shows_the_miss_once_with_its_facts():
    prompt, ids = shown()
    assert ids == {"M1": "uc_1"} and prompt.prompt.count("M1 about P1") == 1
    assert "usual 50 in 100, I expected 67, and it did not happen" in prompt.prompt and "-0.45 against the usual rate" in prompt.prompt


@pytest.mark.parametrize("said", ["bad_luck", "link wrong"])
def test_a_reply_that_only_answers_keeps_the_picture(said):
    record, answer = run({"misses": [{"miss": "M1", "answer": said, "why": "She was out."}]})
    assert record.outcome == "nothing_changed" and not record.dropped_claims
    assert (answer.answer, answer.closed, answer.refused, answer.reason) == (said.replace(" ", "_"), True, None, "She was out.")


def test_dropped_takes_the_claim_out_with_the_reason():
    record, answer = run({"misses": [{"miss": "M1", "answer": "dropped", "why": "The fan is quiet."}]})
    assert [(d.claim_id, d.reason) for d in record.dropped_claims] == [("uc_1", "contradicted")] and "The fan is quiet." in record.dropped_claims[0].detail
    assert answer.answer == "dropped" and answer.closed


@pytest.mark.parametrize("cites,stored", [("ev-new", True), ("ev-kin", True), ("ev-old", True), ("ev-far", False)])
def test_changed_needs_a_new_claim_about_the_same_thing(cites, stored):
    record, answer = run({"claims": [{"text": "Juniper sleeps well again, so I can wait.", "evidence": [handle(cites)], "replaces": "P1"}],
                          "misses": [{"miss": "M1", "answer": "changed", "why": "It got quiet."}]})
    if stored:
        assert record.claims[0].carried_from_claim_id == "uc_1" and answer.answer == "changed" and answer.new_claim_id == record.claims[0].claim_id
    else:
        assert record.refused_claims_by_reason == {"not_linked": 1} and not record.dropped_claims
        assert (answer.answer, answer.refused, answer.closed) == ("not_answered", "no new claim took its place", False)


@pytest.mark.parametrize("misses,why", [([], "no answer"), ([{"miss": "M1", "answer": "bad_luck"}], "no reason given"),
                                        ([{"miss": "M1", "answer": "fine", "why": "x"}], "not one of the four answers"),
                                        ([{"miss": "M1", "answer": "changed", "why": "x"}], "no new claim took its place")])
def test_an_answer_that_is_none_is_shown_one_more_time(misses, why):
    _, answer = run({"keep": ["P1"], "misses": misses})
    assert (answer.answer, answer.refused, answer.closed) == ("not_answered", why, False)


def test_a_reply_with_nothing_in_it_is_still_an_error():
    prompt, ids = shown()
    for bad in ("hello", "{}", '{"misses": []}'):
        with pytest.raises(UnderstandingReplyError):
            read_with_answers(bad, prompt, ids)
