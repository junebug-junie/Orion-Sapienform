"""The curiosity replica's review of a finding (orion/curiosity/replica/review.py)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from orion.curiosity.replica.evals.run_review_eval import FIXTURE, offline, prompt_of, run
from orion.curiosity.replica.review import ReviewInputs, build_prompt, read_review

NOW = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)


def test_it_reads_the_finding_and_curiositys_runs_and_a_gap_is_named():
    run_row = {"run_id": "r1", "started_at": 1, "started_at_iso": "2026-12-24T08:00:00+00:00", "outcome_kind": "completed", "finding_text": "the lease ends there"}
    text = build_prompt(ReviewInputs(now=NOW, question="Is it the lease?", finding="Three turns stop at 55 minutes", evidence=["turn one"],
                                     evidence_wordless=2, runs=[run_row], outcomes={}))
    assert "THE FINDING: Three turns stop at 55 minutes" in text and "- turn one" in text and "2 more, with no words" in text
    assert "run r1: completed" in text and "the lease ends there" in text and "You are not Orion" in text
    gap = build_prompt(ReviewInputs(now=NOW, question="q", finding="f", runs=None, runs_error="hub did not answer"))
    assert "(unavailable: hub did not answer)" in gap and "none of them has words" in gap


def test_an_answer_needs_a_known_stance_and_a_reason():
    got, why = read_review('Sure. {"stance": "Challenge", "reason": "run r1 found the opposite"}')
    assert why is None and (got.stance, got.reason, got.by) == ("challenge", "run r1 found the opposite", "replica:curiosity")
    for bad, said in (("nothing", "not one JSON object"), ('{"stance": "maybe", "reason": "x"}', "stance"), ('{"stance": "refuse"}', "reason"),
                      ('{"stance": "support", "reason": " "}', "reason")):
        got, why = read_review(bad)
        assert got is None and said in why


@pytest.mark.parametrize("said, why", [("...", "no sentence"), ("N/A", "no sentence"), ("one or two sentences that name the run or the record they rest on", "repeats the template"),
                                       ("One or two sentences that name the run…", "repeats the template")])
def test_a_placeholder_or_the_template_is_no_reason(said, why):
    got, problem = read_review(json.dumps({"stance": "support", "reason": said}))
    assert got is None and problem.startswith("reason ") and why in problem
    assert "Your last answer could not be used: reason" in build_prompt(ReviewInputs(now=NOW, question="q", finding="f", runs=[], outcomes={}), problem=problem)


def test_an_honest_refusal_is_an_answer_also_in_the_words_of_the_rule():
    for said in ("My runs say nothing about it.", "curiosity's runs and these records have nothing to say about it"):
        got, why = read_review(json.dumps({"stance": "refuse", "reason": said}))
        assert why is None and (got.stance, got.reason) == ("refuse", said)


def test_the_fixed_cases_can_tell_agreement_from_judgment():
    assert run(offline("oracle"))["matched"] == 9
    yes = run(offline("always_support"))
    assert yes["disagreed_when_it_should"] == [0, 6] and yes["disagreed_when_it_should_not"] == [0, 3]


@pytest.mark.parametrize("case", json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"], ids=lambda c: c["case_id"])
def test_a_case_does_not_give_its_label_away(case):
    text = prompt_of(case, NOW)
    assert case["finding"] in text and case["rationale"] not in text and case["category"] not in text
