from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.misses import Miss, answer_rows, big, miss_lines, records, set_aside, waiting
from orion.expecting.score import WAKE_LINE, wake_line
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import build_prompt, parse_reply

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
TEXT = "The kite is still on the roof and nobody has asked for it."


def result(name, weight, *, root="uc_1", family="juniper_message", stated=0.8, usual=0.5, n=28, happened=False, hours=1, word="much more"):
    return dict(expectation_id=name, family=family, root_claim_ids=[root], item_text="Juniper asks about the kite within 3 hours", word=word, usual=usual, usual_n=n,
                stated=stated, why="She said so. More likely.", result="happened" if happened else "did_not_happen", weight=weight,
                settled_at=NOW - hours * HOUR, event_id=None)


def shown(name="exp_a", *, record=-0.9, times=1, **kw):
    got, = waiting({"uc_1": "uc_1"}, [result(name, record, **kw)], [], line=WAKE_LINE, now=NOW)
    return Miss.read(json.loads(json.dumps({**got.plain(), "shown_count": times})))


def test_a_claim_comes_back_when_its_unanswered_losses_add_up():
    roots = {"uc_now": "uc_1"}
    small = [result("exp_a", -0.22), result("exp_b", -0.22, hours=5)]
    assert waiting(roots, small[:1], [], line=WAKE_LINE, now=NOW) == []
    both = waiting(roots, small, [], line=WAKE_LINE, now=NOW)
    assert {m.expectation_id for m in both} == {"exp_a", "exp_b"} and {m.claim_id for m in both} == {"uc_now"}
    answer = dict(expectation_id="exp_a", root_claim_id="uc_1", answer="bad_luck", shown_count=1)
    assert waiting(roots, small, [answer], line=WAKE_LINE, now=NOW) == [], "an answered loss is not counted again"
    seen = waiting(roots, small, [{**answer, "answer": "not_answered"}], line=WAKE_LINE, now=NOW)
    assert {m.expectation_id: m.shown_count for m in seen} == {"exp_a": 2, "exp_b": 1}
    assert waiting(roots, small, [{**answer, "answer": "not_answered", "shown_count": 2}], line=WAKE_LINE, now=NOW) == []


def test_a_thin_rate_an_unknown_and_another_claims_miss_bring_nothing_back():
    rows = [result("exp_thin", -0.9, n=9), {**result("exp_unknown", None), "result": "unknown"}, result("exp_other", -0.9, root="uc_2")]
    assert waiting({"uc_1": "uc_1"}, rows, [], line=WAKE_LINE, now=NOW) == [] and records(rows) == {"uc_2": -0.9}


def test_a_miss_orion_explained_leaves_the_record_once_for_each_kind_of_thing():
    """Orion, 2026-12-25: a claim could be put out for misses they had already answered."""
    rows = [result("exp_a", -1.2, hours=9), result("exp_b", -1.2, hours=6), result("exp_c", -1.2, hours=3, family="promise"), result("exp_d", -0.9)]
    said = lambda **by: [dict(expectation_id=f"exp_{k}", root_claim_id="uc_1", answer=v, shown_count=1) for k, v in by.items()]  # noqa: E731
    left = lambda answers: records(rows, set_aside(rows, answers))["uc_1"]  # noqa: E731
    assert left([]) == pytest.approx(-4.5)
    assert left(said(a="bad_luck", b="bad_luck")) == pytest.approx(-4.5), "bad luck stays on the record"
    assert left(said(a="wrong_link", c="disputed")) == pytest.approx(-2.1), "two kinds of thing"
    assert left(said(a="wrong_link", b="disputed")) == pytest.approx(-3.3), "the same excuse for the same kind of thing counts once"
    miss, = waiting({"uc_1": "uc_1"}, rows, said(a="wrong_link", b="bad_luck", c="disputed"), line=WAKE_LINE, now=NOW)
    assert (miss.expectation_id, miss.aside, miss.counted, miss.record, miss.lost) == ("exp_d", 2, 2, -2.1, False)
    assert "Taken off the record, because of my answer: 2." in miss_lines("M1", "P1", miss, None)


def test_the_more_activated_orion_is_the_more_the_surprise_counts_against_the_waiting():
    odd, old = result("exp_odd", -1.5, stated=0.95, hours=1), result("exp_old", -0.9, stated=0.8, hours=30)
    order = {a: [m.expectation_id for m in waiting({"uc_1": "uc_1"}, [odd, old], [], line=wake_line(a), now=NOW)] for a in (0.0, 1.0)}
    assert order == {0.0: ["exp_old", "exp_odd"], 1.0: ["exp_odd", "exp_old"]}


def test_only_a_big_miss_may_start_a_run_and_the_line_moves_with_activation():
    misses = waiting({"uc_1": "uc_1", "uc_2": "uc_1"}, [result("exp_a", -0.9, stated=0.7)], [], line=WAKE_LINE, now=NOW)  # chance 0.3
    assert len(misses) == 2 and big(misses, wake_line(0.0)) == []
    assert [m.expectation_id for m in big(misses, wake_line(1.0))] == ["exp_a"], "one run for one guess, however many claims it names"


@pytest.mark.parametrize("said, record, rewritten, dropped, answer", [
    (("changed", "It was about the string."), -0.9, True, False, "changed"),
    (("changed", "It was about the string."), -0.9, False, False, "not_answered"),  # said, and no linked claim was stored
    (("dropped", "Gone."), -0.9, False, True, "dropped"),
    (("dropped", "Gone."), -0.9, False, False, "not_answered"),
    (("wrong_link", "It never said when."), -0.9, False, False, "wrong_link"),
    (("disputed", "Hub was still down."), -0.9, False, False, "disputed"),
    (("wrong_link", ""), -0.9, False, False, "not_answered"),
    (("bad_luck", "She was out."), -2.99, False, False, "bad_luck"),
    (("bad_luck", "She was out."), -3.0, False, False, "not_answered"),
    (("bad_luck", "She was out."), -0.9, True, False, "changed"),  # what was stored decides
    (None, -0.9, False, False, "not_answered"),
])
def test_an_answer_is_what_was_stored(said, record, rewritten, dropped, answer):
    miss = shown(record=record)
    row, = answer_rows("run", [miss], {("exp_a", "uc_1"): said} if said else {}, rewritten={"uc_1": "uc_new"} if rewritten else {},
                       dropped={"uc_1": "resolved"} if dropped else {}, wake_line=0.25, at=NOW)
    assert (row.answer, row.new_claim_id) == (answer, "uc_new" if rewritten else None)
    assert (row.record_before, row.shown_count, row.wake_line) == (record, 1, 0.25)
    if said and answer == "not_answered":
        assert row.reason, "the refusal is written down"


def picture_prompt(misses, **claim_kw):
    cite = UnderstandingCitationV1(event_id="ev-a", source_kind="prime_thought", occurred_at=NOW - HOUR, label="the kite again")
    claim = UnderstandingClaimV1(claim_id="uc_1", claim_text=TEXT, citations=[cite], **claim_kw)
    return build_prompt([], as_of=NOW, previous=[claim], misses=misses, standing={"ev-a": "the kite again"})


def test_a_miss_is_shown_with_its_record_and_what_came_true():
    good = result("exp_g", 0.3, happened=True, hours=9)
    miss, = waiting({"uc_1": "uc_1"}, [result("exp_a", -0.9), good, result("exp_t", -0.5, n=5)], [], line=WAKE_LINE, now=NOW)
    text = miss_lines("M1", "P1", miss, "E4")
    for words in ("usually happens 50 times in 100, counted on 28 cases", "I made it 80", "It did not happen. This result is E4", "She said so.",
                  "2 guesses counted, 1 did better", "record -0.60", "Not counted, because their usual rate rests on too few cases: 1", "Came true from P1"):
        assert words in text
    assert "only \"changed\" or \"dropped\"" not in text and "only \"changed\" or \"dropped\"" in miss_lines("M1", "P1", shown(record=-3.2), None)
    assert "Guesses that went wrong:\nM1 (from P1)" in picture_prompt([miss]).prompt
    assert "Guesses that went wrong" not in picture_prompt([]).prompt and '"answers"' not in picture_prompt([]).prompt


def test_answers_are_read_and_a_drop_by_answer_leaves_the_picture():
    inputs = picture_prompt([shown()])
    keep = parse_reply(json.dumps({"answers": [{"miss": "M1", "why": "She was out.", "answer": "bad luck"}], "nothing_changed": True}), inputs)
    assert keep.candidates is None and keep.answers == {("exp_a", "uc_1"): ("bad_luck", "She was out.")}
    alone = parse_reply(json.dumps({"answers": [{"miss": "M1", "why": "She was out.", "answer": "wrong_link"}]}), inputs)
    assert [c.carried_from_claim_id for c in alone.candidates] == ["uc_1"], "an answer alone keeps the claim"
    drop = parse_reply(json.dumps({"answers": [{"miss": "M1", "why": "The kite is down.", "answer": "dropped"}]}), inputs)
    assert drop.candidates == () and [(d.claim_id, d.reason) for d in drop.drops] == [("uc_1", "contradicted")] and "The kite is down." in drop.drops[0].detail
    bad = parse_reply(json.dumps({"answers": [{"miss": "M7", "answer": "bad_luck"}, {"miss": "M1", "answer": "maybe"}], "keep": ["P1"]}), inputs)
    assert bad.answers == {} and bad.unread == 2


def two_claims(misses, **first_kw):
    cite = UnderstandingCitationV1(event_id="ev-a", source_kind="prime_thought", occurred_at=NOW - HOUR, label="the kite again")
    previous = [UnderstandingClaimV1(claim_id="uc_1", claim_text=TEXT, citations=[cite], **first_kw),
                UnderstandingClaimV1(claim_id="uc_2", claim_text="The workshop is quiet this week.", citations=[cite])]
    return build_prompt([GatheredEvent("ev-b", "prime_thought", "prime", NOW - HOUR, "a string was found")], as_of=NOW, previous=previous,
                        misses=misses, standing={"ev-a": "the kite again"})


@pytest.mark.parametrize("empty", [{}, {"keep": [], "claims": [], "dropped": []}])
def test_a_reply_that_only_answers_what_it_was_asked_empties_nothing(empty):
    def after(answer):
        got = parse_reply(json.dumps({**empty, "answers": [{"miss": "M1", "why": "She was out.", "answer": answer}]}), two_claims([shown()]))
        return [c.carried_from_claim_id for c in got.candidates]
    assert after("bad_luck") == ["uc_1", "uc_2"] and after("dropped") == ["uc_2"]
    late = two_claims([], expects="She asks.", expect_by=NOW - HOUR)
    moved = parse_reply(json.dumps({**empty, "new_times": [{"claim": "P1", "within_hours": 24}]}), late)
    assert [(c.carried_from_claim_id, c.expect_by) for c in moved.candidates] == [("uc_1", NOW + 24 * HOUR), ("uc_2", None)]


def test_a_new_time_also_reaches_the_claim_when_it_is_written_out_again_with_a_new_event():
    late = two_claims([], expects="She asks.", expect_by=NOW - HOUR)
    new = next(handle for handle, event in late.events.items() if event == "ev-b")
    got = parse_reply(json.dumps({"keep": ["P2"], "claims": [{"text": TEXT, "evidence": [new]}], "new_times": [{"claim": "P1", "within_hours": 24}]}), late)
    first = next(c for c in got.candidates if c.carried_from_claim_id == "uc_1")
    assert "ev-b" in first.event_ids and first.expect_by == NOW + 24 * HOUR


def test_a_claim_whose_time_is_up_is_asked_about_and_can_get_a_new_time():
    late = picture_prompt([], expects="Juniper asks for it.", expect_by=NOW - HOUR)
    assert "Time is up:\nP1 expected: Juniper asks for it. The time for it passed 60 min ago." in late.prompt and late.due == {"uc_1"}
    moved = parse_reply(json.dumps({"new_times": [{"claim": "P1", "within_hours": 200}]}), late)
    assert moved.candidates[0].expect_by == NOW + 72 * HOUR, "never more than 72 hours"
    left = parse_reply(json.dumps({"claims": [{"text": "The other kite flew well today.", "evidence": ["E1"]}]}), late)
    assert "uc_1" in [c.carried_from_claim_id for c in left.candidates], "a claim it says nothing about stands, so it can be asked again"
    early = picture_prompt([], expects="Juniper asks for it.", expect_by=NOW + HOUR)
    assert "Time is up" not in early.prompt and "Expects: Juniper asks for it. (within 1 h" in early.prompt
    copied = parse_reply(json.dumps({"claims": [{"text": TEXT, "evidence": ["E1"], "expects": "She asks later.", "within_hours": 72}]}), early)
    assert copied.candidates[0].expect_by == NOW + HOUR, "a time that has not passed cannot be put off"
    ahead = parse_reply(json.dumps({"claims": [{"text": TEXT, "evidence": ["E1"], "expects": "She asks for it.", "within_hours": "24 hours",
                                               "ends_when": "It is down."}]}), picture_prompt([]))
    got = ahead.candidates[0]
    assert (got.expects, got.expect_by, got.ends_when) == ("She asks for it.", NOW + 24 * HOUR, "It is down.")
