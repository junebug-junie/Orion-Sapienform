"""A lost bet comes back to the belief it tested (orion/curiosity/returned_bets.py, select_priors, finding_bet links)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity import finding_bet as fb
from orion.curiosity import returned_bets as rb
from orion.curiosity.kickoff_prompt import _finding_bet_section
from orion.curiosity.worldview import LIVE_PRIOR_IDS_CYPHER, WorldviewUnavailable, read_snapshot, select_priors, with_head
from orion.world_pulse_read.resonance_strain import StrainNote

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
CLAUSE = {"bet_observable": "SELECT count(*) FROM chat_history_log", "bet_expected": "> 5", "bet_deadline": "3d",
          "bet_stated_p": 0.8, "bet_why": "weekday rhythm"}


def ms(at):
    return int(at.timestamp() * 1000)


def prior(prior_id, confidence=0.9, tested_at=None, times=1):
    return {"prior_id": prior_id, "claim": f"claim {prior_id}", "confidence": confidence, "status": "supported",
            "times_tested": times, "formed_from": "", "last_tested_at": tested_at or ms(NOW - timedelta(days=20))}


def bet(run_id, prior_ids, status="not_happened", p=0.85, settled=NOW - timedelta(days=1), per_prior=None, **kw):
    return {"run_id": run_id, "prior_ids": prior_ids, "observable": "SELECT count(*) FROM chat_history_log",
            "expected_op": ">", "expected_a": 5.0, "expected_b": None, "stated_p": p, "clamped": [], "status": status,
            "observed": 2.0, "settled_at": settled, "per_prior": per_prior, **kw}


def pick(rows, bets, *, strained=None, sample=6, coverage=1, **kw):
    offered, _, _ = select_priors(rows, sample=sample, stale_after=0, coverage_slots=coverage, strained=strained,
                                  bets=rb.belief_bets(bets, NOW), **kw)
    return offered


def returned(offered):
    return [(p.prior_id, p.lost_bet_run_id) for p in offered if p.lost_bet_note]


# many priors nearer 0.5 than the sure ones, so only a returned bet lifts a sure one to the top
FILLER = [prior(f"f{i}", 0.5) for i in range(12)]


# --- naming the belief ---------------------------------------------------------------------------------------
class Graph:
    def __init__(self, props, live=("p.one", "p.two"), live_error=False):
        self.props, self.live, self.live_error, self.asked = props, live, live_error, []

    def query(self, cypher):
        self.asked.append(cypher)
        if cypher == LIVE_PRIOR_IDS_CYPHER:
            if self.live_error:
                raise WorldviewUnavailable("down")
            return [{"prior_id": i} for i in self.live]
        assert "t.bet_prior_ids AS bet_prior_ids" in cypher
        return [self.props]


@pytest.mark.parametrize("written,ids,reason", [
    ("[p.one, p.two]", ("p.one", "p.two"), None),          # how FalkorDB hands a list back
    (["p.one"], ("p.one",), None),
    ("p.two", ("p.two",), None),                           # one bare id
    ('["p.one"]', ("p.one",), None),
    ("[p.one, p.one]", ("p.one",), None),
    ("[p.one, p.gone]", ("p.one",), "not a live belief: p.gone"),
    ("[p.on]", (), "not a live belief: p.on"),             # a shortened id is never completed
    ("[p.one, p.two, p.gone]", (), "more than 2 beliefs named: 3"),
    ("[]", (), None), (None, (), None), ("", (), None),
])
def test_a_named_belief_is_linked_only_on_an_exact_match_and_the_bet_always_stands(written, ids, reason):
    d = fb.read_bet(Graph({**CLAUSE, "bet_prior_ids": written}), "ab12cd34", NOW)
    assert d.placed and d.stated_p == 0.8
    assert (d.prior_ids, d.prior_link_reason) == (ids, reason)


def test_unread_beliefs_cost_the_link_and_not_the_bet():
    d = fb.read_bet(Graph({**CLAUSE, "bet_prior_ids": "[p.one]"}, live_error=True), "ab12cd34", NOW)
    assert d.placed and d.prior_ids == () and d.prior_link_reason == "beliefs_unread"


def test_a_bet_that_names_nothing_asks_the_graph_nothing_more_and_a_link_alone_is_no_bet():
    g = Graph(CLAUSE)
    assert fb.read_bet(g, "ab12cd34", NOW).placed and len(g.asked) == 1
    alone = fb.read_bet(Graph({"bet_prior_ids": "[p.one]"}), "ab12cd34", NOW)
    assert (alone.status, alone.reason, alone.prior_ids) == ("no_bet", "absent", ())


def test_the_prompt_offers_the_field_and_leaves_it_optional():
    text = "\n".join(_finding_bet_section(run_id="ab12cd34"))
    assert "t.bet_prior_ids = [" in text and "Leaving this out is fine" in text
    assert "What it means is yours to decide" in text


# --- coming back ---------------------------------------------------------------------------------------------
def test_a_miss_brings_its_belief_to_the_top_with_the_facts():
    per = [{"kind": "tested", "prior_id": "sure", "before": 0.8, "after": 0.9, "tested_delta": 1}]
    offered = pick(FILLER + [prior("sure")], [bet("aa11", ["sure"], per_prior=per)])
    assert offered[0].prior_id == "sure" and returned(offered) == [("sure", "aa11")]
    text = offered[0].preview()
    assert ("A bet that named this belief missed. bet: curiosity.finding:aa11; "
            "query: [SELECT count(*) FROM chat_history_log]; expected: > 5; observed: 2; stated chance: 85%; "
            "confidence before that run 0.80, after it 0.90") in text
    assert "bets: 0 held, 1 missed" in text
    assert offered[0].confidence == 0.9 and offered[0].status == "supported"   # nothing about the belief moved


@pytest.mark.parametrize("row", [
    bet("aa11", ["sure"], status="happened"),
    bet("aa11", ["sure"], p=0.5),
    bet("aa11", ["sure"], settled=NOW - timedelta(days=7)),
    bet("aa11", ["someone-else"]),
])
def test_held_half_expected_old_or_other_bets_do_not_bring_it_back(row):
    offered = pick(FILLER + [prior("sure")], [row])
    assert returned(offered) == [] and "sure" not in [p.prior_id for p in offered[:5]]


def test_a_test_after_the_grade_clears_it_and_a_later_miss_still_counts():
    tested = prior("sure", tested_at=ms(NOW - timedelta(hours=30)))
    old = bet("aa11", ["sure"], p=0.95, settled=NOW - timedelta(days=3))
    assert returned(pick(FILLER + [tested], [old])) == []
    # The cleared 95% miss must not hide a smaller one graded after the test.
    assert returned(pick(FILLER + [tested], [old, bet("bb22", ["sure"], p=0.6)])) == [("sure", "bb22")]


def test_the_biggest_surprise_goes_first_and_at_most_two_come_back():
    rows = FILLER + [prior(x) for x in ("a", "b", "c")]
    bets = [bet("a1", ["a"], p=0.55), bet("b1", ["b"], p=0.85), bet("c1", ["c"], p=0.7)]
    assert returned(pick(rows, bets)) == [("b", "b1"), ("c", "c1")]


def test_article_challenges_take_the_places_first():
    rows = FILLER + [prior(x) for x in ("a", "b", "x", "y")]
    bets = [bet("a1", ["a"], p=0.98), bet("b1", ["b"], p=0.9)]
    strain = lambda *ids: {i: StrainNote(i, NOW - timedelta(days=2), "r1", "quote", "http://x") for i in ids}  # noqa: E731
    both = pick(rows, bets, strained=strain("x", "y"))
    assert {p.prior_id for p in both if p.strain_note} == {"x", "y"} and returned(both) == []
    one = pick(rows, bets, strained=strain("x"))
    assert [p.prior_id for p in one[:2]] == ["x", "a"] and returned(one) == [("a", "a1")]
    # One belief with both: the article's note, and one place, not two.
    same = pick(rows, bets, strained=strain("a"))
    assert [p.prior_id for p in same[:2]] == ["a", "b"] and same[0].strain_note and not same[0].lost_bet_note


def test_every_listed_belief_shows_its_held_and_lost_bets():
    bets = [bet(f"h{i}", ["f1"], status="happened", settled=NOW - timedelta(days=60)) for i in range(3)]
    offered = pick(FILLER[:4], bets + [bet("m1", ["f1"], p=0.3)])
    lines = {p.prior_id: p.preview() for p in offered}
    assert "bets: 3 held, 1 missed" in lines["f1"] and "bets:" not in lines["f2"]


def test_the_list_is_unchanged_without_bets_and_the_replica_reorder_keeps_the_note():
    rows = FILLER + [prior("sure")]
    kw = dict(sample=6, stale_after=0, coverage_slots=1, rotate_seed="r")
    assert select_priors(rows, **kw) == select_priors(rows, bets=rb.BeliefBets(), **kw)

    class Reader:
        def query(self, cypher):
            return rows if "p.claim AS claim" in cypher and "LIMIT 2000" in cypher else []

    view = read_snapshot(Reader(), sample=6, stale_after=0, coverage_slots=1, rotate_seed="r",
                         bets=rb.belief_bets([bet("aa11", ["sure"])], NOW))
    again = with_head(view, ["f3"], sample=6, stale_after=0, rotate_seed="r", coverage_slots=1)
    assert returned(view.live_priors) == returned(again.live_priors) == [("sure", "aa11")]
    assert again.live_priors[1].prior_id == "f3"


# --- did it work? --------------------------------------------------------------------------------------------
def lost(i, retested=None, status="not_happened", returned=True):
    """One graded bet on belief b<i>, and the outcome row of the run that tested it (before, after), if one did."""
    settled = NOW - timedelta(days=30) + timedelta(hours=i)
    row = {"run_id": f"r{i:04.1f}", "prior_ids": [f"b{i}"], "status": status, "settled_at": settled,
           "returned_at": settled + timedelta(hours=2) if returned else None}
    out = [] if retested is None else [{"run_id": f"t{i:04.1f}", "completed_at": settled + timedelta(days=2), "per_prior": [
        {"kind": "tested", "prior_id": f"b{i}", "before": retested[0], "after": retested[1]}]}]
    return row, out


def judged(cases, now=NOW):
    return rb.judge_returns([r for r, _ in cases], [o for _, os in cases for o in os], now)


@pytest.mark.parametrize("n,word", [(10, "works"), (7, "works"), (6, "unclear"), (5, "unclear"), (4, "adds_nothing"),
                                    (0, "adds_nothing")])
def test_the_word_is_fixed_by_how_many_of_ten_were_tested_again(n, word):
    v = judged([lost(i, (0.8, 0.6) if i < n else None) for i in range(10)])
    assert (v["verdict"], v["missed_retested"], v["lowered"], v["raised"]) == (word, n, n, 0)


def test_nine_returns_or_one_still_open_is_no_answer_yet():
    assert judged([lost(i, (0.8, 0.6)) for i in range(9)])["verdict"] is None
    ten = [lost(i, (0.8, 0.6)) for i in range(9)] + [lost(9)]
    during = ten[9][0]["settled_at"] + timedelta(days=6)
    assert judged(ten, during) == {"returned": 10, "finished": 9, "verdict": None}
    assert judged(ten, during + timedelta(days=2))["verdict"] == "works"


def test_only_the_first_ten_to_return_are_read_and_only_real_retests_count():
    cases = [lost(i) for i in range(10)] + [lost(i, (0.8, 0.6)) for i in range(10, 20)]
    assert judged(cases)["missed_retested"] == 0
    row, (out,) = lost(0, (0.8, 0.6))
    for change in ({"completed_at": row["settled_at"] + timedelta(hours=1)},     # tested before it came back
                   {"completed_at": row["settled_at"] + timedelta(days=8)},      # after it had expired
                   {"run_id": row["run_id"]},                                    # the run that placed the bet
                   {"per_prior": [{**out["per_prior"][0], "kind": "formed"}]}):
        assert judged([(row, [{**out, **change}])] + [lost(i) for i in range(1, 10)])["missed_retested"] == 0, change


def test_held_bets_are_the_comparison_over_the_same_weeks():
    held = [lost(i, (0.8, 0.9) if i == 3.5 else None, status="happened", returned=False) for i in (2.5, 3.5, 4.5)]
    v = judged([lost(i, (0.8, 0.9)) for i in range(10)] + held + [lost(500, status="happened", returned=False)])
    assert (v["held_read"], v["held_retested"]) == (3, 1)
    text = rb.verdict_summary(v, 12, 20)
    assert text.startswith("showing a lost bet beside its belief works: 10 of 10 tested again within 7 days")
    assert "held bets 1 of 3" in text and "12 of 20 new bets named a belief" in text and "lowered it" not in text
    down = judged([lost(i, (0.8, 0.6)) for i in range(10)])
    assert "Every retest that moved a belief lowered it (10)." in rb.verdict_summary(down, 1, 1)
    assert len(rb.verdict_summary(down, 100, 200)) <= 300
