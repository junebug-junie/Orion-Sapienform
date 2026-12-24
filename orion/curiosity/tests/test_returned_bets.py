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
            "observed": 2.0, "settled_at": settled, "per_prior": per_prior, "returned_run_id": None, **kw}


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


def test_every_miss_gets_one_turn_before_any_repeats():
    """Orion's rule. Run after run, with nothing retested: each miss is shown once, then the biggest surprises again."""
    chances = {"a": 0.95, "b": 0.9, "c": 0.8, "d": 0.6, "e": 0.55}
    bets, seen = {k: bet(f"{k}1", [k], p=p) for k, p in chances.items()}, []
    for run in range(4):
        shown = returned(pick(FILLER + [prior(k) for k in chances], list(bets.values())))
        seen.append("".join(k for k, _ in shown))
        for k, _ in shown:
            bets[k]["returned_run_id"] = bets[k]["returned_run_id"] or f"run{run}"
    assert seen == ["ab", "cd", "ea", "ab"]
    # Two misses on one belief: the one not shown yet, though it surprised less.
    two = [bet("aa11", ["sure"], p=0.95, returned_run_id="r"), bet("bb22", ["sure"], p=0.6)]
    assert returned(pick(FILLER + [prior("sure")], two)) == [("sure", "bb22")]


def test_article_challenges_take_the_places_first():
    rows = FILLER + [prior(x) for x in ("a", "b", "x", "y")]
    bets = [bet("a1", ["a"], p=0.98), bet("b1", ["b"], p=0.9)]
    strain = lambda *ids: {i: StrainNote(i, NOW - timedelta(days=2), "r1", "quote", "http://x") for i in ids}  # noqa: E731
    both = pick(rows, bets, strained=strain("x", "y"))
    assert {p.prior_id for p in both if p.strain_note} == {"x", "y"} and returned(both) == []
    one = pick(rows, bets, strained=strain("x"))
    assert [p.prior_id for p in one[:2]] == ["x", "a"] and returned(one) == [("a", "a1")]
    # A lost bet lengthens the list; it pushes no other belief off it. An article challenge takes a place, as before.
    assert len(one) == 7 and len(both) == 6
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
    picks = ["f1", "f2", "f3", "f4", "f5"]     # as many as the ordered places: none is cut by the returned belief
    full = with_head(view, picks, sample=6, stale_after=0, rotate_seed="r", coverage_slots=1)
    assert [p.prior_id for p in full.live_priors[:6]] == ["sure", *picks]


# --- did it work? --------------------------------------------------------------------------------------------
def lost(i, retested=None, status="not_happened", shown_after=timedelta(hours=2), tested_after=timedelta(days=2)):
    """One graded bet on belief b<i>, shown to run s<i>, and the run t<i> that tested it (before, after), if one did."""
    settled = NOW - timedelta(days=30) + timedelta(hours=i)
    came_back = status == "not_happened" and shown_after is not None
    row = {"run_id": f"r{i:04.1f}", "prior_ids": [f"b{i}"], "status": status, "settled_at": settled, "stated_p": 0.8,
           "returned_at": settled + shown_after if came_back else None, "returned_run_id": f"s{i}" if came_back else None,
           "returned_prior_ids": [f"b{i}"] if came_back else None}
    out = [{"run_id": f"s{i}", "completed_at": settled + shown_after + timedelta(hours=1), "per_prior": []}] if came_back else []
    if retested is not None:
        out.append({"run_id": f"t{i}", "completed_at": settled + tested_after, "per_prior": [
            {"kind": "tested", "prior_id": f"b{i}", "before": retested[0], "after": retested[1]}]})
    return row, out


def judged(cases, now=NOW):
    return rb.judge_returns([r for r, _ in cases], [o for _, os in cases for o in os], now)


def held_bets(n, retested):
    return [lost(1 + i / 10, (0.8, 0.9) if i <= retested else None, status="happened") for i in range(1, n + 1)]


@pytest.mark.parametrize("n,held,held_retested,word", [
    (10, 50, 4, "works"), (5, 50, 4, "works"),
    (4, 50, 4, "unclear"), (4, 50, 0, "unclear"),   # beats the held bets, but lost bets come back more with no note too
    (2, 50, 4, "unclear"), (1, 50, 0, "adds_nothing"), (0, 50, 4, "adds_nothing"),
    (5, 50, 25, "adds_nothing"), (7, 50, 25, "unclear"),   # held bets were retested just as often: the note did nothing
    (10, 0, 0, "unclear"), (0, 0, 0, "adds_nothing"),       # nothing to compare with can never read "works"
])
def test_the_word_comes_from_the_held_bets_of_the_same_weeks(n, held, held_retested, word):
    v = judged([lost(i, (0.8, 0.6) if i < n else None) for i in range(10)] + held_bets(held, held_retested))
    assert (v["held_read"], v["held_retested"]) == (held, held_retested)
    assert (v["verdict"], v["missed_retested"], v["lowered"], v["raised"]) == (word, n, n, 0)


def test_the_luck_number_matches_fishers_exact_test():
    assert rb._by_luck(3, 4, 1, 4) == pytest.approx(17 / 70) and rb._by_luck(0, 10, 0, 0) == 1.0


def test_there_is_no_answer_before_ten_or_before_their_seven_days_are_over():
    assert judged([lost(i, (0.8, 0.6)) for i in range(9)])["verdict"] is None
    # All ten tested within two days. The held bets of the same weeks still need their full 7 days.
    ten = [lost(i, (0.8, 0.6)) for i in range(10)]
    last = ten[9][0]["settled_at"]
    assert judged(ten, last + timedelta(days=7)) == {"returned": 10, "never_shown": 0, "verdict": None}
    assert judged(ten, last + timedelta(days=7, minutes=1))["verdict"] == "unclear"


def test_too_few_returns_get_an_interim_answer_60_days_after_the_first():
    """Orion's question: a note that rarely comes back must not sit unjudged for ever."""
    after = lost(0)[0]["returned_at"] + timedelta(days=60)
    before = after - timedelta(minutes=1)
    assert judged([lost(0, (0.8, 0.6))], before)["verdict"] is None
    v = judged([lost(0, (0.8, 0.6)), lost(1)], after)
    assert (v["verdict"], v["returned"], v["missed_retested"]) == ("too_few", 2, 1)
    assert "too few to judge yet. 1 of 2" in rb.verdict_summary(v, {"placed": 80, "named": 5, "linked": 5})
    assert judged([], after)["verdict"] is None and judged([lost(0, shown_after=None)], after)["verdict"] is None


def test_only_the_first_ten_to_return_are_read():
    assert judged([lost(i) for i in range(10)] + [lost(i, (0.8, 0.6)) for i in range(10, 20)])["missed_retested"] == 0


def test_a_miss_first_shown_late_or_to_a_run_that_never_finished_is_no_fair_try():
    ten = [lost(i, (0.8, 0.6)) for i in range(9)]
    assert judged(ten + [lost(9, shown_after=timedelta(days=6))])["returned"] == 9
    row, _ = lost(9)
    assert judged(ten + [(row, [])])["returned"] == 9
    never = [lost(20 + i, shown_after=None) for i in range(3)]
    assert judged(ten + never)["never_shown"] == 3


def test_only_a_retest_of_a_shown_belief_by_a_run_that_could_see_it_counts():
    row, (shown, tested) = lost(0, (0.8, 0.6))
    rest = [lost(i) for i in range(1, 10)]
    entry = tested["per_prior"][0]
    count = lambda r, outs: judged([(r, outs)] + rest)["missed_retested"]  # noqa: E731
    assert count(row, [shown, tested]) == 1
    assert count(row, [{**shown, "per_prior": [entry]}]) == 1                                  # the run it was shown to
    under_way = {**tested, "completed_at": shown["completed_at"] - timedelta(minutes=30)}      # began before the note did
    assert count(row, [shown, under_way]) == 0
    assert count(row, [shown, {**tested, "completed_at": row["settled_at"] + timedelta(days=8)}]) == 0
    assert count(row, [shown, {**tested, "per_prior": [{**entry, "kind": "formed"}]}]) == 0
    assert count({**row, "prior_ids": ["b0", "other"], "returned_prior_ids": ["other"]}, [shown, tested]) == 0


def test_held_bets_are_the_comparison_over_the_same_weeks():
    held = [lost(i, (0.8, 0.9) if i == 3.5 else None, status="happened") for i in (2.5, 3.5, 4.5)]
    v = judged([lost(i, (0.8, 0.9)) for i in range(10)] + held + [lost(500, status="happened")])
    assert (v["held_read"], v["held_retested"]) == (3, 1)
    naming = {"placed": 20, "named": 14, "linked": 12}
    text = rb.verdict_summary(v, naming)
    assert text == ("lost bet notes: they work. 10 of 10 tested again in 7 days, held bets 1 of 3; 0 never shown. "
                    "12 of the last 20 bets named a live belief.")


def test_the_warning_sign_survives_the_cut_of_orions_now():
    from orion.schemas.temporal_self import NOW_LABEL_MAX

    v = judged([lost(i, (0.8, 0.6)) for i in range(10)])
    text = "experiment result: " + rb.verdict_summary({**v, "verdict": "adds_nothing", "held_read": 100, "held_retested": 100,
                                                       "never_shown": 100},
                                                      {"placed": 100, "named": 100, "linked": 100})
    assert "Every retest that moved a belief lowered it (10)." in text[:NOW_LABEL_MAX - 1] and "100 never shown" in text
