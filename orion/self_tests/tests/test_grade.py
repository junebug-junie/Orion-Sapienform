"""The grading, on made-up sets whose right answer is known (acceptance check 6)."""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from orion.self_tests import grade as g
from orion.self_tests.draw import BLOCK, FEED, NOTES, next_loss

BOTH = (FEED, NOTES)


def made(seed, blocks=40, notes=0.0, feed=0.0, drift=0.0, missing=0.0, missing_lost=0.0, strata=("a", "b"), cut=0):
    """Scores with SD 1 around a different level for each stratum. notes and feed: what losing each one does."""
    rng, out = random.Random(seed), []
    for level, name in enumerate(strata):
        for b in range(blocks):
            lost = []
            for place in range(BLOCK - (cut if b == blocks - 1 else 0)):
                lost.append(next_loss(lost, BOTH, rng))
                y = 5 * level + rng.gauss(0, 1) + {NOTES: notes, FEED: feed, None: 0}[lost[-1]] + drift * b / blocks
                gone = rng.random() < (missing_lost if lost[-1] == NOTES else missing)
                out.append(g.Start(name, b, place, BOTH, lost[-1], None if gone else y))
    return out


def test_a_known_effect_gives_the_right_one_of_the_three_answers():
    up = g.grade(made(1, notes=0.8), NOTES, "up", redraws=4000)
    assert up.verdict == "held_up" and 0.5 < up.effect_sd < 1.1 and up.p_chance < 0.001
    assert g.grade(made(1, notes=0.8), NOTES, "down", redraws=4000).verdict == "was_wrong"
    assert g.grade(made(1, notes=-0.8), NOTES, "down", redraws=4000).verdict == "held_up"
    assert g.grade(made(2, blocks=300), NOTES, "up", redraws=4000).verdict == "was_wrong"
    few = g.grade(made(3, blocks=3), NOTES, "up", redraws=4000)
    assert few.verdict == "could_not_tell" and few.effect_sd is not None


def test_no_effect_stays_within_the_bar():
    n = 600
    past = sum(g.grade(made(s, blocks=12), NOTES, "up", redraws=600, seed=s).p_chance <= g.BAR for s in range(n))
    assert past / n <= 0.025 + 3 * (0.025 * 0.975 / n) ** 0.5
    assert past > 0    # a bar nothing ever passes would prove nothing


def test_an_effect_of_the_other_test_or_a_slow_change_does_not_pass_as_this_one():
    n = 300
    past = sum(g.grade(made(s, blocks=12, feed=2.0, drift=6.0), NOTES, "up", redraws=600, seed=s).p_chance <= g.BAR for s in range(n))
    assert past / n <= 0.025 + 3 * (0.025 * 0.975 / n) ** 0.5


def test_a_change_that_matters_is_called_wrong_no_more_often_than_the_bar_allows():
    n = 400
    wrong = sum(g.grade(made(s, blocks=20, notes=g.MATTERS_SD), NOTES, "up", redraws=600, seed=s).verdict == "was_wrong" for s in range(n))
    assert wrong / n <= 0.0125 + 3 * (0.0125 * 0.9875 / n) ** 0.5


def by_hand(starts, section):
    """The chance, by trying every order there is: one stratum, SD of the usual scores left out (it cancels)."""
    blocks = {}
    for s in starts:
        blocks.setdefault(s.block, []).append(s)
    pools = []
    for rows in blocks.values():
        pools.append([s for s in rows if s.lost in (None, section)])
    def stat(picked):
        lost = [p[i].score for p, i in zip(pools, picked)]
        rest = [s.score for p, i in zip(pools, picked) for j, s in enumerate(p) if j != i]
        return np.mean(lost) - np.mean(rest)
    real = stat([next(i for i, s in enumerate(p) if s.lost == section) for p in pools])
    every = [stat(c) for c in itertools.product(*[range(len(p)) for p in pools])]
    return real, 2 * min(np.mean([e >= real - 1e-9 for e in every]), np.mean([e <= real + 1e-9 for e in every]))


@pytest.mark.parametrize("seed", range(4))
def test_the_chance_is_the_share_of_all_possible_draws(seed):
    starts = made(seed, blocks=4, strata=("a",))
    real, p = by_hand(starts, NOTES)
    got = g.grade(starts, NOTES, "up", redraws=200_000)
    usual = np.std([s.score for s in starts if s.lost is None], ddof=1)
    assert got.effect_sd == pytest.approx(real / usual) and got.p_chance == pytest.approx(min(1, p), abs=0.008)


def test_an_unfinished_block_may_not_have_reached_its_place_yet():
    rows = [g.Start("a", 0, i, BOTH, None, float(i)) for i in range(3)]
    s = g._Stratum([rows], NOTES)
    assert s.places[0] == 7 and s.held[0] == 3 and not s.lost.any()     # 3 seen, 5 to come, one of those is the feed's
    s = g._Stratum([[*rows, g.Start("a", 0, 3, BOTH, FEED, 9.0)]], NOTES)
    assert s.places[0] == 7 and s.has.sum() == 3
    assert g.grade(made(5, cut=5), NOTES, "up", redraws=500).missing.usual_starts < 480


def test_a_group_that_loses_more_scores_is_said_first():
    grade = g.grade(made(1, notes=0.8, missing=0.02, missing_lost=0.4), NOTES, "up", redraws=4000)
    m = grade.missing
    assert m.differs and m.lost_without_score > 20 and m.lost_starts == 80
    assert grade.words()[0].startswith("Read this first") and str(m.lost_without_score) in grade.words()[0]
    same = g.grade(made(1, notes=0.8, missing=0.05, missing_lost=0.05), NOTES, "up", redraws=4000)
    assert not same.missing.differs and same.words()[0].startswith("It held up") and "A score was missing" in same.words()[1]


def test_every_answer_says_that_orion_was_not_blind():
    for grade in (g.grade(made(1), NOTES, "up", redraws=200), g.grade([], NOTES, "up", redraws=200)):
        assert any("not blind" in line for line in grade.words())


def test_wrong_does_not_claim_that_nothing_happens():
    text = g.grade(made(2, blocks=300), NOTES, "up", redraws=2000).words()[0]
    assert "0.4 or more that way is ruled out. A smaller one is not." in text


def test_nothing_to_compare_is_could_not_tell():
    empty = g.grade([], NOTES, "up")
    assert empty.verdict == "could_not_tell" and empty.effect_sd is None and "too few" in empty.words()[0]
    unscored = [g.Start("a", s.block, s.place, s.sections, s.lost, None) for s in made(1, blocks=2, strata=("a",))]
    got = g.grade(unscored, NOTES, "up", redraws=200)
    assert got.verdict == "could_not_tell" and got.strata_left_out == ("a",) and got.missing.lost_without_score == 2


def test_a_run_that_could_not_lose_the_section_is_not_compared():
    feed_only = [g.Start("c", 0, i, (FEED,), FEED if i == 2 else None, 100.0 + i) for i in range(8)]
    with_them, without = (g.grade(made(1) + extra, NOTES, "up", redraws=500) for extra in (feed_only, []))
    assert with_them == without


def test_the_same_rows_give_the_same_answer_in_any_order():
    rows = made(7, notes=0.4)
    assert g.grade(rows, NOTES, "up", redraws=500) == g.grade(rows[::-1], NOTES, "up", redraws=500)


@pytest.mark.parametrize("lost", [[NOTES, NOTES], [None] * 8, ["dreams"]])
def test_a_block_the_draw_could_not_make_is_refused(lost):
    with pytest.raises(ValueError, match="not one this draw"):
        g.grade([g.Start("a", 0, i, BOTH, x, 1.0) for i, x in enumerate(lost)], NOTES, "up")
