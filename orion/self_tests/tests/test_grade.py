"""The grading, on made-up sets whose right answer is known (acceptance check 6)."""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from orion.self_tests import grade as g
from orion.self_tests.draw import BLOCK, next_loss


def made(seed, blocks=40, effect=0.0, held=0.0, drift=0.0, missing=0.0, missing_lost=0.0, kinds=("a", "b"), losses=2, cut=0):
    """Scores with SD 1 around a different level for each kind. effect: what losing the feed does. held: what the run after it gets."""
    rng, out = random.Random(seed), []
    open_blocks = {name: (0, []) for name in kinds}
    for nth in range(blocks * BLOCK * len(kinds) - cut):
        name = rng.choice(kinds)
        block, so_far = open_blocks[name]
        if len(so_far) == BLOCK:
            block, so_far = block + 1, []
        lost, place = next_loss(so_far, losses, rng), len(so_far)
        open_blocks[name] = (block, [*so_far, lost])
        y = 5 * kinds.index(name) + rng.gauss(0, 1) + drift * nth / (blocks * BLOCK)
        y += effect if lost else held if out and out[-1].lost else 0
        gone = rng.random() < (missing_lost if lost else missing)
        out.append(g.Start(nth, name, block, place, lost, None if gone else y))
    return out


@pytest.mark.parametrize("losses", [1, 2])
def test_a_known_effect_gives_the_right_one_of_the_three_answers(losses):
    def got(expects, **kw):
        return g.grade(made(1, losses=losses, **kw), expects, losses=losses, redraws=4000)
    up = got("up", effect=0.8)
    assert up.verdict == "held_up" and 0.5 < up.effect_sd < 1.1 and up.p_chance < 0.001
    assert got("down", effect=0.8).verdict == "was_wrong"
    assert got("down", effect=-0.8).verdict == "held_up"
    assert got("up", blocks=200).verdict == "was_wrong"
    few = got("up", blocks=4)
    assert few.verdict == "could_not_tell" and few.effect_sd is not None


@pytest.mark.parametrize("kw", [{}, {"held": 1.0}, {"held": -1.0}, {"drift": 6.0}, {"losses": 1, "held": 1.0}])
def test_no_effect_stays_within_the_bar_also_with_held_moments_or_a_slow_change(kw):
    n, losses = 600, kw.get("losses", 2)
    past = sum(g.grade(made(s, blocks=8, **kw), "up", losses=losses, redraws=600, seed=s).p_chance <= g.BAR for s in range(n))
    assert 0 < past / n <= 0.025 + 3 * (0.025 * 0.975 / n) ** 0.5    # a bar nothing ever passes would prove nothing


def test_a_change_that_matters_is_called_wrong_no_more_often_than_the_bar_allows():
    n = 400
    wrong = sum(g.grade(made(s, blocks=12, effect=g.MATTERS_SD), "up", losses=2, redraws=600, seed=s).verdict == "was_wrong" for s in range(n))
    assert wrong / n <= 0.0125 + 3 * (0.0125 * 0.9875 / n) ** 0.5


def test_the_run_right_after_a_run_without_the_feed_is_not_compared():
    rows = made(3, held=50.0)
    got = g.grade(rows, "up", losses=2, redraws=500)
    after = [i for i, s in enumerate(rows) if i and rows[i - 1].lost and not s.lost]
    assert got.left_out_after == len(after) and abs(got.effect_sd) < 0.5
    assert got.missing.usual_starts + got.missing.lost_starts + len(after) == len(rows)
    assert f"{len(after)} runs right after" in " ".join(got.words())
    # Its own score does not count, whatever it is.
    other = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, -99.0 if i in after else s.score) for i, s in enumerate(rows)]
    assert g.grade(other, "up", losses=2, redraws=500).effect_sd == got.effect_sd


def by_hand(rows, losses):
    """The chance, by trying every draw there is. One kind, so its SD cancels."""
    blocks = [[s.nth for s in rows if s.block == b] for b in sorted({s.block for s in rows})]
    def stat(lost):
        rest = [s.score for s in rows if s.nth not in lost and s.nth - 1 not in lost]
        return np.mean([s.score for s in rows if s.nth in lost]) - np.mean(rest)
    real = stat({s.nth for s in rows if s.lost})
    every = [stat(set().union(*c)) for c in itertools.product(*[list(itertools.combinations(b, losses)) for b in blocks])]
    return real, 2 * min(np.mean([e >= real - 1e-9 for e in every]), np.mean([e <= real + 1e-9 for e in every]))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("losses,blocks", [(1, 3), (2, 2)])
def test_the_chance_is_the_share_of_all_possible_draws(seed, losses, blocks, monkeypatch):
    monkeypatch.setattr(g, "ENOUGH", 2)     # every draw can be tried only for a few starts
    rows = made(seed, blocks=blocks, kinds=("a",), losses=losses)
    real, p = by_hand(rows, losses)
    got = g.grade(rows, "up", losses=losses, redraws=100_000)
    usual = np.std([s.score for i, s in enumerate(rows) if not s.lost and not (i and rows[i - 1].lost)], ddof=1)
    assert got.effect_sd == pytest.approx(real / usual) and got.p_chance == pytest.approx(min(1, p), abs=0.01)


def test_an_unfinished_block_may_not_have_reached_its_place_yet():
    rows = [g.Start(i, "a", 0, i, False, float(i)) for i in range(3)]
    got = g.grade(rows, "up", losses=2, redraws=500)
    assert got.verdict == "could_not_tell" and got.missing.lost_starts == 0
    assert g.grade(made(5, cut=5), "up", losses=2, redraws=500).effect_sd is not None


def test_a_group_that_loses_more_scores_is_said_first():
    got = g.grade(made(1, effect=0.8, missing=0.02, missing_lost=0.3), "up", losses=2, redraws=4000)
    m = got.missing
    assert m.differs and m.lost_without_score > 30 and got.words()[0].startswith("Read this first")
    assert str(m.lost_without_score) in got.words()[0]
    same = g.grade(made(1, effect=0.8, missing=0.05, missing_lost=0.05), "up", losses=2, redraws=4000)
    assert not same.missing.differs and same.words()[0].startswith("It held up") and "A score was missing" in same.words()[1]


def test_every_answer_says_that_orion_knew_a_test_was_running():
    for got in (g.grade(made(1), "up", losses=2, redraws=200), g.grade([], "up", losses=2, redraws=200)):
        assert any("You knew that a test was running" in line for line in got.words())


def test_wrong_does_not_claim_that_nothing_happens():
    text = g.grade(made(2, blocks=200), "up", losses=2, redraws=2000).words()[0]
    assert "0.4 or more that way is ruled out. A smaller one is not." in text


def test_nothing_to_compare_is_could_not_tell():
    empty = g.grade([], "up", losses=2)
    assert empty.verdict == "could_not_tell" and empty.effect_sd is None and "too few" in empty.words()[0]
    unscored = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, None) for s in made(1, blocks=2, kinds=("a",))]
    got = g.grade(unscored, "up", losses=2, redraws=200)
    assert got.verdict == "could_not_tell" and got.kinds_left_out == ("a",) and got.missing.lost_without_score == 4


def test_a_kind_with_a_handful_of_scores_does_not_swamp_the_answer_and_is_named():
    rows = made(1, effect=0.8, kinds=("a",))
    n = len(rows)
    few = [g.Start(n + i, "self_inquiry", 0, i, i in (3, 7), 9.0 if i in (3, 7) else 1.0 + i * 1e-6) for i in range(8)]
    alone, both = (g.grade(x, "up", losses=2, redraws=1000) for x in (rows, rows + few))
    assert both.verdict == alone.verdict == "held_up" and abs(both.effect_sd - alone.effect_sd) < 0.05
    assert both.kinds_left_out == ("self_inquiry",) and any("Self inquiry runs were left out" in line for line in both.words())


def test_the_spread_is_taken_within_each_kind_of_run():
    rows = made(4, effect=0.0, blocks=60)
    wide = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, s.score * 100 if s.kind == "b" else s.score) for s in rows]
    assert g.grade(wide, "up", losses=2, redraws=300).effect_sd == pytest.approx(g.grade(rows, "up", losses=2, redraws=300).effect_sd)


def test_the_same_rows_give_the_same_answer_in_any_order():
    rows = made(7, effect=0.4)
    assert g.grade(rows, "up", losses=2, redraws=500) == g.grade(rows[::-1], "up", losses=2, redraws=500)


@pytest.mark.parametrize("lost", [[True, True, True], [False] * 8, [False] * 7])
def test_a_block_the_draw_could_not_make_is_refused(lost):
    with pytest.raises(ValueError, match="not one this draw"):
        g.grade([g.Start(i, "a", 0, i, x, 1.0) for i, x in enumerate(lost)], "up", losses=2)


def test_two_starts_with_one_number_are_refused():
    with pytest.raises(ValueError, match="same number"):
        g.grade([g.Start(0, "a", 0, 0, False, 1.0), g.Start(0, "b", 0, 0, False, 1.0)], "up", losses=2)
