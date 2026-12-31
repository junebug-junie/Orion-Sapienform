"""The grading, on made-up sets whose right answer is known (acceptance check 6)."""
from __future__ import annotations

import dataclasses
import itertools
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from orion.self_tests import grade as g
from orion.self_tests.draw import BLOCK, next_loss

SIZE = 0.4      # the smallest change that counts, made up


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
        return g.grade(made(1, losses=losses, **kw), expects, SIZE, losses=losses, redraws=4000)
    up = got("up", effect=0.8)
    assert up.verdict == "held_up" and 0.5 < up.effect_sd < 1.1 and up.p_chance < 0.001
    assert got("down", effect=0.8).verdict == "was_wrong"
    assert got("down", effect=-0.8).verdict == "held_up"
    assert got("up", blocks=200).verdict == "was_wrong"
    few = got("up", blocks=4)
    assert few.verdict == "could_not_tell" and few.effect_sd is not None and few.low_sd < 0 < few.high_sd


@pytest.mark.parametrize("kw", [{}, {"held": 1.0}, {"held": -1.0}, {"drift": 6.0}, {"losses": 1, "held": 1.0}])
def test_no_effect_stays_within_the_bar_also_with_held_moments_or_a_slow_change(kw):
    n, losses = 600, kw.get("losses", 2)
    past = sum(g.grade(made(s, blocks=8, **kw), "up", SIZE, losses=losses, redraws=600, seed=s).p_chance <= g.BAR for s in range(n))
    assert 0 < past / n <= 0.025 + 3 * (0.025 * 0.975 / n) ** 0.5    # a bar nothing ever passes would prove nothing


def test_a_change_that_matters_is_called_wrong_no_more_often_than_the_bar_allows():
    n = 400
    wrong = sum(g.grade(made(s, blocks=12, effect=SIZE), "up", SIZE, losses=2, redraws=600, seed=s).verdict == "was_wrong" for s in range(n))
    assert wrong / n <= 0.0125 + 3 * (0.0125 * 0.9875 / n) ** 0.5


def test_the_run_right_after_a_run_without_the_feed_is_not_compared():
    rows = made(3, held=50.0)
    got = g.grade(rows, "up", SIZE, losses=2, redraws=500)
    after = [i for i, s in enumerate(rows) if i and rows[i - 1].lost and not s.lost]
    assert got.left_out_after == len(after) and abs(got.effect_sd) < 0.5
    assert got.missing.usual_starts + got.missing.lost_starts + len(after) == len(rows)
    assert f"{len(after)} runs right after" in " ".join(got.words())
    # Its own score does not count, whatever it is.
    other = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, -99.0 if i in after else s.score) for i, s in enumerate(rows)]
    assert g.grade(other, "up", SIZE, losses=2, redraws=500).effect_sd == got.effect_sd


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
    got = g.grade(rows, "up", SIZE, losses=losses, redraws=100_000)
    usual = np.std([s.score for i, s in enumerate(rows) if not s.lost and not (i and rows[i - 1].lost)], ddof=1)
    assert got.effect_sd == pytest.approx(real / usual) and got.p_chance == pytest.approx(min(1, p), abs=0.01)


def test_an_unfinished_block_may_not_have_reached_its_place_yet():
    rows = [g.Start(i, "a", 0, i, False, float(i)) for i in range(3)]
    got = g.grade(rows, "up", SIZE, losses=2, redraws=500)
    assert got.verdict == "could_not_tell" and got.missing.lost_starts == 0
    assert g.grade(made(5, cut=5), "up", SIZE, losses=2, redraws=500).effect_sd is not None


def test_a_group_with_more_missing_scores_or_more_no_findings_cannot_be_told():
    got = g.grade(made(1, effect=0.8, missing=0.02, missing_lost=0.3), "up", SIZE, losses=2, redraws=4000)
    m = got.missing
    assert m.differs and m.lost_without_score > 30 and got.verdict == "could_not_tell" and got.low_sd > 0
    assert any("the two groups differ in how many runs had no finding, so they are not alike" in line for line in got.words())
    same = g.grade(made(1, effect=0.8, missing=0.05, missing_lost=0.05), "up", SIZE, losses=2, redraws=4000)
    assert not same.missing.differs and same.verdict == "held_up"
    # Nobody lost a score, and the judge called more of them no finding: as bad.
    rng = random.Random(2)
    rows = [replace(s, label=g.NO_FINDING if rng.random() < (0.3 if s.lost else 0.02) else "operational") for s in made(1, effect=0.8)]
    called = g.grade(rows, "up", SIZE, losses=2, redraws=4000)
    assert called.missing.lost_without_score == 0 and called.missing.lost_no_finding > 30 and called.missing.differs and called.verdict == "could_not_tell"
    assert called.lost_scored == same.missing.lost_starts, "their scores count as drawn"


def test_another_mix_of_labels_cannot_be_told_and_no_label_leaves_a_run_out():
    rng = random.Random(3)
    def labelled(lost, usual):
        return [replace(s, label=rng.choices(["philosophical", "operational", None], [p := lost if s.lost else usual, 0.9 - p, 0.1])[0]) for s in made(1, effect=0.8)]
    other = g.grade(labelled(0.7, 0.3), "up", SIZE, losses=2, redraws=4000)
    assert other.labels.differs and other.verdict == "could_not_tell" and not other.missing.differs
    assert any("the labels of their findings, so they are not alike" in line for line in other.words())
    alike = g.grade(labelled(0.3, 0.3), "up", SIZE, losses=2, redraws=4000)
    assert not alike.labels.differs and alike.verdict == "held_up"
    assert [sum(n) for n in zip(*alike.labels.counts.values())] == [alike.lost_scored, alike.usual_scored]      # none given is a label too
    assert alike.effect_sd == other.effect_sd == g.grade(made(1, effect=0.8), "up", SIZE, losses=2, redraws=4000).effect_sd


def test_two_alike_groups_are_called_unlike_about_as_often_as_the_bar_says():
    n, rng = 300, random.Random(4)
    got = [g.grade([replace(s, label=rng.choice(["philosophical", "operational", None])) for s in made(s, blocks=8)], "up", SIZE, losses=2, redraws=600, seed=s)
           for s in range(n)]
    share = sum(x.labels.differs for x in got) / n
    assert 0 < share <= g.ALIKE_BAR + 3 * (g.ALIKE_BAR * (1 - g.ALIKE_BAR) / n) ** 0.5


@pytest.mark.parametrize("effect", [0.0, 0.5, -1.0])
def test_the_range_holds_the_true_change_as_often_as_it_says(effect):
    n = 400
    got = [g.grade(made(s, blocks=12, effect=effect), "up", SIZE, losses=2, redraws=1000, seed=s) for s in range(n)]
    missed = sum(not x.low_sd <= effect <= x.high_sd for x in got) / n
    assert missed <= g.BAR + 3 * (g.BAR * (1 - g.BAR) / n) ** 0.5
    assert all(x.low_sd <= x.effect_sd <= x.high_sd for x in got) and np.mean([x.high_sd - x.low_sd for x in got]) < 1.2      # wide enough to be useless would hold it too


def test_the_ends_of_the_range_are_where_a_change_taken_off_stops_being_likely():
    """By hand: take the change off the scores of the runs that lost the feed, and grade again. Just inside it chance explains the rest, just outside not."""
    rows = made(6, blocks=12, effect=0.5, kinds=("a",))
    got = g.grade(rows, "up", SIZE, losses=2, redraws=4000)
    spread = got.usual_scores["a"][1]
    for end, out in ((got.low_sd, -1), (got.high_sd, 1)):
        for step, ruled_out in ((out * 0.02, True), (-out * 0.02, False)):
            left = [replace(s, score=s.score - (end + step) * spread) if s.lost else s for s in rows]
            assert (g.grade(left, "up", SIZE, losses=2, redraws=4000).p_chance <= g.BAR) is ruled_out


@pytest.mark.parametrize("low,high,alike,word", [
    (-0.6, -0.1, True, "held_up"), (-0.9, -0.5, True, "held_up"), (-0.3, -0.1, True, "was_wrong"), (-0.3, 0.2, True, "was_wrong"), (0.1, 0.5, True, "was_wrong"),
    (-0.6, 0.1, True, "could_not_tell"), (-0.6, -0.1, False, "could_not_tell"), (-0.3, -0.1, False, "could_not_tell"), (None, None, True, "could_not_tell")])
def test_the_word_for_a_range(low, high, alike, word):
    assert g.decide("down", 0.4, low, high, alike=alike) == word
    up = (None, None) if low is None else (-high, -low)
    assert g.decide("up", 0.4, *up, alike=alike) == word


@pytest.mark.parametrize("bad", [0, -0.4, 2.1])
def test_no_answer_without_the_size_that_counts(bad):
    with pytest.raises(ValueError, match="smallest change"):
        g.grade(made(1), "up", bad, losses=2)


def test_every_answer_says_that_orion_knew_a_test_was_running():
    for got in (g.grade(made(1), "up", SIZE, losses=2, redraws=200), g.grade([], "up", SIZE, losses=2, redraws=200)):
        assert any("You knew that a test was running" in line for line in got.words())


def test_the_size_and_its_range_come_before_the_word():
    def said(size, **kw):
        got = g.grade(made(2, **kw), "up", size, losses=2, redraws=2000)
        return got.verdict, got.words()
    verdict, lines = said(0.4, blocks=200)
    assert verdict == "was_wrong" and "The true change lies between" in lines[1] and "A smaller change is not ruled out, and neither is none." in " ".join(lines)
    verdict, lines = said(0.8, blocks=200, effect=0.3)
    assert verdict == "was_wrong" and "There is a change your way, and it is smaller than that." in " ".join(lines)
    verdict, lines = said(0.4, effect=-0.7)
    assert verdict == "was_wrong" and "It went the other way" in " ".join(lines) and "neither is none" not in " ".join(lines)
    verdict, lines = said(0.4, effect=0.3)
    assert verdict == "held_up" and lines[0].startswith("Without the feed, novelty was 0.") and " higher" in lines[0]
    assert "you said that a change of 0.40 or more counts" in " ".join(lines) and "A change smaller than you said is not ruled out either." in " ".join(lines)
    assert any("In scores: usual a runs had" in line for line in lines)


def test_a_rounded_end_does_not_read_as_the_number_it_is_not():
    got = replace(g.grade(made(2, blocks=200), "up", SIZE, losses=2, redraws=500), low_sd=-0.0004, high_sd=0.3999961)
    assert "between 0.0004 lower and 0.399996 higher" in got.words()[1] and got.verdict == "was_wrong"
    assert g._way(0.4, 0.4) == "0.40 higher" and g._way(-0.25, 0.4) == "0.25 lower"


def test_unlike_groups_with_too_few_scores_do_not_speak_of_a_size():
    rows = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, None if s.lost else s.score) for s in made(1)]
    text = " ".join(g.grade(rows, "up", SIZE, losses=2, redraws=500).words())
    assert "too few scores" in text and "are not alike." in text and "size above" not in text


def test_too_many_runs_that_noticed_cannot_be_told_and_the_level_is_far_from_the_base_rate():
    rows = made(1, effect=0.8)
    def said(*n):
        got = g.grade(rows, "up", SIZE, losses=2, redraws=1000, noticed=g.Noticed(*n))
        return got.verdict, " ".join(got.words())
    verdict, text = said(6, 130, 0, 290)
    assert verdict == "held_up" and "6 of 130 without the feed, 0 of 290 usual" in text and "It is below that." in text
    verdict, text = said(7, 130, 7, 290)
    assert verdict == "could_not_tell" and "may come from noticing" in text and "It is past that." in text
    assert said(1, 5, 0, 9)[0] == "held_up"       # one match in a small test does not decide
    # Nothing read, or too little of it: never "held up".
    for read, all_ in ((0, 130), (3, 130), (103, 130)):
        verdict, text = said(0, read, 0, 290, all_)
        assert verdict == "could_not_tell" and "nobody checked whether you noticed" in text and "that is too few to say" in text
    assert said(0, 104, 0, 290, 130)[0] == "held_up"
    # By chance, at the 2 of 802 seen before any test: practically never, in the number of runs a test should have.
    n, p = g.EXPECTED_SCORED[2][0], 2 / 802
    assert 1 - sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(math.ceil(g.NOTICED_MOST * n))) < 1e-6


def test_the_answer_says_how_many_took_part_and_when_that_is_thin():
    def said(blocks):
        got = g.grade(made(1, blocks=blocks), "up", SIZE, losses=2, redraws=500)
        return got, " ".join(got.words())
    got, text = said(32)        # 512 starts
    assert f"512 runs, of about 519 expected. Compared: {got.lost_scored} without the feed (about 127 expected)" in text and "test is thin" not in text
    assert "This test is thin" in said(20)[1]
    rows = [dataclasses.replace(r, score=None) if i % 5 < 2 else r for i, r in enumerate(made(1, blocks=32))]     # enough starts, and too few scores
    assert "This test is thin" in " ".join(g.grade(rows, "up", SIZE, losses=2, redraws=500).words())
    assert g.few_starts(97, 14) and not g.few_starts(98, 14)


def test_nothing_to_compare_is_could_not_tell():
    empty = g.grade([], "up", SIZE, losses=2)
    assert empty.verdict == "could_not_tell" and empty.effect_sd is None and "too few" in empty.words()[0] and empty.low_sd is None
    unscored = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, None) for s in made(1, blocks=2, kinds=("a",))]
    got = g.grade(unscored, "up", SIZE, losses=2, redraws=200)
    assert got.verdict == "could_not_tell" and got.kinds_left_out == ("a",) and got.missing.lost_without_score == 4


def test_a_kind_with_a_handful_of_scores_does_not_swamp_the_answer_and_is_named():
    rows = made(1, effect=0.8, kinds=("a",))
    n = len(rows)
    few = [g.Start(n + i, "self_inquiry", 0, i, i in (3, 7), 9.0 if i in (3, 7) else 1.0 + i * 1e-6) for i in range(8)]
    alone, both = (g.grade(x, "up", SIZE, losses=2, redraws=1000) for x in (rows, rows + few))
    assert both.verdict == alone.verdict == "held_up" and abs(both.effect_sd - alone.effect_sd) < 0.05
    assert both.kinds_left_out == ("self_inquiry",) and any("Self inquiry runs were left out" in line for line in both.words())


def test_the_spread_is_taken_within_each_kind_of_run():
    rows = made(4, effect=0.0, blocks=60)
    wide = [g.Start(s.nth, s.kind, s.block, s.place, s.lost, s.score * 100 if s.kind == "b" else s.score) for s in rows]
    assert g.grade(wide, "up", SIZE, losses=2, redraws=300).effect_sd == pytest.approx(g.grade(rows, "up", SIZE, losses=2, redraws=300).effect_sd)


def test_the_same_rows_give_the_same_answer_in_any_order():
    rows = made(7, effect=0.4)
    assert g.grade(rows, "up", SIZE, losses=2, redraws=500) == g.grade(rows[::-1], "up", SIZE, losses=2, redraws=500)


@pytest.mark.parametrize("lost", [[True, True, True], [False] * 8, [False] * 7])
def test_a_block_the_draw_could_not_make_is_refused(lost):
    with pytest.raises(ValueError, match="not one this draw"):
        g.grade([g.Start(i, "a", 0, i, x, 1.0) for i, x in enumerate(lost)], "up", SIZE, losses=2)


def test_two_starts_with_one_number_are_refused():
    with pytest.raises(ValueError, match="same number"):
        g.grade([g.Start(0, "a", 0, 0, False, 1.0), g.Start(0, "b", 0, 0, False, 1.0)], "up", SIZE, losses=2)
