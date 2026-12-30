"""Who may lose what, and the block-of-eight draw (acceptance checks 3 and the one-in-four limit)."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import fields, replace

import pytest

from orion.self_tests import draw as d

PLAIN = d.RunFacts(**{f.name: False for f in fields(d.RunFacts) if f.name != "kind"}, kind="investigate")


def blocks_of(sections, n, seed):
    rng, block, out = random.Random(seed), [], []
    for _ in range(n):
        if len(block) == d.BLOCK:
            block = []
        block.append(d.next_loss(block, sections, rng))
        out.append(block[-1])
    return out


def test_every_fact_is_in_exactly_one_rule():
    names = {f.name for f in fields(d.RunFacts)} - {"kind"}
    assert set(d.LOSES_NOTHING) | set(d.KEEPS_NOTES) == names and not set(d.LOSES_NOTHING) & set(d.KEEPS_NOTES)


@pytest.mark.parametrize("kind", d.KINDS)
def test_who_may_lose_what(kind):
    plain = replace(PLAIN, kind=kind)
    assert d.may_lose(plain) == {d.NOTES, d.FEED}
    for name in ("from_juniper", "urgent", "forced", "trial_question"):
        assert d.may_lose(replace(plain, **{name: True})) == frozenset(), name
    for name in ("queued_focus", "juniper_answer", "correction", "consult_result", "carried_question", "naming_voice_or_showing"):
        assert d.may_lose(replace(plain, **{name: True})) == {d.FEED}, name
        assert d.may_lose(replace(plain, **{name: True}, urgent=True)) == frozenset(), name


def test_another_kind_of_run_loses_nothing():
    for kind in ("chat", "dream", "prime", ""):
        assert d.may_lose(replace(PLAIN, kind=kind)) == frozenset()


def test_a_fact_nobody_looked_up_is_an_error_and_not_a_no():
    with pytest.raises(TypeError, match="queued_focus"):
        d.may_lose(replace(PLAIN, queued_focus=None))
    with pytest.raises(TypeError):
        d.RunFacts(kind="investigate")


def test_a_start_that_can_lose_nothing_never_draws():
    assert d.in_play(frozenset(), d.SECTIONS) == () and d.in_play({d.FEED}, {d.NOTES}) == ()
    with pytest.raises(ValueError, match="does not draw"):
        d.next_loss([], ())


@pytest.mark.parametrize("sections", [(d.FEED, d.NOTES), (d.FEED,), (d.NOTES,)])
def test_a_block_takes_one_start_for_each_test_and_never_more_than_one_in_four(sections):
    for seed in range(200):
        out = blocks_of(sections, 40, seed)
        for i in range(0, 40, d.BLOCK):
            assert Counter(out[i:i + d.BLOCK]) == {None: d.BLOCK - len(sections), **{s: 1 for s in sections}}
        for n in range(d.BLOCK, 41, d.BLOCK):
            assert sum(x is not None for x in out[:n]) * 4 <= n


def test_every_pair_of_places_comes_as_often():
    """8 places for one, 7 for the other: 56 pairs, each 1 in 56."""
    n = 28_000
    seen = Counter()
    rng = random.Random(4)
    for _ in range(n):
        block = []
        for _ in range(d.BLOCK):
            block.append(d.next_loss(block, (d.FEED, d.NOTES), rng))
        seen[block.index(d.FEED), block.index(d.NOTES)] += 1
    assert len(seen) == 56
    chi = sum((c - n / 56) ** 2 / (n / 56) for c in seen.values())
    assert chi < 93.2   # 55 degrees of freedom: 0.1% of fair draws are higher


def test_the_draw_refuses_a_block_that_is_not_its_own():
    with pytest.raises(ValueError):
        d.next_loss([d.NOTES], (d.FEED,))
    with pytest.raises(ValueError):
        d.next_loss([d.FEED, d.FEED], (d.FEED, d.NOTES))
    with pytest.raises(ValueError, match="full"):
        d.next_loss([d.FEED, *[None] * 7], (d.FEED,))


def test_a_third_test_cannot_be_open():
    with pytest.raises(ValueError):
        d.in_play({"a", "b", "c"}, {"a", "b", "c"})
    with pytest.raises(ValueError):
        d.next_loss([], ("a", "b", "c"))
