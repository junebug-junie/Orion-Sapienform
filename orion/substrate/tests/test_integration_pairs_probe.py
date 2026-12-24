"""The probe behind docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md. Made-up numbers only."""
from __future__ import annotations

import numpy as np

from orion.substrate import demon
from orion.substrate import integration_rung as ir
from scripts import integration_pairs_probe as pp


def made_up(link: float = 0.0, seed: int = 1) -> tuple[ir.Grid, np.ndarray]:
    grid = ir.window_grid(1.0)
    z = np.random.default_rng(seed).normal(size=(grid.n, 4))
    z[1:, 1] += link * z[:-1, 0]
    return grid, np.random.default_rng(seed + 1).poisson(np.exp(1.0 + 0.5 * z)).astype(float)


def test_each_group_costs_what_the_live_scorer_says():
    grid, counts = made_up()
    prep = ir.prepare(counts, grid)
    shifts = np.concatenate([np.zeros((1, 4), dtype=int), ir.draw_shifts(4, 20, np.random.default_rng(0))])
    costs, _ = pp.group_costs(*pp.losses(pp.shift_sums(prep, shifts)))
    for k, g in enumerate(pp.GROUPS):
        alone = ir.Prepared(resid=prep.resid[list(g)], fold=prep.fold, per_day=prep.per_day)
        two = [p for p in demon.set_partitions(len(g)) if len(p) == 2]
        assert np.allclose(ir.cut_costs(alone, shifts[:, list(g)], two)[0].min(1), costs[:, k])


def test_a_strong_planted_pair_is_named_and_the_others_are_not():
    grid, counts = made_up(link=2.0)
    causes = np.random.default_rng(5).normal(size=(grid.n, 3))
    orders = pp.day_orders(4, 27, 200, np.random.default_rng(0))
    sure = pp.family(pp.group_costs(*pp.losses(pp.day_sums(counts, grid, causes, orders)))[0])
    assert sure[pp.GROUPS.index((0, 1))] == 1.0 and max(sure[pp.GROUPS.index(g)] for g in ((0, 2), (0, 3), (1, 2), (1, 3), (2, 3))) < 0.975


def test_a_quiet_holiday_that_all_parts_share_is_not_a_link_once_daily_levels_are_out():
    grid, orders = ir.window_grid(1.0), pp.day_orders(4, 27, 200, np.random.default_rng(0))
    quiet = np.where((np.arange(grid.n) // 24 >= 2) & (np.arange(grid.n) // 24 < 12), -1.0, 0.0)[:, None]
    named = {True: 0, False: 0}
    for seed in range(10):
        counts = np.random.default_rng(seed).poisson(np.exp(1.5 + np.repeat(quiet, 4, axis=1))).astype(float)
        for daily in named:
            sure = pp.family(pp.group_costs(*pp.losses(pp.day_sums(counts, grid, None, orders, daily=daily)))[0])
            named[daily] += int(sure.max() >= 0.99)
    assert named[False] >= 9 and named[True] <= 1


def test_a_copy_keeps_every_day_whole_and_the_first_is_the_real_order():
    orders = pp.day_orders(4, 27, 5, np.random.default_rng(0))
    assert (orders[0] == np.arange(27)).all() and (np.sort(orders, axis=2) == np.arange(27)).all()


def test_the_bar_is_the_worst_case():
    calm, noisy = np.zeros((100, 10)), np.zeros((100, 10))
    noisy[:, 0] = np.linspace(0, 1, 100)
    bar = pp.bar_for([calm, noisy])
    assert (noisy.max(1) > bar).mean() <= pp.WRONG and (noisy.max(1) >= bar).mean() >= pp.WRONG


def slowly(counts, grid, causes, order, g, waves=0):
    """The hours rule for one pair and one copy, written out step by step."""
    hour, day = np.arange(grid.n) % 24, np.arange(grid.n) // 24
    weekend = ir.slow_causes(grid)[:, 0]
    X = np.column_stack([np.eye(24)[hour], causes, weekend[:, None] * np.eye(24)[hour]])
    y, fold = np.log1p(counts), day // 3
    h = np.arange(24) + 0.5
    B = np.column_stack([np.cos(np.pi * k * h / 24) for k in range(waves + 1)])
    for M in (X, y):
        for d in range(day.max() + 1):
            M[day == d] -= B @ np.linalg.lstsq(B, M[day == d], rcond=None)[0]
    if order is not None:  # the causes come out, the days move, and the causes come out again
        r = y - X @ np.linalg.lstsq(X, y, rcond=1e-8)[0]
        y = np.column_stack([np.concatenate([r[day == d, i] for d in order[i]]) for i in range(4)])
    e = np.empty_like(y)
    for f in range(fold.max() + 1):
        e[fold == f] = y[fold == f] - X[fold == f] @ np.linalg.lstsq(X[fold != f], y[fold != f], rcond=1e-8)[0]
    now = np.array([t for t in range(grid.n - 1) if day[t] == day[t + 1]])
    total = 0.0
    for f in range(fold.max() + 1):
        tr, te = now[fold[now] != f], now[fold[now] == f]
        for i in g:
            for sign, use in ((1, [i]), (-1, list(g))):
                A = lambda s: np.column_stack([np.ones(len(s)), e[s][:, use]])  # noqa: E731
                b = np.linalg.lstsq(A(tr), e[tr + 1, i], rcond=None)[0]
                var = ((e[tr + 1, i] - A(tr) @ b) ** 2).sum() / (len(tr) - len(use) - 1)
                total += sign * 0.5 * (len(te) * np.log2(var) + ((e[te + 1, i] - A(te) @ b) ** 2).sum() / (var * np.log(2)))
    return total / len(now)


def test_the_hours_rule_is_what_a_plain_slow_version_says():
    grid, counts = made_up(link=1.0)
    causes = np.random.default_rng(5).normal(size=(grid.n, 3))
    counts = counts + np.random.default_rng(6).poisson(np.exp(causes[:, :1]))  # every part answers a shared cause
    orders = pp.day_orders(4, 27, 2, np.random.default_rng(0))
    for waves in (0, 3):
        costs, _ = pp.group_costs(*pp.losses(pp.day_sums(counts, grid, causes, orders, waves=waves)))
        for g in ((0, 1), (2, 3)):
            want = [slowly(counts, grid, causes, None if k == 0 else orders[k], g, waves) for k in range(3)]
            assert np.allclose(costs[:, pp.GROUPS.index(g)], want, atol=1e-6)


def test_a_group_that_costs_nothing_to_split_is_never_named():
    costs = np.random.default_rng(0).normal(-1.0, 0.01, size=(101, 10))
    costs[0] = -0.5  # far above every copy, still below zero
    assert (pp.family(costs) == 0).all()


def test_the_second_label_drops_most_of_a_pair_that_only_shares_a_driver():
    rng, grid = np.random.default_rng(3), ir.window_grid(1.0)
    e = rng.normal(size=(grid.n, 4))
    for t in range(1, grid.n):  # part 0 drives itself, 1 and 2
        e[t, 0] += 0.9 * e[t - 1, 0]
        e[t, 1:3] += e[t - 1, 0]
    prep = ir.prepare(np.exp(e - e.min()) - 1, grid)  # log1p gives e back
    costs, direct = pp.group_costs(*pp.losses(pp.shift_sums(prep, np.zeros((1, 4), dtype=int))))
    k = pp.PAIRS.index((1, 2))
    assert costs[0, k] > 0.05 and direct[0, k] < 0.2 * costs[0, k]


def test_a_shared_daytime_that_differs_each_day_reads_as_a_link_until_slow_waves_are_out():
    grid, orders, named = ir.window_grid(1.0, 26 * 24, "2026-11-25T07:00:00+00:00"), pp.day_orders(4, 26, 200, np.random.default_rng(0)), {0: 0, 3: 0}
    for seed in range(10):
        drive = pp.shared_swings("daytime", 0.7, seed, 648)[7:7 + grid.n]
        counts = np.random.default_rng(seed).poisson(np.exp(1.5 + drive)).astype(float)
        for waves in named:
            named[waves] += int(pp.family(pp.group_costs(*pp.losses(pp.day_sums(counts, grid, None, orders, waves=waves)))[0]).max() >= 0.99)
    assert named[0] >= 8 and named[3] <= 2
