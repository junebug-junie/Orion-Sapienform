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
