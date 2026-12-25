"""What a test of two and three parts could see, on simulated parts (issue #3296, tried and dropped). It never scores a real window.

Ten groups (six pairs, four triples) of the same four parts, each scored on its own rows, headline causes taken out. Five rules:

  each_alone    a group beats 97.5% of its own whole-day shifts (what the four-part test does), ten chances to be wrong
  shifts        a group beats 97.5% of the shifted copies' BEST group (Westfall and Young's max-T), one chance for all ten
  days          the same max-T rule, but a copy puts each part's days in an order of their own. A pair has twelve different
                whole-day shifts, and 27 days have more orders than can be counted
  hours         the days rule after each part's own level of each day is taken out, so a quiet holiday or weekend that all parts
                share cannot pass for a link. Only movement from hour to hour inside a day is left
  hours_direct  the hours rule for pairs only, where a pair must add something the other two parts do not already say

    python scripts/integration_pairs_probe.py --out docs/superpowers/evidence/2026-12-24-integration-pairs-probe
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion.substrate import demon  # noqa: E402
from orion.substrate import integration_rung as ir  # noqa: E402
from orion.substrate import integration_rung_controls as ic  # noqa: E402

PAIRS = list(itertools.combinations(range(4), 2))
GROUPS = PAIRS + list(itertools.combinations(range(4), 3))
RULES = ("each_alone", "shifts", "days", "hours", "hours_direct")
DAY_ORDERS = 1000
WRONG = 0.03  # how often a window with no link may name any group at all


def shift_sums(prep: ir.Prepared, shifts: np.ndarray) -> list[tuple]:
    return [ir._sums_complete(prep, shifts, f) for f in range(prep.resid.shape[2])]


def day_orders(n: int, days: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(1 + draws, parts, days): the real order first, then every part's days in an order of its own."""
    return np.stack([np.tile(np.arange(days), (n, 1))] + [np.stack([rng.permutation(days) for _ in range(n)]) for _ in range(draws)])


def day_sums(counts: np.ndarray, grid: ir.Grid, causes: np.ndarray | None, orders: np.ndarray, *, again: bool = True,
             daily: bool = True, waves: int = 0) -> list[tuple]:
    """The same sums with days moved as blocks. Steps across midnight are not scored, in the real order either, so a moved day has
    no false edge. ``again``: every copy has the shared causes taken out again after its days moved (Freedman and Lane). Taking
    the same causes out of two parts leaves the same small error in both, and a copy without it is too easy to beat.
    ``daily``: each day's own mean is taken out of every part, and of the causes, first, and weekends get a time of day of their own.
    ``waves``: this many slow half-waves are taken out of every day too, so a daytime that is busier on some days than others goes as well."""
    per, days, n = grid.per_day, grid.n // grid.per_day, counts.shape[1]
    X = np.eye(per)[np.arange(grid.n) % per]
    X = X if causes is None else np.concatenate([X, causes], axis=1)
    y, fold = np.log1p(counts), ir.fold_of(grid.n, per)
    if daily:
        weekend = ir.slow_causes(grid)[:, :1]
        X = np.concatenate([X, weekend * np.eye(per)[np.arange(grid.n) % per]], axis=1)

        slow = np.stack([np.cos(np.pi * k * (np.arange(per) + 0.5) / per) for k in range(waves + 1)], axis=1)
        slow /= np.linalg.norm(slow, axis=0)

        def level_out(v: np.ndarray) -> np.ndarray:
            v = v.reshape(days, per, -1)
            return (v - np.einsum("hq,gq,dgk->dhk", slow, slow, v)).reshape(grid.n, -1)
        y, X = level_out(y), level_out(X)

    def left_out(v: np.ndarray) -> np.ndarray:
        """(..., steps): each step minus a fit that never saw its own three days."""
        out = np.empty_like(v)
        for f in range(fold.max() + 1):
            tr = fold != f
            out[..., ~tr] = v[..., ~tr] - (v[..., tr] @ np.linalg.pinv(X[tr], rcond=1e-8).T) @ X[~tr].T
        return out

    pick = np.arange(n)[None, :, None]
    if again:
        r = (y - X @ (np.linalg.pinv(X, rcond=1e-8) @ y)).T.reshape(n, days, per)
        moved = r[pick, orders].reshape(len(orders), n, grid.n)
        moved[0] = y.T
        moved = left_out(moved).reshape(len(orders), n, days, per)
    else:
        moved = left_out(y.T).reshape(n, days, per)[pick, orders]
    fold = fold[::per]
    u = np.concatenate([np.ones((len(orders), 1, days, per - 1)), moved[..., :-1], moved[..., 1:]], axis=1).transpose(0, 2, 1, 3)
    by_day = u @ u.transpose(0, 1, 3, 2)
    whole, out = by_day.sum(1), []
    for f in range(fold.max() + 1):
        held, k = by_day[:, fold == f].sum(1), int((fold == f).sum()) * (per - 1)
        out.append((np.full(len(orders), days * (per - 1) - k), whole - held, np.full(len(orders), k), held))
    return out


def losses(sums: list[tuple], n: int = 4) -> tuple[dict, np.ndarray]:
    """Held-out bits of part i forecast from group g (i in g), for all fifteen groups: ir.cut_costs' own sums, kept apart."""
    groups = [g for k in range(1, n + 1) for g in itertools.combinations(range(n), k)]
    out = {(i, g): np.zeros(len(sums[0][0])) for g in groups for i in g}
    pairs = np.zeros(len(sums[0][0]))
    for m_tr, g_tr, m_te, g_te in sums:
        pairs += m_te
        for g in groups:
            now, nxt, size = [0] + [1 + j for j in g], [n + 1 + i for i in g], len(g)
            M, c = g_tr[:, now][:, :, now], g_tr[:, now][:, :, nxt]
            M = M + 1e-9 * np.trace(M, axis1=1, axis2=2)[:, None, None] * np.eye(size + 1)
            beta = np.linalg.solve(M, c)
            var = np.maximum((g_tr[:, nxt, nxt] - (beta * c).sum(1)) / (m_tr[:, None] - (size + 1)), 1e-12)
            sse = g_te[:, nxt, nxt] - 2 * (beta * g_te[:, now][:, :, nxt]).sum(1) + (beta * (g_te[:, now][:, :, now] @ beta)).sum(1)
            for b, i in enumerate(g):
                out[i, g] += 0.5 * (m_te * np.log2(var[:, b]) + sse[:, b] / (var[:, b] * np.log(2)))
    return out, pairs


def group_costs(loss: dict, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(draws, 10): the weakest cut of each group on its own rows. (draws, 6): what each pair adds to the other two parts."""
    cols = []
    for g in GROUPS:
        parts = [[tuple(g[k] for k in p) for p in part] for part in demon.set_partitions(len(g)) if len(part) == 2]
        cols.append(np.min([sum(loss[i, p] - loss[i, g] for p in part for i in p) for part in parts], axis=0))
    every = (0, 1, 2, 3)
    direct = [sum(loss[i, tuple(k for k in every if k != j)] - loss[i, every] for i, j in ((a, b), (b, a))) for a, b in PAIRS]
    return np.stack(cols, 1) / pairs[:, None], np.stack(direct, 1) / pairs[:, None]


def family(costs: np.ndarray) -> np.ndarray:
    """Row 0 is the real order. Per group: the share of copies whose BEST group it beats, or 0 when splitting it costs nothing."""
    null = costs[1:]
    t = (costs - null.mean(0)) / null.std(0)
    return np.where(costs[0] > 0, (t[1:].max(1)[:, None] < t[0]).mean(0), 0.0)


def simulate(world: ic.World, rng: np.random.Generator, pushes=(), days: float = 0.0, carry: float = 0.0, drive: np.ndarray | None = None,
             by_count: bool = False) -> np.ndarray:
    """``pushes``: (from, to, strength), one step later, as in ic.simulate. ``days``: share of each part's spread that lasts a day,
    the total kept. ``carry``: how much of that daily level is still there the next day. ``by_count``: a part pushes by how many rows it wrote,
    not by a hidden busyness its rows may never show."""
    g, m = world.grid, world.models
    spread = np.array([x.spread for x in m])
    log_rate = np.stack([np.log(x.profile[np.arange(g.n) % g.per_day]) for x in m], axis=1)
    z = ic.latents(m, g.n, rng)
    own = z * spread * np.sqrt(1 - days)
    if days:
        level = rng.normal(size=(g.n // g.per_day + 1, 4))
        for d in range(1, len(level)):
            level[d] = carry * level[d - 1] + np.sqrt(1 - carry ** 2) * level[d]
        own = own + (level * spread * np.sqrt(days))[np.arange(g.n) // g.per_day]
    if drive is not None:
        own = own + drive

    def draw(busy: np.ndarray) -> np.ndarray:
        busy = busy - np.log(np.mean(np.exp(np.minimum(busy, 5.0)), axis=0))
        return rng.poisson(np.exp(np.minimum(log_rate + busy, 6.0))).astype(float)

    first, busy = draw(own), own.copy()
    if by_count:
        e = np.log1p(first) - np.log1p(first).reshape(-1, g.per_day, 4).mean(0)[np.arange(g.n) % g.per_day]
        z = e / e.std(0)
    for a, b, s in pushes:
        busy[1:, b] += s * z[:-1, a]
    if not by_count:
        return draw(busy)
    pushed, last = {b for _, b, _ in pushes}, draw(busy)
    return np.stack([last[:, i] if i in pushed else first[:, i] for i in range(4)], axis=1)


def shared_slow(grid: ir.Grid) -> dict[str, np.ndarray]:
    """What every part may share for a day or longer without any part driving another. The first real window holds Christmas."""
    day, hour = np.arange(grid.n) // grid.per_day, np.arange(grid.n) % grid.per_day
    zero = datetime.fromisoformat(grid.start)
    weekend = np.array([(zero + timedelta(hours=float(s))).astimezone(ir.DENVER).weekday() >= 5 for s in grid.starts])
    daytime = (hour >= 15) | (hour < 3)  # 08:00 to 20:00 in Denver
    holiday = (day >= 2) & (day < 12)
    return {"all quieter at weekends": weekend, "all quieter for ten days": holiday, "all quieter from the middle on": day >= 13,
            "all quieter for ten days, by day only": holiday & daytime, "all quieter at weekends, by day only": weekend & daytime}


def cases(world: ic.World) -> dict[str, dict]:
    both = lambda g, s: [(a, b, s / np.sqrt(len(g) - 1)) for a, b in itertools.permutations(g, 2)]  # noqa: E731
    name = lambda g: "+".join(world.names[i] for i in g)  # noqa: E731
    out = {"no link": {}, "no link, half of each spread lasts a day": {"days": 0.5},
           "no link, half of each spread lasts for days (0.7 left the next day)": {"days": 0.5, "carry": 0.7}}
    for g in GROUPS:
        out[f"{name(g)} linked both ways, 1.5 times"] = {"pushes": both(g, 0.4)}
    for g in PAIRS:
        out[f"{name(g)} linked both ways, 1.5 times, half of each spread lasts a day"] = {"pushes": both(g, 0.4), "days": 0.5}
    for a, b in itertools.permutations(range(4), 2):
        out[f"{world.names[a]} pushes {world.names[b]}, 1.5 times"] = {"pushes": [(a, b, 0.4)]}
    for a in range(4):
        out[f"{world.names[a]} pushes the other three, 2.2 times"] = {"pushes": [(a, b, 0.8) for b in range(4) if b != a]}
    out["all four linked, 1.5 times"] = {"pushes": both((0, 1, 2, 3), 0.4)}
    for how in ("same_hour", "one_after_another", "hours_apart"):
        out[f"no link, all answer her turns, {how}"] = {"drive": 0.4 * ic.response(world.turns, world.grid, how, 4)}
    for label, when in shared_slow(world.grid).items():
        out[f"no link, {label}"] = {"drive": np.repeat(-0.8 * when[:, None].astype(float), 4, axis=1)}
    for b in (0, 1, 3):
        out[f"imagining's rows push {world.names[b]}, 1.5 times"] = {"pushes": [(2, b, 0.4)], "by_count": True}
    out["imagining's rows push the other three, 2.2 times"] = {"pushes": [(2, b, 0.8) for b in (0, 1, 3)], "by_count": True}
    out["prime+inquiry and imagining+seeing linked, 1.5 times"] = {"pushes": both((0, 1), 0.4) + both((2, 3), 0.4)}
    return out


def one(world: ic.World, X: np.ndarray, shifts: np.ndarray, orders: np.ndarray, seed: int, spec: dict) -> np.ndarray:
    """(rules, groups): how sure each rule is of each group."""
    counts = simulate(world, np.random.default_rng([seed, 4242 if spec.get("pushes") else 777]), **spec)
    costs, _ = group_costs(*losses(shift_sums(ir.prepare(counts, world.grid, causes=X), shifts)))
    alone = np.maximum(costs, 0.0)
    day_costs, _ = group_costs(*losses(day_sums(counts, world.grid, X, orders, daily=False)))
    hour_costs, hour_direct = group_costs(*losses(day_sums(counts, world.grid, X, orders)))
    return np.stack([(alone[1:] < alone[0]).mean(0), family(costs), family(day_costs), family(hour_costs), np.r_[family(hour_direct), [0.0] * 4]])


_AT: dict = {}


def _start(world, X, shifts, orders) -> None:
    _AT["at"] = (world, X, shifts, orders)


def _one(job) -> np.ndarray:
    return one(*_AT["at"], *job)


def bar_for(no_link: list[np.ndarray]) -> float:
    """The lowest bar that at most 3% of windows (WRONG) pass, in the worst of the cases with no link."""
    return max(float(np.quantile(p.max(1), 1 - WRONG, method="higher")) for p in no_link)


def hint(world: ic.World, X: np.ndarray, runs: int) -> dict:
    """The one real run printed the cost of all fourteen ways to split the four parts, every one below zero. How often is that so
    when a pair is linked? Found after the fact, so it is a hint and not a result."""
    real = json.loads((Path(__file__).resolve().parents[1] / "docs/superpowers/evidence/2026-12-23-integration-rung/results.json").read_text())
    cuts = real["versions"]["main"]["scores"]["1.0h"][ir.HEADLINE]["every_cut"]
    parts, zero, out = [p for p in demon.set_partitions(4) if len(p) > 1], np.zeros((1, 4), dtype=int), {}
    for label, spec in cases(world).items():
        low = [ir.cut_costs(ir.prepare(simulate(world, np.random.default_rng([r, 4242]), **spec), world.grid, causes=X), zero, parts)[0].max() < 0
               for r in range(runs)]
        out[label] = round(float(np.mean(low)), 3)
    return {"real_cuts": len(cuts), "real_highest_cut": max(cuts.values()), "windows": runs, "every_cut_below_zero": out}


WAVES = (0, 1, 2, 3, 4, 6)


# How far each part's days really differ, beyond what counting alone gives (real_daily_swings.json): prime, inquiry, imagining, seeing.
REAL_SIZES = {"all day": (0.27, 0.19, 0.19, 0.35), "daytime": (0.35, 0.32, 0.08, 0.34)}


def shared_swings(name: str, size: float | tuple, seed: int, steps: int) -> np.ndarray:
    """A level every part shares and that is drawn afresh each Denver day: all day, 08:00 to 20:00, or from and to a different hour each day."""
    if isinstance(size, tuple):  # one shared level, a size of its own for each part
        return shared_swings(name, 1.0, seed, steps) * np.array(size)
    rng, t = np.random.default_rng([seed, 55]), np.arange(steps)
    day, hour = (t + 17) // 24, (t + 17) % 24  # step 0 is midnight UTC, 17:00 in Denver in winter
    level = size * rng.normal(size=steps // 24 + 3)
    if name == "daytime":
        on = (hour >= 8) & (hour < 20)
    elif name == "daytime, edges move":
        begins, ends = rng.uniform(6, 11, len(level)), rng.uniform(18, 24, len(level))
        on = (hour >= begins[day]) & (hour < ends[day])
    elif name == "ten quieter daytimes":
        level, on = np.full(len(level), -size), (day >= 3) & (day < 13) & (hour >= 8) & (hour < 20)
    else:
        on = np.ones(steps, dtype=bool)
    return np.repeat((level[day] * on)[:, None], 4, axis=1)


def _one_swing(job) -> np.ndarray:
    """(waves, groups): is each group named, with days that start at midnight in Denver."""
    seed, spec, swing = job
    world, X, _, orders = _AT["at"]
    if swing:
        spec = {**spec, "drive": shared_swings(*swing, seed, world.grid.n)}
    counts, cut = simulate(world, np.random.default_rng([seed, 31337]), **spec), slice(7, 7 + 24 * orders.shape[2])
    start = (datetime.fromisoformat(world.grid.start) + timedelta(hours=7)).isoformat()
    grid = ir.Grid(hours=1.0, n=cut.stop - cut.start, start=start)
    return np.stack([family(group_costs(*losses(day_sums(counts[cut], grid, X[cut], orders, waves=w)))[0]) >= ir.ABOVE for w in WAVES])


def swings(world: ic.World, X: np.ndarray, runs: int, workers: int) -> dict:
    """How often a shared level that changes from day to day passes for a link, and what taking it out costs."""
    jobs = {"no link": ({}, None)}
    for name, sizes in (("all day", (0.4, 0.7)), ("daytime", (0.2, 0.4, 0.7)), ("daytime, edges move", (0.2, 0.4, 0.7)), ("ten quieter daytimes", (0.8,))):
        jobs |= {f"no link, shared level, {name}, {s}": ({}, (name, s)) for s in sizes}
    jobs["no link, all answer her turns, one_after_another"] = ({"drive": 0.4 * ic.response(world.turns, world.grid, "one_after_another", 4)}, None)
    for a, b in PAIRS:
        jobs[f"{world.names[a]}+{world.names[b]} linked both ways, 1.5 times, half of each spread lasts a day"] = (
            {"pushes": [(a, b, 0.4), (b, a, 0.4)], "days": 0.5}, None)
    orders, out = day_orders(4, world.grid.n // 24 - 1, DAY_ORDERS, np.random.default_rng(1)), {}
    with multiprocessing.get_context("fork").Pool(workers, _start, (world, X, None, orders)) as pool:
        for label, (spec, swing) in jobs.items():
            seen = np.stack(pool.map(_one_swing, [(r, spec, swing) for r in range(runs)], chunksize=5))
            pair = {tuple(sorted(p[:2])) for p in spec.get("pushes", ())}
            v = seen[:, :, GROUPS.index(pair.pop())] if pair else seen.any(2)
            out[label] = dict(zip(map(str, WAVES), v.mean(0).round(3).tolist()))
            print(label, out[label], flush=True)
    return {"windows": runs, "real_window_scored": False, "days_start": "midnight in Denver", "slow_waves_taken_out": out}


def _live_one(job) -> bool:
    seed, swing = job
    world, X, shifts, _ = _AT["at"]
    counts = simulate(world, np.random.default_rng([seed, 31337]), drive=shared_swings(*swing, seed, world.grid.n) if swing else None)
    two = [p for p in demon.set_partitions(4) if len(p) == 2]
    size = np.maximum(ir.cut_costs(ir.prepare(counts, world.grid, causes=X), shifts, two)[0].min(1), 0.0)
    return bool((size[1:] < size[0]).mean() >= ir.ABOVE)


def live_swings(world: ic.World, X: np.ndarray, shifts: np.ndarray, runs: int, workers: int) -> dict:
    """The same shared levels, read by the score that is live each week: all four parts, its main pass, its whole-day shifts."""
    out = {}
    with multiprocessing.get_context("fork").Pool(workers, _start, (world, X, shifts, None)) as pool:
        for swing in (None, ("all day", 0.2), ("all day", 0.4), ("all day", 0.7), ("daytime", 0.4), ("daytime", 0.7), ("daytime, edges move", 0.7),
                      *REAL_SIZES.items()):
            label = "no link" if swing is None else f"no link, shared level, {swing[0]}, {swing[1]}"
            out[label] = round(float(np.mean(pool.map(_live_one, [(r, swing) for r in range(runs)], chunksize=5))), 3)
    return {"windows": runs, "real_window_scored": False, "reads_as_one_system": out}


def made_with(world: ic.World, X: np.ndarray) -> dict:
    """What the made-up windows were built from, so a rerun can tell whether the past rows behind them have changed."""
    h = hashlib.sha256()
    for a in [m.profile for m in world.models] + [np.array([[m.spread, m.stay] for m in world.models]), X, world.turns]:
        h.update(np.round(np.asarray(a, dtype=float), 9).tobytes())
    return {"habits_and_causes": f"sha256:{h.hexdigest()[:16]}", "parts_hash": ir.parts_hash(), "numpy": np.__version__, "window_start": world.grid.start}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=120)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hint", action="store_true", help="only what the published four-part result already hints about pairs")
    ap.add_argument("--swings", action="store_true", help="only a shared level that changes from day to day, with days that start at midnight in Denver")
    ap.add_argument("--live-swings", action="store_true", help="only how the live four-part score reads the same shared levels")
    args = ap.parse_args()
    from scripts.integration_rung_limits import main_world

    world = main_world()
    X, names = ir.causes_for(ir.HEADLINE, world.causes), ["+".join(world.names[i] for i in g) for g in GROUPS]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "inputs.json").write_text(json.dumps(made_with(world, X), indent=1) + "\n")
    if args.live_swings:
        shifts = np.concatenate([np.zeros((1, 4), dtype=int), ir.draw_shifts(4, ir.EVERY_SHIFT, np.random.default_rng(0))])
        (args.out / "live_swings.json").write_text(json.dumps(live_swings(world, X, shifts, args.runs, args.workers), indent=1) + "\n")
        return 0
    if args.swings:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "swings.json").write_text(json.dumps(swings(world, X, args.runs, args.workers), indent=1) + "\n")
        return 0
    if args.hint:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "hint.json").write_text(json.dumps(hint(world, X, args.runs), indent=1) + "\n")
        return 0
    shifts = np.concatenate([np.zeros((1, 4), dtype=int), ir.draw_shifts(4, ir.EVERY_SHIFT, np.random.default_rng(0))])
    orders = day_orders(4, world.grid.n // world.grid.per_day, DAY_ORDERS, np.random.default_rng(1))
    sure, specs = {}, cases(world)
    with multiprocessing.get_context("fork").Pool(args.workers, _start, (world, X, shifts, orders)) as pool:
        for label, spec in specs.items():
            t0 = time.time()
            runs = args.runs * (1 if spec.get("pushes") else 5)  # how often it is wrong needs more windows than how often it is right
            sure[label] = np.stack(pool.map(_one, [(r, spec) for r in range(runs)], chunksize=5))  # (windows, rules, groups)
            print(f"{time.time() - t0:.0f}s {label}: any group over 0.975: {(sure[label].max(2) >= ir.ABOVE).mean(0).round(3).tolist()}", flush=True)
    # The bar comes from the even windows of the cases with no link. Everything reported about them is from the odd ones.
    quiet = [k for k, s in specs.items() if not s.get("pushes")]
    bars = {rule: bar_for([sure[k][::2, j] for k in quiet]) for j, rule in enumerate(RULES)}
    out = {"groups": names, "real_window_scored": False, "arrangements": len(shifts) - 1, "day_orders": DAY_ORDERS, "wrong_at_most": WRONG,
           "measured_bar": bars, "cases": {}}
    for label, spec in specs.items():
        linked = {tuple(sorted(p[:2])) for p in spec.get("pushes", ())}
        true = np.array([g in linked if len(g) == 2 else len({x for p in linked if set(p) <= set(g) for x in p}) == 3 for g in GROUPS])
        p = sure[label] if linked else sure[label][1::2]
        rec = {"windows": len(p), "linked": [n for n, t in zip(names, true) if t]}
        for j, rule in enumerate(RULES):
            for bar_name, bar in (("at_0.975", ir.ABOVE), ("at_measured_bar", bars[rule])):
                seen = p[:, j] > bar if bar_name != "at_0.975" else p[:, j] >= bar
                rec.setdefault(rule, {})[bar_name] = {
                    # The second label is for pairs only. A triple has none, which is not a rate of zero.
                    "seen": {n: None if rule == "hours_direct" and "+" in n[n.index("+") + 1:] else v for n, v in zip(names, seen.mean(0).round(3).tolist())}, "names_a_group_with_no_link": round(float((seen & ~true).any(1).mean()), 3),
                    "names_a_pair_with_no_link": round(float((seen & ~true)[:, :6].any(1).mean()), 3)}
        out["cases"][label] = rec
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print("bars", bars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
