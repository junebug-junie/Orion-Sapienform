"""What the integration test cannot see, on simulated parts (issue #3296, PR #5844). It never scores the real window.

The size is the weakest cut: every way of splitting the parts must cost something. So parts that are linked while one
other part stands alone read as "none seen". And the smallest link it can find was measured on simulated parts whose
busy spells come and go by the hour. Parts that also have busy and quiet days hide a link better.

    python scripts/integration_rung_limits.py --out docs/superpowers/evidence/2026-12-23-integration-rung-limits
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orion.substrate import integration_rung as ir  # noqa: E402
from orion.substrate import integration_rung_controls as ic  # noqa: E402
from scripts import integration_rung_real as real  # noqa: E402
from scripts import integration_rung_replay as rp  # noqa: E402

PASSES = (ir.HEADLINE, "1_raw")
LINK = 0.4  # the link behind "multiplies a part's next step by 1.5"


def main_world() -> ic.World:
    """The controls' world for the main version at one hour: each part's own habits, never how they move together."""
    rows = rp.load_rows()
    waits, ms, owner, _ = rp.load_waits()
    turns, seen = rp.her_times(rows)
    names, grid = ir.part_names(False), ir.window_grid(1.0)
    kept, _ = ir.assign([r for r in rows if r.at >= 0], outreach=False)
    counts = ir.count_rows(kept, names, grid)
    return ic.World(names=names, grid=grid, models=tuple(ic.fit_part(counts[:, i], grid.per_day) for i in range(len(names))),
                    causes=rp.causes_on(grid, turns, seen, waits, ms, owner, names), turns=turns, waits=waits, waited_ms=ms, wait_owner=owner)


def simulate(world: ic.World, rng: np.random.Generator, *, linked: tuple[int, ...] = (), link: float = 0.0, days: float = 0.0) -> np.ndarray:
    """ic.simulate, with two additions. ``linked``: only these parts drive each other. ``days``: this share of each
    part's own spread is a level that lasts a whole day, drawn for each part alone. Its total spread stays the same."""
    g, m = world.grid, tuple(replace(x, spread=x.spread * np.sqrt(1 - days)) for x in world.models)
    drive = np.zeros((g.n, len(m)))
    if days:
        level = rng.normal(size=(g.n // g.per_day + 1, len(m))) * [x.spread * np.sqrt(days) for x in world.models]
        drive += level[np.arange(g.n) // g.per_day]
    if not linked or len(linked) == len(m):
        return ic.simulate(m, g, rng, link=link if linked else 0.0, drive=drive)
    out = ic.simulate(m, g, rng, drive=drive)
    out[:, list(linked)] = ic.simulate([m[i] for i in linked], g, rng, link=link, drive=drive[:, list(linked)])
    return out


def case(world: ic.World, runs: int, linked=(), link=0.0, days=0.0) -> dict:
    got = []
    for r in range(runs):
        rng = np.random.default_rng([r, *linked, round(link * 10), round(days * 10)])
        c = simulate(world, rng, linked=linked, link=link, days=days)
        s = ir.run_passes(c, world.names, world.grid, world.causes, seed=r, passes=PASSES)
        alone = None
        if 1 < len(linked) < len(world.names):
            i = list(linked)
            alone = ir.run_passes(c[:, i], tuple(world.names[k] for k in i), world.grid, world.causes, seed=r, passes=PASSES[:1])[PASSES[0]].above
        got.append((s[PASSES[0]].above, alone, s[PASSES[0]].size, s["1_raw"].size))
    size = np.array([[g[2], g[3]] for g in got])
    return {"linked": [world.names[i] for i in linked], "link": link, "share_of_spread_by_day": days, "runs": runs,
            "seen_by_the_test": float(np.mean([g[0] for g in got])),
            "seen_when_only_the_linked_parts_are_scored": None if got[0][1] is None else float(np.mean([g[1] for g in got])),
            "size_median": {p: round(float(np.median(size[:, k])), 4) for k, p in enumerate(PASSES)},
            "size_lowest_5pct": {p: round(float(np.quantile(size[:, k], 0.05)), 4) for k, p in enumerate(PASSES)},
            "sizes": {p: np.round(size[:, k], 5).tolist() for k, p in enumerate(PASSES)}}


def conversation_check(world: ic.World, runs: int, seen: float) -> dict:
    """How often parts with no link differ this much between conversations and the same hours outside them (Orion, PR #5844).
    The conversation hours are the real ones. ``seen``: the difference in the one real run."""
    g, X = world.grid, ir.causes_for(ir.HEADLINE, world.causes)
    arcs = real.load_arcs(rp.read)["conversation"]

    def drive(how: str) -> np.ndarray:
        return 0.4 * ic.response(world.turns, g, how, len(world.names))

    kinds = {"parts on their own": lambda rng: simulate(world, rng), "half of each part's spread lasts a day": lambda rng: simulate(world, rng, days=0.5),
             "all parts answer her turns in the same hour": lambda rng: ic.simulate(world.models, g, rng, drive=drive("same_hour")),
             "the parts answer her turns 0 to 3 hours later": lambda rng: ic.simulate(world.models, g, rng, drive=drive("one_after_another"))}
    out = {"conversations": len(arcs), "difference_in_the_real_run": seen, "runs": runs}
    for name, make in kinds.items():
        got = []
        for r in range(runs):
            prep = ir.prepare(make(np.random.default_rng([r, 77])), g, causes=X)
            s = ir.score(prep, world.names, n_null=7, rng=np.random.default_rng(r))  # only its weakest cut is used
            cost = ir.step_costs(prep, s.partitions[s.cut])
            got.append(ir.compare_steps(cost, real.arc_mask(arcs, g, len(cost)), np.arange(len(cost)) % g.per_day, n_boot=400, rng=np.random.default_rng(r)))
        d = np.array([x["difference_bits"] for x in got])
        out[name] = {"difference_sd": round(float(d.std()), 4), "as_large_as_the_real_one": float((d >= seen).mean()),
                     "its_own_90pct_range_above_zero": float(np.mean([x["p5"] > 0 for x in got])),
                     "p_different_at_least_0.997": float(np.mean([x["p_different"] >= 0.997 for x in got]))}
        print(name, out[name], flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--conversation-only", action="store_true", help="keep the saved cases and redo only the conversation check")
    args = ap.parse_args()
    world, where = main_world(), args.out / "results.json"
    if args.conversation_only:
        out = json.loads(where.read_text())
        out["conversation_check"] = conversation_check(world, 200, 0.09255)
        where.write_text(json.dumps(out, indent=1) + "\n")
        return 0
    every = tuple(range(len(world.names)))
    todo = [dict(), dict(linked=every, link=LINK)]
    todo += [dict(linked=c, link=s) for k in (2, 3) for c in itertools.combinations(every, k) for s in (LINK, 2 * LINK)]
    todo += [dict(days=d, linked=ln, link=LINK if ln else 0.0) for d in (0.25, 0.5, 0.75, 0.9) for ln in ((), every)]
    out = {"parts": list(world.names), "grain_hours": 1.0, "real_window_scored": False, "cases": []}
    for t in todo:
        c = case(world, args.runs, **t)
        out["cases"].append(c)
        print({k: v for k, v in c.items() if k != "sizes"}, flush=True)
    out["conversation_check"] = conversation_check(world, 200, 0.09255)
    args.out.mkdir(parents=True, exist_ok=True)
    where.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
