"""Did the faster scorer give the same numbers as the plain one it replaced? (issue #3296, PR #5844, asked for by Orion)

The one real score came from commit FAST. This loads the scorer and the controls of FAST, of PLAIN (the commit before it)
and of the working tree, and puts the same simulated windows through all three. Every score is compared whole: the size at every cut, in the window and
in each shifted copy of it, the weakest cut and P(real). It never scores the real window.

    python scripts/integration_rung_scorer_check.py --out docs/superpowers/evidence/2026-12-23-integration-rung-scorer-check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import integration_rung_replay as rp  # noqa: E402 -- first: it sets one thread before numpy loads
import numpy as np  # noqa: E402

from orion.substrate import integration_rung as ir  # noqa: E402
from orion.substrate import integration_rung_controls as ic  # noqa: E402

FAST = "32f31ab0e1"  # the code that made the recorded result
PLAIN = FAST + "~1"
IMPORT = "from orion.substrate import integration_rung as ir"
DRAWS = 200


def at_commit(commit: str, tag: str) -> tuple[types.ModuleType, dict]:
    """The controls module of a commit, using that commit's own scorer."""
    said, made = {}, None
    for name in ("integration_rung", "integration_rung_controls"):
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:orion/substrate/{name}.py"], capture_output=True, text=True, check=True).stdout
        said[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
        if name.endswith("controls"):
            if text.count(IMPORT) != 1:
                raise SystemExit(f"{commit}: the controls import the scorer in a way this check does not know")
            text = text.replace(IMPORT, f"import integration_rung_{tag} as ir")
        made = types.ModuleType(f"{name}_{tag}")
        made.__file__ = str(REPO / f"orion/substrate/{name}.py")
        sys.modules[made.__name__] = made
        exec(compile(text, f"{commit}:{name}.py", "exec"), made.__dict__)  # noqa: S102 -- this repo's own code
    if made.ir is ir:
        raise SystemExit("the check would compare the working tree with itself")
    return made, said


def worlds() -> dict[tuple[str, float], ic.World]:
    """Both versions at the three grains, as the replay builds them: each part's own habits, never how they move together."""
    rows, (waits, ms, owner, _) = rp.load_rows(), rp.load_waits()
    turns, seen = rp.her_times(rows)
    sittings, out = rp.load_sittings(), {}
    for version, outreach in (("main", False), ("with_outreach", True)):
        names = ir.part_names(outreach)
        mine, _ = ir.assign([r for r in rows if r.at >= 0], outreach=outreach)
        hourly = ir.window_grid(1.0)
        checks = ir.check_parts(ir.count_rows(mine, names, hourly), names, hourly)
        for h in ir.GRAINS:
            grid = ir.window_grid(h)
            counts = ir.count_rows(mine, names, grid)
            out[version, h] = ic.World(
                names=names, grid=grid, models=tuple(ic.fit_part(counts[:, i], grid.per_day) for i in range(len(names))),
                causes=rp.causes_on(grid, turns, seen, waits, ms, owner, names, sittings if outreach else None),
                turns=turns, waits=waits, waited_ms=ms, wait_owner=owner,
                can_fall_silent=tuple(checks[n].longest_silence_h >= 1 for n in names))
    return out


def specs(w: ic.World) -> list[tuple]:
    return [("independent", None, ic.LINKED), ("one_system", 0.3, ic.LINKED), ("one_system_own_queue", 0.4, ic.LINKED),
            ("copies", None, ("1_raw", "2_copies")), ("juniper", ("over_twelve_hours", 0.5), ic.SHARED),
            ("queue_all", ("one_after_another", 1.5), ic.SHARED), ("outage", None, ic.CORE), ("outage_unmarked", None, ic.CORE),
            ("pair", ("prime", "seeing", "juniper", "one_after_another", ic.drive_limit(w.models)), ic.SHARED),
            ("weekend", 0.8, ic.CORE + (ir.SLOW,))]


def kept(module: types.ModuleType) -> list:
    """Every Score the module's own scorer makes from now on. A pass that reuses another's score makes none, so none counts twice."""
    made, score = [], module.ir.score

    def keep(*a, **kw):
        made.append(score(*a, **kw))
        return made[-1]

    module.ir.score = keep
    return made


def gap(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(np.asarray(a) - np.asarray(b))
    if not np.isfinite(d).all():
        raise SystemExit("a cost is not a number, so it cannot be compared")
    return float(d.max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=4, help="simulated windows for each kind and cell")
    args = ap.parse_args()
    (plain, plain_sha), (fast, fast_sha) = at_commit(PLAIN, "plain"), at_commit(FAST, "fast")
    scores = {"plain": kept(plain), "fast": kept(fast), "now": kept(ic)}
    out: dict = {"real_window_scored": False, "plain": {"commit": PLAIN, "sha256": plain_sha}, "fast": {"commit": FAST, "sha256": fast_sha},
                 "null_draws": DRAWS, "windows_of_each_kind": args.windows, "cells": {}}
    for (version, h), w in worlds().items():
        same = {"other_verdict": 0, "other_p_real": 0, "other_weakest_cut": 0, "largest_gap_window": 0.0, "largest_gap_shifted_copies": 0.0}
        cell = {"scores": 0, "above": 0, "fast": dict(same), "now": dict(same), "cpu_sec": {"plain": 0.0, "fast": 0.0}}
        for spec in specs(w):
            for seed in range(args.windows):
                for name, module in (("plain", plain), ("fast", fast), ("now", ic)):
                    scores[name].clear()
                    t = time.process_time()
                    module.one_run(w, spec, seed, DRAWS)
                    if name != "now":
                        cell["cpu_sec"][name] += time.process_time() - t
                if not scores["plain"] or len({len(v) for v in scores.values()}) != 1:
                    raise SystemExit(f"{version} {h} {spec[0]}: not the same number of scores")
                cell["scores"] += len(scores["plain"])
                cell["above"] += sum(a.above for a in scores["plain"])
                for name in ("fast", "now"):
                    c = cell[name]
                    for a, b in zip(scores["plain"], scores[name]):
                        c["other_verdict"] += a.above != b.above
                        c["other_p_real"] += a.p_real != b.p_real
                        c["other_weakest_cut"] += a.cut != b.cut
                        c["largest_gap_window"] = max(c["largest_gap_window"], gap(a.costs, b.costs))
                        c["largest_gap_shifted_copies"] = max(c["largest_gap_shifted_copies"], gap(a.null_costs, b.null_costs))
        cell["cpu_sec"] = {k: round(v, 1) for k, v in cell["cpu_sec"].items()}
        out["cells"][f"{version} {h}h"] = cell
        print(version, h, cell, flush=True)
    cells = list(out["cells"].values())
    out["all"] = {k: sum(c[k] for c in cells) for k in ("scores", "above")} | {
        name: {k: (max if "gap" in k else sum)(c[name][k] for c in cells) for k in cells[0][name]} for name in ("fast", "now")}
    print(out["all"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
