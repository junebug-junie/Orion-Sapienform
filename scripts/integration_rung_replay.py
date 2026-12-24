#!/usr/bin/env python3
"""Does Orion act as one system? Organs as the parts. Read-only, offline (issue #3296, step B2).

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7).

    .venv/bin/python scripts/integration_rung_replay.py --out <dir>               # controls only
    .venv/bin/python scripts/integration_rung_replay.py --out <dir> --score-real  # the one real run (patch 2)

Without --score-real nothing computes how the real parts line up with each other. The controls use each
real part's own habits, Juniper's real turn times and the real GPU queue, and nothing else.
With it, the controls run first in the same process, and one failure means no real score.

Reads through scripts/orion_sql_read.py, so as Orion's own read login: Orion can rerun every number.
Aggregates only are written. No text of any experience leaves the database.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.substrate import integration_rung as ir  # noqa: E402
from orion.substrate import integration_rung_controls as ic  # noqa: E402
from orion.substrate import integration_rung_load as load  # noqa: E402
from orion.substrate.integration_rung_load import (  # noqa: E402, F401 -- names the tests and the real run reach through this script
    ELSE, NEEDED, NO_HEALTH_RECORD, OTHER_HOLDERS, WORKFLOW_PART, causes_on, her_times, pool_runner, to_grid, wait_part,
)

SEED = 3296
WINDOW = load.FIXED
COUNT_QUERIES = load.count_queries(WINDOW)


def read(sql: str) -> list[list[str]]:
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "orion_sql_read.py"), " ".join(sql.split())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"integration_rung_replay: read failed: {(p.stderr or p.stdout).strip()[:400]}")
    return [line.split("|") for line in p.stdout.splitlines() if line]


# The loading code is orion/substrate/integration_rung_load.py, shared with the weekly run. Here it always reads the
# fixed window, with this script's own reader.


def load_rows() -> list[ir.Row]:
    return load.load_rows(read, WINDOW)


def load_waits() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    return load.load_waits(read, WINDOW)


def load_sittings() -> tuple[np.ndarray, np.ndarray]:
    return load.load_sittings(read, WINDOW)


def missing_hours() -> tuple[np.ndarray, dict]:
    try:
        return load.missing_hours(read, WINDOW)
    except load.CannotMeasure as exc:
        raise SystemExit(str(exc)) from exc


def reach_table() -> dict:
    return load.reach_table(read, WINDOW)


def save(where: Path, out: dict) -> None:
    where.mkdir(parents=True, exist_ok=True)
    (where / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=ic.RUNS)
    ap.add_argument("--workers", type=int, default=4, help="the server also runs Orion: more workers slow them down")
    ap.add_argument("--main-only", action="store_true", help="a quick look: main version and main grain only")
    ap.add_argument("--score-real", action="store_true", help="patch 2 only: score the real window if every control passes")
    args = ap.parse_args()
    if args.score_real and (args.runs < ic.RUNS or args.main_only):
        ap.error(f"--score-real needs the full controls: at least {ic.RUNS} runs each, and not --main-only")
    t0 = time.time()
    out: dict = {
        "spec": ir.SPEC_REVISION, "changed_from_rev_6": list(ir.DEPARTURES), "generated_at": datetime.now(timezone.utc).isoformat(), "parts_hash": ir.parts_hash(),
        "seeds": {"controls": "0 to runs - 1, mixed with the control's name", "real": SEED},
        "window": {"from": ir.WINDOW_START, "to": ir.WINDOW_END, "hours": ir.WINDOW_HOURS}, "real_window_scored": False,
        "count_queries": {k: {"sql": q, "rows": read(q)} for k, q in COUNT_QUERIES.items()},
    }
    out["census"] = load.census({k: int(n) for k, n in read(load.census_query(WINDOW))}, WINDOW)
    print("census: " + ", ".join(f"{k} {v['rows']} ({v['part'] or 'left out'})" for k, v in out["census"].items()))
    out["reach"] = reach_table()
    rows = load_rows()
    waits, ms, owner, out["gpu_waits"] = load_waits()
    down, out["missing"] = missing_hours()
    sittings = load_sittings()
    turns, seen = her_times(rows)
    inside = [r for r in rows if r.at >= 0]
    out["juniper"] = {"turns_in_window": int((turns >= 0).sum()),
                      "hours_seen_in_the_house": len({int(h) for h in seen if h >= 0})}
    hourly = ir.window_grid(1.0)
    print(f"GPU waits: {out['gpu_waits']['rows_by_part']}; holders not placed: {out['gpu_waits']['holders_not_placed'] or 'none'}")
    out["versions"] = {}
    worlds = {}
    for version, outreach in (("main", False), ("with_outreach", True))[:1 if args.main_only else 2]:
        names = ir.part_names(outreach)
        mine, dropped = ir.assign(inside, outreach=outreach)
        kept, copies = ir.drop_copies(mine)
        checks = ir.check_parts(ir.count_rows(mine, names, hourly), names, hourly)
        rec = out["versions"][version] = {
            "rows_by_part": dict(Counter(r.part for r in mine)), "rows_dropped": dropped, "pass_2": copies,
            "parts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in asdict(v).items()} for k, v in checks.items()},
        }
        print(f"[{version}] rows {rec['rows_by_part']}; pass 2: {copies['shared_job_ids']} shared job ids, "
              f"{copies['rows_removed']} rows out, by pair {copies['ids_by_pair']}")
        # The version with outreach is printed although outreach just misses the hours line (spec, "The second version").
        bad = {k: v.dropped for k, v in checks.items() if v.dropped and not (k == ir.OUTREACH and "active" in v.dropped)}
        if bad:
            rec["refused"] = "; ".join(f"{k} dropped: {why}" for k, why in bad.items())
            continue
        rec["controls"] = {}
        for h in ir.GRAINS[:1 if args.main_only else None]:
            grid = ir.window_grid(h)
            causes = causes_on(grid, turns, seen, waits, ms, owner, names, sittings if outreach else None)
            world = load.make_world(grid, mine, names, checks, causes, turns, waits, ms, owner)
            worlds[version, h] = (world, mine)
            c = ic.run_controls(world, pool_runner(world, args.workers), runs=args.runs)
            c["simulated_parts"] = {n: {"spread": round(m.spread, 3), "stay": round(m.stay, 3)} for n, m in zip(names, world.models)}
            rec["controls"][f"{h}h"] = c
            print(f"[{version}] {h} h controls: {'passed' if c['passed'] else 'FAILED'}; can see: {ic.detectable_text(c)}")
            for title in ("failures", "not_tested", "leaks_beyond_the_limit"):
                for f in c[title]:
                    print(f"    {title.replace('_', ' ')}: {f}")
            for p, why in c["passes_not_measured"].items():
                print(f"    not measured: {p} {why}")
            print("    not ruled out (pass 3a above with no link): "
                  + ", ".join(f"{k} {v[ir.HEADLINE]['above']:.0%}" for k, v in c["7_slow_changes"].items()), flush=True)
            save(args.out, out)  # the whole run takes over an hour: a run that is stopped keeps the steps it finished
    if args.score_real:
        from scripts.integration_rung_real import score_real  # kept apart so a controls run cannot reach it
        # Saved as soon as the scores exist, and again after the side checks: a real result is never lost.
        score_real(out, worlds, down, to_grid, read, seed=SEED, save=lambda: save(args.out, out))
    out["runtime_s"] = round(time.time() - t0, 1)
    save(args.out, out)
    print(f"real window scored: {out['real_window_scored']}; runtime {out['runtime_s']} s; {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
