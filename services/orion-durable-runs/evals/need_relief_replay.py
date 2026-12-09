"""Replay eval: learn relief (needs-not-cost Patch 3, M3) over the last 30 days of live Postgres, read-only.

Runs the SAME reads (app.relief_store.read_inputs) and the SAME fold (app.relief_store.compute ->
orion/physiology/need_history.py -> orion/physiology/relief.py) the live learner runs, on a read-only session.
Writes nothing to the database.

Reports, honestly:
* where each need's series came from, and which needs could NOT be reconstructed (and why);
* metric gate step 4 for every reconstructed need: share of samples at rest (0), whether it returns to 0 after a
  deficit, the longest run pinned at one nonzero value, and a decay check (a geometric fall to 0 with no input);
* every family x need test, the Benjamini-Hochberg survivors at FDR 10%, and the acceptance check (>= 3 survivors).

Usage (from the repo root):
    PYTHONPATH=.:services/orion-durable-runs .venv/bin/python services/orion-durable-runs/evals/need_relief_replay.py \
        [--dsn postgresql://postgres:postgres@localhost:55432/conjourney] [--days 30] [--json out.json]
Exit 0 when at least 3 pairs survive BH, 1 when fewer (acceptance FAIL), 2 when the read fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
SERVICE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(SERVICE)]

from app.relief_store import compute, read_inputs  # noqa: E402
from orion.integration.organs import load_organs  # noqa: E402
from orion.physiology.families import load_families  # noqa: E402
from orion.physiology.need_history import Tick, build_series  # noqa: E402

DEFAULT_DSN = os.environ.get("ORION_RELIEF_REPLAY_DSN", "postgresql://postgres:postgres@localhost:55432/conjourney")
ACCEPT_SURVIVORS = 3


class ReadOnlyPool:
    """The psycopg pool shape relief_store reads through, on one read-only connection per use."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    @asynccontextmanager
    async def connection(self):
        import psycopg
        from psycopg.rows import dict_row

        conn = await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row,
                                                     options="-c default_transaction_read_only=on")
        try:
            yield conn
        finally:
            await conn.close()


def rest_check(series) -> dict:
    """Metric gate step 4 on one need series: does it rest at 0, return to 0, pin, or decay to 0?"""
    v = list(series.values)
    if not v:
        return {"samples": 0}
    zero = sum(1 for x in v if x == 0.0)
    returns = sum(1 for a, b in zip(v, v[1:]) if a > 0.0 and b == 0.0)
    longest, run, prev = 0, 0, None
    for x in v:
        run = run + 1 if (x == prev and x != 0.0) else (1 if x != 0.0 else 0)
        longest, prev = max(longest, run), x
    ratios = [b / a for a, b in zip(v, v[1:]) if a > 0 and 0 < b < a]
    geometric = (len(ratios) >= 10 and max(ratios) - min(ratios) < 1e-3)
    return {"samples": len(v), "share_at_rest": round(zero / len(v), 4), "returns_to_rest": returns,
            "min": round(min(v), 4), "max": round(max(v), 4), "distinct": len(set(round(x, 4) for x in v)),
            "longest_pinned_nonzero_run": longest, "geometric_decay_suspect": geometric}


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--allowance", type=float, default=30.0, help="activity allowance, USD/month (Juniper: 30)")
    ap.add_argument("--tz", default="America/Denver")
    ap.add_argument("--json", default=None, help="also write the full report here")
    args = ap.parse_args()

    hi = datetime.now(timezone.utc)
    lo = hi - timedelta(days=args.days)
    registry = load_organs()
    fams, err = load_families(ROOT / "config/physiology/families.yaml")
    if fams is None:
        print(f"families config unreadable: {err}")
        return 2
    lanes = {f: list(c.lanes) for f, c in fams.families.items()}
    try:
        inputs = await read_inputs(ReadOnlyPool(args.dsn), lo=lo, hi=hi, own_kinds=list(registry.kinds_of("prime")),
                                   registered_kinds=sorted(registry.organ_of))
    except Exception as exc:  # noqa: BLE001
        print(f"READ FAILED: {type(exc).__name__}: {exc}")
        return 2
    tz = ZoneInfo(args.tz)
    est, source, counts = compute(inputs, lo=lo, hi=hi, tz=tz, allowance=args.allowance, family_lanes=lanes)
    # The same series, for the rest-point check (compute folds them; rebuild for the report).
    from app.relief_store import _utc
    from orion.physiology.body import EnergyHour, EnergyPrice
    ticks = [Tick(at=_utc(r["generated_at"]), heat=r.get("heat"), energy=r.get("energy"), lanes=r.get("lanes"),
                  needs=r.get("needs")) for r in inputs["ticks"]]
    series, _ = build_series(
        ticks=ticks, start=lo, end=hi, tz=tz,
        energy_hours=[EnergyHour(_utc(r["hour_start"]), float(r["kwh"])) for r in inputs["hours"] if r.get("kwh") is not None],
        energy_prices=[EnergyPrice(_utc(r["hour_start"]), float(r.get("marginal_usd_per_kwh") or r.get("marginal_unweighted")))
                       for r in inputs["prices"] if (r.get("marginal_usd_per_kwh") or r.get("marginal_unweighted")) is not None],
        allowance=args.allowance, message_times=[_utc(r["at"]) for r in inputs["msgs"]],
        surprise_rows=[{"occurred_at": _utc(r["occurred_at"]), "surprise_nats": r["surprise_nats"],
                        "first_used_at": _utc(r.get("first_used_at"))} for r in inputs["surprises"]])
    gate = {n: rest_check(s) for n, s in sorted(series.items())}
    survivors = [e for e in est if e.bh_pass]
    # Acceptance counts RELIEF only: a pair that survives BH with r < 0 says the need got WORSE after the act
    # (a cost, or a confound the strata miss), not that the act relieves it.
    relief = [e for e in survivors if e.r > 0]
    tested = [e for e in est if e.n >= 3]
    real = [e for e in est if e.status in ("tested", "too_few_pairs")]   # the BH family (m)
    by_status = {s: sum(1 for e in est if e.status == s) for s in ("tested", "too_few_pairs", "no_closes", "no_series")}
    unlearnable = sum(1 for e in real if not e.learnable)
    report = {
        "window": [lo.isoformat(), hi.isoformat()], "counts": counts, "need_sources": source, "rest_check": gate,
        "tests_total": len(real), "rows_total": len(est), "by_status": by_status,
        "unlearnable_in_window": unlearnable, "tests_with_3_pairs": len(tested), "bh_survivors": len(survivors), "relief_survivors": len(relief),
        "worsening_survivors": len(survivors) - len(relief),
        "learned": sum(1 for e in est if e.learned), "accept_min_survivors": ACCEPT_SURVIVORS,
        "survivors": [e.__dict__ for e in sorted(survivors, key=lambda e: e.p_value)],
        "smallest_p": [e.__dict__ for e in sorted(tested, key=lambda e: e.p_value)[:15]],
    }
    print(f"window {lo:%Y-%m-%d %H:%M}Z .. {hi:%Y-%m-%d %H:%M}Z")
    print("inputs:", json.dumps(counts))
    print("need sources:")
    for n, s in sorted(source.items()):
        print(f"  {n:<11} {s}")
    print("metric gate step 4 (rest point) per reconstructed need:")
    for n, g in gate.items():
        print(f"  {n:<11} {json.dumps(g)}")
    print(f"rows by status: {json.dumps(by_status)}; tests that can never reach n >= 30 in this window "
          f"(slow families): {unlearnable}")
    print(f"tests: {len(real)} family x need in BH ({len(tested)} with >= 3 matched episodes); "
          f"BH survivors at FDR 10%: {len(survivors)} ({len(relief)} relief r>0, {len(survivors) - len(relief)} "
          f"worsening r<0); learned (BH and n >= 30): {report['learned']}")
    print("relief survivors (family, need, n, r):")
    for e in sorted(relief, key=lambda e: -e.r):
        print(f"  {e.family:<32} {e.need:<10} n={e.n:<4} r={e.r}")
    print("smallest p (family, need, n, mean_drop, se, p, bh):")
    for e in sorted(tested, key=lambda e: e.p_value)[:15]:
        print(f"  {e.family:<32} {e.need:<10} n={e.n:<4} drop={e.mean_drop!s:<10} se={e.se!s:<10} "
              f"p={e.p_value:.3g} bh={e.bh_pass} r={e.r}")
    verdict = "PASS" if len(relief) >= ACCEPT_SURVIVORS else "FAIL"
    print(f"acceptance (>= {ACCEPT_SURVIVORS} BH survivors with r > 0): {verdict}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
