"""Replay the series break over real stored bets, hour by hour (read-only eval).

    POSTGRES_URI=postgresql://... python -P -m orion.self_monitor.series_replay [--days 7] [--step-hours 6] [--json]

Reads every self-monitor source once, adapts the rows the way the live organ does
(``collect.adapt_rows``), then steps ``now`` back through the last ``--days`` and, at each step, reduces
the window with the real ``reduce_bets``. For every faculty that holds more than one ``belief_key`` in some
step's window it prints, per step: the keys, how the break reads (``switch`` / ``side_by_side``), the bets
the grade holds out, and the faculty's candidate status, graded count and reliability. A switch shows the hold
(status unchanged while the new key has fewer than ``SERIES_CUTOVER`` graded answers) and then the cut-over.

Candidate status, not held status: hysteresis is the host's (``advance``), and this reads the window alone.
Shared bet primitives Patch C, acceptance 6 (Orion's review of #4100).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional, Sequence

from orion.schemas.self_monitor import SettledBetV1
from orion.self_monitor.catalog import UNGRADEABLE
from orion.self_monitor.record import WINDOW_DAYS, reduce_bets, series_break, series_shape


def _reads(shape: Optional[str], held: frozenset[str]) -> str:
    if shape is None:
        return "one_key"
    if shape == "switch" and not held:
        return "switch_blended"  # the older keys are too thin to grade alone, so both blend (record.py)
    return shape


def replay_series(bets: Sequence[SettledBetV1], steps: Iterable[datetime], *,
                  window_days: float = WINDOW_DAYS) -> dict[str, list[dict[str, Any]]]:
    """faculty -> one row per step, for faculties with two or more belief keys in some step's window."""
    out: dict[str, list[dict[str, Any]]] = {}
    by_faculty: dict[str, list[SettledBetV1]] = {}
    for bet in bets:
        by_faculty.setdefault(bet.faculty, []).append(bet)
    for now in steps:
        start = now - timedelta(days=window_days)
        records = None
        for faculty, fbets in sorted(by_faculty.items()):
            keys = sorted({b.belief_key for b in fbets if b.belief_key and start <= b.settled_at <= now})
            if len(keys) < 2 and faculty not in out:
                continue
            if records is None:
                records = {r.faculty: r for r in reduce_bets(bets, now=now, window_days=window_days,
                                                              ungradeable=UNGRADEABLE)}
            held, note = series_break(fbets, now=now, window_days=window_days)
            shape = series_shape(fbets, now=now, window_days=window_days)
            rec = records.get(faculty)
            out.setdefault(faculty, []).append({
                "at": now.isoformat(), "keys": keys,
                "reads": _reads(shape, held),
                "held_out": len(held),
                "status": rec.candidate_status if rec else None,
                "n_graded": rec.n_graded if rec else 0,
                "reliability": None if rec is None or rec.reliability is None else round(rec.reliability, 3),
                "note": note,
            })
    return out


def _live_bets(postgres_url: str, since: datetime) -> tuple[list[SettledBetV1], list[str]]:
    from sqlalchemy import text

    from orion.self_monitor.collect import SOURCES, adapt_rows, first_line
    from orion.self_monitor.report import _engine

    engine = _engine(postgres_url)
    bets: list[SettledBetV1] = []
    errors: list[str] = []
    for name, sql, adapt in SOURCES:
        try:
            with engine.connect() as conn:
                rows = [dict(r._mapping) for r in conn.execute(text(sql), {"since": since})]
        except Exception as exc:  # named, never silent
            errors.append(f"{name}: {first_line(exc)}")
            continue
        got, err = adapt_rows(name, rows, adapt)
        bets.extend(got)
        if err:
            errors.append(err)
    return bets, errors


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=7.0)
    parser.add_argument("--step-hours", type=float, default=6.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    url = os.environ.get("POSTGRES_URI") or os.environ.get("DATABASE_URL")
    if not url:
        print("POSTGRES_URI or DATABASE_URL required", file=sys.stderr)
        return 2
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    bets, errors = _live_bets(url, now - timedelta(days=args.days + WINDOW_DAYS))
    n = int(args.days * 24 / args.step_hours)
    steps = [now - timedelta(hours=args.step_hours * i) for i in range(n, -1, -1)]
    result = replay_series(bets, steps)
    if args.json:
        print(json.dumps({"bets": len(bets), "source_errors": errors, "faculties": result}, indent=2))
    else:
        print(f"{len(bets)} bets read; faculties with two or more belief keys in a window: {len(result)}")
        for faculty, rows in result.items():
            print(f"\n{faculty}")
            for r in rows:
                rel = "  -  " if r["reliability"] is None else f"{r['reliability']:5.0%}"
                print(f"  {r['at'][:16]}  {r['reads']:<14} keys={len(r['keys'])} held_out={r['held_out']:>4} "
                      f"{r['status'] or '-':<13} graded={r['n_graded']:>4} works={rel}")
        for err in errors:
            print(f"SOURCE ERROR {err}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
