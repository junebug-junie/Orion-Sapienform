"""What each motor speed actually does, fitted from stored roam segments.

    python -m orion.embodiment.roam.learn            # fit, print, store one row
    python -m orion.embodiment.roam.learn --no-store # fit and print only

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Learning from the rows").

Reads embodied_roam_segment. Each trace sample (orion/embodiment/roam/trace.py)
goes into a speed bin by its mean absolute motor value. Per bin:

* shift_per_s: camera shift per second with the motors at that speed
  (total shift / total seconds, so long samples count for more);
* stuck_share: the share of samples followed by "stuck" within 2 s;
* samples and seconds: how much data the two numbers rest on.

The "stopped" bin (motors at zero) is the camera's noise floor: shift with no
drive. A speed whose shift_per_s is no higher than that did not move the car.

The fit is stored as one JSON row in body_roam_motion_model. With no segments
it prints "no segments yet", writes nothing, and exits 0. It never invents a row.

Per bin it also stores the p50 and p95 of the per-sample shift rate. The p95 of the motors-off bin is
the camera's noise with its spread attached, and a stillness threshold has to clear the spread, not
the mean: that is what policy.stall_shift_px reads. Rows fitted before that column existed carry no
percentiles, and policy falls back to the mean for them.

What the fit implies for the body is printed under the table, and the service logs that whole block
after every roam ("roam_learned"). policy.py derives the implication; pace_policy.py holds the
numbers the body actually runs on. Printing the diff is what makes an aging snapshot visible.

The numbers are camera shift, not metres. See trace.py for the units.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.embodiment.roam import pace_policy, policy
from orion.embodiment.roam.policy import iter_rate_percentiles
from orion.embodiment.roam.trace import TraceSample, segment_samples

SPEED_BIN_WIDTH = 32
SPEED_MAX = 255
FITTED_BY_CLI = "roam.learn"
NO_SEGMENTS = "no segments yet"
DSN_ENVS = ("BODY_ROAM_DATABASE_URL", "DATABASE_URL")

SEGMENTS_SQL = "SELECT segment_id, roam_id, trace, events FROM embodied_roam_segment ORDER BY started_at"
TABLE_PRESENT_SQL = "SELECT to_regclass('embodied_roam_segment') IS NOT NULL"
INSERT_SQL = (
    "INSERT INTO body_roam_motion_model (model_id, fitted_at, segments, samples, bins, fitted_by) "
    "VALUES (:model_id, :fitted_at, :segments, :samples, CAST(:bins AS jsonb), :fitted_by)"
)


def speed_bin(speed: float) -> tuple[int, int]:
    """(low, high) of the bin a mean absolute motor value falls in. Zero is its own bin."""
    if speed <= 0:
        return (0, 0)
    lo = min(int((speed - 1) // SPEED_BIN_WIDTH) * SPEED_BIN_WIDTH + 1, SPEED_MAX)
    return (lo, min(lo + SPEED_BIN_WIDTH - 1, SPEED_MAX))


def fit_samples(samples: Iterable[TraceSample], *, exclude_coasting: bool = True) -> list[dict[str, Any]]:
    """One dict per speed bin that has data, slowest first. samples counts every sample. seconds counts only
    the ones whose camera shift was measured: it is what shift_per_s is divided by. shift_p50_per_s and
    shift_p95_per_s rank the same measured samples by their own rate, so the spread survives the average.

    When `exclude_coasting=True`, a stopped sample immediately following a non-zero motor command is
    excluded from the stopped bin because it measures deceleration/coasting rather than camera stillness.
    """
    acc: dict[tuple[int, int], dict[str, Any]] = {}
    prev_speed = 0.0
    for s in samples:
        sb = speed_bin(s.speed)
        is_coasting = exclude_coasting and (sb == (0, 0) and prev_speed > 0)
        prev_speed = s.speed
        if is_coasting:
            continue
        b = acc.setdefault(sb, {"samples": 0, "seconds": 0.0, "shift": 0.0, "stuck": 0,
                                "rates": []})
        b["samples"] += 1
        if s.shift_px is not None:
            b["seconds"] += s.dt_s
            b["shift"] += s.shift_px
            b["rates"].append(s.shift_px / s.dt_s)
        b["stuck"] += 1 if s.stuck_within_2s else 0
    out = []
    for (lo, hi), b in sorted(acc.items()):
        p50, p95 = iter_rate_percentiles(b["rates"])
        out.append({
            "speed_lo": lo, "speed_hi": hi, "samples": int(b["samples"]), "seconds": round(b["seconds"], 3),
            "shift_per_s": round(b["shift"] / b["seconds"], 4) if b["seconds"] > 0 else None,
            "shift_p50_per_s": p50, "shift_p95_per_s": p95,
            "stuck_share": round(b["stuck"] / b["samples"], 4),
        })
    return out


def fit(segments: Sequence[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The motion model of these segments, or None when they hold no sample."""
    acc_samples: list[TraceSample] = []
    used = 0
    for seg in segments:
        got = segment_samples(seg)
        if got:
            used += 1
            # Track coasting strictly within each segment so segment boundaries never bleed.
            prev_speed = 0.0
            for s in got:
                if speed_bin(s.speed) == (0, 0) and prev_speed > 0:
                    prev_speed = s.speed
                    continue
                prev_speed = s.speed
                acc_samples.append(s)
    if not acc_samples:
        return None
    return {"segments": used, "samples": len(acc_samples), "bins": fit_samples(acc_samples, exclude_coasting=False)}


def format_table(model: Mapping[str, Any]) -> str:
    lines = [f"{model['segments']} segments, {model['samples']} samples",
             f"{'speed':>9}  {'samples':>7}  {'seconds':>8}  {'shift/s':>8}  {'p95/s':>8}  {'stuck<2s':>8}"]
    for b in model["bins"]:
        name = "stopped" if b["speed_hi"] == 0 else f"{b['speed_lo']}-{b['speed_hi']}"
        rate = "-" if b["shift_per_s"] is None else f"{b['shift_per_s']:.2f}"
        p95 = b.get("shift_p95_per_s")
        p95_s = "-" if p95 is None else f"{p95:.2f}"
        lines.append(f"{name:>9}  {b['samples']:>7}  {b['seconds']:>8.1f}  {rate:>8}  {p95_s:>8}  "
                     f"{b['stuck_share'] * 100:>7.1f}%")
    return "\n".join(lines)


def implied_text(model: Mapping[str, Any]) -> str:
    """What this fit says the pace table and the stillness threshold should be, and how far that is from
    the numbers the body runs on now (pace_policy.py). Reads only the fit: it stores nothing and sends
    nothing. The roam service logs this after every roam, so a fit that has outgrown the checked-in
    numbers is visible in the record instead of only here."""
    pol = policy.policy_from_fit(model, table=pace_policy.PACE_SPEEDS)
    diff = pol.diff_against(pace_policy.PACE_SPEEDS, pace_policy.STALL_SHIFT_PX)
    if pol.fallback:
        # The fallback number is not the fit's opinion, so it is not drift either.
        diff = tuple(d for d in diff if not d.startswith("stall_shift_px"))
    lines = ["the fit implies:"]
    lines.append("  pace " + " ".join(f"{w}={pol.pace_speeds[w]}" for w in policy.PACE_ORDER)
                 + f"   (the body runs {', '.join(f'{w}={pace_policy.PACE_SPEEDS[w]}' for w in policy.PACE_ORDER)})")
    lines.append(f"  stall_shift_px={pol.stall_shift_px}"
                 + ("  <- this fit derives nothing, that is the hand-picked fallback, not a finding"
                    if pol.fallback else "")
                 + f"   (the body runs {pace_policy.STALL_SHIFT_PX})")
    if diff:
        lines.append(f"  drift from pace_policy.py ({pace_policy.FIT_ID}):")
        lines.extend(f"    {d}" for d in diff)
    elif not pol.endorsed:
        lines.append(
            f"  NOT KNOWN: this fit endorses no bins; pace_policy.py ({pace_policy.FIT_ID}) "
            "stands on the checked-in values, not on this fit"
        )
    elif pol.fallback:
        lines.append(
            f"  pace matches pace_policy.py ({pace_policy.FIT_ID}); "
            "stall_shift_px stands on fallback (fit sets no threshold)"
        )
    else:
        lines.append(f"  matches pace_policy.py ({pace_policy.FIT_ID})")
    for name in pol.refused:
        lines.append(f"  refused: {name}")
    return "\n".join(lines)


# ------------------------------------------------------------------ database (thin)
def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, (str, bytes)) else v


def load_segments(conn: Any) -> Optional[list[dict[str, Any]]]:
    """Every stored segment's trace and events. None when the table does not exist yet."""
    from sqlalchemy import text

    if not conn.execute(text(TABLE_PRESENT_SQL)).scalar():
        return None
    rows = conn.execute(text(SEGMENTS_SQL)).mappings().all()
    return [{"segment_id": r["segment_id"], "roam_id": r["roam_id"], "trace": _json(r["trace"]),
             "events": _json(r["events"])} for r in rows]


def store_model(conn: Any, model: Mapping[str, Any], *, fitted_by: str, now: Optional[datetime] = None) -> str:
    from sqlalchemy import text

    model_id = f"motion-{uuid.uuid4().hex[:16]}"
    conn.execute(text(INSERT_SQL), {
        "model_id": model_id, "fitted_at": now or datetime.now(timezone.utc), "segments": model["segments"],
        "samples": model["samples"], "bins": json.dumps(model["bins"]), "fitted_by": fitted_by,
    })
    return model_id


def learn_once(conn: Any, *, store: bool = True, fitted_by: str = FITTED_BY_CLI,
               now: Optional[datetime] = None) -> tuple[Optional[dict[str, Any]], Optional[str], str]:
    """Fit from the database. Returns (model or None, stored model id or None, what to print)."""
    segments = load_segments(conn)
    if segments is None:
        return None, None, f"{NO_SEGMENTS} (the table embodied_roam_segment does not exist)"
    model = fit(segments)
    if model is None:
        return None, None, NO_SEGMENTS
    model_id = store_model(conn, model, fitted_by=fitted_by, now=now) if store else None
    tail = f"\nstored as {model_id} in body_roam_motion_model" if model_id else "\nnot stored (--no-store)"
    return model, model_id, format_table(model) + tail + "\n" + implied_text(model)


@lru_cache(maxsize=1)
def _engine(dsn: str):
    from sqlalchemy import create_engine

    return create_engine(dsn)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m orion.embodiment.roam.learn", description=__doc__.split("\n")[0])
    parser.add_argument("--dsn", default=None, help=f"Postgres URL. Default: the env {' or '.join(DSN_ENVS)}.")
    parser.add_argument("--no-store", action="store_true", help="print the table, store nothing")
    args = parser.parse_args(argv)
    dsn = args.dsn or next((os.environ[k] for k in DSN_ENVS if os.environ.get(k)), None)
    if not dsn:
        print(f"no database URL: give --dsn or set {' or '.join(DSN_ENVS)}", file=sys.stderr)
        return 2
    engine = _engine(dsn)
    try:
        with engine.begin() as conn:
            _, _, text_out = learn_once(conn, store=not args.no_store)
    finally:
        engine.dispose()
    print(text_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
