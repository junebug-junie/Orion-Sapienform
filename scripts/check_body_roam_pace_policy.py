#!/usr/bin/env python3
"""Does the newest fit of the body's own motion still support the pace table and stall threshold the
car runs on? Read only: it stores nothing, sends nothing, and touches no car.

    python3 scripts/check_body_roam_pace_policy.py
    python3 scripts/check_body_roam_pace_policy.py --dsn postgresql://user:pass@host/db

With no --dsn it reads the first of $BODY_ROAM_DATABASE_URL, $DATABASE_URL, $ORION_CURIOSITY_PG_DSN, and
if none is set it goes through scripts/orion_sql_read.py, which uses docker exec. Either way the role is
read-only: one select, no writes.

Why it exists: the numbers the body runs on (orion/embodiment/roam/pace_policy.py -> ROAM_PACE_SPEEDS
in orion/embodiment/body_motion_table.py, STALL_SHIFT_PX in services/orion-body-runtime/app/roam.py)
are derived from a fit and CHECKED IN, not computed at run time. That is deliberate: the spec says no
model supplies a speed, and the Pi process has no database to read one from. The cost of checking them
in is that they age. This script pays that cost back: it re-derives the two numbers from the newest row
of body_roam_motion_model and prints what has moved.

Exit 0: the checked-in numbers are what the newest fit derives. Exit 1: they are not — the lines name
each move, and changing them is a PR to review, with the fit id and the receipts in the description.
Exit 2: nothing is known — the table could not be read, has no rows, or the newest fit supports no
numbers at all (too few samples). "Cannot tell" is never reported as agreement.

A fit changes every roam (orion-body-roam calls learn after each one), so exit 1 is expected now and
then. It is not an alarm about the car: it says the difference between what the body has measured and
what it commands is now big enough that a person should look at it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from orion.embodiment.roam import learn, pace_policy, policy  # noqa: E402

SQL = ("select model_id, fitted_at, segments, samples, bins from body_roam_motion_model "
       "order by fitted_at desc limit 1")

# Where to look for a Postgres URL before falling back to the read-only door. The first two are what
# orion-body-roam itself uses (learn.py); the third is the read-only URL `dig` runs on.
DSN_ENVS = learn.DSN_ENVS + ("ORION_CURIOSITY_PG_DSN",)


def _read_door() -> Optional[dict[str, Any]]:
    """The newest fit, through Orion's own read role (scripts/orion_sql_read.py). None if it cannot be read."""
    from orion_sql_read import argv as sql_argv

    try:
        proc = subprocess.run(sql_argv(SQL), capture_output=True, text=True, timeout=90, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"cannot read: {exc}", file=sys.stderr)
        return None
    if proc.returncode != 0:
        print(f"cannot read: {proc.stderr.strip() or 'psql exited ' + str(proc.returncode)}", file=sys.stderr)
        return None
    line = next((ln for ln in proc.stdout.splitlines() if ln.strip()), "")
    if not line:
        return {}
    parts = line.split("|", 4)
    if len(parts) != 5:
        print(f"cannot read: unexpected row shape: {line[:120]}", file=sys.stderr)
        return None
    model_id, fitted_at, segments, samples, bins = parts
    return {"model_id": model_id, "fitted_at": fitted_at, "segments": int(segments),
            "samples": int(samples), "bins": json.loads(bins)}


def _read_dsn(dsn: str) -> Optional[dict[str, Any]]:
    try:
        from sqlalchemy import create_engine, text
    except ImportError as exc:
        print(f"cannot read over TCP: {exc}", file=sys.stderr)
        return None

    engine = create_engine(dsn)
    try:
        with engine.connect() as conn:
            row = conn.execute(text(SQL)).mappings().first()
    except Exception as exc:                                    # any driver/permission failure is "cannot read"
        print(f"cannot read: {exc}", file=sys.stderr)
        return None
    finally:
        engine.dispose()
    if row is None:
        return {}
    bins = row["bins"]
    return {"model_id": row["model_id"], "fitted_at": str(row["fitted_at"]), "segments": row["segments"],
            "samples": row["samples"], "bins": json.loads(bins) if isinstance(bins, (str, bytes)) else bins}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/check_body_roam_pace_policy.py", description=__doc__.splitlines()[0])
    ap.add_argument("--dsn", default=None, help="Postgres URL. Default: the env "
                    + " or ".join(DSN_ENVS) + ", and if none is set, Orion's read-only door (docker exec, role orion_readonly).")
    args = ap.parse_args(argv)

    env_key = next((k for k in DSN_ENVS if os.environ.get(k)), None)
    dsn = args.dsn or (os.environ.get(env_key) if env_key else None)
    row: Optional[dict[str, Any]] = None
    if dsn:
        print(f"reading over TCP ({'--dsn' if args.dsn else f'${env_key}'})")
        row = _read_dsn(dsn)
        if row is None and not args.dsn:
            print("falling back to scripts/orion_sql_read.py (docker exec, role orion_readonly)")
            row = _read_door()
    else:
        print("reading through scripts/orion_sql_read.py (docker exec, role orion_readonly)")
        row = _read_door()
    if row is None:
        return 2
    if not row:
        print("no fit: body_roam_motion_model has no rows. Run python -m orion.embodiment.roam.learn after a roam.")
        return 2

    print(f"newest fit: {row['model_id']} fitted_at {row['fitted_at']} "
          f"({row['segments']} segments, {row['samples']} samples)")
    pol = policy.policy_from_fit(row, tick_s=pace_policy.TICK_S, table=pace_policy.PACE_SPEEDS)
    print(policy.format_policy(pol, fit_id=str(row["model_id"]), fitted_at=str(row["fitted_at"])))
    print(f"checked in (pace_policy.py, {pace_policy.FIT_ID} fitted_at {pace_policy.FITTED_AT}): "
          + " ".join(f"{w}={pace_policy.PACE_SPEEDS[w]}" for w in policy.PACE_ORDER)
          + f" stall_shift_px={pace_policy.STALL_SHIFT_PX}")

    if not pol.endorsed:
        print("NOT KNOWN: this fit endorses no speed bins (see the refused lines above). "
              "The checked-in numbers stand on the older fit, not on this one.")
        return 2
    diff = pol.diff_against(pace_policy.PACE_SPEEDS, pace_policy.STALL_SHIFT_PX)
    if pol.fallback:
        # When the fit sets no stillness threshold (quiet camera p95=0.0 or pre-percentile row),
        # only compare the endorsed pace speeds; stall_shift_px stands on the checked-in fallback.
        diff = tuple(d for d in diff if not d.startswith("stall_shift_px"))
    if not diff:
        if pol.fallback:
            print("MATCH: pace speeds match this fit; stall_shift_px stands on fallback (fit sets no threshold).")
        else:
            print("MATCH: the body runs what this fit derives.")
        return 0
    print("DRIFT — what this fit says the body should run on instead:")
    for d in diff:
        print(f"  {d}")
    print("Changing them is a PR: pace_policy.py (the numbers and their receipts), and the pins in "
          "orion/embodiment/tests/test_body_motion_table.py and "
          "services/orion-body-runtime/tests/test_motion_table.py.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
