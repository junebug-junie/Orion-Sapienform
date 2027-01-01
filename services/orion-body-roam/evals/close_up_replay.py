"""Does the blurred close-up rule (orion-vision-retina app/floor_nav.py, CLOSE_UP_SHARPEST) hold on real looks?

Reads stored car looks and prints numbers only. It never prints, copies or writes a picture: they show a private home.
The percept store keeps a car look for about 50 hours, so run it soon after a roam.

    python scripts/orion_sql_read.py "SELECT look_sha256, roam_id FROM body_roam_decision WHERE decided_at > '...' \\
        AND look_sha256 IS NOT NULL" | python services/orion-body-roam/evals/close_up_replay.py --percepts /mnt/orion-percepts

A look that the car itself called a close-up has no picture address in its row, so it is not in here: this finds the
close-ups that the car missed. evals/stopping_distance.py counts the ones it called, against what the eyes read.

Look at the looks nearest the line by hand before you trust the split: the rule knows sharpness, not what is there.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services" / "orion-vision-retina"))

from app import floor_nav as fn  # noqa: E402

ROW = re.compile(r"^([0-9a-f]{64})\|(\S+)\s*$")


def judge(frame: np.ndarray) -> dict:
    """One look through the reflex, with the rule and without it."""
    out = fn.FloorNav().update(0.0, frame)
    line, fn.CLOSE_UP_SHARPEST = fn.CLOSE_UP_SHARPEST, 0.0
    try:
        before = fn.FloorNav().update(0.0, frame)
    finally:
        fn.CLOSE_UP_SHARPEST = line
    return {"sharpest": out["sharpest"], "close_up": out["close_up"], "blind": not before["floor_seen"],
            "ahead_before": min(before["free"][3:6])}


def summary(rows: list[dict]) -> str:
    lit = [r for r in rows if not r["blind"]]
    hit = [r for r in lit if r["close_up"]]
    rest = sorted(r["sharpest"] for r in lit if not r["close_up"])
    return "\n".join([
        f"looks {len(rows)}, too dark or flat to judge {len(rows) - len(lit)}, lit {len(lit)}",
        f"line {fn.CLOSE_UP_SHARPEST}: close-ups {len(hit)}, of them the car would have driven on before "
        f"{sum(r['ahead_before'] >= 0.25 for r in hit)}",
        f"sharpest close-up {max((r['sharpest'] for r in hit), default=None)}, "
        f"softest five of the rest {rest[:5]}",
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--percepts", type=Path, required=True)
    args = ap.parse_args()
    from PIL import Image

    rows, gone = [], 0
    for line in sys.stdin:
        m = ROW.match(line)
        if not m:
            continue
        path = args.percepts / f"{m[1]}.bin"
        if not path.exists():
            gone += 1
            continue
        with Image.open(path) as im:
            rows.append(judge(np.asarray(im.convert("RGB"))))
    print(f"no longer stored {gone}")
    print(summary(rows) if rows else "no looks to judge")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
