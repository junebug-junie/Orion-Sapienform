"""How far does the car roll on after its eyes see a near thing? Read from stored roam segments, numbers only.

For each stop by the eyes (a "near" event) it prints, from sense_trace and trace:
  seen     the first reading under the stop line while the wheels were told to go forward
  stopped  the reading when forward motion ended, and how long after "seen"
  least    the nearest reading in the 0.6 s after that; stopped - least is the roll-on

The car turns in place after a stop, which points the eyes at something else. So trust the roll-on only for stops at a
flat wall. The time counts from the reading, so it leaves out the ping itself
(one every 60 ms) and the serial line to the Pi.

    python scripts/orion_sql_read.py "SELECT json_build_object('roam_id', roam_id, 'trace', trace, 'sense_trace', \\
        sense_trace, 'events', events, 'escapes', escapes, 'ended', roam_ended_reason) FROM embodied_roam_segment \\
        WHERE started_at > '...' ORDER BY started_at" | python services/orion-body-roam/evals/stopping_distance.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any, Iterable

STOP_CM = 31        # EYES_STOP_CM + EYES_NOSE_CM in services/orion-body-runtime/app/roam.py
AFTER_MS = 600


def stops(seg: dict[str, Any]) -> list[dict[str, int]]:
    trace = seg.get("trace") or []
    senses = [(r[0], r[1]) for r in seg.get("sense_trace") or [] if r[1] is not None and r[1] >= 0]
    out = []
    for ev in seg.get("events") or []:
        if ev[1] != "near":
            continue
        # The tick that stopped the car, and the last one before it that still drove forward.
        end = next((r[0] for r in trace if r[0] >= ev[0] and not (r[1] > 0 and r[2] > 0)), None)
        if end is None:
            continue
        near = [(t, cm) for t, cm in senses if end - 1000 <= t <= end and cm < STOP_CM]
        after = [cm for t, cm in senses if end <= t <= end + AFTER_MS]
        if not near or not after:
            continue
        out.append({"at_ms": end, "seen_cm": near[0][1], "waited_ms": end - near[0][0], "stopped_cm": near[-1][1],
                    "least_cm": min(after), "roll_on_cm": near[-1][1] - min(after)})
    return out


def close_ups(seg: dict[str, Any]) -> Counter:
    """What the eyes read when each blurred close-up began. "far" (over 80 cm): blur and eyes disagree, so perhaps a
    rug and not a thing at the nose. Only the start of a close-up is stored, so this counts starts and not ticks."""
    out: Counter = Counter()
    for ev in seg.get("events") or []:
        if ev[1] != "close_up":
            continue
        got = [r[1] for r in seg.get("sense_trace") or [] if ev[0] - 500 <= r[0] <= ev[0] and r[1] is not None]
        seen = [cm for cm in got if cm >= 0]
        out["no reading" if not got else "far" if not seen or min(seen) > 80 else
            "near" if min(seen) < STOP_CM else "between"] += 1
    return out


def report(segments: Iterable[dict[str, Any]]) -> str:
    segs = list(segments)
    rows = [(s.get("roam_id"), x) for s in segs for x in stops(s)]
    lines = [f"segments {len(segs)}, with sensor rows {sum(bool(s.get('sense_trace')) for s in segs)}, "
             f"escapes {sum(int(s.get('escapes') or 0) for s in segs)}, "
             f"ended {dict(Counter(s['ended'] for s in segs if s.get('ended')))}",
             f"close-ups by what the eyes read {dict(sum((close_ups(s) for s in segs), Counter()))}",
             f"stops by the eyes {len(rows)}"]
    lines += [f"{roam} {x}" for roam, x in rows]
    return "\n".join(lines)


def main() -> int:
    segs = [json.loads(line) for line in sys.stdin if line.startswith("{")]
    print(report(segs) if segs else "no segments")
    return 0 if segs else 1


if __name__ == "__main__":
    raise SystemExit(main())
