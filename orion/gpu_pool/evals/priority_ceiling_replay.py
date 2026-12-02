"""Replay the priority ceiling (#4217) over the pool's real lease history. Read-only.

For every granted request lease in the window it asks what the pool would now record: a child at the
lower of its priority and its hold's; a one-shot `system` call at its turn's hold priority when an
earlier child of a hold carried the same turn id. Prints the GPU-minutes that move, by holder and
class, and the minutes of protected priorities that move (must be 0).

    python orion/gpu_pool/evals/priority_ceiling_replay.py --days 7
Needs `docker exec orion-athena-sql-db psql` (athena). Exit 1 if a protected priority would move."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from orion.gpu_pool.config import PRIORITIES  # noqa: E402
from orion.gpu_pool.priority_ceiling import TURN_CAP_EXEMPT_CLASSES, TURN_CAPPABLE, capped_priority  # noqa: E402

SQL = """
select json_agg(r order by r.created_at) from (
  select c.lease_id, c.holder, c.work_class, c.priority, c.turn_correlation_id t, c.hold_lease_id,
         h.priority hold_pri, c.created_at,
         (select sum(held_ms) from gpu_pool_events e where e.lease_id = c.lease_id
            and e.event in ('released','expired','cancelled','aborted')) held_ms
  from gpu_pool_leases c left join gpu_pool_leases h on h.lease_id = c.hold_lease_id
  where c.created_at > now() - interval '%d days' and c.granted_at is not null and c.kind = 'request'
) r
"""
PROTECTED = {"urgent", "interactive", "perception", "starved"}


def replay(rows: list[dict]) -> tuple[Counter, Counter, Counter]:
    moved, moved_n, protected = Counter(), Counter(), Counter()
    turn_hold: dict[str, str] = {}
    for r in rows:
        minutes = float(r.get("held_ms") or 0) / 60000.0
        if r.get("hold_lease_id"):
            new = capped_priority(PRIORITIES, r["priority"], r.get("hold_pri"))
            if r.get("t") and r.get("hold_pri"):
                turn_hold[r["t"]] = r["hold_pri"]
        elif r["priority"] in TURN_CAPPABLE and r.get("t") in turn_hold \
                and r["work_class"] not in TURN_CAP_EXEMPT_CLASSES:
            new = capped_priority(PRIORITIES, r["priority"], turn_hold[r["t"]])
        else:
            new = r["priority"]
        if new != r["priority"]:
            key = (r["holder"], r["work_class"], "child" if r.get("hold_lease_id") else "turn", r["priority"], new)
            moved[key] += minutes
            moved_n[key] += 1
            if r["priority"] in PROTECTED and not r.get("hold_lease_id"):
                protected[key] += minutes
    return moved, moved_n, protected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    out = subprocess.run(["docker", "exec", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney",
                          "-At", "-c", SQL % a.days], check=True, capture_output=True, text=True).stdout.strip()
    rows = json.loads(out or "null") or []
    moved, moved_n, protected = replay(rows)
    print(f"rows={len(rows)} moved_calls={sum(moved_n.values())} moved_gpu_min={sum(moved.values()):.0f}")
    for key, mins in moved.most_common(20):
        print(f"  {key[0]:<28} {key[1]:<15} {key[2]:<5} {key[3]}->{key[4]}  calls={moved_n[key]:<6} gpu_min={mins:.0f}")
    print(f"protected_turn_path_moved_gpu_min={sum(protected.values()):.0f}")
    return 1 if protected else 0


if __name__ == "__main__":
    raise SystemExit(main())
