#!/usr/bin/env python3
"""Would naming the concern on a GPU bid change what Orion does? (needs-not-cost design, Patch 4 amendment, 2026-12-24)

Read-only, as orion_readonly (scripts/orion_sql_read.py). Three questions:

1. COVERAGE. How many jobs that bid carry a concern Prime took on? Counted as the families whose run IS a take-on
   (``TAKE_ON_FAMILIES``, run id ``intention-<concern_id>``). Other bids record no concern, so this is what the ledger can
   show, not proof that the others serve none.
2. HEADROOM. A better place in the queue can save a job at most the time it waited between its first bid and its start.
   That is an upper bound for ANY priority rule, so no simulated queue is needed. A job matters more if it started after
   its deadline, or never started.
3. FATE, a biased sample. Of the concerns the act ledger holds, how many ever got a take-on act? The ledger is throttled
   (about one concern bet every 6 h) and promises from a conversation place no bet, so most concerns are missing: do not
   quote this as a settle rate. The counted share comes from orion-mind GET /decisions
   (2026-12-24-prime-two-hour-rule-design.md). "settled" is close to "had a take-on" by construction, so it is never
   evidence that acting helped.

The wait in 2 starts at the first bid. A general take-on that waits its turn has not bid yet, so that wait is not in it.

Usage: python3 scripts/analysis/replay_named_relief.py [--days 28] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TAKE_ON_FAMILIES = ("durable.intention", "durable.letter_chore")


def _t(v: Any) -> Optional[datetime]:
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")) if v else None


def quantile(xs: Iterable[float], q: float) -> Optional[float]:
    s = sorted(xs)
    if not s:
        return None
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def headroom(jobs: Iterable[Mapping[str, Any]]) -> dict:
    """What a perfect queue could have saved these jobs. A job with no start is counted, never dropped."""
    jobs = list(jobs)
    waits, late, never = [], 0, 0
    for j in jobs:
        first, start, deadline = _t(j["first_bid"]), _t(j.get("started")), _t(j.get("deadline"))
        if start is None:
            never += 1
            continue
        waits.append(max(0.0, (start - first).total_seconds() / 60.0))
        late += bool(deadline and start > deadline)
    return {"jobs": len(jobs), "started": len(waits), "never_started": never, "started_after_deadline": late,
            "wait_min_median": quantile(waits, 0.5), "wait_min_p90": quantile(waits, 0.9),
            "wait_min_max": max(waits, default=None)}


def fates(rows: Iterable[Mapping[str, Any]]) -> dict:
    """Closed concerns by how they ended, and how many ever had a take-on act. Open ones are counted apart."""
    out: dict[str, dict[str, int]] = {}
    still_open = 0
    for r in rows:
        if not r.get("closed_at"):
            still_open += 1
            continue
        key = str(r.get("note") or "").split(":", 1)[0].strip() or "no note"
        d = out.setdefault(key, {"n": 0, "had_take_on": 0})
        d["n"] += 1
        d["had_take_on"] += bool(r.get("had_take_on"))
    return {"closed": sum(d["n"] for d in out.values()), "open": still_open,
            "had_take_on": sum(d["had_take_on"] for d in out.values()), "by_end": out,
            "note": "throttled ledger: a sample, not a settle rate"}


def read(sql: str) -> list[dict]:
    one = f"select coalesce(json_agg(x), '[]'::json) from ({sql}) x"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/orion_sql_read.py"), one], capture_output=True, text=True)
    if p.returncode != 0 or p.stdout.lstrip().startswith("ERROR"):
        raise SystemExit(f"READ FAILED: {(p.stdout + p.stderr).strip()[:600]}")
    return json.loads(p.stdout[p.stdout.index("["):p.stdout.rindex("]") + 1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from orion.physiology.binding import BINDING_PRODUCERS

    since = f"now() - interval '{a.days} days'"
    fam = ",".join(f"'{f}'" for f in TAKE_ON_FAMILIES)
    obeyed = ",".join(f"'{p}'" for p in sorted(BINDING_PRODUCERS))
    cover = read(f"select count(distinct want_id) jobs, count(distinct want_id) filter (where family in ({fam})) take_on, "
                 f"count(distinct want_id) filter (where producer in ({obeyed})) obeyed, "
                 f"count(distinct want_id) filter (where producer in ({obeyed}) and family in ({fam})) obeyed_take_on "
                 f"from want_ledger where decided_at > {since}")[0]
    jobs = read(f"select w.want_id, w.first_bid, a.started, w.deadline from (select want_id, family, min(decided_at) first_bid, "
                f"max(decision->'want'->'window'->>'latest') deadline from want_ledger where family in ({fam}) and "
                f"decided_at > {since} group by 1, 2) w left join (select actor, object_ref, min(opened_at) started from "
                f"grammar_acts where actor in ({fam}) group by 1, 2) a on a.actor = w.family and "
                f"a.object_ref = 'durable_run:' || w.want_id")
    concerns = read(f"select c.closed_at, c.outcome_note note, exists (select 1 from grammar_acts i where i.actor = 'prime' "
                    f"and i.verb = 'make' and i.object_ref = 'intention:' || split_part(c.object_ref, ':', 2)) had_take_on "
                    f"from grammar_acts c where c.actor = 'prime' and c.verb = 'predict' and "
                    f"c.object_ref like 'prime_concern:%' and c.opened_at > {since}")
    rep = {"days": a.days, "coverage": cover, "headroom": headroom(jobs), "fate": fates(concerns)}
    print(json.dumps(rep, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
