#!/usr/bin/env python3
"""Would naming the concern on a GPU bid change what Orion does? (needs-not-cost design, Patch 4 amendment, 2026-12-24)

Read-only, as orion_readonly (scripts/orion_sql_read.py). Three questions:

1. COVERAGE. How many jobs that bid carry a concern Prime took on? Counted as the families whose run IS a take-on
   (``TAKE_ON_FAMILIES``, run id ``intention-<concern_id>``). Other bids record no concern, so this is what the ledger can
   show, not proof that the others serve none.
2. HEADROOM. How long take-on runs waited for a GPU, over EVERY wait: from the run's creation to its first grant, and again
   after each release that a new grant followed (a retry, a preemption, a lost lease; retry backoff is included). A better
   place in the queue cannot save more than this. A run that ended with no grant is ``lost``: a run past its deadline is
   failed before it starts, so it would never show up as a late start. One with no grant and no end is ``still_waiting``.
   ``before_run_min`` is the time from Prime's take-on act to the run: where a general take-on waits its turn (PR #5882). It
   includes waits Orion chose with ``not_before``, which no readable table holds.
3. FATE, a biased sample. Of the concerns the act ledger holds, how many ever got a take-on act? The ledger is throttled
   (about one concern bet every 6 h) and promises from a conversation place no bet, so most concerns are missing: do not
   quote this as a settle rate. The counted share comes from orion-mind GET /decisions
   (2026-12-24-prime-two-hour-rule-design.md). "settled" is close to "had a take-on" by construction, so it is never
   evidence that acting helped.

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
TAKE_ON_WORKFLOW = "intention.carry"
GRANTED, RELEASED = "run.resource_granted", "resource.lease_released"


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


def waited_min(created: datetime, events: Iterable[Mapping[str, Any]]) -> Optional[float]:
    """Minutes without a GPU that ended in a grant. None: never granted."""
    total, since, granted = 0.0, created, False
    for e in sorted(events, key=lambda e: _t(e["at"])):
        if e["event"] == GRANTED and since is not None:
            total += max(0.0, (_t(e["at"]) - since).total_seconds() / 60.0)
            since, granted = None, True
        elif e["event"] == RELEASED:
            since = _t(e["at"])
    return total if granted else None


def _spread(xs: list[float]) -> dict:
    return {"n": len(xs), "median": quantile(xs, 0.5), "p90": quantile(xs, 0.9), "max": max(xs, default=None)}


def headroom(runs: Iterable[Mapping[str, Any]]) -> dict:
    """Waits of the granted runs, with the never-granted ones counted beside them, never dropped."""
    runs = list(runs)
    waits, before, lost, waiting = [], [], [], 0
    for r in runs:
        created = _t(r["created_at"])
        if r.get("taken_at"):
            before.append(max(0.0, (created - _t(r["taken_at"])).total_seconds() / 60.0))
        w = waited_min(created, r.get("events") or [])
        if w is not None:
            waits.append(w)
        elif r.get("terminal"):
            lost.append(r["run_id"])
        else:
            waiting += 1
    return {"runs": len(runs), "lost": lost, "still_waiting": waiting, "gpu_wait_min": _spread(waits),
            "before_run_min": _spread(before)}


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
    runs = read(f"select w.run_id, w.created_at, w.terminal, (select min(p.opened_at) from grammar_acts p where "
                f"p.actor = 'prime' and p.verb = 'make' and p.object_ref = 'intention:' || "
                f"replace(w.run_id, 'intention-', '')) taken_at, (select json_agg(json_build_object('event', e.event, 'at', "
                f"e.generated_at)) from durable_resource_events e where e.run_id = w.run_id and e.event in "
                f"('{GRANTED}', '{RELEASED}')) events from durable_run_workflow w where w.workflow = '{TAKE_ON_WORKFLOW}' "
                f"and w.created_at > {since}")
    concerns = read(f"select c.closed_at, c.outcome_note note, exists (select 1 from grammar_acts i where i.actor = 'prime' "
                    f"and i.verb = 'make' and i.object_ref = 'intention:' || split_part(c.object_ref, ':', 2)) had_take_on "
                    f"from grammar_acts c where c.actor = 'prime' and c.verb = 'predict' and "
                    f"c.object_ref like 'prime_concern:%' and c.opened_at > {since}")
    rep = {"days": a.days, "coverage": cover, "headroom": headroom(runs), "fate": fates(concerns)}
    print(json.dumps(rep, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
