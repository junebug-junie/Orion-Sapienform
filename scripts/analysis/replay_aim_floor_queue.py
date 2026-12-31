#!/usr/bin/env python3
"""Would a rank floor on pursuits shorten their wait for a GPU seat? READ-ONLY.

Design: docs/superpowers/specs/2026-12-30-orion-aims-design.md, section 4 and check 2.

For each self-started pursuit turn, this replays the real background queue of class ``agent`` with one
change: the turn joins the queue at its FIRST bid, with the net that variant gives it. The order is the
pool's own rule (orion/gpu_pool/value_order.py ``sequence``). Every other job keeps its real arrival and net.

It walks the seats the pool really handed out. When the rule puts the turn before the job that got the
seat, the turn takes it, and that job waits for the next seat under the same rule. The chain ends at the
seat the turn really got. So reality is the baseline, not a model of it.

Limits: seats keep their real times, so a long turn in place of a short read delays later work more than
this shows. Turns are replayed one at a time. A turn's retry after an early failure is not replayed.

    PYTHONPATH=. .venv/bin/python -P scripts/analysis/replay_aim_floor_queue.py [--days 28]
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional

from orion.gpu_pool.value_order import family_key, pick, sequence

URI = os.environ.get("ORION_ANALYSIS_PG_URI", "postgresql://postgres:postgres@localhost:55432/conjourney")
FAMILY = "durable.pursuit"


@dataclass(frozen=True)
class Job:
    key: str
    family: str
    net: Optional[float]
    arrived: datetime
    avail: datetime     # when it could be served (a re-queued job keeps its arrival)
    start: datetime     # when it really got a seat (seated=False: when it stopped waiting)
    seated: bool = True


KW = dict(net=lambda j: j.net, family=lambda j: j.family, arrived=lambda j: j.arrived)


def before(a: Job, b: Job, waiting: list[Job], now: datetime) -> bool:
    """Does the pool's rule serve ``a`` before ``b`` at ``now``, given everything waiting?"""
    order = [j.key for j in sequence(waiting, now, **KW)]
    return order.index(a.key) < order.index(b.key)


def replay_one(jobs: list[Job], real: Job, arrived: datetime, net: float) -> tuple[Job, list[tuple[Job, float]]]:
    """(the turn with its new start, [(job, minutes later)] for each job it pushed back)."""
    turn = replace(real, arrived=arrived, avail=arrived, net=net)
    others = [j for j in jobs if j.key != real.key]
    seats = [j for j in others if j.seated and arrived <= j.start < real.start]
    loose, new_start, moved = turn, real.start, []
    for holder in seats:                                  # in start order
        now = holder.start
        waiting = [j for j in others if j.avail <= now <= j.start and j.key != loose.key] + [loose]
        if loose.avail > now or not before(loose, holder, waiting, now):
            continue
        if loose.key == turn.key:
            new_start = now
        else:
            moved.append((loose, (now - loose.start).total_seconds() / 60))
        loose = holder
    if loose.key != turn.key:                             # the last one pushed back takes the turn's real seat
        moved.append((loose, (real.start - loose.start).total_seconds() / 60))
    return replace(turn, start=new_start), moved


def load(days: float):
    from sqlalchemy import create_engine, text

    engine = create_engine(URI)
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        bids = c.execute(text("""
            SELECT want_id, decided_at, net, (decision->>'charge')::float AS charge,
                   (decision->>'family_weight')::float AS weight, (decision->>'value_rank')::float AS rank,
                   (decision->>'intensity')::float AS intensity
              FROM want_ledger WHERE family = :f AND decided_at > now() - make_interval(days => :d)
             ORDER BY decided_at"""), {"f": FAMILY, "d": int(days)}).mappings().all()
        since = bids[0]["decided_at"] if bids else None
        rows = c.execute(text("""
            SELECT l.lease_id, l.holder, l.want_net, l.want_family, l.created_at, e.event, e.generated_at
              FROM gpu_pool_leases l JOIN gpu_pool_events e USING (lease_id)
             WHERE l.kind = 'hold' AND l.priority = 'background' AND l.work_class = 'agent'
               AND e.event IN ('granted', 'aborted', 'expired', 'queued')
               AND e.generated_at > CAST(:s AS timestamptz) - interval '1 day'
             ORDER BY e.generated_at"""), {"s": since}).mappings().all() if since else []
        # Waited and never got a seat: they compete, and give up at their last event (still queued: now).
        lost = c.execute(text("""
            SELECT l.lease_id, l.holder, l.want_net, l.want_family, l.created_at,
                   CASE WHEN l.status = 'queued' THEN now() ELSE max(e.generated_at) END AS gone_at
              FROM gpu_pool_leases l JOIN gpu_pool_events e USING (lease_id)
             WHERE l.kind = 'hold' AND l.priority = 'background' AND l.work_class = 'agent'
               AND l.created_at > CAST(:s AS timestamptz) - interval '1 day'
             GROUP BY l.lease_id HAVING count(*) FILTER (WHERE e.event = 'granted') = 0"""), {"s": since}).mappings().all() if since else []
        c.rollback()
    engine.dispose()
    jobs, seen, free = [], Counter(), {}
    for r in rows:
        k = r["lease_id"]
        if r["event"] != "granted":
            free[k] = r["generated_at"]
            continue
        seen[k] += 1
        fam = r["want_family"] or "no bid: " + r["holder"].split(":", 1)[-1].split("-")[0]
        avail = r["created_at"] if seen[k] == 1 else free.get(k, r["created_at"])
        jobs.append((r["holder"], Job(f"{k}#{seen[k]}", fam, r["want_net"], r["created_at"],
                                      max(avail, r["created_at"]), r["generated_at"])))
    for r in lost:
        fam = r["want_family"] or "no bid: " + r["holder"].split(":", 1)[-1].split("-")[0]
        jobs.append((r["holder"], Job(r["lease_id"], fam, r["want_net"], r["created_at"], r["created_at"],
                                      max(r["gone_at"], r["created_at"]), seated=False)))
    return bids, sorted(jobs, key=lambda x: x[1].start)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=28)
    bids, held = load(ap.parse_args().days)
    if not bids:
        print("UNVERIFIED: no pursuit bids in the window")
        return 1
    jobs = [j for _, j in held]
    since = bids[0]["decided_at"]
    fit = n = 0
    for j in jobs:
        w = [o for o in jobs if o.avail <= j.start <= o.start]
        if j.seated and j.start >= since and len(w) > 1:
            n += 1
            fit += family_key(pick(w, j.start, **KW).family) == family_key(j.family)
    print(f"seats since {since:%m-%d %H:%M}: {sum(j.seated and j.start >= since for j in jobs)}; waited and never seated "
          f"{sum(not j.seated and j.start >= since for j in jobs)}; contested {n}; "
          f"the rule names the family that really got it: {fit}/{n}")

    first, turns = {}, {}
    for b in bids:
        first.setdefault(b["want_id"], b)
    for holder, j in held:
        w = holder.split(":", 1)[-1]
        if w in first and j.seated:
            turns.setdefault(w, j)
    variants = [("no hold, same net", None), ("rank = own urgency (as with no history)", "own"),
                ("floor 0.5", 0.5), ("floor 0.75", 0.75)]
    for name, floor in variants:
        print(f"\n== {name}")
        saved, pushed = [], []
        for w, b in first.items():
            real = turns.get(w)
            if real is None:
                print(f"  {w}: never got a seat, left out")
                continue
            least = b["intensity"] if floor == "own" else floor
            net = max(float(b["net"]), 0.0) if floor is None else \
                b["weight"] * max(b["rank"] or 0.0, least) - (b["charge"] or 0.0)
            new, moved = replay_one(jobs, real, b["decided_at"], net)
            was, now = [(x - b["decided_at"]).total_seconds() / 60 for x in (real.start, new.start)]
            saved.append(was - now)
            pushed += moved
            print(f"  {w}: net {net:.2f}  wait {was:5.0f} -> {now:5.0f} min  pushed back {len(moved)}")
        late = sorted(m for _, m in pushed)
        fams = Counter(family_key(j.family) for j, _ in pushed)
        print(f"  turns sooner {sum(s > 1 for s in saved)}/{len(saved)}, minutes saved {sum(saved):.0f}; "
              f"others later {len(late)}, minutes added {sum(late):.0f}"
              + (f", median {late[len(late) // 2]:.0f}, worst {late[-1]:.0f}" if late else ""))
        print(f"  pushed back by family: {dict(fams.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
