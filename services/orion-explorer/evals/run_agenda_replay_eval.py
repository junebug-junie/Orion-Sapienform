#!/usr/bin/env python3
"""Does support on a thread mean anything? The stored findings, replayed through the agenda's own rules (issue #5158, task D2).

Reads the live rows as orion_readonly through scripts/orion_sql_read.py, so it needs no password. EXPLORER_EVAL_READ_DSN, when set, is
read in its place. It writes nothing. Links written by the held-back cites are never read (``skip_writers``, issue #5155).

  PYTHONPATH=../..:. python evals/run_agenda_replay_eval.py [--shuffles 200] [--seed 1]

Every stored finding goes through ``orion.prime.agenda`` ``admit`` and ``refresh`` at the moment it was found, in order, with nobody
answering. Printed: findings a day, how many join, threads a day, ripe threads a day, the largest thread, why a finding adds no
support, and the same for two kinds of shuffled data:

* ``times_shuffled``: the same findings with their times dealt out again. Only the meeting in time is broken.
* ``things_shuffled``: the same findings with their things dealt out again among them. Each keeps its sources, its time and its number of
  things. If this ripens as many threads, a thread says nothing about the things in it.

What Orion held at the time is not stored in a form this can replay, so there are two runs, and the truth lies between them:

* ``nothing_held``: a finding joins only as a change, a contradiction, an answer, or beside one that has joined already.
* ``everything_held``: every finding joins unless all it touches is a hub. The most that could ripen.

Links are read as they are now, so a link written after a finding can join it here earlier than it would have then.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
for p in (HERE.parents[1], REPO):
    sys.path.insert(0, str(p))

from psycopg import sql as pg  # noqa: E402

from app.agenda_page import Links, findings_page, read_links  # noqa: E402
from app.readers import Readers  # noqa: E402
from orion.prime import agenda as rules  # noqa: E402
from orion.schemas.agenda import FINDINGS_PAGE_MAX, AgendaFindingV1  # noqa: E402

HELD_BACK = ("cites",)
DAY = timedelta(days=1)
ENOUGH = timedelta(days=7)      # under this the rates by day are only the hours there are, scaled up
COUNTS = ("joined", "threads", "ripe_threads", "findings_on_a_ripe_thread", "largest_thread")


class Door(Readers):
    """The same reads through the one door to the live database, orion_readonly."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(None, **kw)
        spec = importlib.util.spec_from_file_location("orion_sql_read", REPO / "scripts/orion_sql_read.py")
        self.door = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.door)

    async def rows(self, sql: str, **params: Any) -> list[dict]:
        filled = re.sub(r"%\((\w+)\)s|%%", lambda m: pg.Literal(params[m[1]]).as_string(None) if m[1] else "%", sql)
        query = self.door.check(f"SELECT coalesce(json_agg(t), '[]') FROM ({filled.strip()}) t")
        began = time.perf_counter()
        got = await asyncio.to_thread(subprocess.run, self.door.argv(query), capture_output=True, text=True, timeout=90)
        self.seconds += time.perf_counter() - began
        if got.returncode:
            raise RuntimeError(got.stderr.strip()[:500] or "the read failed")
        return json.loads(got.stdout)


def replay(findings: Sequence[AgendaFindingV1], held: Collection[str], regions: Mapping[str, str] | None) -> dict[str, Any]:
    """One life of the agenda with nobody answering."""
    findings = sorted(findings, key=lambda f: (f.found_at, f.finding_id))
    agenda = rules.new_agenda(findings[0].found_at)
    why: dict[str, Any] = {}
    threads: dict[str, set[str]] = {}
    ripe: set[str] = set()
    for f in findings:
        now = f.found_at
        seen = [g for g in findings if now - rules.LOOK_BACK < g.found_at <= now]
        # orion-mind looks every minute: what ran out before now is gone before this finding joins.
        agenda = rules.refresh(agenda, regions=regions, held=held, now=now)
        agenda = rules.admit(agenda, seen, held=held, now=now)
        agenda = rules.refresh(agenda, regions=regions, held=held, now=now)
        for t in agenda.threads:
            threads.setdefault(t.thread_id, set()).update(s.finding_id for s in t.supports)
            for s in t.supports:
                why.setdefault(s.finding_id, s.no_support)      # as it joined: later it may say only that it expired
            if t.state == "ripe":
                ripe.add(t.thread_id)
    return {"joined": len(why), "threads": len(threads), "ripe_threads": len(ripe),
            "findings_on_a_ripe_thread": len({x for t in ripe for x in threads[t]}), "largest_thread": max(map(len, threads.values()), default=0),
            "support": dict(Counter(v or "counts" for v in why.values()))}


def times_shuffled(findings: Sequence[AgendaFindingV1], rng: random.Random) -> list[AgendaFindingV1]:
    times = [f.found_at for f in findings]
    rng.shuffle(times)
    return [f.model_copy(update={"found_at": at}) for f, at in zip(findings, times)]


def things_shuffled(findings: Sequence[AgendaFindingV1], links: Links, rng: random.Random) -> list[AgendaFindingV1]:
    """Each thing goes with what is linked to it."""
    pool, out = [t for f in findings for t in f.things], []
    hubs = {t for f in findings for t in f.hub_things}
    rng.shuffle(pool)
    for f in findings:
        mine = list(dict.fromkeys(pool.pop() for _ in f.things))
        here = [t for t in mine if t in hubs]
        out.append(f.model_copy(update={"things": mine, "hub_things": here, "linked_refs": links.linked(mine, here)}))
    return out


def spread(runs: Sequence[Mapping[str, Any]], real: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for k in COUNTS:
        got = sorted(r[k] for r in runs)
        out[k] = {"mean": round(statistics.fmean(got), 2), "low_5": got[int(0.05 * (len(got) - 1))], "high_5": got[int(0.95 * (len(got) - 1))],
                  "share_at_or_over_the_real": round(sum(g >= real[k] for g in got) / len(got), 3)}
    return out


def report(findings: Sequence[AgendaFindingV1], links: Links, regions: Mapping[str, str] | None, *, shuffles: int, seed: int) -> dict[str, Any]:
    at = [f.found_at for f in findings]
    span = max(at) - min(at)
    days = max(span / DAY, 1e-9)
    out: dict[str, Any] = {
        "findings": len(findings), "chains": len({f.chain_id for f in findings}), "from": min(at).isoformat(), "to": max(at).isoformat(), "span_hours": round(span.total_seconds() / 3600, 2),
        "rates_are_scaled_up_from_less_than_7_days": span < ENOUGH, "findings_a_day": round(len(findings) / days, 1),
        "by_kind": dict(Counter(f.kind for f in findings)), "with_a_hub": sum(bool(f.hub_things) for f in findings),
        "linked_refs_mean": round(statistics.fmean(len(f.linked_refs) for f in findings), 1),
        "source_keys_mean": round(statistics.fmean(len(f.source_keys) for f in findings), 1)}
    for name, held in (("nothing_held", set()), ("everything_held", {t for f in findings for t in f.things})):
        real = replay(findings, held, regions)
        rng = random.Random(seed)
        out[name] = {**real, "threads_a_day": round(real["threads"] / days, 1), "ripe_threads_a_day": round(real["ripe_threads"] / days, 1),
                     "times_shuffled": spread([replay(times_shuffled(findings, rng), held, regions) for _ in range(shuffles)], real),
                     "things_shuffled": spread([replay(things_shuffled(findings, links, rng), held, regions) for _ in range(shuffles)], real)}
    return out


async def read_all(eyes: Readers) -> tuple[list[AgendaFindingV1], Links, Mapping[str, str] | None]:
    since, found = datetime(2026, 1, 1, tzinfo=timezone.utc), []
    while True:
        page = await findings_page(eyes, since, FINDINGS_PAGE_MAX)
        found += page.findings
        if not page.more:
            break
        since = page.findings[-1].found_at
    return found, await read_links(eyes, (t for f in found for t in f.things), ()), page.regions


async def main(args: argparse.Namespace) -> int:
    dsn = os.environ.get("EXPLORER_EVAL_READ_DSN")
    if dsn:
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        async with AsyncConnectionPool(conninfo=dsn, min_size=1, max_size=1, open=False,
                                       kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}) as pool:
            eyes = Readers(pool, skip_writers=HELD_BACK)
            found, links, regions = await read_all(eyes)
    else:
        eyes = Door(skip_writers=HELD_BACK)
        found, links, regions = await read_all(eyes)
    if not found:
        print("no finding is stored: nothing to replay")
        return 1
    print(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "read_seconds": round(eyes.seconds, 2),
                      **report(found, links, regions, shuffles=args.shuffles, seed=args.seed)}, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    raise SystemExit(asyncio.run(main(ap.parse_args())))
