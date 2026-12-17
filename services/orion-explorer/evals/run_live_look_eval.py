#!/usr/bin/env python3
"""What a look costs and what it finds, on Orion's real records, with the ledger in a throw-away database.

Reads the live database as orion_readonly in read-only transactions. Writes only to EXPLORER_EVAL_LEDGER_DSN, which must not be the live
one. Links written by the held-back cites are never read (``skip_writers``): those reads belong to one planned grading (issue #5155).

  EXPLORER_EVAL_READ_DSN=...live... EXPLORER_EVAL_LEDGER_DSN=...throw-away... python evals/run_live_look_eval.py --looks 100

Prints, for the metric gate and for the database budget that goes to Juniper:
  * the cost of a look by domain, and the budget one full pass in --pass-days would need;
  * findings by kind, and how many looks opened records of two domains or more;
  * bridges: in how many pairs of named things a bridge exists at today's link density. Near 1: a bridge means nothing;
  * convergence: how often the rule fires on real things, and on the same things with time shuffled. The second must stay near 0.05.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
for p in (HERE.parents[1], HERE.parents[3]):
    sys.path.insert(0, str(p))
os.environ.setdefault("ORION_BUS_URL", "redis://unused:6379/0")
os.environ.setdefault("POSTGRES_URI", "postgresql://unused")

from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402

from app.coordinator import Coordinator  # noqa: E402
from app.proposer import Proposer  # noqa: E402
from app.readers import Readers  # noqa: E402
from app.settings import Settings  # noqa: E402
from app.store import DAY, Store  # noqa: E402
from orion.exploration import findings  # noqa: E402
from orion.exploration.findings import Touch  # noqa: E402
from orion.exploration.trail import HUB_OVER  # noqa: E402
from orion.integration.organs import load_organs  # noqa: E402
from orion.rhythm.registry import load_clock_registry  # noqa: E402

HELD_BACK = ("cites",)
PAIRS_SQL = """
SELECT from_ref AS record, to_ref AS thing FROM experience_edge WHERE written_by IN ('memory', 'reading', 'curiosity') AND kind = 'about'
"""


def pool(dsn: str, size: int) -> AsyncConnectionPool:
    return AsyncConnectionPool(conninfo=dsn, min_size=1, max_size=size, open=False,
                               kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})


def bridge_density(rows: list[dict], kind: str, sample: int, rng: random.Random) -> dict:
    """Of random pairs of named things of one kind that no record joins: how many have a bridge (a third thing joined to both)."""
    names, records = defaultdict(set), defaultdict(set)
    for r in rows:
        if r["thing"].startswith(kind + ":"):
            names[r["record"]].add(r["thing"])
            records[r["thing"]].add(r["record"])
    near = {t: {o for rec in recs for o in names[rec]} - {t} for t, recs in records.items()}
    # HUB_OVER counts the records a thing is joined to, as the reader does.
    middle = {t for t, recs in records.items() if len(recs) <= HUB_OVER}
    things = sorted(near)
    apart = bridged = 0
    for _ in range(sample if len(things) > 1 else 0):
        a, c = rng.sample(things, 2)
        if c in near[a]:
            continue
        apart += 1
        bridged += bool(near[a] & near[c] & middle)
    return {"things": len(things), "pairs_not_joined": apart, "with_a_bridge": round(bridged / apart, 4) if apart else None}


async def convergence_rates(eyes: Readers, things: list[str], organ_of: dict, now: datetime, rng: random.Random) -> dict:
    """The rule on each thing's real touches, then on the same touches with each organ moved by a random amount. Every record counts
    as opened here: this measures the test, not what explorers happened to read."""
    real = shuffled = able = 0
    lo = now - findings.CONVERGE_HISTORY
    span = findings.CONVERGE_HISTORY.total_seconds()
    for thing in things:
        rows, fed = await eyes.touches(thing, lo)
        source = findings.one_source([r["record"] for r in rows], fed)
        ts = [Touch(r["record"], organ_of.get(r["source_kind"], r["source_kind"]), r["at"], source[r["record"]]) for r in rows]
        if len({t.organ for t in ts}) < 2:
            continue
        able += 1
        opened = [t.record for t in ts]
        real += findings.convergence(thing, ts, opened, now) is not None
        by = {o: rng.uniform(0, span) for o in sorted({t.organ for t in ts})}
        moved = [Touch(t.record, t.organ, lo + timedelta(seconds=((t.at - lo).total_seconds() + by[t.organ]) % span + 1e-3), t.source) for t in ts]
        shuffled += findings.convergence(thing, moved, opened, now) is not None
    return {"things_asked": len(things), "with_two_organs": able, "fires_on_real_time": real, "fires_on_shuffled_time": shuffled,
            "shuffled_rate": round(shuffled / able, 4) if able else None}


async def possible_links(co: Coordinator, chroma: str, now: datetime) -> dict:
    """What the last day's names and the stored vectors propose, and what opening both records says about each."""
    p = Proposer(co.store, co.readers, chroma)
    made = {"name": await p.by_name(now), "vector": await p.by_vector(now) if chroma else "not asked"}
    # Every second turn belongs to the draw, so two empty ones in a row are the end.
    while work := await co._next_check(now) or await co._next_check(now):
        await co._start(work, now)
        await co.settle()
    checked = Counter((c.proposed_by, c.state) for c in await co.store.candidates("true", {}, limit=1000))
    return {"proposed": made, "after_opening_both": {f"{by}: {state}": n for (by, state), n in checked.items()}}


async def main(args: argparse.Namespace) -> int:
    read_dsn, ledger_dsn = os.environ["EXPLORER_EVAL_READ_DSN"], os.environ["EXPLORER_EVAL_LEDGER_DSN"]
    if read_dsn == ledger_dsn:
        raise SystemExit("the ledger must be a throw-away database, never the live one")
    live, ledger = pool(read_dsn, 2), pool(ledger_dsn, 3)
    await live.open()
    await ledger.open()
    async with ledger.connection() as conn:
        if (await (await conn.execute("SELECT to_regclass('temporal_self_event') AS t")).fetchone())["t"]:
            raise SystemExit("EXPLORER_EVAL_LEDGER_DSN holds temporal_self_event: that looks like the live database")
        if (await (await conn.execute("SELECT count(*) AS n FROM work_chain")).fetchone())["n"]:
            raise SystemExit("the ledger database is not empty: make a new one for each run")

    async def present() -> tuple[str, str, str]:
        return "present", "low_activity", "eval"

    async def no_agenda() -> tuple[None, None]:
        return None, None       # no answer of Prime's steers an eval
    organ_of = dict(load_organs().organ_of)
    clocks = {c.id: c.source.temporal_source_kind for c in load_clock_registry().clocks.values() if c.source.temporal_source_kind}
    store, eyes = Store(ledger, role=None), Readers(live, skip_writers=HELD_BACK)
    settings = Settings(EXPLORER_DB_SECONDS_PER_DAY=1e6)
    co = Coordinator(settings, store, eyes, present, no_agenda, clock_kinds=clocks, organ_of=organ_of, rng=random.Random(args.seed))
    began = datetime.now(timezone.utc)
    for _ in range(args.looks):
        if not await co.one_pass():
            break
        await co.settle()
    now = datetime.now(timezone.utc)
    work = await store.work("true", {}, limit=10000)
    found = await store.findings(began - DAY, limit=10000)
    cost = await store.cost(began - DAY)
    done = [w for w in work if w.state == "done"]
    steps = [s for w in work for s in w.steps_json]
    things = Counter(s.domain for s in co.starts)
    mean = sum(w.db_seconds + w.pick_seconds for w in done) / max(1, len(done))
    looks_a_day = len(co.starts) / args.pass_days
    rng = random.Random(args.seed)
    pairs = await eyes.rows(PAIRS_SQL)
    # Only a thing that two kinds of record are about can converge at all. How many are there?
    subjects = await eyes.rows("SELECT to_ref AS ref, count(DISTINCT split_part(from_ref, ':', 1)) AS kinds FROM experience_edge "
                               "WHERE kind = 'about' AND NOT (written_by = ANY(%(skip)s)) GROUP BY 1", skip=list(HELD_BACK))
    subjects = [r for r in subjects if findings.is_subject(r["ref"])]
    met = sorted(r["ref"] for r in subjects if r["kinds"] > 1)
    out = {
        "at": now.isoformat(timespec="seconds"), "looks": dict(Counter(w.state for w in work)),
        "why_not": dict(Counter((w.reason or "").split(":")[0] for w in work if w.state in ("refused", "failed", "stopped"))),
        "failed_reads": Counter(f"{s.ref.split(':')[0]}: {s.status}: {s.reason}"[:160] for s in steps if s.status == "unavailable").most_common(8),
        "not_found": Counter(s.ref.split(":")[0] for s in steps if s.status == "not_found").most_common(8),
        "cost_by_domain_seconds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "since"} for r in cost],
        "mean_seconds_a_look": round(mean, 4), "things": dict(things),
        "budget_for_one_pass": {"days": args.pass_days, "looks_a_day": round(looks_a_day), "db_seconds_a_day": round(looks_a_day * mean, 1)},
        "steps_mean": round(sum(len(w.steps_json) for w in done) / max(1, len(done)), 2),
        "findings": dict(Counter(f.kind for f in found)),
        "looks_over_two_domains": sum(len((w.result_json or {}).get("domains", [])) >= 2 for w in done),
        "row_bytes_mean": round(sum(len(w.model_dump_json()) for w in work) / max(1, len(work))),
        "bridges": {k: bridge_density(pairs, k, args.pairs, rng) for k in ("referent", "reading_concept")},
        "convergence": {"subjects": len(subjects), "about_which_two_organs_wrote": len(met),
                        **await convergence_rates(eyes, met[:args.things], organ_of, now, rng)},
    }
    out["possible_links"] = await possible_links(co, args.chroma, now)
    print(json.dumps(out, indent=1, default=str))
    await live.close()
    await ledger.close()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--looks", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--things", type=int, default=300)
    ap.add_argument("--pass-days", type=float, default=28)
    ap.add_argument("--chroma", default="", help="the memory vectors' URL; without it only names propose")
    ap.add_argument("--seed", type=int, default=1)
    raise SystemExit(asyncio.run(main(ap.parse_args())))
