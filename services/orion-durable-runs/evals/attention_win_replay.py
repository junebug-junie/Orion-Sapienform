"""Replay the attention winner rules over the live broadcast log (design 2026-12-15, patch 3, acceptance check 2).

Reads only, through psql in the database container (no password, READ ONLY transaction):

    python -P services/orion-durable-runs/evals/attention_win_replay.py --live [--days 7]

It runs the shipped rules (orion/attention/win_offers.py) and the shipped "what happened" queries (app/attention_win_evidence.py)
on real rows, twice, and checks the spacing. It cannot replay two things: which offers Prime would have ignored (the quiet
rule), and the thoughts the offers themselves would have added. So it counts somewhat more wins than the live test will.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1])]

from app import attention_win_evidence as ev  # noqa: E402
from app.attention_win_offers import OFFICE_WANT_SQL, THOUGHTS_SQL, TICKS_SQL  # noqa: E402
from orion.attention import win_offers as wo  # noqa: E402


def literal(v) -> str:
    if isinstance(v, datetime):
        return f"'{v.isoformat()}'::timestamptz"
    if isinstance(v, (list, tuple)):
        return "ARRAY[" + ",".join(literal(x) for x in v) + "]"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


class PsqlConn:
    """Just enough of an async connection for the shipped queries."""

    async def execute(self, sql, params):
        body = (sql % {k: literal(v) for k, v in params.items()}).strip()
        full = f"BEGIN READ ONLY; SELECT coalesce(json_agg(q), '[]') FROM ({body}) q; COMMIT;"
        out = subprocess.run(["docker", "exec", "-i", "-u", "postgres", "orion-athena-sql-db", "psql", "-d", "conjourney", "-qAt",
                              "-v", "ON_ERROR_STOP=1"], input=full, capture_output=True, text=True, check=True).stdout
        rows = json.loads(out)
        for r in rows:
            for k, v in r.items():
                if isinstance(v, str) and k in ("generated_at", "occurred_at", "created_at", "target_ts", "at"):
                    r[k] = datetime.fromisoformat(v)

        class Cur:
            async def fetchall(self):
                return rows
        return Cur()


async def replay(conn, ticks, cache):
    priors, out = [], []
    for w in wo.find_wins(ticks):
        if w.win_id not in cache:
            found = None if w.source in wo.OWN_PATH else await ev.find(
                conn, w.source, w.won_at, w.transition_id, feelings_noticed=False)  # no id: a win from before they carried one
            n = (await (await conn.execute(THOUGHTS_SQL, {"since": w.won_at - wo.DAY, "now": w.won_at})).fetchall())[0]["n"]
            own = w.source == "node:substrate.perception" and bool(
                await (await conn.execute(OFFICE_WANT_SQL, {"won": w.won_at, "first": w.first_at})).fetchall())
            cache[w.win_id] = (found, n, own)
        found, n, own = cache[w.win_id]
        why = wo.why_not_counted(w, priors, prime_thoughts_24h=n, quiet=False, has_own_want=own,
                                 what_happened=found.text if found else None)
        if why is None:
            priors.append(wo.Prior(w.source, w.won_at))
        out.append((w, why, found))
    return out


async def main(days: float) -> int:
    conn = PsqlConn()
    now = datetime.now(timezone.utc)
    rows = await (await conn.execute(TICKS_SQL.strip(), {"since": now - timedelta(days=days), "now": now})).fetchall()
    ticks = [wo.tick_from_row(r["generated_at"], r["contest"], r["loop_id"]) for r in rows]
    cache: dict = {}
    a, b = await replay(conn, ticks, cache), await replay(conn, ticks, cache)
    counted = [w for w, why, _ in a if why is None]
    gaps = [(y.won_at - x.won_at).total_seconds() / 3600 for x, y in zip(counted, counted[1:])]
    worst_day = max((sum(1 for x in counted if timedelta(0) <= w.won_at - x.won_at < wo.DAY) for w in counted), default=0)
    checks = [("same wins twice", [(w.win_id, y) for w, y, _ in a] == [(w.win_id, y) for w, y, _ in b]),
              ("counted wins at least 2 h apart", all(g >= 2 for g in gaps)), ("at most 8 in 24 h", worst_day <= 8),
              ("every counted win says what happened", all(f and f.text for _, y, f in a if y is None)),
              ("some wins counted", bool(counted))]
    tried = [(w, f) for w, _, f in a if w.source not in wo.OWN_PATH]
    print(f"rows {len(ticks)}  wins {len(a)}  counted {len(counted)} ({len(counted) / days:.1f} a day)")
    print("counted by source:", dict(Counter(w.source for w in counted)))
    print("not counted:", dict(Counter(y for _, y, _ in a if y)))
    print("no row saying what happened:", dict(Counter(w.source for w, f in tried if f is None)), "of", len(tried))
    shown = set()
    for w, f in reversed(tried):
        if f and w.source not in shown:
            shown.add(w.source)
            print(f"  e.g. {w.source}: {f.text}")
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", required=True)
    p.add_argument("--days", type=float, default=7.0)
    raise SystemExit(asyncio.run(main(p.parse_args().days)))
