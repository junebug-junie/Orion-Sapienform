"""dream.carry's now, live read (#3972, Orion's review of PR #4092 q5 and q7). Read-only.

For every real dream.carry run of the last ``--days``, rebuild the now that carry would have been shown, with the
endpoint's own candidate SQL (app/temporal_self_store.py NOW_CANDIDATES_SQL) and ``build_now``, under two windows:

* **24h**: since = start - 24 h (the first version of this PR);
* **since_last**: since = the later of start - 24 h and the previous carry's read (what ships: app/admission_runtime.py
  _carry_now_deps reads from the newest CLOSED carry read). Before deploy no carry read exists, so the previous
  carry's start stands in for it, which assumes every earlier carry closed its read (live 2026-11-17..12-01: 22 of
  22 carries made all 6 hops, so each would have). Once carry reads exist, the real closed reads' shown_at are used.

It reports, per policy: how many nows are empty, items per now, the longest label (the label contract: <= 200
characters, code-written), which organs appear, and how much each carry's now repeats the previous carry's
(Jaccard of event ids). Nothing is written: no experience_shown row, no cursor moves (a live GET would write one).

Usage (host): ``ORION_LIVE_DSN=postgresql://postgres:<pw>@localhost:55432/conjourney python services/orion-durable-runs/
evals/dream_carry_now_live_read.py [--days 14] [--check]``. ``--check`` exits 1 when every since_last now is empty or a
label is longer than the contract allows.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
SERVICE = HERE.parents[1]
REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(SERVICE)]

from orion.integration.organs import load_organs  # noqa: E402
from orion.schemas.temporal_self import NOW_LABEL_MAX, NOW_MAX_PER_ORGAN  # noqa: E402
from orion.temporal_self.now import build_now  # noqa: E402

LOOKBACK = timedelta(hours=24)
MARGIN = timedelta(seconds=120)  # the endpoint's NOW_COMMIT_MARGIN_SEC
CARRIES_SQL = ("SELECT r.run_id, r.created_at, s.shown_at AS read_at, s.closed_at IS NOT NULL AS closed"
               " FROM durable_admission_runs r LEFT JOIN experience_shown s"
               " ON s.reader_run_ref = 'dream_carry:' || r.run_id"
               " WHERE r.request::jsonb->>'workflow' = 'dream.carry' AND r.created_at >= %(lo)s ORDER BY r.created_at")


def jaccard(a: set, b: set) -> float | None:
    return None if not (a or b) else round(len(a & b) / len(a | b), 3)


def summarize(nows: list[dict]) -> dict:
    sizes = [len(n["ids"]) for n in nows]
    overlaps = [j for j in (jaccard(set(p["ids"]), set(n["ids"])) for p, n in zip(nows, nows[1:])) if j is not None]
    return {"nows": len(nows), "empty": sum(1 for s in sizes if s == 0),
            "items_mean": round(sum(sizes) / len(sizes), 2) if sizes else None,
            "label_max": max((n["label_max"] for n in nows), default=0),
            "overlap_with_previous_mean": round(sum(overlaps) / len(overlaps), 3) if overlaps else None,
            "overlap_with_previous_max": max(overlaps, default=None),
            "organs": sorted({o for n in nows for o in n["organs"]})}


async def run(dsn: str, days: int) -> dict:
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.temporal_self_store import NOW_CANDIDATES_SQL, _now_row

    reg = load_organs()
    own = sorted(reg.kinds_of("dream"))
    lo = datetime.now(timezone.utc) - timedelta(days=days)
    out: dict = {"days": days, "policies": {}}
    async with AsyncConnectionPool(dsn, min_size=1, max_size=1, open=False,
                                   kwargs={"autocommit": True, "row_factory": dict_row}) as pool:
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                carries = await (await conn.execute(CARRIES_SQL, {"lo": lo})).fetchall()
                per: dict[str, list[dict]] = {"24h": [], "since_last": []}
                prev_as_of = None
                for c in carries:
                    as_of = c["read_at"] or (c["created_at"] - MARGIN)
                    windows = {"24h": as_of - LOOKBACK,
                               "since_last": max(as_of - LOOKBACK, prev_as_of) if prev_as_of else as_of - LOOKBACK}
                    for name, since in windows.items():
                        rows = await (await conn.execute(NOW_CANDIDATES_SQL, {
                            "since": since, "as_of": as_of, "own": own, "per_kind": NOW_MAX_PER_ORGAN})).fetchall()
                        now = build_now([_now_row(r) for r in rows], "dream", since=since, as_of=as_of,
                                        shown_id="live-read", registry=reg)
                        per[name].append({"run_id": c["run_id"], "ids": [i.event_id for i in now.items],
                                          "organs": sorted({i.organ for i in now.items}),
                                          "label_max": max((len(i.label) for i in now.items), default=0)})
                    if c["read_at"] is None or c["closed"]:   # an open real read does not move the window
                        prev_as_of = as_of
    out["carries"] = len(carries)
    out["policies"] = {k: summarize(v) for k, v in per.items()}
    flags = []
    if carries and out["policies"]["since_last"]["empty"] == len(carries):
        flags.append("every since_last now is empty")
    if max(p["label_max"] for p in out["policies"].values()) > NOW_LABEL_MAX:
        flags.append(f"a label is longer than {NOW_LABEL_MAX}")
    out["flags"] = flags
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dsn = os.environ.get("ORION_LIVE_DSN")
    if not dsn:
        print("set ORION_LIVE_DSN", file=sys.stderr)
        return 2
    report = asyncio.run(run(dsn, args.days))
    print(json.dumps(report, indent=1, default=str))
    return 1 if args.check and report["flags"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
