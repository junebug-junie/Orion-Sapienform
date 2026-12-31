#!/usr/bin/env python3
"""Did Orion use what they can do with somebody they met? Read once, 28 days after it is live (acceptance check 8 of
docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md). It reads stored rows only, changes nothing and grades nobody.

  python3 scripts/check_someone_used.py --since 2027-01-02 [--dsn postgresql://...]     (default: SOMEONE_CHECK_DSN)

PASSED: there is somebody with (a) stored words of their own, and (b) after Orion's first "matters" about them, one of:
        a want about them or waiting for them; something asked, answered or changed that cites a part stored after that "matters".
        For anybody the rows can not show (a letter or a card to them) the script says so: read that by hand before you call it FAILED.
NOT USED: Orion never said that anybody matters. That is an answer too, and it is not a failure of the build.
FAILED:  somebody matters, and nothing above followed.
Exit code: 0 for PASSED and NOT USED, 1 for FAILED, 2 when it could not be read.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People  # noqa: E402
from orion.schemas.orion_someone import person_of_ref  # noqa: E402
from orion.someone import carried  # noqa: E402
from orion.someone.someone import THEIR_ROWS_SQL, as_time, fold  # noqa: E402

DAYS = 28
OF_THEIRS = ("asked", "answered", "changed")
EVENTS_SQL = "SELECT * FROM orion_someone_event ORDER BY stored_at, event_id"
WANTS_SQL = "SELECT want_id, about, wait_for, stored_at FROM orion_want_event ORDER BY stored_at"


def judge(events: Iterable[Mapping[str, Any]], people: People, parts: Iterable[Mapping[str, Any]], wants: Iterable[Mapping[str, Any]],
          since: datetime, until: datetime) -> dict[str, Any]:
    """``parts``: words others said themselves (ref, s, at). A sighting, or what somebody told about them, is never one."""
    events = [e for e in events if since <= as_time(e["stored_at"]) < until]
    known = fold(events, people)
    parts, wants = list(parts), [w for w in wants if since <= as_time(w["stored_at"]) < until]
    said_at = {str(p["ref"]): as_time(p["at"]) for p in parts}
    held, found = [], []
    for pid, s in sorted(known.items()):
        first = next((as_time(e["stored_at"]) for e in s.events if e["action"] == "matters"), None)
        if first is None:
            continue
        held.append(pid)
        own = [str(p["ref"]) for p in parts if people.who(p["s"]) == pid and as_time(p["at"]) < until]
        if not own:
            continue
        for w in wants:
            refs = [*(w.get("about") or ()), w.get("wait_for")]
            if as_time(w["stored_at"]) > first and any(people.kept(person_of_ref(r)) == pid for r in refs):
                found.append({"person_id": pid, "said": own[0], "then": f"orion_want_event of {w['want_id']}"})
        for e in s.events:
            if e["action"] in OF_THEIRS and as_time(e["stored_at"]) > first:
                new = [c["ref"] for c in e.get("cites") or () if said_at.get(str(c["ref"]), first) > first]
                if new:
                    found.append({"person_id": pid, "said": own[0], "then": f"orion_someone_event:{e['event_id']} ({e['action']}) cites {new[0]}"})
    return {"result": "passed" if found else "failed" if held else "not used", "mattered": held, "found": found}


def read(dsn: str, since: datetime, until: datetime) -> dict[str, Any]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        conn.read_only = True
        parts = conn.execute(THEIR_ROWS_SQL.format(where="s <> 'juniper'")).fetchall()
        if carried.SOURCE is not None:
            parts += conn.execute(carried.own_words_sql(carried.SOURCE, where="s <> 'juniper'")).fetchall()
        return judge(conn.execute(EVENTS_SQL).fetchall(), People(conn.execute(PERSONS_SQL).fetchall(), conn.execute(ROADS_SQL).fetchall()), parts,
                     conn.execute(WANTS_SQL).fetchall(), since, until)


def words(got: Mapping[str, Any]) -> list[str]:
    out = [f"{got['result'].upper()}: {len(got['mattered'])} mattered, {len(got['found'])} later record(s) about them"]
    out += [f"  {f['person_id']}: said {f['said']}, then {f['then']}" for f in got["found"]]
    if carried.SOURCE is None:
        out.append(f"  carried words: {carried.NOT_THERE}")
    if got["result"] == "failed":
        out.append("  Not read here: a letter or a card addressed to them. Look for one by hand first.")
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True, help="the day it went live, YYYY-MM-DD (UTC)")
    ap.add_argument("--dsn", default=os.getenv("SOMEONE_CHECK_DSN"))
    a = ap.parse_args(argv)
    since = datetime.strptime(a.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    until, now = since + timedelta(days=DAYS), datetime.now(timezone.utc)
    if now < until:
        print(f"NOT YET: the {DAYS} days end on {until:%Y-%m-%d}. What there is so far:")
    try:
        if not a.dsn:
            raise ValueError("no database given: --dsn or SOMEONE_CHECK_DSN")
        got = read(a.dsn, since, until)
    except Exception as exc:  # noqa: BLE001
        print(f"UNREAD: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(words(got)))
    return 1 if got["result"] == "failed" and now >= until else 0


if __name__ == "__main__":
    raise SystemExit(main())
