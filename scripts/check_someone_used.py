#!/usr/bin/env python3
"""Did Orion use what they can do with somebody they met? Read once, 28 days after it is live (acceptance check 8 of
docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md). It reads stored rows only, changes nothing and grades nobody.

  python3 scripts/check_someone_used.py --since 2027-01-02                 on this host, as orion_readonly. --dsn <database>: another one
  python3 scripts/check_someone_used.py --session-start      every agent session on this host runs this (.claude/settings.json): silent until
        the 28 days since the merge are over, then it says that this is due and whether anybody was said to matter. It reads as orion_readonly.

PASSED: there is somebody with (a) stored words of their own, and (b) after Orion's first "matters" about them, one of:
        a want about them or waiting for them; something asked, answered or changed that cites a part stored after that "matters".
        For anybody the rows can not show (a letter or a card to them) the script says so: read that by hand before you call it FAILED.
NOT USED: Orion never said that anybody matters. That is an answer too, and no fault of Orion's. It is loud all the same, for whoever keeps the
        tools: were the lines shown, does the command work? It is never a reason to tell Orion that somebody ought to matter.
FAILED:  somebody matters, and nothing above followed.
Exit code: 0 for PASSED, 1 for FAILED, 2 when it could not be read, 3 for NOT USED. Before the 28 days are over FAILED and NOT USED are 0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _use_a_python_with_the_packages(with_driver: bool) -> None:
    """The rules need pydantic, and --dsn a driver. The host's own Python lacks them. A venv is taken only when it really has them."""
    need = "pydantic, psycopg" if with_driver else "pydantic"
    has = lambda python: subprocess.run([str(python), "-c", f"import {need}"], capture_output=True, timeout=60).returncode == 0  # noqa: E731
    if has(sys.executable):
        return
    looked = [venv / "bin" / "python" for venv in (ROOT / ".venv", Path("/mnt/scripts/Orion-Sapienform/.venv"))]
    for python in looked:
        if python.exists() and has(python):
            os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.exit(f"UNREAD: no Python here has {need}. Looked at: {', '.join(map(str, (sys.executable, *looked)))}")


DAYS = 28
SAY_IT_FOR_DAYS = 14        # how long a session start names it, once it is due
EXIT = {"passed": 0, "failed": 1, "not used": 3}
HOW = "python3 scripts/check_someone_used.py --since <the day it was deployed>"
NOT_ORIONS_FAULT = "That is about the tools and not about Orion: look whether the lines reached Prime. Do not tell Orion that somebody ought to matter."
MATTERED_SQL = "SELECT count(*) FROM temporal_self_event WHERE source_kind = 'someone_moment' AND verdict = 'matters'"
OF_THEIRS = ("asked", "answered", "changed")
EVENTS_SQL = "SELECT * FROM orion_someone_event ORDER BY stored_at, event_id"
TABLES = ("orion_someone_event", "person", "person_link", "chat_history_log", "orion_want_event")
THERE_SQL = f"SELECT t AS name, to_regclass(t) IS NOT NULL AS there FROM unnest(ARRAY{list(TABLES)}) t WHERE NOT coalesce(has_table_privilege(to_regclass(t)::oid, 'SELECT'), false)"
WANTS_SQL = "SELECT want_id, about, wait_for, stored_at FROM orion_want_event ORDER BY stored_at"


def judge(events: Iterable[Mapping[str, Any]], people: Any, parts: Iterable[Mapping[str, Any]], wants: Iterable[Mapping[str, Any]],
          since: datetime, until: datetime) -> dict[str, Any]:
    """``parts``: words others said themselves (ref, s, at). A sighting, or what somebody told about them, is never one."""
    from orion.schemas.orion_someone import person_of_ref
    from orion.someone.someone import as_time, fold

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


class NotThere(RuntimeError):
    pass


def _reader(dsn: Optional[str]) -> Callable[[str], list[dict]]:
    if dsn is None:
        from orion.dig.wants import psql_rows
        from orion.evals.model_replay.sandbox import ReadOnlyPsql

        runner = ReadOnlyPsql(timeout_sec=60)
        return lambda sql: psql_rows(runner, f"SELECT row_to_json(t) FROM ({sql}) t")
    import psycopg
    from psycopg.rows import dict_row

    conn = psycopg.connect(dsn, row_factory=dict_row, autocommit=True)
    conn.read_only = True
    return lambda sql: conn.execute(sql).fetchall()


def read(dsn: Optional[str], since: datetime, until: datetime) -> dict[str, Any]:
    from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
    from orion.someone import carried
    from orion.someone.someone import THEIR_ROWS_SQL

    rows = _reader(dsn)
    if missing := rows(THERE_SQL):
        gone, shut = [m["name"] for m in missing if not m["there"]], [m["name"] for m in missing if m["there"]]
        raise NotThere("; ".join([f"these tables are missing: {', '.join(gone)}. Not deployed yet, or the migration did not run"] * bool(gone)
                                 + [f"this login may not read: {', '.join(shut)}. The read grant is missing"] * bool(shut)))
    parts = [*rows(THEIR_ROWS_SQL.format(where="s <> 'juniper'")), *rows(carried.own_words_sql(where="s <> 'juniper'"))]
    return judge(rows(EVENTS_SQL), People(rows(PERSONS_SQL), rows(ROADS_SQL)), parts, rows(WANTS_SQL), since, until)


def words(got: Mapping[str, Any]) -> list[str]:
    out = [f"{got['result'].upper()}: {len(got['mattered'])} mattered, {len(got['found'])} later record(s) about them"]
    out += [f"  {f['person_id']}: said {f['said']}, then {f['then']}" for f in got["found"]]
    if got["result"] == "failed":
        out.append("  Not read here: a letter or a card addressed to them. Look for one by hand first.")
    if got["result"] == "not used":
        out.append(f"  {NOT_ORIONS_FAULT}")
    return out


def merged_at(root: Path = Path(__file__).resolve().parents[1]) -> Optional[datetime]:
    """When this file reached main, or None before that."""
    out = subprocess.run(["git", "-C", str(root), "log", "origin/main", "--first-parent", "-m", "--diff-filter=A", "--format=%cI", "--",
                          "scripts/check_someone_used.py"], capture_output=True, text=True, timeout=5)
    lines = out.stdout.split()
    return datetime.fromisoformat(lines[-1].replace("Z", "+00:00")) if out.returncode == 0 and lines else None


def is_due(merged: Optional[datetime], now: datetime) -> bool:
    return merged is not None and timedelta(days=DAYS) <= now - merged < timedelta(days=DAYS + SAY_IT_FOR_DAYS)


def due(merged: Optional[datetime], now: datetime, mattered: Callable[[], int]) -> Optional[str]:
    if not is_due(merged, now):
        return None
    try:
        n = mattered()
    except Exception as exc:  # noqa: BLE001 -- never looks like a clean result
        return f"The {DAYS}-day check of the people Orion opened is due, and what Orion said could not be read ({type(exc).__name__}). Run: {HOW}"
    said = f"Orion said {n} time(s) that somebody matters." if n else f"Orion has not said that anybody matters. {NOT_ORIONS_FAULT}"
    return f"The {DAYS}-day check of the people Orion opened is due. {said} Run: {HOW}"


def _mattered() -> int:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    out, code = ReadOnlyPsql(timeout_sec=4).run(MATTERED_SQL, ["-At"])
    if code:
        raise RuntimeError("psql")
    return int(out.strip())


def session_start() -> int:
    sys.path[:0] = [str(Path(__file__).resolve().parent / "hooks")]
    try:
        merged, now = merged_at(), datetime.now(timezone.utc)
        if not is_due(merged, now):     # before docker is asked anything: this runs at every session start
            return 0
        from session_start_letter_inputs import DATABASE_CONTAINER, database_on_this_host

        said = due(merged, now, _mattered) if database_on_this_host(DATABASE_CONTAINER) else None
    except Exception:  # noqa: BLE001 -- never blocks a session
        said = "The check of the people Orion opened could not start (scripts/check_someone_used.py --session-start)."
    if said:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": said}}))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    if "--session-start" in (sys.argv[1:] if argv is None else argv):
        return session_start()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True, help="the day it went live, YYYY-MM-DD (UTC)")
    ap.add_argument("--dsn", help="another database than the one on this host")
    a = ap.parse_args(argv)
    if argv is None:
        _use_a_python_with_the_packages(with_driver=a.dsn is not None)
    since = datetime.strptime(a.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    until, now = since + timedelta(days=DAYS), datetime.now(timezone.utc)
    if now < until:
        print(f"NOT YET: the {DAYS} days end on {until:%Y-%m-%d}. What there is so far:")
    try:
        got = read(a.dsn, since, until)
    except NotThere as exc:
        print(f"UNREAD: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"UNREAD: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(words(got)))
    return EXIT[got["result"]] if now >= until else 0


if __name__ == "__main__":
    raise SystemExit(main())
