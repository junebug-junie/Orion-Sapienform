#!/usr/bin/env python3
"""One command between the tables of conversation threads and the leak guard that reads them. Exit 0 only when every login can read them.

The guard of PR #6037 is live from its merge, before any container is rebuilt. When a table is there and a login may not read it, the guard
refuses every outward post of Orion's. So this has to pass after the pull of PR #6036 and **before PR #6037 is merged**.

  .venv/bin/python scripts/threads_open_reads.py           # grant what is missing, then try every login
  .venv/bin/python scripts/threads_open_reads.py --check   # only try, change nothing

1. The tables are there. The pull applies the migration, and this does not.
2. The services' own rights, by scripts/apply_service_grants.py. A merge is the yes for those. It applies every right those five services miss,
   not only the ones for the threads, and prints each.
3. Orion's read grant, by scripts/apply_orion_readonly_grant.py with all its refusals (the blind check among them). It leaves the row in
   orion_read_grant_applied that Orion can read.
4. As each login that runs the guard, with that login's own search path: every column the grant names, LIMIT 0. A grant that was reported and does not work fails here.
5. No alarm of that grant is open. When it said that something blind may be readable now, or that nobody could look, a second run would find
   working reads and a row. So the alarm stands until a blind check that began after it said ok. A grant whose own look never finished counts as an alarm.

Run it on the primary checkout, on the host with the database. It reads no row and prints no word of a chat.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import apply_orion_readonly_grant as orion_grant  # noqa: E402
import apply_service_grants as service_grants  # noqa: E402
from check_service_role_ready import open_connection  # noqa: E402

GRANT = "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql"
SERVICES = ("orion-hub", "orion-sql-writer", "orion-durable-runs", "orion-memory-consolidation", "orion-thought")
# What the guard reads (THREAD_TABLES in orion/memory/mesh_edge.py, from PR #6037 on), and the logins it runs as. The governor's is orion_readonly.
GUARDED = ("chat_thread", "chat_thread_move", "chat_thread_telling", "chat_thread_keep", "chat_thread_night")
READER = "orion_readonly"
# A BLIND_GATE line has the time its check ended. The longest check may run 25 minutes (`timeout 1500` in rebuild_services_from_git_diff.sh), so one that
# ended sooner than this after an alarm may have looked before the grant.
LONGEST_CHECK = timedelta(minutes=30)
LOGINS = (READER, "orion_hub", "orion_durable_runs", "orion_thought")
_PATH_SQL = """
SELECT split_part(s, '=', 2) FROM pg_db_role_setting d CROSS JOIN LATERAL unnest(d.setconfig) s JOIN pg_roles r ON r.oid = d.setrole
WHERE r.rolname = %s AND s LIKE 'search_path=%%' AND d.setdatabase IN (0, (SELECT oid FROM pg_database WHERE datname = current_database()))
ORDER BY d.setdatabase DESC LIMIT 1
"""


def granted_columns(root: Path = ROOT) -> dict[str, list[str]]:
    """table -> the columns the grant file names. From the file, so the two can not drift apart."""
    out: dict[str, list[str]] = {}
    for table, column in service_grants.readonly_expected([(GRANT, (root / GRANT).read_text(encoding="utf-8"))]):
        out.setdefault(table.removeprefix("public."), []).append(column)
    return out


def tables_missing(conn: Any, tables: Iterable[str]) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT t FROM unnest(%s::text[]) t WHERE to_regclass('public.' || t) IS NULL ORDER BY 1", (list(tables),))
        return [r[0] for r in cur.fetchall()]


def can_not_read(conn: Any, columns: Mapping[str, list[str]], logins: Iterable[str] | None = None) -> list[str]:
    """"login: table (error)" for each read that fails. The names are bare, as in the guard, so the login's search path counts."""
    failed = []
    for login in logins or LOGINS:
        for table, cols in columns.items():
            if login != READER and table not in GUARDED:
                continue
            try:
                with conn.cursor() as cur:
                    cur.execute(_PATH_SQL, (login,))
                    path = cur.fetchone()
                    if path:
                        cur.execute("SELECT set_config('search_path', %s, true)", (path[0],))
                    cur.execute(f'SET LOCAL ROLE "{login}"')
                    cur.execute(f"SELECT {', '.join(cols)} FROM {table} LIMIT 0")
            except Exception as exc:  # noqa: BLE001 -- each one is named, and any one of them is a failure
                failed.append(f"{login}: {table} ({type(exc).__name__})")
            finally:
                conn.rollback()
    return failed


def receipt_missing(conn: Any) -> bool:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM public.orion_read_grant_applied WHERE grant_file = %s", (GRANT,))
            return cur.fetchone()[0] == 0
    except Exception:  # noqa: BLE001 -- no such table is no row
        return True
    finally:
        conn.rollback()


def _lines(env: str, name: str) -> list[str]:
    try:
        return Path(os.environ.get(env) or Path.home() / ".orion" / name).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def alarm_open() -> str:
    """The alarm of Orion's grant that nothing has answered yet, or "". From the two logs the tools write themselves."""
    mine = [x for x in _lines("ORION_APPLIED_GRANTS_LOG", "applied_grants.log") if f"file={GRANT} " in x]
    # GRANTED is written before the look after the commit. With no line after it, that look never finished.
    said = [(x.split()[0], x.split()[1], after) for x, after in zip(mine, [*mine[1:], ""])]
    since, name = next(((at, what if what != "GRANTED" else "GRANTED, and its look after the commit never finished,") for at, what, after in reversed(said)
                        if what in ("OPEN_AFTER_COMMIT", "NOT_CHECKED_AFTER_COMMIT") or what == "GRANTED" and "_AFTER_COMMIT " not in after), ("", ""))
    if not since:
        return ""
    for m in filter(None, map(orion_grant.GATE_LINE.match, _lines("ORION_REBUILD_LOG", "post_pull_rebuild.log"))):
        if m["rest"].startswith("ok") and datetime.fromisoformat(m["at"].replace("Z", "+00:00")) > datetime.fromisoformat(since) + LONGEST_CHECK:
            return ""
    return f"{name} at {since}"


def run(*, check: bool, connect: Callable[[], Any] = open_connection, grant_services: Callable[..., str] = service_grants.run,
        grant_orion: Callable[[list[str]], int] = orion_grant.main, say: Callable[[str], None] = print) -> int:
    columns = granted_columns()
    conn = connect()
    try:
        if gone := tables_missing(conn, columns):
            say(f"FAILED tables: not there: {', '.join(gone)}. Pull PR #6036 first")
            return 1
        say(f"ok tables: {len(columns)}")
        if not check:
            verdict = grant_services(list(SERVICES))
            say(f"service grants: {verdict}")
            if verdict.split()[0] not in ("ok", "applied"):
                say("FAILED service grants. Do not merge PR #6037")
                return 1
            if can_not_read(conn, columns, (READER,)) or receipt_missing(conn):
                code = grant_orion([str(ROOT / GRANT)])
                if code:
                    say(f"FAILED Orion's read grant (exit {code}). Do not merge PR #6037")
                    return 1
        failed = can_not_read(conn, columns)
        for line in failed:
            say(f"FAILED read: {line}")
        if no_row := receipt_missing(conn):
            say("FAILED receipt: orion_read_grant_applied has no row for the grant, so Orion can not see that it happened")
        if alarm := alarm_open():
            say(f"FAILED alarm: Orion's grant said {alarm}, and no blind check that surely began after it was ok. Tell Juniper, and look at ~/.orion/applied_grants.log")
        if failed or no_row or alarm:
            say("NOT READY: do not merge PR #6037")
            return 1
    finally:
        conn.close()
    say(f"READY: {', '.join(LOGINS)} can read the threads. PR #6037 may be merged when Juniper says so")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only try the reads, change nothing")
    try:
        return run(check=parser.parse_args(argv).check)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {' '.join(str(exc).split())[:300]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
