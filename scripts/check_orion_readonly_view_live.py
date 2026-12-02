#!/usr/bin/env python3
"""Live gate: does Orion's read-only view orion_scope.substrate_action_outcomes have every column the grant file says?

Why (Orion's review of #4103, round 2, question 5): the grant file is not a migration, so nothing applies it after a
deploy, and the shape test (tests/test_orion_readonly_sky_trail_grants_sql.py) pins only the file's text. When a
migration adds a column (surprise_kind, #4102) and nobody re-applies the file, Orion's own SQL stays blind to it.
Plain run: read-only. Exit 0: the live view has every column the file lists. Exit 1: it lacks some; prints them and
the apply command.

--deploy (Orion's review of #4103, round 3, question 1: the check was a step an agent could skip, and on 12-02 nobody
ran it): scripts/rebuild_services_from_git_diff.sh runs this after every deploy run. When the live view lacks a column
the file lists, it re-applies the grant file (one transaction, ON_ERROR_STOP) and checks again. It never applies when
the live view already shows a blind column, or when the file itself lists one. Prints one verdict line
(ok | applied | failed | skipped ...) and always exits 0: a view problem never fails the deploy run, the line in
~/.orion/post_pull_rebuild.log says what happened. Kill switch (in the rebuild script): ORION_POST_PULL_READONLY_VIEW=0.

Run: python3 scripts/check_orion_readonly_view_live.py [--deploy]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

GRANT_FILE = Path(__file__).resolve().parent / "sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql"
VIEW_RE = re.compile(r"CREATE OR REPLACE VIEW orion_scope\.substrate_action_outcomes AS\s+SELECT (.+?)\s+"
                     r"FROM public\.substrate_action_outcomes;", re.S)
LIVE_SQL = ("SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'orion_scope' AND table_name = 'substrate_action_outcomes'")
SQL_DB = "orion-athena-sql-db"
PSQL = ["psql", "-U", "postgres", "-d", "conjourney"]
APPLY = (f"docker exec -i {SQL_DB} psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
         "< scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql")


def file_columns(sql: str) -> list[str]:
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    m = VIEW_RE.search(body)
    if not m:
        raise SystemExit("view orion_scope.substrate_action_outcomes not found in the grant file")
    return [c.strip() for c in m.group(1).split(",")]


def live_columns() -> set[str]:
    out = subprocess.run(["docker", "exec", SQL_DB, *PSQL, "-Atc", LIVE_SQL],
                         capture_output=True, text=True, check=True, timeout=60)
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


def missing(want: list[str], have: set[str]) -> list[str]:
    return [c for c in want if c not in have]


def unlisted(want: list[str], have: set[str]) -> list[str]:
    """Columns the live view shows that the file no longer lists (a column hidden in the file stays live until the
    view is dropped and re-created: CREATE OR REPLACE VIEW cannot drop a column)."""
    return sorted(have - set(want))


# Columns the view must never show live (the blind-arm rule; see the grant file's header).
NEVER = ("arm",)


def apply_grant_file() -> None:
    """Re-apply the grant file. It is one BEGIN ... COMMIT, so a failure (say, its migration is not applied yet and
    the view names a column the table lacks) changes nothing."""
    with GRANT_FILE.open() as fh:
        subprocess.run(["docker", "exec", "-i", SQL_DB, *PSQL, "-q", "-v", "ON_ERROR_STOP=1"], stdin=fh,
                       capture_output=True, text=True, check=True, timeout=120)


def _why(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        last = [ln.strip() for ln in (exc.stderr or exc.stdout or "").splitlines() if ln.strip()][-1:]
        return f"rc={exc.returncode}" + (f" {last[0][:160]}" if last else "")
    return f"{type(exc).__name__}: {str(exc)[:160]}"


def _no_sql_db(exc: BaseException) -> bool:
    """docker missing, or no sql-db container on this host (the rebuild script also runs on circe)."""
    if isinstance(exc, FileNotFoundError):
        return True
    return isinstance(exc, subprocess.CalledProcessError) and "No such container" in (exc.stderr or "")


def deploy_step(read_live: Callable[[], set[str]] = live_columns,
                apply: Callable[[], None] = apply_grant_file) -> str:
    """One verdict line for the post-pull rebuild run. Never raises."""
    try:
        want = file_columns(GRANT_FILE.read_text())
    except (OSError, SystemExit) as exc:
        return f"failed reason=grant_file_unreadable {exc}"
    try:
        have = read_live()
    except Exception as exc:  # noqa: BLE001 -- the deploy run must go on
        return "skipped reason=no_sql_db_container" if _no_sql_db(exc) else f"failed reason=read_failed {_why(exc)}"
    leaked = [c for c in NEVER if c in have]
    if leaked:
        return f"failed reason=view_shows_blind_column {','.join(leaked)} (not applied: needs a human)"
    listed = [c for c in NEVER if c in want]
    if listed:
        return f"failed reason=grant_file_lists_blind_column {','.join(listed)} (not applied)"
    extra = unlisted(want, have)
    if extra:
        return (f"failed reason=view_shows_unlisted_column {','.join(extra)} "
                "(not applied: CREATE OR REPLACE VIEW cannot drop a column; needs DROP VIEW by a human)")
    gap = missing(want, have)
    if not gap:
        return f"ok columns={len(want)}"
    try:
        apply()
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=apply_failed missing={','.join(gap)} {_why(exc)}"
    try:
        after = read_live()
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=recheck_failed missing_before={','.join(gap)} {_why(exc)}"
    still, leaked = missing(want, after), [c for c in NEVER if c in after]
    if still or leaked:
        return f"failed reason=still_wrong missing={','.join(still) or '-'} blind_shown={','.join(leaked) or '-'}"
    return f"applied missing_before={','.join(gap)} columns={len(want)}"


def main(read_live: Callable[[], set[str]] = live_columns, argv: list[str] | None = None) -> int:
    if "--deploy" in (sys.argv[1:] if argv is None else argv):
        print(deploy_step(read_live))
        return 0
    want = file_columns(GRANT_FILE.read_text())
    have = read_live()
    leaked = [c for c in NEVER if c in have]
    if leaked:
        print(f"FAIL orion_scope.substrate_action_outcomes shows {', '.join(leaked)} to orion_readonly")
        return 1
    extra = unlisted(want, have)
    if extra:
        print(f"FAIL orion_scope.substrate_action_outcomes shows {', '.join(extra)}, which the grant file does not list: "
              "drop and re-create the view by hand")
        return 1
    gap = missing(want, have)
    if gap:
        print(f"FAIL orion_scope.substrate_action_outcomes lacks {', '.join(gap)}: re-apply the grant file "
              f"(after its migration):\n  {APPLY}")
        return 1
    print(f"ok orion_scope.substrate_action_outcomes has all {len(want)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
