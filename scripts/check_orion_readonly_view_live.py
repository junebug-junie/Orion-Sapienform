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

Access, not just shape (Orion's review of #4236, question 1): both modes also SELECT the view AS orion_readonly
(`SET ROLE orion_readonly`, then `SELECT ... LIMIT 0`). A revoked grant reads as "denied", so "ok" means Orion can
read every listed column. In --deploy mode a denied read is repaired like a missing column: re-apply, check again.

ORION_READONLY_VIEW_PSQL (optional; tests and CI only): the psql command prefix, default
`docker exec -u postgres [-i] orion-athena-sql-db psql -U postgres -d conjourney`. tests/test_orion_readonly_view_deploy_pg.py points
it at a throwaway Postgres to run the real apply path.

Run: python3 scripts/check_orion_readonly_view_live.py [--deploy]
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Callable

GRANT_FILE = Path(__file__).resolve().parent / "sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql"
# The same view as it stands since the daily look-back: the same columns, with an act's marks covered while Orion is asked about it. Where
# its table is live, a repair runs this file too, or the repair itself would take the cover off in silence.
COVER_FILE = Path(__file__).resolve().parent / "sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql"
COVER_LIVE_SQL = "SELECT to_regclass('public.look_back_open') IS NOT NULL"
# The file above sets a second view, temporal_self_event, and this one replaced it (the run of a concern is covered too). It needed Juniper's
# own yes, so a repair runs it only where it was live before.
COVER_RUN_FILE = Path(__file__).resolve().parent / "sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql"
# It is known by the sentence it puts in the place of the label, which no other SQL file has. A kind's name alone would also match a later view
# that only mentions it.
COVER_RUN_SAYS = "how code says this closed is covered while Orion looks back at it; it comes back after the answer is saved"
COVER_RUN_LIVE_SQL = f"SELECT coalesce(strpos(pg_get_viewdef(to_regclass('orion_scope.temporal_self_event')), '{COVER_RUN_SAYS}') > 0, false)"
VIEW_RE = re.compile(r"CREATE OR REPLACE VIEW orion_scope\.substrate_action_outcomes AS\s+SELECT (.+?)\s+"
                     r"FROM public\.substrate_action_outcomes;", re.S)
LIVE_SQL = ("SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'orion_scope' AND table_name = 'substrate_action_outcomes'")
SQL_DB = "orion-athena-sql-db"
PSQL = ["psql", "-X", "-U", "postgres", "-d", "conjourney"]  # -X: no .psqlrc output in the read
APPLY = (f"docker exec -u postgres -i {SQL_DB} psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
         "< scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql")


def file_columns(sql: str) -> list[str]:
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    m = VIEW_RE.search(body)
    if not m:
        raise SystemExit("view orion_scope.substrate_action_outcomes not found in the grant file")
    return [c.split()[-1] for c in m.group(1).split(",")]  # "CASE ... END AS name" is name


ROLE = "orion_readonly"
ACCESS_SQL = "SELECT count(*) FROM (SELECT * FROM orion_scope.substrate_action_outcomes LIMIT 0) AS s"


def psql_cmd(*, stdin: bool = False) -> list[str]:
    custom = os.environ.get("ORION_READONLY_VIEW_PSQL", "").strip()
    if custom:
        return shlex.split(custom)
    return ["docker", "exec", "-u", "postgres", *(["-i"] if stdin else []), SQL_DB, *PSQL]


def live_columns() -> set[str]:
    out = subprocess.run([*psql_cmd(), "-Atc", LIVE_SQL], capture_output=True, text=True, check=True, timeout=60)
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


def role_can_read() -> bool:
    """True when orion_readonly can SELECT every column of the view, tried as that role. False on "permission denied"
    (a revoked grant, a view re-created without its GRANT); any other error raises."""
    out = subprocess.run([*psql_cmd(), "-q", "-At", "-v", "ON_ERROR_STOP=1", "-c", f"SET ROLE {ROLE}", "-c", ACCESS_SQL],
                         capture_output=True, text=True, timeout=60)
    if out.returncode == 0 and out.stdout.strip() == "0":
        return True
    # Only a denied READ means Orion is blind. "permission denied to set role" is the checker's own problem: raise.
    # "column" (Orion's review of #4236 round 2, q3): a column-level revoke may read "permission denied for column x
    # of relation y"; the apply repairs it like any other denied read.
    if re.search(r"permission denied for (view|relation|table|schema|column)", out.stderr or ""):
        return False
    raise subprocess.CalledProcessError(out.returncode or 1, "psql", output=out.stdout, stderr=out.stderr)


def missing(want: list[str], have: set[str]) -> list[str]:
    return [c for c in want if c not in have]


def unlisted(want: list[str], have: set[str]) -> list[str]:
    """Columns the live view shows that the file no longer lists (a column hidden in the file stays live until the
    view is dropped and re-created: CREATE OR REPLACE VIEW cannot drop a column)."""
    return sorted(have - set(want))


# Columns the view must never show live (the blind-arm rule; see the grant file's header).
# What it must blank on the cooling act's rows only is not visible in names: the blind check reads the rows (row_mark).
NEVER = ("arm",)


def apply_grant_file() -> None:
    """Re-apply the grant file, then each covering file that was live before. Each is one BEGIN ... COMMIT, so a failure (say, its
    migration is not applied yet and the view names a column the table lacks) changes nothing."""
    def live(sql: str) -> bool:
        return subprocess.run([*psql_cmd(), "-Atc", sql], capture_output=True, text=True, check=True, timeout=60).stdout.strip() == "t"

    covers = [path for path, sql in ((COVER_FILE, COVER_LIVE_SQL), (COVER_RUN_FILE, COVER_RUN_LIVE_SQL)) if live(sql)]
    for path in (GRANT_FILE, *covers):
        with path.open() as fh:
            subprocess.run([*psql_cmd(stdin=True), "-q", "-v", "ON_ERROR_STOP=1"], stdin=fh,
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


def this_host_runs_sql_db() -> bool:
    """True when this host's deploy list includes orion-sql-db (athena: no include file, so every service; circe: an
    include file without it). Same host rule as the rebuild script's migration step. Unknown counts as True: a
    missing container is then reported, never skipped in silence."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import rebuild_affected_services as ras  # noqa: PLC0415

        root = Path(__file__).resolve().parents[1]
        allow = ras.load_host_allowlist(root, ras.detect_mesh_host(root))
    except Exception:  # noqa: BLE001
        return True
    return allow is None or "orion-sql-db" in allow


STEP_PREFIX = "READONLY_VIEW "


def grant_sha(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()[:12]


def last_apply_still_wrong(sha: str) -> bool:
    """True when this step's previous line in the rebuild log is "failed reason=still_wrong" for the SAME grant file
    (grant_sha=<sha>): an apply of this file already ran and did not fix the view, so another would repeat the same
    write every deploy (Orion's review of #4236 round 2, q4). A changed grant file is applied again. Reads
    ORION_REBUILD_LOG only (the rebuild script sets it); unset, it never holds."""
    log = os.environ.get("ORION_REBUILD_LOG", "").strip()
    if not log:
        return False
    try:
        with open(log, encoding="utf-8", errors="replace") as fh:
            last = None
            for raw in fh:
                parts = raw.split(" ", 3)
                if len(parts) == 4 and parts[3].startswith(STEP_PREFIX):
                    last = parts[3]
    except OSError:
        return False
    return (bool(last) and last[len(STEP_PREFIX):].startswith("failed reason=still_wrong")
            and f"grant_sha={sha}" in last.split())


def deploy_step(read_live: Callable[[], set[str]] = live_columns,
                apply: Callable[[], None] = apply_grant_file,
                can_read: Callable[[], bool] = role_can_read,
                hosts_sql_db: Callable[[], bool] = this_host_runs_sql_db,
                apply_held: Callable[[str], bool] = last_apply_still_wrong) -> str:
    """One verdict line for the post-pull rebuild run. Never raises."""
    try:
        sql = GRANT_FILE.read_text()
        sha = grant_sha(sql)
        want = file_columns(sql)
    except (OSError, SystemExit) as exc:
        return f"failed reason=grant_file_unreadable {exc}"
    try:
        have = read_live()
    except Exception as exc:  # noqa: BLE001 -- the deploy run must go on
        if not _no_sql_db(exc):
            return f"failed reason=read_failed {_why(exc)}"
        # Skipped only where no sql-db belongs (circe). On a host that runs it, a missing container is a failure, so
        # a renamed or vanished container escalates instead of skipping every deploy (round 2, q1).
        if hosts_sql_db():
            return f"failed reason=sql_db_container_missing {SQL_DB} {_why(exc)}"
        return "skipped reason=no_sql_db_on_this_host"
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
    try:
        readable = can_read() if not gap else False  # a view missing a column is repaired anyway
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=access_check_failed {_why(exc)}"
    if not gap and readable:
        return f"ok columns={len(want)} {ROLE}=select"
    before = f"missing_before={','.join(gap) or '-'} access_before={'not_checked' if gap else 'denied'}"
    if apply_held(sha):
        # Same reason as the line before, so the stuck-step report (check_rebuild_log.py) fires on this run.
        return (f"failed reason=still_wrong {before} grant_sha={sha} apply=held "
                "(the last apply of this grant file did not fix it: needs a human)")
    try:
        apply()
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=apply_failed {before} {_why(exc)}"
    try:
        after = read_live()
        readable_after = can_read()
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=recheck_failed {before} {_why(exc)}"
    still, leaked = missing(want, after), [c for c in NEVER if c in after]
    if still or leaked or not readable_after:
        return (f"failed reason=still_wrong missing={','.join(still) or '-'} blind_shown={','.join(leaked) or '-'} "
                f"{ROLE}={'select' if readable_after else 'denied'} grant_sha={sha}")
    return f"applied {before} columns={len(want)} {ROLE}=select"


def main(read_live: Callable[[], set[str]] = live_columns, argv: list[str] | None = None,
         can_read: Callable[[], bool] = role_can_read) -> int:
    if "--deploy" in (sys.argv[1:] if argv is None else argv):
        print(deploy_step(read_live, can_read=can_read))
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
    if not can_read():
        print(f"FAIL {ROLE} cannot SELECT orion_scope.substrate_action_outcomes (permission denied): re-apply the "
              f"grant file:\n  {APPLY}")
        return 1
    print(f"ok orion_scope.substrate_action_outcomes has all {len(want)} columns and {ROLE} can SELECT it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
