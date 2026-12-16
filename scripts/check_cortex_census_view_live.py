#!/usr/bin/env python3
"""Proof that the cortex census view exists, and the post-pull step that applies it when it does not.

Why (Orion's review of PR #4617, round 3, question 1): scripts/sql/2026-12-07_cortex_routing_census_7d.sql
is a CREATE VIEW. The migration auto-apply allowlist refuses a SELECT, so a pull never applied it
(issue #4639). A plain run still only reads. It prints one dated line:

    ok 2026-12-08T04:10:00Z as orion_readonly: to_regclass not null, rows=31, calls=54796,
       cortex_exec_call_share=0.189800 hand_count=0.189800 match=yes

It reads through scripts/orion_sql_read.py, as orion_readonly, so the line shows what Orion can see.
The view share and the hand count come from one statement, so both use the same now().

Exit 0: ok. Exit 1: missing (to_regclass null), empty (zero rows) or mismatch. Exit 2: the read failed
(for example "permission denied": the grant in the SQL file was not applied, or the #4164 table grant
was revoked).

--deploy (the post-pull CENSUS_VIEW step in scripts/rebuild_services_from_git_diff.sh): when the view
is missing, or orion_readonly cannot SELECT it, re-apply the SQL file and check again. An empty view
or a share that does not match is not repaired: CREATE OR REPLACE VIEW does not add rows. A denied
base-table read (llm_call_usage) is not repaired either: it logs failed reason=base_grant_missing and
names the grant file, which this step never applies. Prints one
verdict line (ok | applied | failed | skipped ...) and always exits 0. A view problem never fails the
deploy run. Kill switch (in the rebuild script): ORION_POST_PULL_CENSUS_VIEW=0.

This is not the sky-trail READONLY_VIEW step. That step has a blind-column contract for
orion_scope.substrate_action_outcomes and does not apply this file.

Run: python3 scripts/check_cortex_census_view_live.py [--deploy]
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

READER = Path(__file__).resolve().parent / "orion_sql_read.py"
SQL_FILE = Path(__file__).resolve().parent / "sql/2026-12-07_cortex_routing_census_7d.sql"
VIEW = "public.cortex_routing_census_7d"
EXISTS_SQL = f"SELECT to_regclass('{VIEW}') IS NOT NULL"
# One statement: view and hand count share now(). The hand count is the query in the SQL file header.
COMPARE_SQL = (
    "WITH v AS (SELECT count(*) AS n, coalesce(sum(calls), 0) AS calls, "
    "max(cortex_exec_call_share) AS s FROM cortex_routing_census_7d), "
    "h AS (SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0) AS s "
    "FROM llm_call_usage WHERE recorded_at > now() - interval '7 days' AND recorded_at <= now()) "
    "SELECT v.n, v.calls, round(v.s, 6), round(h.s, 6), "
    "(v.s IS NOT DISTINCT FROM h.s) FROM v, h"
)
SQL_DB = "orion-athena-sql-db"
STEP_PREFIX = "CENSUS_VIEW "

Runner = Callable[[str], "tuple[int, str]"]


def run_reader(query: str) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, str(READER), query], capture_output=True, text=True,
                          timeout=120, check=False)
    return proc.returncode, (proc.stdout if proc.returncode == 0 else proc.stderr).strip()


def verdict(run: Runner, stamp: str) -> tuple[int, str]:
    head = f"{stamp} as orion_readonly:"
    rc, out = run(EXISTS_SQL)
    if rc != 0:
        return 2, f"failed {head} read_failed {out.splitlines()[-1] if out else ''}".rstrip()
    if out.strip() != "t":
        return 1, f"missing {head} to_regclass('{VIEW}') is null (the CENSUS_VIEW step applies the SQL file)"
    rc, out = run(COMPARE_SQL)
    if rc != 0:
        return 2, f"failed {head} read_failed {out.splitlines()[-1] if out else ''}".rstrip()
    n, calls, share, hand, same = out.strip().split("|")
    body = (f"to_regclass not null, rows={n}, calls={calls}, "
            f"cortex_exec_call_share={share or 'null'} hand_count={hand or 'null'}")
    if int(n) == 0:
        return 1, f"empty {head} {body} (zero rows: look at the recorder)"
    if same != "t":
        return 1, f"mismatch {head} {body} match=no"
    return 0, f"ok {head} {body} match=yes"


def psql_cmd() -> list[str]:
    # Fixed, never from env (Orion r1 on PR #4689, q5): the apply path writes as postgres, so an override
    # would let a caller point it at another container. Tests inject apply= instead.
    return ["docker", "exec", "-u", "postgres", "-i", SQL_DB, "psql", "-X", "-U", "postgres", "-d", "conjourney"]


def apply_sql_file() -> None:
    """Re-apply the view file. It is one BEGIN ... COMMIT, so a failure changes nothing."""
    with SQL_FILE.open() as fh:
        subprocess.run([*psql_cmd(), "-q", "-v", "ON_ERROR_STOP=1"], stdin=fh,
                       capture_output=True, text=True, check=True, timeout=120)


def _hosts_sql_db() -> bool:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_orion_readonly_view_live import this_host_runs_sql_db  # noqa: PLC0415

    return this_host_runs_sql_db()


def file_sha(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()[:12]


def last_apply_still_wrong(sha: str) -> bool:
    """True when this step's previous log line is still_wrong for the same SQL file."""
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
            and f"sql_sha={sha}" in last.split())


# The view is security_invoker, so orion_readonly also needs SELECT on the base table. That grant lives in
# its own file, which this step does not apply: a revoked base-table grant may be deliberate, and this step
# only puts back what the view file itself grants (Orion r1 on PR #4689, q3).
BASE_TABLE = "llm_call_usage"
BASE_GRANT_FILE = "scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql"


def _repairable(code: int, line: str) -> bool:
    """Missing view, or the view's own grant (the SQL file puts it back). Empty and mismatch are not."""
    if code == 1 and "is null" in line:
        return True
    return code == 2 and f"permission denied for view {VIEW.split('.')[-1]}" in line


def _base_grant_missing(code: int, line: str) -> bool:
    return code == 2 and f"permission denied for table {BASE_TABLE}" in line


def deploy_step(run: Runner,
                stamp: str,
                apply: Callable[[], None] = apply_sql_file,
                hosts_sql_db: Callable[[], bool] = _hosts_sql_db,
                apply_held: Callable[[str], bool] = last_apply_still_wrong) -> str:
    """One verdict line for the post-pull rebuild run. Never raises."""
    try:
        if not hosts_sql_db():
            return "skipped reason=no_sql_db_on_this_host"
    except Exception as exc:  # noqa: BLE001 -- the deploy run must go on
        return f"failed reason=host_check_failed {type(exc).__name__}: {exc}"[:200]
    try:
        sql = SQL_FILE.read_text()
        sha = file_sha(sql)
    except OSError as exc:
        return f"failed reason=sql_file_unreadable {exc}"
    try:
        code, line = verdict(run, stamp)
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=read_failed {type(exc).__name__}: {exc}"[:200]
    if code == 0:
        return line
    if _base_grant_missing(code, line):
        return (f"failed reason=base_grant_missing {line} (orion_readonly cannot SELECT {BASE_TABLE}; "
                f"this step does not apply {BASE_GRANT_FILE}: needs a human)")
    if not _repairable(code, line):
        word = "empty" if line.startswith("empty") else "mismatch" if line.startswith("mismatch") else "read_failed"
        return f"failed reason={word} {line}"
    if apply_held(sha):
        return (f"failed reason=still_wrong {line} sql_sha={sha} apply=held "
                "(the last apply of this file did not fix it: needs a human)")
    try:
        apply()
    except Exception as exc:  # noqa: BLE001
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            last = [ln.strip() for ln in (exc.stderr or exc.stdout or "").splitlines() if ln.strip()][-1:]
            detail = f" rc={exc.returncode}" + (f" {last[0][:120]}" if last else "")
        else:
            detail = f" {type(exc).__name__}: {exc}"[:160]
        return f"failed reason=apply_failed{detail}"
    try:
        code2, line2 = verdict(run, stamp)
    except Exception as exc:  # noqa: BLE001
        return f"failed reason=recheck_failed {type(exc).__name__}: {exc}"[:200]
    if code2 == 0:
        return f"applied {line2} sql_sha={sha}"
    return f"failed reason=still_wrong {line2} sql_sha={sha}"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if "--deploy" in argv:
        print(deploy_step(run_reader, stamp))
        return 0
    code, line = verdict(run_reader, stamp)
    print(line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
