#!/usr/bin/env python3
"""Live drift check: the Postgres writer registry against the live database (issue #4793, D1).

Why: config/integration/postgres_table_writers.yaml says which tables exist, which roles should exist
and which privileges each writer role holds. CI has no database, so scripts/check_postgres_table_writers.py
can only check the repo. This script asks the live database (conjourney on orion-athena-sql-db) the same
questions and prints what differs. It is an operator / agent command, like make check-sql-migrations-applied;
not a CI gate.

What it compares:

  tables  every relkind r/p table in every non-system schema (pg_class; partitions skipped), against every
          table the registry names (primary writers, unattributed, operator_writes).
            new          live, but the registry does not name it                          -> fails
            missing      the registry names it, it is not live, and it is not a dropped table -> fails
            resurrected  meta.live_census.dropped_tables lists it (retired on purpose by a
                         DROP migration) but it is live again                             -> fails
  roles   every role in pg_roles (pg_* built-ins skipped), against the roles the registry names.
            unknown  live, but neither a service role / target_role / current_role nor
                     meta.live_census.known_roles                                     -> fails
            missing  a service's current_role (the role its DSN logs in as) is not live,
                     or a known_roles entry is not live                               -> fails
            planned  a service's role or target_role that is not live yet              -> note
  grants  for every writer role that exists live: its table and column privileges (pg_class.relacl and
          pg_attribute.attacl, readable by every role) against the registry's privileges for the tables
          it writes (primary and shared_writers entries). update_columns makes UPDATE a per-column grant.
            missing grant  the registry lists the privilege, the role lacks it         -> fails
            extra grant    the role holds a table privilege the registry does not list -> fails
          Read-only target roles are not compared: their reads are not inventoried.
            missing read   a known_roles entry's must_read table the role cannot SELECT -> fails
                           (orion_readonly must read the exo tables: PR #4838 deploy step 3)
  sessions  pg_stat_activity backends per login role, printed every run. A service whose current_role
          is its own role but has no backend is listed. --require-sessions makes that a failure; it is
          opt-in because a service that opens a connection per call can have none at a given moment.
          This is the live evidence that superuser use went down after a swap, not just a registry flag.
  wrong login  a session whose application_name is a registry service (the service's directory name, set
          by the service; orion-exo-exploration does) but whose login role is not that service's
          current_role                                                                -> fails
          This catches a rollback to the superuser DSN that the registry still calls swapped.

Read-only: it connects with ORION_READONLY_PG_DSN (the root .env_example key the host analysis scripts use;
taken from the environment, else from the repo's root .env, else from the primary checkout's root .env),
refuses any role but orion_readonly, and runs in a READ ONLY transaction.

Who runs it: an operator or agent, after a D1 deploy step and before closing a D1 ticket. It is not
scheduled yet (issue #4865 tracks wiring it into a host cron watch).

Exit codes: 0 = no unexplained difference; 1 = drift; 2 = could not check (no DSN, no psycopg2, no
connection, a catalog query failed), so an infra failure is never read as a pass.

    python3 scripts/check_postgres_live_drift.py           # or: make check-postgres-live-drift
    python3 scripts/check_postgres_live_drift.py --require-sessions
    python3 scripts/check_postgres_live_drift.py --json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "config/integration/postgres_table_writers.yaml"
DSN_ENV = "ORION_READONLY_PG_DSN"
READ_ROLE = "orion_readonly"
READ_DATABASE = "conjourney"
TABLE_PRIVILEGES = ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER")

LIVE_TABLES_SQL = """
SELECT n.nspname || '.' || c.relname
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'p')
  AND n.nspname NOT IN ('pg_catalog', 'information_schema')
  AND n.nspname !~ '^pg_'
  AND NOT c.relispartition
"""
LIVE_ROLES_SQL = "SELECT rolname FROM pg_roles WHERE rolname !~ '^pg_'"
# Table and view privileges granted to the named roles (grantee 0 is PUBLIC and is skipped). A registry reads list
# may name a view, so leaving views out here would report that grant as missing forever.
# The second half is grants on single columns (pg_attribute.attacl), reported as 'UPDATE (column)'. The registry
# writes those as update_columns. Without it a column-limited UPDATE would read as a missing UPDATE forever.
LIVE_GRANTS_SQL = """
WITH who AS (SELECT oid, rolname FROM pg_roles WHERE rolname = ANY(%s))
SELECT r.rolname, n.nspname || '.' || c.relname, a.privilege_type
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
CROSS JOIN LATERAL aclexplode(c.relacl) a
JOIN who r ON r.oid = a.grantee
WHERE c.relkind IN ('r', 'p', 'v', 'm') AND c.relacl IS NOT NULL
UNION ALL
SELECT r.rolname, n.nspname || '.' || c.relname, a.privilege_type || ' (' || att.attname || ')'
FROM pg_attribute att
JOIN pg_class c ON c.oid = att.attrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
CROSS JOIN LATERAL aclexplode(att.attacl) a
JOIN who r ON r.oid = a.grantee
WHERE c.relkind IN ('r', 'p', 'v', 'm') AND att.attacl IS NOT NULL AND NOT att.attisdropped
"""
# usename and application_name are visible to orion_readonly for every session (checked live 2026-12-09). The query
# column is not NULL for other roles' sessions, but it reads '<insufficient privilege>' (105 of 105 postgres rows,
# 16:33Z): orion_readonly is not a member of pg_read_all_stats or pg_monitor (pg_has_role USAGE false). Its own
# session's text is visible to it, as Postgres always allows. This script never reads the query column.
LIVE_SESSIONS_SQL = """
SELECT usename, coalesce(application_name, ''), count(*) FROM pg_stat_activity
WHERE usename IS NOT NULL AND datname = current_database()
GROUP BY 1, 2
"""

# application_name values that are not a service directory but must still log in as a role.
_EXTRA_LOGIN = {
    "orion-prediction-finding-bet": "orion_prediction",
}


# --- what the registry says ----------------------------------------------------------------

def registry_tables(reg: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for entry in (reg.get("services") or {}).values():
        for t in (entry or {}).get("tables") or []:
            out.add(str((t or {}).get("name", "")).lower())
    for key in ("unattributed", "operator_writes"):
        for e in reg.get(key) or []:
            out.add(str((e or {}).get("table", "")).lower())
    out.discard("")
    return out


def _census(reg: dict[str, Any]) -> dict[str, Any]:
    return ((reg.get("meta") or {}).get("live_census") or {})


def dropped_tables(reg: dict[str, Any]) -> dict[str, str]:
    """table -> the migration that dropped it on purpose."""
    out: dict[str, str] = {}
    for e in _census(reg).get("dropped_tables") or []:
        e = e or {}
        out[str(e.get("table", "")).lower()] = str(e.get("dropped_by", ""))
    out.pop("", None)
    return out


def known_roles(reg: dict[str, Any]) -> dict[str, str]:
    """Roles outside the per-service scheme that must exist (postgres, orion_readonly, analytics)."""
    out: dict[str, str] = {}
    for e in _census(reg).get("known_roles") or []:
        e = e or {}
        out[str(e.get("role", ""))] = str(e.get("why", ""))
    out.pop("", None)
    return out


def service_roles(reg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """(required, planned): role -> the service that names it.

    required: a current_role, the role a service's DSN logs in as. It must be live.
    planned:  a writer's role or a reader's target_role that is not its current_role yet.
    """
    required: dict[str, str] = {}
    planned: dict[str, str] = {}
    for svc, entry in (reg.get("services") or {}).items():
        entry = entry or {}
        current = entry.get("current_role")
        if current:
            required[str(current)] = svc
        for key in ("role", "target_role"):
            role = entry.get(key)
            if role and role != current:
                planned.setdefault(str(role), svc)
    for role in required:
        planned.pop(role, None)
    return required, planned


def must_read(reg: dict[str, Any]) -> dict[str, list[str]]:
    """known role -> tables it must be able to SELECT (meta.live_census.known_roles[].must_read)."""
    out: dict[str, list[str]] = {}
    for e in _census(reg).get("known_roles") or []:
        e = e or {}
        if e.get("role") and e.get("must_read"):
            out[str(e["role"])] = [str(t).lower() for t in e["must_read"]]
    return out


def _priv(priv: Any) -> str:
    """'UPDATE', or 'UPDATE (column)' for a grant on one column: the keyword upper case, the column as written."""
    word, sep, rest = str(priv).partition(" ")
    return word.upper() + sep + rest


def _entry_privileges(entry: dict[str, Any]) -> set[str]:
    """An entry's privileges. With update_columns, UPDATE becomes one 'UPDATE (column)' per column."""
    privs = {str(p).upper() for p in entry.get("privileges") or []}
    columns = entry.get("update_columns") or []
    if columns and "UPDATE" in privs:
        privs.discard("UPDATE")
        privs.update(f"UPDATE ({c})" for c in columns)
    return privs


def expected_grants(reg: dict[str, Any]) -> dict[str, set[tuple[str, str]]]:
    """writer role -> {(table, privilege)} the registry says it holds.

    Primary writes, shared writes, and SELECT on the service's reads list.
    """
    services = reg.get("services") or {}
    role_of = {svc: str((e or {}).get("role")) for svc, e in services.items()
               if (e or {}).get("writer") is True and (e or {}).get("role")}
    out: dict[str, set[tuple[str, str]]] = {r: set() for r in role_of.values()}
    for svc, entry in services.items():
        for t in (entry or {}).get("tables") or []:
            t = t or {}
            name = str(t.get("name", "")).lower()
            if svc in role_of:
                out[role_of[svc]].update((name, p) for p in _entry_privileges(t))
            for sw in t.get("shared_writers") or []:
                sw = sw or {}
                other = str(sw.get("service", ""))
                if other in role_of:
                    out[role_of[other]].update((name, p) for p in _entry_privileges(sw))
        if svc in role_of:
            for name in (entry or {}).get("reads") or []:
                out[role_of[svc]].add((str(name).lower(), "SELECT"))
    return out


# --- the diff (pure; tests feed it fixtures) -------------------------------------------------

@dataclass
class Drift:
    new_tables: list[str] = field(default_factory=list)
    missing_tables: list[str] = field(default_factory=list)
    dropped_absent: list[str] = field(default_factory=list)
    resurrected: list[str] = field(default_factory=list)
    unknown_roles: list[str] = field(default_factory=list)
    missing_roles: list[str] = field(default_factory=list)
    planned_roles: list[str] = field(default_factory=list)
    planned_but_live: list[str] = field(default_factory=list)
    grants_compared: list[str] = field(default_factory=list)
    missing_grants: list[str] = field(default_factory=list)
    missing_reads: list[str] = field(default_factory=list)
    extra_grants: list[str] = field(default_factory=list)
    sessions: dict[str, int] = field(default_factory=dict)
    app_sessions: list[str] = field(default_factory=list)
    wrong_login: list[str] = field(default_factory=list)
    roles_without_sessions: list[str] = field(default_factory=list)
    require_sessions: bool = False
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return bool(self.new_tables or self.missing_tables or self.resurrected or self.unknown_roles
                    or self.missing_roles or self.missing_grants or self.extra_grants or self.wrong_login
                    or self.missing_reads
                    or (self.require_sessions and self.roles_without_sessions))


def diff(reg: dict[str, Any], live_tables: Iterable[str], live_roles: Iterable[str], *,
         live_grants: Optional[Iterable[tuple[str, str, str]]] = None,
         sessions: Optional[dict[str, int]] = None, require_sessions: bool = False,
         app_sessions: Optional[Iterable[tuple[str, str, int]]] = None) -> Drift:
    live_t = {t.lower() for t in live_tables}
    live_r = set(live_roles)
    reg_t = registry_tables(reg)
    dropped = set(dropped_tables(reg))
    known = known_roles(reg)
    required, planned = service_roles(reg)

    d = Drift(require_sessions=require_sessions)
    d.new_tables = sorted(live_t - reg_t)
    absent = reg_t - live_t
    d.missing_tables = sorted(absent - dropped)
    d.dropped_absent = sorted(absent & dropped)
    d.resurrected = sorted(dropped & live_t)

    named = set(known) | set(required) | set(planned)
    d.unknown_roles = sorted(live_r - named)
    d.missing_roles = sorted((set(known) | set(required)) - live_r)
    d.planned_roles = sorted(set(planned) - live_r)
    d.planned_but_live = sorted(set(planned) & live_r)

    if live_grants is not None:
        held: dict[str, set[tuple[str, str]]] = {}
        for role, table, priv in live_grants:
            held.setdefault(role, set()).add((table.lower(), _priv(priv)))
        for role, want in sorted(expected_grants(reg).items()):
            if role not in live_r:
                continue
            d.grants_compared.append(role)
            have = held.get(role, set())
            d.missing_grants += [f"{role}: {p} on {t}" for t, p in sorted(want - have)]
            d.extra_grants += [f"{role}: {p} on {t}" for t, p in sorted(have - want)]
        # A known role's must_read list: e.g. orion_readonly must read the exo tables before exo deploys as its
        # own role, or Orion loses sight of the service (PR #4838 deploy step 3). Only SELECT is checked.
        for role, tables in sorted(must_read(reg).items()):
            have = held.get(role, set())
            d.missing_reads += [f"{role}: SELECT on {t}" for t in tables if (t, "SELECT") not in have]

    # A service that names itself (application_name = its services/ directory) must log in as the registry's
    # current_role. This is what catches a rollback to the superuser DSN that the registry still calls swapped.
    services = reg.get("services") or {}
    rows = list(app_sessions or [])
    if sessions is None and rows:
        sessions = {}
        for user, _app, n in rows:
            sessions[user] = sessions.get(user, 0) + n
    for user, app, n in sorted(rows):
        if not app:
            continue
        d.app_sessions.append(f"{app} as {user}: {n}")
        # The finding-bet session logs in as orion_prediction and then SET LOCAL ROLE
        # orion_readonly. usename stays orion_prediction. The name is not a service
        # directory, so it still has to be checked or a superuser bet session is invisible.
        want = (services.get(app) or {}).get("current_role") or _EXTRA_LOGIN.get(app)
        if want and user != want:
            d.wrong_login.append(f"{app}: {n} session(s) log in as {user}, the registry's current_role is {want}")
    d.sessions = dict(sorted((sessions or {}).items()))
    if sessions is not None:
        d.roles_without_sessions = sorted(r for r in required if r not in known and not sessions.get(r))
    d.counts = {"live_tables": len(live_t), "registry_tables": len(reg_t), "live_roles": len(live_r),
                "required_roles": len(set(known) | set(required)), "planned_roles": len(planned)}
    return d


def render(d: Drift, reg: dict[str, Any]) -> str:
    required, planned = service_roles(reg)
    known = known_roles(reg)

    def block(title: str, items: list[str], who: Optional[dict[str, str]] = None) -> list[str]:
        if not items:
            return [f"{title}: none"]
        return [f"{title} ({len(items)}):"] + [
            f"  - {i}" + (f"  ({who[i]})" if who and i in who else "") for i in items]

    c = d.counts
    lines = [f"tables: {c['live_tables']} live, {c['registry_tables']} in the registry; "
             f"roles: {c['live_roles']} live, {c['required_roles']} required, {c['planned_roles']} planned"]
    lines += block("new tables (live, not in the registry)", d.new_tables)
    lines += block("missing tables (in the registry, not live, not dropped on purpose)", d.missing_tables)
    lines.append(f"dropped on purpose and absent (meta.live_census.dropped_tables): {len(d.dropped_absent)}")
    lines += block("resurrected tables (dropped on purpose, live again)", d.resurrected)
    lines += block("unknown roles (live, not named by the registry)", d.unknown_roles)
    lines += block("missing roles (a service logs in as it, or known_roles lists it; not live)",
                   d.missing_roles, {**known, **required})
    lines.append(f"planned roles not created yet: {len(d.planned_roles)}")
    lines += block("planned roles already live (swap the service's DSN next)", d.planned_but_live, planned)
    lines.append("grants compared for live writer roles: " + (", ".join(d.grants_compared) or "none"))
    lines += block("missing grants (registry lists it, role lacks it)", d.missing_grants)
    lines += block("extra grants (role holds it, registry does not list it)", d.extra_grants)
    lines += block("missing reads (known_roles must_read; apply that role's grant file)", d.missing_reads)
    lines.append("sessions by login role: " + (", ".join(f"{r}={n}" for r, n in d.sessions.items()) or "none"))
    lines.append("sessions by application_name: " + ("; ".join(d.app_sessions) or "none set"))
    lines += block("wrong login (a service's sessions use another role than its current_role)", d.wrong_login)
    lines += block("service roles with no session now" + (" (--require-sessions: fails)" if d.require_sessions
                                                           else " (note; --require-sessions makes it fail)"),
                   d.roles_without_sessions, required)
    lines.append("check_postgres_live_drift: " + ("FAIL (unexplained drift)" if d.failed else "ok"))
    return "\n".join(lines) + "\n"


# --- live read ---------------------------------------------------------------------------------

class CannotCheck(RuntimeError):
    pass


@dataclass
class Live:
    tables: list[str]
    roles: list[str]
    grants: list[tuple[str, str, str]]
    sessions: dict[str, int]
    app_sessions: list[tuple[str, str, int]] = field(default_factory=list)


_DSN_LINE = re.compile(r"^\s*" + DSN_ENV + r"\s*=\s*(.*?)\s*$")


def _dsn_from_env_file(path: Path) -> Optional[str]:
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _DSN_LINE.match(line)
            if m and m.group(1):
                return m.group(1).strip().strip("'\"")
    except OSError:
        return None
    return None


def find_dsn(root: Path) -> Optional[str]:
    if os.environ.get(DSN_ENV, "").strip():
        return os.environ[DSN_ENV].strip()
    candidates = [root / ".env"]
    try:
        common = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], check=True, capture_output=True, text=True).stdout.strip()
        if common:
            candidates.append(Path(common).parent / ".env")  # the primary checkout (worktrees have no .env)
    except (OSError, subprocess.CalledProcessError):
        pass
    for p in candidates:
        dsn = _dsn_from_env_file(p)
        if dsn:
            return dsn
    return None


def read_live(dsn: str, grant_roles: Iterable[str] = ()) -> Live:
    try:
        import psycopg2  # type: ignore
    except ImportError as exc:
        raise CannotCheck("psycopg2 is not installed in this python (use make check-postgres-live-drift, "
                          "which picks the repo venv)") from exc
    try:
        conn = psycopg2.connect(dsn, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001 - any connect failure means "could not check"
        raise CannotCheck(f"could not connect with {DSN_ENV}: {' '.join(str(exc).split())}") from exc
    try:
        return _read_catalog(conn, sorted(set(grant_roles)))
    except psycopg2.Error as exc:
        # A query error after connecting is "could not check" (exit 2), never "drift" (exit 1).
        raise CannotCheck(f"catalog read failed: {' '.join(str(exc).split())}") from exc
    finally:
        conn.close()


def _read_catalog(conn, grant_roles: list[str]) -> Live:
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("BEGIN READ ONLY")
    cur.execute("SET LOCAL statement_timeout = '30s'")
    cur.execute("SELECT current_user, current_database()")
    role, database = cur.fetchone()
    if role != READ_ROLE:
        raise CannotCheck(f"refused: {DSN_ENV} logs in as {role!r}; only {READ_ROLE} is allowed")
    if database != READ_DATABASE:
        raise CannotCheck(f"refused: {DSN_ENV} opens {database!r}; only {READ_DATABASE} is allowed")
    cur.execute(LIVE_TABLES_SQL)
    tables = [r[0] for r in cur.fetchall()]
    cur.execute(LIVE_ROLES_SQL)
    roles = [r[0] for r in cur.fetchall()]
    cur.execute(LIVE_GRANTS_SQL, (grant_roles,))
    grants = [(r[0], r[1], r[2]) for r in cur.fetchall()]
    cur.execute(LIVE_SESSIONS_SQL)
    app_sessions = [(r[0], r[1], int(r[2])) for r in cur.fetchall()]
    sessions: dict[str, int] = {}
    for user, _app, n in app_sessions:
        sessions[user] = sessions.get(user, 0) + n
    cur.execute("ROLLBACK")
    return Live(tables, roles, grants, sessions, app_sessions)


def load_registry(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / REGISTRY).read_text(encoding="utf-8")) or {}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-sessions", action="store_true",
                    help="fail when a service's own current_role has no backend in pg_stat_activity")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    reg = load_registry(root)
    dsn = find_dsn(root)
    if not dsn:
        print(f"check_postgres_live_drift: cannot check: {DSN_ENV} is not set (environment or root .env)",
              file=sys.stderr)
        return 2
    try:
        live = read_live(dsn, set(expected_grants(reg)) | set(must_read(reg)))
    except CannotCheck as exc:
        print(f"check_postgres_live_drift: cannot check: {exc}", file=sys.stderr)
        return 2
    d = diff(reg, live.tables, live.roles, live_grants=live.grants, sessions=live.sessions,
             require_sessions=args.require_sessions, app_sessions=live.app_sessions)
    if args.json:
        print(json.dumps({**asdict(d), "failed": d.failed}, indent=2))
    else:
        print(render(d, reg), end="")
    return 1 if d.failed else 0


if __name__ == "__main__":
    sys.exit(main())
