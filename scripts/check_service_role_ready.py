#!/usr/bin/env python3
"""Refuse to bring a service up until its limited Postgres role is ready.

scripts/safe_docker_build.sh runs this before compose, only for ``up``. A
refusal leaves the running container up.

The migration gate cannot see these files. It reads services/orion-sql-db/*.sql
and confirms tables, columns, indexes, and sequences. CREATE ROLE is none of
those, and the file can set a password, so it is never auto-applied. Missing grants on a role that
exists are applied by the post-pull run before it gets here (scripts/apply_service_grants.py).

A service with no scripts/sql/*_create_role_<role>.sql is not checked, with one exception: a service that logs in as Orion's
own read login (the harness governor) needs the orion_scope views the registry lists for it. The pull applies no view, and
a governor without one holds every GitHub write of Orion's (PR #6038).

Exit 0: nothing to check, or the role can log in, the DSN logs in as it with a password, and it holds every
        privilege the registry lists for the service (tables, views, schemas, the sequences behind
        serial columns it inserts into, and membership in another role).
Exit 1: the password is missing, the DSN names another user, the role is not in pg_roles or may not log in, or a privilege is missing.
Exit 2: the database could not be read. No answer is not ready.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.postgres.checkpoint_setup import PINNED_CHECKPOINT_LATEST, version_sql  # noqa: E402
from orion.postgres.role_ready import (  # noqa: E402
    CHECKPOINT_SCHEMA,
    Verdict,
    dedicated_dsn_key,
    env_value,
    grants_verdict,
    ledger_verdict,
    password_verdict,
    read_probe_verdict,
    role_present_verdict,
    role_sql_files,
    unknown_verdict,
)
from orion.postgres.role_sql import ROLE_MEMBERSHIP, grants_for, update_columns_for  # noqa: E402


class ConnectError(RuntimeError):
    pass


def open_connection():
    try:
        import psycopg2
    except ImportError:
        raise ConnectError("psycopg2 is not installed in this python; cannot check pg_roles")
    dsn = dict(
        host=os.environ.get("ORION_PG_HOST", "localhost"),
        port=int(os.environ.get("ORION_PG_PORT", "55432")),
        user=os.environ.get("ORION_PG_USER", "postgres"),
        password=os.environ.get("ORION_PG_PASSWORD", os.environ.get("PGPASSWORD", "postgres")),
        dbname=os.environ.get("ORION_PG_DB", "conjourney"),
        connect_timeout=5,
    )
    try:
        conn = psycopg2.connect(**dsn)
    except Exception as exc:
        raise ConnectError(
            f"could not connect to {dsn['host']}:{dsn['port']}/{dsn['dbname']}: "
            f"{' '.join(str(exc).split())}"
        )
    conn.set_session(readonly=True, autocommit=True)
    return conn


def role_can_login(conn, role: str) -> bool | None:
    """None when there is no such role."""
    cur = conn.cursor()
    try:
        cur.execute("SELECT rolcanlogin FROM pg_roles WHERE rolname = %s", (role,))
        row = cur.fetchone()
        return None if row is None else bool(row[0])
    finally:
        cur.close()


# Effective privileges, so a grant to PUBLIC counts. A NULL means the table, schema or role is not there.
_TABLES_SQL = """
SELECT w.name, w.privilege, to_regclass(w.name) IS NOT NULL,
       has_table_privilege(%s::name, to_regclass(w.name)::oid, w.privilege)
FROM unnest(%s::text[], %s::text[]) AS w(name, privilege)
"""
# UPDATE held on named columns only (registry update_columns). has_table_privilege says no for these.
# A NULL attnum means the column is not there (or its table is not); the privilege function then answers NULL.
_COLUMNS_SQL = """
SELECT w.name, w.col, a.attnum IS NOT NULL,
       has_column_privilege(%s::name, to_regclass(w.name)::oid, a.attnum, 'UPDATE')
FROM unnest(%s::text[], %s::text[]) AS w(name, col)
LEFT JOIN pg_attribute a ON a.attrelid = to_regclass(w.name) AND a.attname = w.col AND NOT a.attisdropped
"""
_SCHEMAS_SQL = """
SELECT w.name, has_schema_privilege(%s::name, to_regnamespace(w.name)::oid, 'USAGE')
FROM unnest(%s::text[]) AS w(name)
"""
# A serial column's default calls nextval, which needs USAGE on the sequence the column owns.
_SEQUENCES_SQL = """
SELECT n.nspname || '.' || s.relname, has_sequence_privilege(%s::name, s.oid, 'USAGE')
FROM pg_depend d
JOIN pg_class s ON s.oid = d.objid AND s.relkind = 'S'
JOIN pg_namespace n ON n.oid = s.relnamespace
WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_class'::regclass AND d.deptype = 'a'
  AND d.refobjid IN (SELECT to_regclass(w.name)::oid FROM unnest(%s::text[]) AS w(name))
"""
_MEMBERS_SQL = """
SELECT w.name, CASE WHEN r.oid IS NULL THEN NULL ELSE pg_has_role(%s::name, r.oid, 'MEMBER') END
FROM unnest(%s::text[]) AS w(name) LEFT JOIN pg_roles r ON r.rolname = w.name
"""


@dataclass(frozen=True)
class Missing:
    """One privilege the live role lacks. kind: table | column | schema | sequence | member."""
    kind: str
    name: str
    privilege: str
    present: bool = True  # False: the table, column, schema or role itself is not in the database
    column: str = ""      # kind column only: name is its table

    def __str__(self) -> str:
        if self.kind == "table":
            return f"{self.privilege} on {self.name}" + ("" if self.present else " (the table is not in the database)")
        if self.kind == "column":
            return (f"{self.privilege} ({self.column}) on {self.name}"
                    + ("" if self.present else " (the column is not in the database)"))
        if self.kind == "member":
            return f"membership in {self.name}"
        return f"{self.privilege} on {self.kind} {self.name}"


def missing_items(conn, reg: dict, service: str, role: str) -> tuple[list[Missing], int]:
    """(what the live role lacks, how many privileges were checked), against the registry.
    scripts/apply_service_grants.py grants from this same list, so it cannot disagree with the gate."""
    grants = grants_for(reg, service)
    limited = update_columns_for(reg, service)
    pairs = sorted((table, priv) for table, privs in grants.items() for priv in privs
                   if not (priv == "UPDATE" and table in limited))
    columns = sorted((table, col) for table, cols in limited.items() if "UPDATE" in grants.get(table, ())
                     for col in cols)
    schemas = sorted({table.split(".", 1)[0] for table in grants})
    inserts = sorted(table for table, privs in grants.items() if "INSERT" in privs)
    members = list(ROLE_MEMBERSHIP.get(service, ()))
    missing: list[Missing] = []
    checked = 0
    cur = conn.cursor()
    try:
        cur.execute(_TABLES_SQL, (role, [t for t, _ in pairs], [p for _, p in pairs]))
        rows = cur.fetchall()
        if len(rows) != len(pairs):
            raise RuntimeError(f"asked about {len(pairs)} table privileges, got {len(rows)} answers")
        checked += len(rows)
        for table, priv, exists, held in sorted(rows):
            if not exists or not held:
                missing.append(Missing("table", table, priv, bool(exists)))
        if columns:
            cur.execute(_COLUMNS_SQL, (role, [t for t, _ in columns], [c for _, c in columns]))
            rows = cur.fetchall()
            if len(rows) != len(columns):
                raise RuntimeError(f"asked about {len(columns)} column privileges, got {len(rows)} answers")
            checked += len(rows)
            missing += [Missing("column", table, "UPDATE", bool(exists), col)
                        for table, col, exists, held in sorted(rows) if not exists or not held]
        for sql, kind, names in (
            (_SCHEMAS_SQL, "schema", schemas),
            (_SEQUENCES_SQL, "sequence", inserts),
            (_MEMBERS_SQL, "member", members),
        ):
            cur.execute(sql, (role, names))
            rows = cur.fetchall()
            checked += len(rows)
            missing += [Missing(kind, name, "MEMBER" if kind == "member" else "USAGE", held is not None)
                        for name, held in sorted(rows) if not held]
    finally:
        cur.close()
    return missing, checked


READ_LOGIN = "orion_readonly"


def missing_read_views(conn, reg: dict, service: str) -> list[Missing]:
    """The orion_scope views the registry lists for a service on Orion's own read login, that this login cannot read now."""
    entry = (reg.get("services") or {}).get(service) or {}
    if entry.get("current_role") != READ_LOGIN or not any(str(n).startswith("orion_scope.") for n in entry.get("reads") or []):
        return []
    items, _checked = missing_items(conn, reg, service, READ_LOGIN)
    return [i for i in items if i.kind == "table" and i.name.startswith("orion_scope.")]


def _makers(repo: Path, view: str) -> str:
    """The files in scripts/sql that make the view."""
    made = [f"scripts/sql/{p.name}" for p in sorted((repo / "scripts" / "sql").glob("*.sql"))
            if re.search(rf"^\s*CREATE\s+(OR\s+REPLACE\s+)?VIEW\s+{re.escape(view)}\b", p.read_text(encoding="utf-8", errors="replace"), re.I | re.M)]
    return ", ".join(made) or "no file in scripts/sql makes it"


def missing_privileges(conn, reg: dict, service: str, role: str) -> tuple[list[str], int]:
    """missing_items() as the lines the gate prints."""
    items, checked = missing_items(conn, reg, service, role)
    return [str(item) for item in items], checked


def ledger_state(conn, schema: str) -> tuple[bool, int | None]:
    """(table exists, max(v)). schema is public or gpu_pool, checked by version_sql."""
    cur = conn.cursor()
    try:
        cur.execute("SELECT to_regclass(%s) IS NOT NULL", (f"{schema}.checkpoint_migrations",))
        present = bool(cur.fetchone()[0])
        if not present:
            return False, None
        cur.execute(version_sql(schema))
        row = cur.fetchone()
        version = None if row[0] is None else int(row[0])
        return True, version
    finally:
        cur.close()


def open_service_connection(dsn: str):
    """Connect as the service's own role from its .env DSN, translating Docker-only host to host PG."""
    try:
        import psycopg2
    except ImportError:
        raise ConnectError("psycopg2 is not installed in this python; cannot probe service reads")
    try:
        parsed = urlsplit(dsn)
        host = parsed.hostname or "localhost"
        port = parsed.port or 5432
    except ValueError:
        raise ConnectError("invalid DSN format") from None
    if host == "orion-athena-sql-db":
        host = os.environ.get("ORION_PG_HOST", "localhost")
        port = int(os.environ.get("ORION_PG_PORT", "55432"))
    dbname = (parsed.path or "/conjourney").lstrip("/") or "conjourney"
    user = unquote(parsed.username or "")
    password = unquote(parsed.password or "")
    try:
        conn = psycopg2.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            dbname=dbname,
            connect_timeout=5,
            options="-c statement_timeout=5000",
        )
    except Exception as exc:
        pgcode = getattr(exc, "pgcode", None)
        first = " ".join(str(exc).split())
        if pgcode in ("28P01", "28000") or "authentication failed" in first.lower():
            raise PermissionError(f"role {user} could not authenticate to {host}:{port}/{dbname} ({pgcode or 'auth'})")
        raise ConnectError(f"could not connect as {user} to {host}:{port}/{dbname}: {first}")
    try:
        conn.set_session(readonly=True, autocommit=True)
    except Exception:
        conn.close()
        raise
    return conn


def probe_service_reads(conn, reg: dict, service: str) -> tuple[list[str], int]:
    """Execute ``SELECT 1 FROM schema.table LIMIT 1`` as the service role for every SELECT relation."""
    grants = grants_for(reg, service)
    select_tables = sorted(table for table, privs in grants.items() if "SELECT" in privs)
    failures: list[str] = []
    cur = conn.cursor()
    try:
        for table in select_tables:
            schema, name = table.split(".", 1) if "." in table else ("public", table)
            q_schema = '"' + schema.replace('"', '""') + '"'
            q_name = '"' + name.replace('"', '""') + '"'
            try:
                cur.execute(f"SELECT 1 FROM {q_schema}.{q_name} LIMIT 1")
                cur.fetchone()
            except Exception as exc:  # noqa: BLE001
                pgcode = getattr(exc, "pgcode", None) or type(exc).__name__
                msg = " ".join(str(exc).splitlines()[:1]).strip()
                failures.append(f"{table} ({pgcode}: {msg})")
    finally:
        cur.close()
    return failures, len(select_tables)


def run(service: str, repo: Path, *, connect=None, probe_reads: bool = False, probe_connect=None) -> int:
    reg = yaml.safe_load((repo / "config" / "integration" / "postgres_table_writers.yaml").read_text(
        encoding="utf-8")) or {}
    entry = (reg.get("services") or {}).get(service)
    role = str((entry or {}).get("current_role") or "")
    files = role_sql_files(repo, role)
    env_path = repo / "services" / service / ".env"
    env_text = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else None
    early = password_verdict(service, entry, files, env_text)
    if early is not None and early.code == 0 and role == READ_LOGIN:
        try:
            conn = (connect or open_connection)()
            try:
                gone = missing_read_views(conn, reg, service)
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001 -- unknown is a refusal, never a pass
            early = unknown_verdict(service, " ".join(str(exc).split()) or type(exc).__name__)
        else:
            if gone:
                lines = "\n".join(f"  {str(i).replace('the table', 'the view')}: apply {_makers(repo, i.name)}" for i in gone)
                early = Verdict(1, f"role gate [{service}]: {role} cannot read {len(gone)} view(s) this service needs:\n{lines}\n"
                                   "With scripts/apply_orion_readonly_grant.py, through Juniper's prompt. Compose has not run, so a "
                                   f"running {service} container stays up. Override for one command: ORION_ALLOW_ROLE_NOT_READY=1.")
    if early is not None:
        print(early.line, file=sys.stderr if early.code else sys.stdout)
        return early.code
    try:
        conn = (connect or open_connection)()
        try:
            can_login = role_can_login(conn, role)
            present = can_login is not None
            ledger = None
            grants = missing_privileges(conn, reg, service, role) if present else ([], 0)
            if present and service in CHECKPOINT_SCHEMA:
                ledger = ledger_state(conn, CHECKPOINT_SCHEMA[service])
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 -- unknown is a refusal, never a pass
        verdict = unknown_verdict(service, " ".join(str(exc).split()) or type(exc).__name__)
        print(verdict.line, file=sys.stderr)
        return verdict.code
    verdict = role_present_verdict(service, role, files, can_login)
    print(verdict.line, file=sys.stderr if verdict.code else sys.stdout)
    if verdict.code:
        return verdict.code
    held = grants_verdict(service, role, files, *grants)
    print(held.line, file=sys.stderr if held.code else sys.stdout)
    if held.code:
        return held.code
    if ledger is not None:
        led = ledger_verdict(service, present=ledger[0], version=ledger[1], latest=PINNED_CHECKPOINT_LATEST)
        if led is not None and led.code:
            print(led.line, file=sys.stderr)
            return led.code
        if led is not None:
            print(led.line)
    if probe_reads:
        key = dedicated_dsn_key(entry or {})
        dsn = env_value(env_text, key) if key else None
        try:
            sconn = (probe_connect or open_service_connection)(dsn or "")
            try:
                failures, probed = probe_service_reads(sconn, reg, service)
            finally:
                sconn.close()
        except PermissionError as exc:
            print(f"role gate [{service}]: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            verdict = unknown_verdict(service, " ".join(str(exc).split()) or type(exc).__name__)
            print(verdict.line, file=sys.stderr)
            return verdict.code
        probed_verdict = read_probe_verdict(service, role, failures, probed)
        print(probed_verdict.line, file=sys.stderr if probed_verdict.code else sys.stdout)
        if probed_verdict.code:
            return probed_verdict.code
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--service", required=True)
    ap.add_argument(
        "--probe-reads",
        action="store_true",
        help="Connect as the service role from its .env DSN and run SELECT 1 LIMIT 1 on every SELECT relation.",
    )
    args = ap.parse_args(argv)
    return run(args.service, REPO_ROOT, probe_reads=args.probe_reads)


if __name__ == "__main__":
    raise SystemExit(main())
