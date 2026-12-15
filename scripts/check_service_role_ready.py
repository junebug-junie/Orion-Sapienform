#!/usr/bin/env python3
"""Refuse to bring a service up until its limited Postgres role is ready.

scripts/safe_docker_build.sh runs this before compose, only for ``up``. A
refusal leaves the running container up.

The migration gate cannot see these files. It reads services/orion-sql-db/*.sql
and confirms tables, columns, indexes, and sequences. CREATE ROLE is none of
those, and the file needs a password, so it must not be auto-applied.

A service with no scripts/sql/*_create_role_<role>.sql is not checked.

Exit 0: nothing to check, or the role exists and the DSN has a password.
Exit 1: the password is missing, or the role is not in pg_roles.
Exit 2: the database could not be read. No answer is not ready.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.postgres.checkpoint_setup import PINNED_CHECKPOINT_LATEST, version_sql  # noqa: E402
from orion.postgres.role_ready import (  # noqa: E402
    CHECKPOINT_SCHEMA,
    ledger_verdict,
    password_verdict,
    role_present_verdict,
    role_sql_files,
    unknown_verdict,
)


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


def role_exists(conn, role: str) -> bool:
    cur = conn.cursor()
    try:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        return cur.fetchone() is not None
    finally:
        cur.close()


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


def run(service: str, repo: Path, *, connect=None) -> int:
    reg = yaml.safe_load((repo / "config" / "integration" / "postgres_table_writers.yaml").read_text(
        encoding="utf-8")) or {}
    entry = (reg.get("services") or {}).get(service)
    role = str((entry or {}).get("current_role") or "")
    files = role_sql_files(repo, role)
    env_path = repo / "services" / service / ".env"
    env_text = env_path.read_text(encoding="utf-8", errors="replace") if env_path.is_file() else None
    early = password_verdict(service, entry, files, env_text)
    if early is not None:
        print(early.line, file=sys.stderr if early.code else sys.stdout)
        return early.code
    try:
        conn = (connect or open_connection)()
        try:
            present = role_exists(conn, role)
            ledger = None
            if present and service in CHECKPOINT_SCHEMA:
                ledger = ledger_state(conn, CHECKPOINT_SCHEMA[service])
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 -- unknown is a refusal, never a pass
        verdict = unknown_verdict(service, " ".join(str(exc).split()) or type(exc).__name__)
        print(verdict.line, file=sys.stderr)
        return verdict.code
    verdict = role_present_verdict(service, role, files, present)
    print(verdict.line, file=sys.stderr if verdict.code else sys.stdout)
    if verdict.code:
        return verdict.code
    if ledger is not None:
        led = ledger_verdict(service, present=ledger[0], version=ledger[1], latest=PINNED_CHECKPOINT_LATEST)
        if led is not None and led.code:
            print(led.line, file=sys.stderr)
            return led.code
        if led is not None:
            print(led.line)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--service", required=True)
    args = ap.parse_args(argv)
    return run(args.service, REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
