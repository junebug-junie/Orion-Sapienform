"""The hand-applied role files, and the deploy gate that checks their grants, against a REAL Postgres.

Each file can create the role (with a password verifier) or only re-apply its grants (without one). The second way
must leave the password alone, and the gate must name exactly what a role has lost (issues #5055, #5057).

Server: POST_PULL_MIGRATIONS_TEST_POSTGRES_URI (CI: a throwaway service container), else skipped. The files name the
database conjourney, so the test makes it, and refuses a server that already has one: that could be the live one.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest
import yaml

psycopg2 = pytest.importorskip("psycopg2")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.checkpoint_setup import PINNED_CHECKPOINT_LATEST  # noqa: E402
from orion.postgres.role_ready import dedicated_dsn_key, role_sql_files  # noqa: E402
from orion.postgres.role_sql import SERIAL_BY_TABLE, grants_for, sequences_for, update_columns_for  # noqa: E402
from scripts.check_service_role_ready import run  # noqa: E402

URI = os.environ.get("POST_PULL_MIGRATIONS_TEST_POSTGRES_URI", "").strip()
REGISTRY = REPO / "config/integration/postgres_table_writers.yaml"
REG = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
ROLES = {
    name: entry["current_role"] for name, entry in sorted(REG["services"].items())
    if role_sql_files(REPO, (entry or {}).get("current_role") or "")
}
# table -> the columns some role's UPDATE is limited to. The fixture tables need those columns to exist.
LIMITED = {table: cols for service in ROLES for table, cols in update_columns_for(REG, service).items()}
PASSWORD = "0123456789abcdef" * 3


class Server:
    def __init__(self, uri: str) -> None:
        u = urlparse(uri)
        self.args = dict(host=u.hostname or "localhost", port=u.port or 5432, user=unquote(u.username or "postgres"),
                         password=unquote(u.password or ""))

    def connect(self, dbname: str = "conjourney", **over):
        conn = psycopg2.connect(dbname=dbname, **{**self.args, **over})
        conn.autocommit = True
        return conn

    def q(self, sql: str, args: tuple = (), dbname: str = "conjourney") -> list:
        conn = self.connect(dbname)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, args or None)
                return cur.fetchall() if cur.description else []
        finally:
            conn.close()

    def apply(self, service: str, pw: str | None = None) -> subprocess.CompletedProcess:
        """Run the file the way its header says. pw None: the file alone. Else the \\set line comes first."""
        sql = role_sql_files(REPO, ROLES[service])[0].read_text(encoding="utf-8")
        env = {**os.environ, "PGPASSWORD": self.args["password"]}
        return subprocess.run(
            ["psql", "-X", "-h", self.args["host"], "-p", str(self.args["port"]), "-U", self.args["user"],
             "-d", "conjourney", "-v", "ON_ERROR_STOP=1"],
            input=(f"\\set pw {pw}\n" if pw is not None else "") + sql, text=True, capture_output=True, env=env)

    def stored(self, role: str) -> tuple:
        return self.q("SELECT rolpassword, rolcanlogin, rolinherit, rolsuper FROM pg_authid WHERE rolname = %s", (role,))[0]


@pytest.fixture(scope="module")
def server():
    if not URI:
        if os.environ.get("CI"):
            pytest.fail("CI must provide POST_PULL_MIGRATIONS_TEST_POSTGRES_URI; a skip here hides the only real proof")
        pytest.skip("no POST_PULL_MIGRATIONS_TEST_POSTGRES_URI")
    srv = Server(URI)
    home = urlparse(URI).path.lstrip("/") or "postgres"
    if srv.q("SELECT 1 FROM pg_database WHERE datname = 'conjourney'", dbname=home):
        pytest.fail("this server already has a conjourney database; the test only runs on a throwaway server")
    srv.q("CREATE DATABASE conjourney", dbname=home)
    made = [*ROLES.values(), "orion_readonly"]
    try:
        srv.q("CREATE ROLE orion_readonly NOLOGIN; CREATE SCHEMA gpu_pool; CREATE SCHEMA orion_scope")
        for table in sorted({t for service in ROLES for t in grants_for(REG, service)}):
            schema, name = table.split(".")
            column = "id int"
            if table in SERIAL_BY_TABLE:
                sequence = SERIAL_BY_TABLE[table].split(".")[1]
                column = f"{sequence.removeprefix(name + '_').removesuffix('_seq')} bigserial"
            elif name == "checkpoint_migrations":
                column = "v int"
            column += "".join(f", {extra} text" for extra in LIMITED.get(table, ()))
            srv.q(f"CREATE VIEW {table} AS SELECT 1 AS id" if name == "durable_run_workflow" or schema == "orion_scope"
                  else f"CREATE TABLE {table} ({column})")
            if name == "checkpoint_migrations":
                srv.q(f"INSERT INTO {table} VALUES ({PINNED_CHECKPOINT_LATEST})")
        yield srv
    finally:
        srv.q("DROP DATABASE IF EXISTS conjourney WITH (FORCE)", dbname=home)
        for role in made:
            srv.q(f"DROP ROLE IF EXISTS {role}", dbname=home)


@pytest.fixture(scope="module")
def checkout(tmp_path_factory) -> Path:
    """What the gate reads from the primary checkout: the registry, the role files and each .env."""
    root = tmp_path_factory.mktemp("repo")
    (root / "config/integration").mkdir(parents=True)
    shutil.copy2(REGISTRY, root / "config/integration")
    (root / "scripts/sql").mkdir(parents=True)
    for service, role in ROLES.items():
        for path in role_sql_files(REPO, role):
            shutil.copy2(path, root / "scripts/sql")
        (root / "services" / service).mkdir(parents=True)
        key = dedicated_dsn_key(REG["services"][service])
        (root / "services" / service / ".env").write_text(f"{key}=postgresql://{role}:{PASSWORD}@db:5432/conjourney\n")
    return root


@pytest.mark.parametrize("service", ROLES)
def test_the_file_makes_the_role_then_repairs_grants_without_touching_the_password(server, checkout, capsys, service) -> None:
    role = ROLES[service]

    def gate() -> tuple[int, str]:
        capsys.readouterr()
        code = run(service, checkout, connect=server.connect)
        return code, capsys.readouterr().err

    # No role yet: the gate refuses, and the file will not make a role that has no password.
    assert gate()[0] == 1
    refused = server.apply(service)
    assert refused.returncode != 0 and f"role {role} does not exist" in refused.stderr
    empty = server.apply(service, "")
    assert empty.returncode != 0 and "not a SCRAM-SHA-256 verifier" in empty.stderr
    assert server.q("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)) == []

    # Command 2 of the header: the password goes in as a verifier, and the role can log in with it.
    verifier = subprocess.run([sys.executable, str(REPO / "scripts/pg_scram_verifier.py")], input=PASSWORD,
                              text=True, capture_output=True, check=True).stdout.strip()
    made = server.apply(service, verifier)
    assert made.returncode == 0, made.stderr
    assert verifier not in made.stdout + made.stderr
    assert server.stored(role) == (verifier, True, False, False)
    server.connect(user=role, password=PASSWORD).close()
    assert gate() == (0, "")

    # Each kind of grant lost is named.
    grants = grants_for(REG, service)
    table, privilege = next((t, sorted(p)[0]) for t, p in sorted(grants.items()))
    lost = [f"{privilege} on {table}"]
    server.q(f"REVOKE {privilege} ON {table} FROM {role}")
    for sequence in sequences_for(grants):
        server.q(f"REVOKE ALL ON SEQUENCE {sequence} FROM {role}")
        lost.append(f"USAGE on sequence {sequence}")
    for schema in sorted({t.split(".")[0] for t in grants} - {"public"}):
        server.q(f"REVOKE USAGE ON SCHEMA {schema} FROM {role}")
        lost.append(f"USAGE on schema {schema}")
    if server.q("SELECT pg_has_role(%s, 'orion_readonly', 'MEMBER')", (role,))[0][0]:
        server.q(f"REVOKE orion_readonly FROM {role}")
        lost.append("membership in orion_readonly")
    code, err = gate()
    assert code == 1
    assert sorted(line.strip() for line in err.splitlines() if line.strip() in lost) == sorted(lost)
    assert f"missing {len(lost)} of " in err and PASSWORD not in err

    # Command 1 of the header: the grants come back. The password, and a login someone switched off, stay as they were.
    server.q(f"ALTER ROLE {role} NOLOGIN")
    empty = server.apply(service, "")
    assert empty.returncode != 0 and gate()[0] == 1  # a wrong .env changes nothing
    repaired = server.apply(service)
    assert repaired.returncode == 0, repaired.stderr
    assert "grants only" in repaired.stderr
    assert server.stored(role) == (verifier, False, False, False)
    code, err = gate()
    assert code == 1 and "login is switched off" in err
    server.q(f"ALTER ROLE {role} LOGIN")
    assert gate() == (0, "")


def test_a_table_the_database_does_not_have_is_refused(server, checkout, capsys) -> None:
    """Runs after the roles exist (file order)."""
    server.q("ALTER TABLE public.exploration_work RENAME TO exploration_work_gone")
    try:
        assert run("orion-explorer", checkout, connect=server.connect) == 1
        assert "public.exploration_work (the table is not in the database)" in capsys.readouterr().err
    finally:
        server.q("ALTER TABLE public.exploration_work_gone RENAME TO exploration_work")


def test_an_update_limited_to_columns_reaches_those_columns_and_no_other(server, checkout, capsys) -> None:
    """Runs after the roles exist (file order). The letter-input mark is the one column-limited grant today."""
    from scripts.check_postgres_live_drift import LIVE_GRANTS_SQL

    service, role, table, col = "orion-durable-runs", "orion_durable_runs", "public.orion_letter_input", "used_by_letter_date"
    assert LIMITED[table] == (col,)
    conn = server.connect(user=role, password=PASSWORD)
    try:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE {table} SET {col} = 'x'")
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute(f"UPDATE {table} SET id = 1")
    finally:
        conn.close()
    rows = server.q(LIVE_GRANTS_SQL, ([role],))
    assert (role, table, f"UPDATE ({col})") in rows and (role, table, "UPDATE") not in rows
    assert (role, table, "SELECT") in rows
    # The deploy gate names a lost column grant, and the file puts it back.
    assert run(service, checkout, connect=server.connect) == 0
    capsys.readouterr()
    server.q(f"REVOKE UPDATE ({col}) ON {table} FROM {role}")
    assert run(service, checkout, connect=server.connect) == 1
    assert f"UPDATE ({col}) on {table}" in capsys.readouterr().err
    assert server.apply(service).returncode == 0
    assert run(service, checkout, connect=server.connect) == 0


def test_a_table_wide_update_from_an_older_file_does_not_outlive_the_column_grant(server) -> None:
    """Runs after the roles exist (file order). A column grant adds to a table grant, it does not replace it."""
    from scripts.check_postgres_live_drift import LIVE_GRANTS_SQL

    service, role, table, col = "orion-durable-runs", "orion_durable_runs", "public.orion_letter_input", "used_by_letter_date"
    server.q(f"GRANT UPDATE ON {table} TO {role}")
    assert (role, table, "UPDATE") in server.q(LIVE_GRANTS_SQL, ([role],))
    applied = server.apply(service)
    assert applied.returncode == 0, applied.stderr
    rows = server.q(LIVE_GRANTS_SQL, ([role],))
    assert (role, table, "UPDATE") not in rows and (role, table, f"UPDATE ({col})") in rows
    conn = server.connect(user=role, password=PASSWORD)
    try:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE {table} SET {col} = 'y'")
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute(f"UPDATE {table} SET id = 2")
    finally:
        conn.close()


def test_the_drift_check_sees_a_grant_on_a_view(server) -> None:
    from scripts.check_postgres_live_drift import LIVE_GRANTS_SQL

    rows = server.q(LIVE_GRANTS_SQL, (["orion_durable_runs"],))
    assert ("orion_durable_runs", "public.durable_run_workflow", "SELECT") in rows


def test_probe_reads_connects_as_service_role_and_catches_42501(server, checkout, capsys) -> None:
    """Issue #5573: --probe-reads executes SELECT 1 LIMIT 1 as the service role against real Postgres."""
    service = "orion-cortex-exec"
    role = ROLES[service]

    def probe_connect(_dsn: str):
        conn = server.connect(user=role, password=PASSWORD)
        conn.set_session(readonly=True, autocommit=True)
        return conn

    capsys.readouterr()
    assert run(service, checkout, connect=server.connect, probe_reads=True, probe_connect=probe_connect) == 0
    out, err = capsys.readouterr()
    assert "read probe passed on all" in out and err == "" and PASSWORD not in out + err

    # Revoke SELECT on one relation directly and confirm probe_service_reads catches 42501 as the role itself.
    from scripts.check_service_role_ready import probe_service_reads

    target = "public.substrate_episode_summaries"
    server.q(f"REVOKE SELECT ON {target} FROM {role}")
    try:
        sconn = probe_connect("")
        try:
            failures, probed = probe_service_reads(sconn, REG, service)
        finally:
            sconn.close()
        assert probed >= 1
        assert any(target in item and "42501" in item for item in failures), failures
    finally:
        server.q(f"GRANT SELECT ON {target} TO {role}")
