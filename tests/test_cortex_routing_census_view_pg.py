"""The census view against a real Postgres (issue #4261).

Applies scripts/sql/2026-12-07_cortex_routing_census_7d.sql and checks that
cortex_exec_call_share matches a hand count on llm_call_usage, as orion_readonly.

Database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI, orion-readonly-blind-guard.yml), else a
local initdb cluster, else skipped. In CI a missing server fails the test. Never the live database.
"""
from __future__ import annotations

import glob
import os
import shutil
import socket
import subprocess
import uuid
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

psycopg2 = pytest.importorskip("psycopg2")

REPO = Path(__file__).resolve().parents[1]
SQL_PATH = REPO / "scripts/sql/2026-12-07_cortex_routing_census_7d.sql"
URI_ENV = "BLIND_ARM_GUARD_TEST_POSTGRES_URI"

SETUP = """
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN
        CREATE ROLE orion_readonly;
    END IF;
END $$;
CREATE TABLE public.llm_call_usage (
    recorded_at timestamptz NOT NULL,
    holder text,
    path text,
    verb text,
    prompt_tokens integer,
    completion_tokens integer
);
GRANT SELECT ON public.llm_call_usage TO orion_readonly;
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _psql(admin: dict, sql: str | None = None, path: Path | None = None) -> None:
    env = {**os.environ, "PGPASSWORD": admin["password"]}
    cmd = ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-h", admin["host"], "-p", str(admin["port"]),
           "-U", admin["user"], "-d", admin["dbname"]]
    if path is not None:
        cmd.extend(["-f", str(path)])
    proc = subprocess.run(cmd, input=sql, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def _connect(admin: dict):
    return psycopg2.connect(host=admin["host"], port=admin["port"], user=admin["user"],
                            password=admin["password"], dbname=admin["dbname"])


def _exec(admin: dict, sql: str) -> None:
    conn = _connect(admin)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
    finally:
        conn.close()


@pytest.fixture()
def census_db(tmp_path):
    """Throwaway database with the real view file applied and the #4164 table grant replayed."""
    if not shutil.which("psql"):
        if os.environ.get("CI"):
            pytest.fail("CI must provide psql; a skip here hides the census proof")
        pytest.skip("no psql")
    uri = os.environ.get(URI_ENV, "").strip()
    if uri:
        u = urlparse(uri)
        server = dict(host=u.hostname or "localhost", port=u.port or 5432,
                      user=unquote(u.username or "postgres"), password=unquote(u.password or ""),
                      dbname=u.path.lstrip("/") or "postgres")
        name = f"census_{uuid.uuid4().hex[:10]}"
        _exec(server, f'CREATE DATABASE "{name}"')
        admin = {**server, "dbname": name}
        try:
            _psql(admin, sql=SETUP)
            _psql(admin, path=SQL_PATH)
            _psql(admin, path=SQL_PATH)
            yield admin
        finally:
            _exec(server, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        return
    bins = sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb"),
                  key=lambda b: (Path(b).parts[-3] != "15", -int(Path(b).parts[-3])))
    if not bins:
        if os.environ.get("CI"):
            pytest.fail(f"CI must provide {URI_ENV} or a local initdb")
        pytest.skip("no local initdb")
    bindir = Path(bins[0]).parent
    data, sock = tmp_path / "pgdata", tmp_path / "sock"
    sock.mkdir()
    subprocess.run([str(bindir / "initdb"), "-D", str(data), "-U", "postgres", "-A", "trust"],
                   check=True, capture_output=True)
    port = _free_port()
    subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-w", "-l", str(tmp_path / "pg.log"),
                    "-o", f"-k {sock} -p {port} -c listen_addresses=''", "start"],
                   check=True, capture_output=True)
    admin = dict(host=str(sock), port=port, user="postgres", password="", dbname="postgres")
    try:
        _psql(admin, sql=SETUP)
        _psql(admin, path=SQL_PATH)
        _psql(admin, path=SQL_PATH)
        yield admin
    finally:
        subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-m", "immediate", "stop"],
                       capture_output=True)


def test_share_matches_a_hand_count_and_the_role_can_read_it(census_db):
    conn = _connect(census_db)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO llm_call_usage
                    (recorded_at, holder, path, verb, prompt_tokens, completion_tokens)
                VALUES
                    (now() - interval '1 day', 'cortex-exec', 'bus_rpc', 'stance_react', 10, 5),
                    (now() - interval '1 day', 'cortex-exec', 'bus_rpc', '', 1, 1),
                    (now() - interval '2 days', 'cortex-exec', 'bus_rpc', NULL, 0, 0),
                    (now() - interval '1 day', 'cortex-exec', 'http_openai', 'x', 4, 6),
                    (now() - interval '1 day', 'orion-mind', 'bus_rpc', '', 100, 0),
                    (now() - interval '1 day', 'http:anthropic', 'http_anthropic', '', 7, 3),
                    (now() - interval '8 days', 'cortex-exec', 'bus_rpc', 'old', 1000, 1000)
            """)
            cur.execute("SET ROLE orion_readonly")
            cur.execute("""
                SELECT holder, path, calls, calls_with_verb, tokens,
                       call_share, cortex_exec_call_share
                  FROM cortex_routing_census_7d
            """)
            rows = {
                (h, p): (calls, verbs, tokens, share, cortex)
                for h, p, calls, verbs, tokens, share, cortex in cur.fetchall()
            }
            assert rows[("cortex-exec", "bus_rpc")][:3] == (3, 1, 17)
            assert rows[("cortex-exec", "http_openai")][:3] == (1, 1, 10)
            assert rows[("orion-mind", "bus_rpc")][:3] == (1, 0, 100)
            assert rows[("http:anthropic", "http_anthropic")][:3] == (1, 0, 10)
            assert len(rows) == 4
            # 3 of 6 calls on the bus_rpc row. A missing ::numeric cast would make this 0.
            assert rows[("cortex-exec", "bus_rpc")][3] == rows[("cortex-exec", "bus_rpc")][0] / 6
            shares = {cortex for *_, cortex in rows.values()}
            assert len(shares) == 1
            # Do not sum call_share in Python and expect 1. Numeric division of 1/6
            # repeats, and the four shares summed to 1.00000000000000000001 here.
            cur.execute("""
                SELECT bool_and(window_start = now() - interval '7 days')
                  FROM cortex_routing_census_7d
            """)
            assert cur.fetchone()[0] is True
            cur.execute("RESET ROLE")
            cur.execute("""
                SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0),
                       count(*)
                  FROM llm_call_usage
                 WHERE recorded_at > now() - interval '7 days'
            """)
            hand_share, hand_n = cur.fetchone()
            assert hand_n == 6
            assert shares.pop() == hand_share
            cur.execute("DELETE FROM llm_call_usage")
            cur.execute("SET ROLE orion_readonly")
            cur.execute("SELECT count(*) FROM cortex_routing_census_7d")
            assert cur.fetchone()[0] == 0
            cur.execute("RESET ROLE")
            cur.execute("REVOKE SELECT ON public.llm_call_usage FROM orion_readonly")
            cur.execute("SET ROLE orion_readonly")
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute("SELECT * FROM cortex_routing_census_7d")
    finally:
        conn.rollback()
        conn.close()
