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
    recorder text NOT NULL,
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
            cur.execute("SELECT current_setting('server_version')")
            version = cur.fetchone()[0]
            # Shown in the CI log (-rP), so the log names the major that proved the view.
            print(f"census pg: server_version={version} via="
                  f"{'service' if os.environ.get(URI_ENV, '').strip() else 'local initdb'}")
            if os.environ.get(URI_ENV, "").strip():
                assert version.split(".")[0] == "15", version  # live is 15.19
            cur.execute("""
                INSERT INTO llm_call_usage
                    (recorded_at, recorder, holder, path, verb, prompt_tokens, completion_tokens)
                VALUES
                    (now() - interval '1 day', 'gateway', 'cortex-exec', 'bus_rpc', 'stance_react', 10, 5),
                    (now() - interval '1 day', 'gateway', 'cortex-exec', 'bus_rpc', '', 1, 1),
                    (now() - interval '2 days', 'gateway', 'cortex-exec', 'bus_rpc', NULL, 0, 0),
                    (now() - interval '1 day', 'gateway', 'cortex-exec', 'http_openai', 'x', 4, 6),
                    (now() - interval '1 day', 'gateway', 'orion-mind', 'bus_rpc', '', 100, 0),
                    (now() - interval '1 day', 'gateway', 'http:anthropic', 'http_anthropic', '', 7, 3),
                    -- one null side: prompt + completion is null, so a bare sum drops the row
                    (now() - interval '1 day', 'gateway', 'http:anthropic', 'http_anthropic', '', NULL, 3),
                    -- both null: after coalesce, tokens stay 0 and the row is unmetered
                    (now() - interval '1 day', 'gateway', 'http:anthropic', 'http_anthropic', '', NULL, NULL),
                    -- measured zero, not a missing figure
                    (now() - interval '1 day', 'gateway', 'dream', 'bus_rpc', '', 0, 0),
                    -- a second recorder is counted; the view does not filter recorder
                    (now() - interval '1 day', 'not_gateway', 'side-door', 'bus_rpc', 'v', 2, 2),
                    -- both token columns null, and nothing else in the group
                    (now() - interval '1 day', 'gateway', 'unmetered', 'bus_rpc', '', NULL, NULL),
                    (now() - interval '8 days', 'gateway', 'cortex-exec', 'bus_rpc', 'old', 1000, 1000),
                    (now() + interval '1 day', 'gateway', 'cortex-exec', 'bus_rpc', 'future', 50, 50)
            """)
            cur.execute("SET ROLE orion_readonly")
            cur.execute("""
                SELECT holder, path, calls, calls_with_verb, tokens, calls_missing_tokens,
                       call_share, cortex_exec_call_share, token_share
                  FROM cortex_routing_census_7d
            """)
            fetched = cur.fetchall()
            rows = {
                (h, p): (calls, verbs, tokens, missing, share, cortex)
                for h, p, calls, verbs, tokens, missing, share, cortex, _ in fetched
            }
            token_shares = {(h, p): ts for h, p, *_, ts in fetched}
            assert rows[("cortex-exec", "bus_rpc")][:4] == (3, 1, 17, 0)
            assert rows[("cortex-exec", "http_openai")][:4] == (1, 1, 10, 0)
            assert rows[("orion-mind", "bus_rpc")][:4] == (1, 0, 100, 0)
            # 7+3, plus the known side of the partial row (3), plus 0 for the fully null row.
            # A sum of prompt_tokens + completion_tokens would have left this at 10.
            assert rows[("http:anthropic", "http_anthropic")][:4] == (3, 0, 13, 2)
            assert rows[("dream", "bus_rpc")][:4] == (1, 0, 0, 0)
            assert rows[("unmetered", "bus_rpc")][:4] == (1, 0, 0, 1)
            assert rows[("side-door", "bus_rpc")][:4] == (1, 1, 4, 0)
            assert len(rows) == 7
            assert all(tokens is not None for _, _, tokens, *_ in rows.values())
            # 3 of 11 calls on the bus_rpc row. Compare numerics in Postgres: 3/11 is not
            # exact in binary float. A missing ::numeric cast would make this 0.
            cur.execute("SELECT (3::numeric / 11)")
            assert rows[("cortex-exec", "bus_rpc")][4] == cur.fetchone()[0]
            assert rows[("cortex-exec", "bus_rpc")][4] != 0
            # 13 of 144 coalesced tokens in the window sit on http:anthropic.
            cur.execute("SELECT (13::numeric / 144)")
            assert token_shares[("http:anthropic", "http_anthropic")] == cur.fetchone()[0]
            assert sum(token_shares.values()) == 1
            shares = {cortex for *_, cortex in rows.values()}
            assert len(shares) == 1
            cur.execute("""
                SELECT bool_and(window_start = now() - interval '7 days'),
                       bool_and(window_end = now())
                  FROM cortex_routing_census_7d
            """)
            assert cur.fetchone() == (True, True)
            cur.execute("RESET ROLE")
            cur.execute("""
                SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0),
                       count(*)
                  FROM llm_call_usage
                 WHERE recorded_at > now() - interval '7 days'
                   AND recorded_at <= now()
            """)
            hand_share, hand_n = cur.fetchone()
            assert hand_n == 11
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


def test_proof_line_query_and_all_null_token_share(census_db):
    """PR #4617, Orion round 3: the proof script's query agrees as orion_readonly (q1), and a window
    with no metered tokens makes every token_share NULL while call_share stays valid (q2)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "check_cortex_census_view_live", REPO / "scripts/check_cortex_census_view_live.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    conn = _connect(census_db)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO llm_call_usage
                    (recorded_at, recorder, holder, path, verb, prompt_tokens, completion_tokens)
                VALUES
                    (now() - interval '1 day', 'gateway', 'cortex-exec', 'bus_rpc', 'v', NULL, NULL),
                    (now() - interval '1 day', 'gateway', 'orion-mind', 'bus_rpc', '', NULL, NULL),
                    (now() - interval '1 day', 'gateway', 'orion-mind', 'bus_rpc', '', NULL, NULL)
            """)
            cur.execute("SET ROLE orion_readonly")
            cur.execute(check.EXISTS_SQL)
            assert cur.fetchone()[0] is True
            cur.execute(check.COMPARE_SQL)
            n, calls, share, hand, same = cur.fetchone()
            assert (n, calls, same) == (2, 3, True)
            assert share == hand
            cur.execute("SELECT calls, calls_missing_tokens, tokens, call_share, token_share "
                        "FROM cortex_routing_census_7d")
            rows = cur.fetchall()
            # Metering stalled: tokens 0 and calls_missing_tokens = calls on every row.
            assert all(t == 0 and m == c for c, m, t, _, _ in rows)
            assert all(ts is None for *_, ts in rows)
            assert sum(cs for _, _, _, cs, _ in rows) == 1
            # No cortex-exec call in the window: the view says 0, like the hand count, so the proof
            # line reads ok, not mismatch.
            cur.execute("RESET ROLE")
            cur.execute("DELETE FROM llm_call_usage WHERE holder = 'cortex-exec'")
            cur.execute("SET ROLE orion_readonly")
            cur.execute(check.COMPARE_SQL)
            n, calls, share, hand, same = cur.fetchone()
            assert (n, calls, share, hand, same) == (1, 2, 0, 0, True)
    finally:
        conn.rollback()
        conn.close()


def _load_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "check_cortex_census_view_live", REPO / "scripts/check_cortex_census_view_live.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def _readonly_runner(admin: dict):
    """Runs one query as orion_readonly and answers like psql -At: (rc, 'a|b|t') or (1, error text)."""
    def run(query: str):
        conn = _connect(admin)
        try:
            with conn.cursor() as cur:
                cur.execute("SET ROLE orion_readonly")
                cur.execute(query)
                rows = cur.fetchall()
        except psycopg2.Error as exc:
            return 1, f"ERROR:  {str(exc).strip()}"
        finally:
            conn.rollback()
            conn.close()

        def cell(v):
            return "" if v is None else ("t" if v is True else "f" if v is False else str(v))
        return 0, "\n".join("|".join(cell(v) for v in row) for row in rows)
    return run


def test_deploy_step_drill_apply_and_recheck_end_to_end(census_db):
    """Orion r1 on PR #4689, q1: the drill. Drop the view, then revoke its grant, then revoke the base
    table grant, on a throwaway database. The real SQL file is applied; the recheck reads as orion_readonly."""
    check = _load_check()
    run = _readonly_runner(census_db)
    applies = {"n": 0}

    def apply():
        applies["n"] += 1
        _psql(census_db, path=SQL_PATH)

    _exec(census_db, "INSERT INTO llm_call_usage (recorded_at, recorder, holder, path, verb) VALUES "
                     "(now() - interval '1 day', 'gateway', 'cortex-exec', 'bus_rpc', 'v'), "
                     "(now() - interval '1 day', 'gateway', 'orion-mind', 'bus_rpc', '')")

    def step():
        return check.deploy_step(run, "2026-12-08T00:00:00Z", apply=apply, hosts_sql_db=lambda: True,
                                 apply_held=lambda _sha: False)

    assert step().startswith("ok ") and applies["n"] == 0
    _exec(census_db, "DROP VIEW public.cortex_routing_census_7d")
    line = step()
    assert line.startswith("applied ok ") and "match=yes" in line, line
    assert applies["n"] == 1
    _exec(census_db, "REVOKE SELECT ON public.cortex_routing_census_7d FROM orion_readonly")
    line = step()
    assert line.startswith("applied ok ") and applies["n"] == 2, line
    _exec(census_db, "REVOKE SELECT ON public.llm_call_usage FROM orion_readonly")
    line = step()
    assert line.startswith("failed reason=base_grant_missing"), line
    assert "permission denied for table llm_call_usage" in line and applies["n"] == 2
