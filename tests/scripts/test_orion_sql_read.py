"""scripts/orion_sql_read.py: the keep-up runs' one read-only door to live Postgres."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import orion_sql_read as sr  # noqa: E402


@pytest.mark.parametrize("q", ["select 1", "  SELECT count(*) from t;", "with x as (select 1) select * from x",
                               "explain select 1", "show server_version", "table t", "values (1)",
                               "select count(*) from temporal_self_event where source_table ilike '%copy%'",
                               "select 'set_config' as word"])
def test_reads_pass(q):
    assert sr.check(q)


@pytest.mark.parametrize("q, why", [
    ("", "empty"),
    ("select 1; drop table t", "one statement"),
    ("delete from t", "read only"),
    ("update t set a = 1", "read only"),
    ("begin; select 1", "one statement"),
    ("explain analyze select 1", "EXPLAIN ANALYZE"),
    ("select pg_terminate_backend(123)", "pg_terminate_backend"),
    ("select set_config('default_transaction_read_only', 'off', false)", "set_config"),
    ("select * from dblink('x', 'delete from t') as r(a int)", "dblink"),
    ("select \"set_config\"('a', 'b', false)", "set_config"),
    ("select set_config/**/('a', 'b', false)", "set_config"),
])
def test_writes_and_escapes_are_refused(q, why):
    with pytest.raises(ValueError, match=why):
        sr.check(q)


def test_the_query_runs_inside_a_read_only_transaction():
    a = sr.argv("select 1")
    cs = [a[i + 1] for i, x in enumerate(a) if x == "-c"]
    assert cs == ["SET statement_timeout = '60s'", "BEGIN READ ONLY", "select 1", "ROLLBACK"]
    assert "ON_ERROR_STOP=1" in a


def test_it_connects_as_orions_read_role_never_postgres():
    a = sr.argv("select 1")
    assert a[a.index("-U") + 1] == "orion_readonly"
    assert "postgres" not in a[a.index("-U") + 1:a.index("-U") + 2]


def test_the_target_is_fixed_not_read_from_env(monkeypatch):
    """Orion r2 on PR #4327, q7: env must not retarget the door at another of athena's database containers."""
    monkeypatch.setenv("ORION_SQL_CONTAINER", "orion-athena-sql-writer")
    monkeypatch.setenv("ORION_SQL_DATABASE", "postgres")
    import importlib
    a = importlib.reload(sr).argv("select 1")
    assert a[a.index("exec") + 2] == "orion-athena-sql-db" and a[a.index("-d") + 1] == "conjourney"



@pytest.mark.parametrize("rows", ["SET\nok\n", "BEGIN\nROLLBACK\n", "2806\n", ""])
def test_rows_are_passed_through_whole_even_when_they_read_like_psql_tags(monkeypatch, capsys, rows):
    """Orion r3 on PR #4327, q2: a row whose value was SET, BEGIN or ROLLBACK was dropped."""
    import subprocess
    monkeypatch.setattr(sr.subprocess, "run", lambda a, **k: subprocess.CompletedProcess(a, 0, rows, ""))
    assert sr.main(["select 1"]) == 0
    assert capsys.readouterr().out == rows
