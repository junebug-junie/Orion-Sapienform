"""scripts/orion_sql_read.py: the keep-up runs' one read-only door to live Postgres."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import orion_sql_read as sr  # noqa: E402


@pytest.mark.parametrize("q", ["select 1", "  SELECT count(*) from t;", "with x as (select 1) select * from x",
                               "explain select 1", "show server_version", "table t", "values (1)"])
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
