"""Boot DDL skips what already exists (issue #4795, D1 patch 2).

On Postgres 15 a role without CREATE on schema public fails even a no-op
`CREATE TABLE IF NOT EXISTS` ("permission denied for schema public"), and a
role that does not own the table fails a no-op `CREATE INDEX IF NOT EXISTS`
("must be owner of table"). Checked on postgres:15.19 on 2026-12-09. So once
the service runs as orion_exo_exploration, ensure_tables() must send no DDL
for objects that exist. These tests would have caught the old behavior, which
sent every CREATE statement on every boot.
"""
from __future__ import annotations

import re

import pytest

from app.storage import ddl, repository


ALL_NAMES = [f"public.{t.table}" for t in ddl.TABLES] + [
    f"public.{name}" for t in ddl.TABLES for name, _ in t.indexes
]


class FakeCursor:
    """Answers to_regclass() from a set of existing names; records every other statement."""

    def __init__(self, existing: set[str]):
        self.existing = existing
        self.ddl: list[str] = []
        self._row = None

    def execute(self, sql, params=None):
        if "to_regclass" in sql:
            self._row = (params[0] in self.existing,)
            return
        if "COUNT(*)" in sql:
            self._row = (5,)  # interest rules already seeded
            return
        self.ddl.append(sql)

    def fetchone(self):
        return self._row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConn:
    def __init__(self, cur: FakeCursor):
        self._cur = cur

    def cursor(self):
        return self._cur


def _run_ensure_tables(monkeypatch, existing: set[str]) -> list[str]:
    cur = FakeCursor(existing)

    from contextlib import contextmanager

    @contextmanager
    def fake_pg_conn():
        yield FakeConn(cur)

    monkeypatch.setattr(repository, "pg_conn", fake_pg_conn)
    repository.ensure_tables()
    return cur.ddl


def test_everything_present_sends_no_ddl(monkeypatch):
    assert _run_ensure_tables(monkeypatch, set(ALL_NAMES)) == []


def test_empty_database_creates_every_table_and_index(monkeypatch):
    sent = _run_ensure_tables(monkeypatch, set())
    creates = [s for s in sent if "CREATE TABLE" in s]
    indexes = [s for s in sent if "CREATE INDEX" in s]
    assert len(creates) == len(ddl.TABLES) == 4
    assert len(indexes) == sum(len(t.indexes) for t in ddl.TABLES) == 9


def test_one_missing_index_sends_only_that_index(monkeypatch):
    missing = "public.ix_exo_exploration_listings_current_expires_at"
    sent = _run_ensure_tables(monkeypatch, set(ALL_NAMES) - {missing})
    assert len(sent) == 1
    assert "ix_exo_exploration_listings_current_expires_at" in sent[0]


def test_a_missing_table_brings_its_indexes_and_nothing_else(monkeypatch):
    gone = {"public.exo_exploration_crawl_runs", "public.ix_exo_exploration_crawl_runs_started_at"}
    sent = _run_ensure_tables(monkeypatch, set(ALL_NAMES) - gone)
    assert len(sent) == 2
    assert "CREATE TABLE IF NOT EXISTS exo_exploration_crawl_runs" in sent[0]
    assert "ix_exo_exploration_crawl_runs_started_at" in sent[1]


@pytest.mark.parametrize("t", ddl.TABLES, ids=lambda t: t.table)
def test_names_match_the_statements_they_guard(t):
    # The to_regclass name and the statement must agree, or the check guards the wrong object.
    m = re.search(r"CREATE TABLE IF NOT EXISTS (\w+)", t.create)
    assert m and m.group(1) == t.table
    for name, sql in t.indexes:
        m = re.search(r"CREATE INDEX IF NOT EXISTS (\w+)\s+ON (\w+)", sql)
        assert m and m.group(1) == name and m.group(2) == t.table


def test_an_empty_dsn_fails_loudly_instead_of_falling_back(monkeypatch):
    from app.settings import settings
    from app.storage import pg

    monkeypatch.setattr(settings, "exo_exploration_pg_dsn", "")
    with pytest.raises(RuntimeError, match="EXO_EXPLORATION_PG_DSN"):
        with pg.pg_conn():
            pass
