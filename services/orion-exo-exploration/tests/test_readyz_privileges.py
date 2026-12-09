"""/readyz names a missing table privilege (PR #4838, Orion's review point 8).

After the D1 swap the service runs as orion_exo_exploration. If a grant is lost, the crawl fails with a
permission error deep in a loop. /readyz now asks Postgres for every privilege the service needs and
answers 503 with the missing ones by name.
"""
from __future__ import annotations

from contextlib import contextmanager

from app.routers import health
from app.storage import ddl


class Cur:
    def __init__(self, missing):
        self.missing = missing
        self.last = None
        self.params = None

    def execute(self, sql, params=None):
        self.last, self.params = sql, params

    def fetchone(self):
        return ("orion_exo_exploration",)

    def fetchall(self):
        return self.missing

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch(monkeypatch, cur):
    class Conn:
        def cursor(self):
            return cur

    @contextmanager
    def fake():
        yield Conn()

    monkeypatch.setattr(health, "pg_conn", fake)


def test_all_privileges_present_is_ready(monkeypatch):
    cur = Cur([])
    _patch(monkeypatch, cur)
    assert health.readyz() == {"ok": True, "postgres": "reachable", "role": "orion_exo_exploration"}
    tables, privs = cur.params
    assert len(tables) == len(privs) == sum(len(v) for v in ddl.REQUIRED_PRIVILEGES.values()) == 12


def test_a_missing_privilege_is_named(monkeypatch):
    _patch(monkeypatch, Cur([("exo_exploration_crawl_runs", "INSERT")]))
    resp = health.readyz()
    assert resp.status_code == 503
    assert b"INSERT on exo_exploration_crawl_runs" in resp.body
    assert b"orion_exo_exploration" in resp.body
