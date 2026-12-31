"""/readyz names what is missing (PR #4838, Orion's review points 8 and round-2 point 5).

After the D1 swap the service runs as orion_exo_exploration. Two failures look alike in a crawl log but need
different repairs: a missing table or index (needs a migration; the role cannot create it, issue #4795) and a
lost grant (re-apply the role SQL). /readyz answers 503 and lists them in two fields.
"""
from __future__ import annotations

from contextlib import contextmanager

from app.routers import health
from app.storage import ddl


class Cur:
    def __init__(self, missing_objects, missing_privileges):
        self.answers = {"to_regclass('public.' || o)": missing_objects, "has_table_privilege": missing_privileges}
        self.rows = []
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        self.rows = []
        if "unnest(%s::text[]) AS req(o)" in sql:
            self.rows = [(o,) for o in self.answers["to_regclass('public.' || o)"]]
        elif "has_table_privilege" in sql:
            self.rows = self.answers["has_table_privilege"]

    superuser = False

    def fetchone(self):
        return ("postgres", True) if self.superuser else ("orion_exo_exploration", False)

    def fetchall(self):
        return self.rows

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


def test_everything_present_is_ready(monkeypatch):
    cur = Cur([], [])
    _patch(monkeypatch, cur)
    assert health.readyz() == {"ok": True, "postgres": "reachable", "role": "orion_exo_exploration"}
    (objects,) = cur.calls[1][1]
    assert len(objects) == 4 + 9  # every table and every index (the #4795 failure class)
    tables, privs = cur.calls[2][1]
    assert len(tables) == len(privs) == sum(len(v) for v in ddl.REQUIRED_PRIVILEGES.values()) == 12


def test_a_lost_grant_is_named_as_a_privilege(monkeypatch):
    _patch(monkeypatch, Cur([], [("exo_exploration_crawl_runs", "INSERT")]))
    resp = health.readyz()
    assert resp.status_code == 503
    assert b'"missing_privileges":["INSERT on exo_exploration_crawl_runs"]' in resp.body
    assert b'"missing_objects":[]' in resp.body


def test_a_missing_index_is_named_as_an_object(monkeypatch):
    _patch(monkeypatch, Cur(["ix_exo_exploration_crawl_runs_started_at"], []))
    resp = health.readyz()
    assert resp.status_code == 503
    assert b'"missing_objects":["ix_exo_exploration_crawl_runs_started_at"]' in resp.body
    assert b'"missing_privileges":[]' in resp.body


def test_a_superuser_login_is_not_ready(monkeypatch):
    # A rollback to the superuser DSN shows here, durably, not only in a pg_stat_activity sample.
    cur = Cur([], [])
    cur.superuser = True
    _patch(monkeypatch, cur)
    resp = health.readyz()
    assert resp.status_code == 503
    assert b'"superuser":true' in resp.body and b'"role":"postgres"' in resp.body
