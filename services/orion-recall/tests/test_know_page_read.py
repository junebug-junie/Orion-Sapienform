"""dig.know writes memory_page_read; a miss keeps concept_id NULL (Swing 5)."""
from __future__ import annotations

from app import worker


def test_persist_know_page_read_inserts_hit_and_miss(monkeypatch):
    inserts: list[tuple] = []

    class FakeCur:
        def execute(self, sql, params):
            inserts.append(params)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeConn:
        autocommit = False

        def cursor(self):
            return FakeCur()

        def close(self):
            return None

    monkeypatch.setattr(worker.settings, "RECALL_PG_DSN", "postgresql://fake/db")
    monkeypatch.setattr(worker.psycopg2, "connect", lambda *a, **k: FakeConn())

    worker._persist_know_page_read(
        read_id="know-1", concept_id="episode_memory:p1", turn_id="turn-1", ref_id="episode_memory:p1",
    )
    worker._persist_know_page_read(
        read_id="know-2", concept_id=None, turn_id="turn-2", ref_id=None,
    )
    assert inserts[0][1] == "episode_memory:p1"
    assert inserts[1][1] is None
