"""dig.know writes memory_page_read; a miss keeps concept_id NULL (Swing 5)."""
from __future__ import annotations

import time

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


def _wait_for(rows: list, *, n: int = 1, timeout: float = 1.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and len(rows) < n:
        time.sleep(0.01)


def test_know_endpoint_error_does_not_log_a_miss(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main

    reads: list[dict] = []

    class Broken:
        async def know(self, *_a, **_k):
            raise RuntimeError("chroma gone")

    async def persist(_decision):
        return None

    async def persist_read(**kwargs):
        reads.append(kwargs)

    monkeypatch.setattr(main, "persist_decision_async", persist)
    monkeypatch.setattr(worker, "persist_know_page_read_async", persist_read)
    worker.set_lived_memory(Broken())
    try:
        resp = TestClient(main.app).post("/lived/know", json={"words": "dog ribbon", "turn_id": "t-err"})
    finally:
        worker.set_lived_memory(None)
    assert resp.json()["status"] == "error"
    time.sleep(0.05)
    assert reads == []


def test_know_endpoint_weak_only_logs_the_weak_hit(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.lived_memory import KnowResult, LivedRecall

    reads: list[dict] = []

    rec = type("R", (), {
        "doc_id": "episode_memory:p2", "kind": "episode", "purpose": "",
        "date": "2026-12-01", "text": "garden", "ended_at": None,
    })()
    weak = type("S", (), {"rec": rec, "fit": 0.2})()

    class Reader:
        cfg = type("C", (), {"timezone": "America/Denver"})()

        async def know(self, *_a, **_k):
            return KnowResult(
                strong=[], weak=[weak], status="below_bar",
                recall=LivedRecall(debug={}),
            )

    async def persist(_decision):
        return None

    async def persist_read(**kwargs):
        reads.append(kwargs)

    monkeypatch.setattr(main, "persist_decision_async", persist)
    monkeypatch.setattr(worker, "persist_know_page_read_async", persist_read)
    worker.set_lived_memory(Reader())
    try:
        resp = TestClient(main.app).post("/lived/know", json={"words": "garden roses", "turn_id": "t-weak"})
    finally:
        worker.set_lived_memory(None)
    assert resp.json()["status"] == "below_bar"
    _wait_for(reads)
    assert reads and reads[0]["concept_id"] == "episode_memory:p2"


def test_know_endpoint_not_kept_does_not_log_a_page_read(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.lived_memory import KnowResult, LivedRecall

    reads: list[dict] = []

    rec = type("R", (), {
        "doc_id": "episode_memory:p1", "kind": "episode", "purpose": "",
        "date": "2026-12-01", "text": "ribbon", "ended_at": None,
    })()
    strong = type("S", (), {"rec": rec, "fit": 0.9})()

    class Reader:
        cfg = type("C", (), {"timezone": "America/Denver"})()

        async def know(self, *_a, **_k):
            return KnowResult(
                strong=[strong], weak=[], status="ok",
                recall=LivedRecall(debug={}),
            )

    async def persist(_decision):
        return None

    async def persist_read(**kwargs):
        reads.append(kwargs)

    monkeypatch.setattr(main, "persist_decision_async", persist)
    monkeypatch.setattr(worker, "persist_know_page_read_async", persist_read)
    worker.set_lived_memory(Reader())
    try:
        resp = TestClient(main.app).post(
            "/lived/know", json={"words": "dog ribbon", "turn_id": "t-keep", "keep": False},
        )
    finally:
        worker.set_lived_memory(None)
    assert resp.json()["status"] == "ok"
    time.sleep(0.05)
    assert reads == []
