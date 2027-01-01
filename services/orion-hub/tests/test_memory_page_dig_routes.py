"""Phase 2 dig open/list routes against a fake pool (Swing 5)."""
from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import memory_page_routes as mp  # noqa: E402

T0 = datetime(2026, 12, 30, 8, tzinfo=timezone.utc)


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def fetchrow(self, sql, *args):
        self.db.calls.append(("fetchrow", sql, args))
        if "FROM self_concept_history" in sql and "ORDER BY version DESC" in sql:
            return self.db.pages.get(args[0])
        if "FROM memory_page_status" in sql:
            status = self.db.status.get(args[0])
            return {"status": status} if status else None
        if "FROM cockpit_turn_sighting" in sql:
            return {"ok": 1} if args[0] in self.db.sighted else None
        return None

    async def fetch(self, sql, *args):
        self.db.calls.append(("fetch", sql, args))
        rows = []
        for cid, row in self.db.pages.items():
            rows.append({
                "concept_id": cid,
                "version": row["version"],
                "created_at": row["created_at"],
                "status": self.db.status.get(cid, "active"),
            })
        return rows

    async def execute(self, sql, *args):
        self.db.calls.append(("execute", sql, args))
        if "INSERT INTO memory_page_read" in sql:
            self.db.reads.append({
                "read_id": args[0], "concept_id": args[1], "version": args[2],
                "turn_id": args[3], "source_kind": args[4], "ref_id": args[5],
            })
        if "INSERT INTO memory_page_status" in sql:
            self.db.status[args[0]] = "active"
            self.db.restored.append(args[0])


class FakePool:
    def __init__(self):
        self.pages = {
            "page:juniper": {
                "concept_id": "page:juniper", "version": 3,
                "content": "Juniper page.", "created_at": T0, "produced_by": "core_page_fold",
            },
            "page:concept:drag-race": {
                "concept_id": "page:concept:drag-race", "version": 1,
                "content": "Drag racing notes [episode_memory:m1].", "created_at": T0,
                "produced_by": "core_page_fold",
            },
        }
        self.status = {"page:concept:drag-race": "archived"}
        self.reads: list[dict] = []
        self.restored: list[str] = []
        self.sighted = {"turn-9"}
        self.calls: list = []

    @asynccontextmanager
    async def acquire(self):
        yield FakeConn(self)


def _req(pool):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=pool)))


def run(coro):
    return asyncio.run(coro)


def test_dig_open_logs_dig_page_and_restores_archived_concept():
    pool = FakePool()
    out = run(mp.dig_open_page(mp.DigPageOpenRequest(slug="drag-race", turn_id="turn-9"), _req(pool)))
    assert out["concept_id"] == "page:concept:drag-race"
    assert out["restored"] is True
    assert pool.reads[0]["source_kind"] == "dig.page"
    assert pool.reads[0]["turn_id"] == "turn-9"
    assert pool.reads[0]["concept_id"] == "page:concept:drag-race"
    assert pool.restored == ["page:concept:drag-race"]


def test_dig_list_logs_one_dig_pages_row_and_does_not_restore():
    pool = FakePool()
    out = run(mp.dig_list_pages(mp.DigPageListRequest(turn_id="turn-9"), _req(pool)))
    assert len(pool.reads) == 1
    assert pool.reads[0]["source_kind"] == "dig.pages"
    assert pool.reads[0]["concept_id"] is None
    assert pool.restored == []
    slugs = {p["slug"] for p in out["pages"]}
    assert "juniper" in slugs
    assert "drag-race" not in slugs  # archived, hidden unless include_archived


def test_dig_open_with_an_unsighted_turn_id_does_not_restore():
    pool = FakePool()
    out = run(mp.dig_open_page(mp.DigPageOpenRequest(slug="drag-race", turn_id="not-a-real-turn"), _req(pool)))
    assert out["restored"] is False
    assert pool.restored == []
    assert pool.reads[0]["turn_id"] == "not-a-real-turn"
    assert pool.status["page:concept:drag-race"] == "archived"


def test_dig_open_without_a_turn_id_does_not_restore():
    pool = FakePool()
    out = run(mp.dig_open_page(mp.DigPageOpenRequest(slug="drag-race"), _req(pool)))
    assert out["concept_id"] == "page:concept:drag-race"
    assert out["restored"] is False
    assert pool.restored == []
    assert pool.reads[0]["turn_id"] is None
    assert pool.status["page:concept:drag-race"] == "archived"


def test_dig_open_unknown_page_is_404():
    pool = FakePool()
    try:
        run(mp.dig_open_page(mp.DigPageOpenRequest(slug="missing"), _req(pool)))
    except HTTPException as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError("missing page must 404")
    assert pool.reads == []
