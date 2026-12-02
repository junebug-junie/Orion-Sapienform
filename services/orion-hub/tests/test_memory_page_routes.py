"""Memory pages routes (issue #3588) against a fake asyncpg pool. Made-up pages only."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import memory_page_routes as mp  # noqa: E402

T0 = datetime(2026, 11, 15, 8, tzinfo=timezone.utc)
ROWS = [{"version": n, "content": f"Biscuit is her dog, day {n} [episode_memory:m{n}].", "created_at": T0 + timedelta(days=n),
         "produced_by": "core_page_fold"} for n in (3, 2, 1)]


def _missing(table):
    from asyncpg.exceptions import UndefinedTableError

    return UndefinedTableError(f'relation "{table}" does not exist')


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def fetch(self, sql, *args):
        self.db.calls.append(sql)
        if "memory_page_fold_attempt" in sql:
            if not self.db.attempt_table:
                raise _missing("memory_page_fold_attempt")
            return self.db.attempts
        if "memory_page_fold_guard" in sql:
            if not self.db.guard_table:
                raise _missing("memory_page_fold_guard")
            return self.db.guards
        if "FROM memory_page_review" in sql:
            if not self.db.review_table:
                raise _missing("memory_page_review")
            if self.db.broken:
                raise ConnectionError("connection dropped")
            return list(reversed(self.db.reviews))
        if "GROUP BY concept_id" in sql:
            return [{"concept_id": "page:juniper", "versions": 3, "latest_version": 3, "latest_at": T0}]
        if "ORDER BY version DESC LIMIT" in sql:
            return [r for r in ROWS][: args[1]]
        if "min(version)" in sql:
            first = min((r["version"] for r in ROWS if r["produced_by"] == args[2]), default=None)
            return [r for r in ROWS if r["version"] in args[1] or r["version"] == first]
        if sql.startswith("SELECT version FROM self_concept_history"):
            return [{"version": r["version"]} for r in ROWS if r["produced_by"] == args[1]]
        raise AssertionError(sql)

    async def fetchrow(self, sql, *args):
        return next(({"produced_by": r["produced_by"]} for r in ROWS if r["version"] == args[1]), None)

    async def execute(self, sql, *args):
        if not self.db.review_table:
            raise RuntimeError('relation "memory_page_review" does not exist')
        self.db.reviews.append({"version": args[2], "reviewed_at": T0 + timedelta(days=9)})


class FakePool:
    def __init__(self, *, guard_table=True, review_table=True, guards=None, broken=False, attempts=None,
                 attempt_table=True):
        self.guard_table, self.review_table, self.broken = guard_table, review_table, broken
        self.attempts, self.attempt_table = attempts or [], attempt_table
        self.guards = guards or []
        self.reviews: list[dict] = []
        self.calls: list[str] = []

    @asynccontextmanager
    async def acquire(self):
        yield FakeConn(self)


def _req(pool):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=pool)))


def run(coro):
    return asyncio.run(coro)


def test_list_shows_every_page_and_the_newest_flags():
    pool = FakePool(guards=[{"concept_id": "page:juniper", "version": 3, "flags": ["steady_shrink"]}])
    out = run(mp.list_pages(_req(pool)))
    pages = {p["slug"]: p for p in out["pages"]}
    assert set(pages) == {"juniper", "origin", "lately", "anchor"}
    assert pages["juniper"]["latest_flags"] == ["steady_shrink"] and pages["origin"]["versions"] == 0
    assert pages["anchor"]["reviewable"] is False
    assert pages["juniper"]["latest_guarded"] is True and pages["origin"]["latest_guarded"] is False


def test_no_guard_row_at_the_newest_version_reads_as_no_reading_with_the_last_attempt():
    # Orion's review of #4108 (Q2): an empty flag list must not look like an all-clear.
    pool = FakePool(guards=[{"concept_id": "page:juniper", "version": 2, "flags": []}],
                    attempts=[{"concept_id": "page:juniper", "decision": "rejected",
                               "error_kinds": ["dropped_pinned_quote"], "attempted_at": T0}])
    juniper = {p["slug"]: p for p in run(mp.list_pages(_req(pool)))["pages"]}["juniper"]
    assert juniper["latest_flags"] == [] and juniper["latest_guarded"] is False
    assert juniper["latest_attempt"]["decision"] == "rejected"
    assert juniper["latest_attempt"]["error_kinds"] == ["dropped_pinned_quote"]
    missing = run(mp.list_pages(_req(FakePool(attempt_table=False))))
    assert "memory_page_fold_attempt_unavailable" in missing["notes"]


def test_page_renders_without_the_guard_tables_and_says_so():
    out = run(mp.get_page("juniper", _req(FakePool(guard_table=False, review_table=False))))
    assert [v["version"] for v in out["versions"]] == [1, 2, 3]
    assert out["notes"] == ["memory_page_review_unavailable", "memory_page_fold_guard_unavailable"]
    assert out["fixed_anchor_version"] == 1 and out["versions"][2]["guard"] is None


def test_a_dropped_connection_is_a_503_not_a_quiet_missing_table():
    with pytest.raises(HTTPException) as e:
        run(mp.get_page("juniper", _req(FakePool(broken=True))))
    assert e.value.status_code == 503


def test_review_marks_a_version_and_moves_the_anchor():
    pool = FakePool()
    saved = run(mp.review_version("juniper", 2, _req(pool)))
    assert saved["ok"] and saved["version"] == 2
    out = run(mp.get_page("juniper", _req(pool)))
    assert out["fixed_anchor_version"] == 2 and out["fixed_anchor_kind"] == "reviewed"


def test_review_refuses_unknown_pages_versions_and_the_anchor_page():
    pool = FakePool()
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("juniper", 99, _req(pool)))
    assert e.value.status_code == 404
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("anchor", 1, _req(pool)))
    assert e.value.status_code == 400
    with pytest.raises(HTTPException) as e:
        run(mp.get_page("nope", _req(pool)))
    assert e.value.status_code == 404
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("juniper", 2, _req(FakePool(review_table=False))))
    assert e.value.status_code == 503
    assert pool.reviews == []


def test_review_refuses_a_version_the_fold_did_not_write(monkeypatch):
    # Orion #4108 round 2, Q3: the guard never anchors on a hand-written version, so the POST says so
    # instead of saving a review that moves nothing.
    hand = {"version": 4, "content": "Biscuit is her dog [episode_memory:m4].", "created_at": T0 + timedelta(days=4),
            "produced_by": "hand"}
    monkeypatch.setattr(sys.modules[__name__], "ROWS", [hand] + ROWS)
    pool = FakePool()
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("juniper", 4, _req(pool)))
    assert e.value.status_code == 400 and e.value.detail == "not_an_anchor_candidate"
    assert pool.reviews == []
    page = run(mp.get_page("juniper", _req(pool)))
    assert {v["version"]: v["anchor_candidate"] for v in page["versions"]} == {1: True, 2: True, 3: True, 4: False}


def test_a_reviewable_page_with_no_fold_versions_offers_no_anchor(monkeypatch):
    # Code review of round 2: with no fold rows the view must not treat hand versions as anchor candidates.
    hand = [dict(r, produced_by="hand") for r in ROWS]
    monkeypatch.setattr(sys.modules[__name__], "ROWS", hand)
    page = run(mp.get_page("juniper", _req(FakePool())))
    assert [v["anchor_candidate"] for v in page["versions"]] == [False, False, False]
