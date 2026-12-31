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
ROWS = [{"version": n, "content": f"Biscuit is her dog, day {n} [episode_memory:m{n}]. "
                                 f'She says "the garden is where I think best" [episode_memory:q{n}].',
         "created_at": T0 + timedelta(days=n), "produced_by": "core_page_fold"} for n in (3, 2, 1)]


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
        if "FROM memory_page_veto" in sql:
            return [v for v in self.db.vetoes if v["revoked_at"] is None]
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
        if "UPDATE memory_page_veto" in sql:
            hit = next((v for v in self.db.vetoes if v["veto_id"] == args[0] and v["revoked_at"] is None), None)
            if hit:
                hit["revoked_at"] = T0
            return {"veto_id": args[0]} if hit else None
        if "coalesce(quote" in sql:
            hit = next((v for v in self.db.vetoes if v["version"] == args[1] and v["sentence_index"] == args[2]
                        and (v["quote"] or "") == (args[3] or "") and v["revoked_at"] is None), None)
            return {"veto_id": hit["veto_id"]} if hit else None
        if "FROM memory_page_veto" in sql:
            return {"?column?": 1} if any(v["version"] == args[1] and v["revoked_at"] is None for v in self.db.vetoes) else None
        row = next((r for r in ROWS if r["version"] == args[1]), None)
        if "SELECT content" in sql:
            return {"content": row["content"], "produced_by": row["produced_by"]} if row else None
        return {"?column?": 1} if row else None

    async def execute(self, sql, *args):
        if "INSERT INTO memory_page_veto" in sql:
            self.db.vetoes.append({"veto_id": args[0], "version": args[2], "sentence_index": args[3], "claim": args[4],
                                   "refs": args[5], "quote": args[6], "created_at": T0, "revoked_at": None})
            return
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
        self.vetoes: list[dict] = []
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



# --------------------------------------------------------------------------- vetoes


def test_a_veto_stores_the_claim_from_the_stored_page_and_blocks_review():
    pool = FakePool()
    out = run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=0), _req(pool)))
    assert out["ok"] and out["quote"] is False
    (veto,) = pool.vetoes
    assert veto["claim"] == "Biscuit is her dog, day 2." and veto["refs"] == ["episode_memory:m2"] and veto["quote"] is None
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("juniper", 2, _req(pool)))
    assert e.value.status_code == 409 and pool.reviews == []
    page = run(mp.get_page("juniper", _req(pool)))
    v2 = page["versions"][1]
    assert v2["has_veto"] is True and v2["sentences"][0]["veto_id"] == veto["veto_id"]
    assert page["versions"][2]["sentences"][0]["veto_id"] is None       # other words on v3: not marked


def test_a_quote_veto_names_only_a_quote_in_that_sentence():
    pool = FakePool()
    run(mp.veto_sentence("juniper", 3, mp.VetoIn(sentence_index=1, quote="The garden is where I think best"), _req(pool)))
    assert pool.vetoes[0]["quote"] == "the garden is where I think best"
    page = run(mp.get_page("juniper", _req(pool)))
    marks = [v["sentences"][1]["vetoed_quotes"] for v in page["versions"]]
    assert all(m and m[0]["quote"] == "the garden is where I think best" for m in marks)   # every version that holds it
    assert page["versions"][2]["sentences"][1]["veto_id"] is None                         # the claim itself stands
    with pytest.raises(HTTPException) as e:
        run(mp.veto_sentence("juniper", 3, mp.VetoIn(sentence_index=0, quote="the garden is where I think best"), _req(pool)))
    assert e.value.status_code == 400


def test_veto_refuses_unknown_versions_sentences_and_the_anchor_page_and_undo_works():
    pool = FakePool()
    for slug, version, idx, code in (("juniper", 99, 0, 404), ("juniper", 2, 7, 404), ("anchor", 1, 0, 400)):
        with pytest.raises(HTTPException) as e:
            run(mp.veto_sentence(slug, version, mp.VetoIn(sentence_index=idx), _req(pool)))
        assert e.value.status_code == code
    out = run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=0), _req(pool)))
    assert run(mp.revoke_veto("juniper", out["veto_id"], _req(pool)))["ok"]
    with pytest.raises(HTTPException) as e:
        run(mp.revoke_veto("juniper", out["veto_id"], _req(pool)))
    assert e.value.status_code == 404
    assert run(mp.review_version("juniper", 2, _req(pool)))["ok"]        # no active veto: reviewable again



def test_a_double_click_makes_one_veto_and_a_later_version_with_the_same_claim_is_not_reviewable():
    pool = FakePool()
    a = run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=1), _req(pool)))
    b = run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=1), _req(pool)))
    assert a["veto_id"] == b["veto_id"] and b["existing"] is True and len(pool.vetoes) == 1
    # Sentence 1 is word for word on v3 too: v3 shows it vetoed and cannot be the anchor.
    page = run(mp.get_page("juniper", _req(pool)))
    assert page["versions"][2]["has_veto"] is True
    pool2 = FakePool()
    run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=0), _req(pool2)))
    # v3's first sentence differs only by a one-digit number, which the word match ignores: same claim.
    with pytest.raises(HTTPException) as e:
        run(mp.review_version("juniper", 3, _req(pool2)))
    assert e.value.status_code == 409 and pool2.reviews == []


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


def test_a_quote_veto_needs_a_pinnable_quote(monkeypatch):
    # Orion's #4112 review, round 2 (Q1): a 1-2 word quoted span is ordinary words; vetoing it would
    # refuse every fold that uses them.
    short = {"version": 4, "content": 'Biscuit is a "good boy" most days [episode_memory:m4].', "created_at": T0 + timedelta(days=4),
             "produced_by": "core_page_fold"}
    monkeypatch.setattr(sys.modules[__name__], "ROWS", [short] + ROWS)
    pool = FakePool()
    with pytest.raises(HTTPException) as e:
        run(mp.veto_sentence("juniper", 4, mp.VetoIn(sentence_index=0, quote="good boy"), _req(pool)))
    assert e.value.status_code == 400 and e.value.detail == "quote_too_short" and pool.vetoes == []


def test_a_reviewable_page_with_no_fold_versions_offers_no_anchor(monkeypatch):
    # Code review of round 2: with no fold rows the view must not treat hand versions as anchor candidates.
    hand = [dict(r, produced_by="hand") for r in ROWS]
    monkeypatch.setattr(sys.modules[__name__], "ROWS", hand)
    page = run(mp.get_page("juniper", _req(FakePool())))
    assert [v["anchor_candidate"] for v in page["versions"]] == [False, False, False]


def test_a_veto_with_no_veto_table_says_the_table_is_missing(monkeypatch):
    # Orion's #4112 review, round 3 (Q5): a half deploy answers a clear 503, not an opaque failure.
    real = FakeConn.fetchrow

    async def fetchrow(self, sql, *args):
        if "memory_page_veto" in sql:
            raise _missing("memory_page_veto")
        return await real(self, sql, *args)
    monkeypatch.setattr(FakeConn, "fetchrow", fetchrow)
    pool = FakePool()
    with pytest.raises(HTTPException) as e:
        run(mp.veto_sentence("juniper", 2, mp.VetoIn(sentence_index=0), _req(pool)))
    assert e.value.status_code == 503 and e.value.detail == "veto_table_missing" and pool.vetoes == []
    with pytest.raises(HTTPException) as e:
        run(mp.revoke_veto("juniper", "vt-x", _req(pool)))
    assert e.value.status_code == 503 and e.value.detail == "veto_table_missing"


def test_get_page_resolves_wiki_links_against_read_only_scratch_shelf(monkeypatch):
    linked = [
        {"version": 1,
         "content": "Juniper uses she/her, see [[lately]], [[walkway-at-dusk]], [[old-note]], [[bad-note]], and [[unwritten]] [episode_memory:m1].",
         "created_at": T0, "produced_by": "core_page_fold"},
    ]
    monkeypatch.setattr(sys.modules[__name__], "ROWS", linked)
    monkeypatch.setattr(mp.scratch_wiki, "shelf_list", lambda: {
        "wiki_dir_present": True,
        "pages": [
            {"slug": "walkway-at-dusk", "archived": False, "stale": False},
            {"slug": "old-note", "archived": True, "stale": False},
            {"slug": "bad-note", "archived": True, "stale": True},
        ],
    })
    page = run(mp.get_page("juniper", _req(FakePool())))
    assert page["versions"][0]["wiki_link_status"] == [
        {"slug": "lately", "target": "core"},
        {"slug": "walkway-at-dusk", "target": "scratch"},
        {"slug": "old-note", "target": "archived"},
        {"slug": "bad-note", "target": "stale"},
        {"slug": "unwritten", "target": "missing"},
    ]
    assert "wiki_shelf_unavailable" not in page["notes"]

    # Unreadable scratch shelf degrades cleanly without blocking core-page view.
    def boom():
        raise OSError("mount unreadable")

    monkeypatch.setattr(mp.scratch_wiki, "shelf_list", boom)
    degraded = run(mp.get_page("juniper", _req(FakePool())))
    assert "wiki_shelf_unavailable" in degraded["notes"]
    assert degraded["versions"][0]["wiki_link_status"] == [
        {"slug": "lately", "target": "core"},
        {"slug": "walkway-at-dusk", "target": "unchecked"},
        {"slug": "old-note", "target": "unchecked"},
        {"slug": "bad-note", "target": "unchecked"},
        {"slug": "unwritten", "target": "unchecked"},
    ]

    # Core-only links (or zero links) do not touch shelf_list at all, even when shelf_list would raise.
    core_only = [
        {"version": 1, "content": "Juniper uses she/her, see [[lately]] and [[origin]] [episode_memory:m1].",
         "created_at": T0, "produced_by": "core_page_fold"},
    ]
    monkeypatch.setattr(sys.modules[__name__], "ROWS", core_only)
    out_core = run(mp.get_page("juniper", _req(FakePool())))
    assert "wiki_shelf_unavailable" not in out_core["notes"]
    assert out_core["versions"][0]["wiki_link_status"] == [
        {"slug": "lately", "target": "core"},
        {"slug": "origin", "target": "core"},
    ]
