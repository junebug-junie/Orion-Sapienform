"""Read-only Hub shelf routes for Orion's scratch wiki (Swing 2).

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md ("Swing 2 — idea 6, Hub shelf").
Temp folder only; no live disk touched.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import wiki_routes

HUB = Path(__file__).resolve().parents[1]
TURN = "turn-shelf-1"


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    home.mkdir()
    repo = tmp_path / "repo"
    deny = repo / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text(hashlib.sha256(b"zzsecret").hexdigest() + "\n", encoding="utf-8")
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(repo))
    app = FastAPI()
    app.include_router(wiki_routes.router)
    return TestClient(app), home


def _seed_page(home: Path, slug: str, title: str, body: str, *, version: int = 1, written: str = "2026-12-27T01:00:00Z") -> None:
    wiki = home / "wiki"
    target = wiki / f"{slug}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    stored = f"wiki:{slug} v{version} turn:{TURN} written:{written}\n{title}\n{body}\n"
    (wiki / f"{slug}.v{version}.md").write_text(stored, encoding="utf-8")
    target.write_text(stored, encoding="utf-8")


def test_empty_shelf_when_wiki_dir_absent_returns_empty_list(shelf):
    client, home = shelf
    res = client.get("/api/wiki")
    assert res.status_code == 200
    body = res.json()
    assert body == {
        "ok": True,
        "pages": [],
        "folders": [],
        "unlisted_count": 0,
        "guard_skipped_count": 0,
        "moves_corrupt_lines": 0,
        "alias_collisions": {},
        "wiki_dir_present": False,
    }
    assert not (home / "wiki").exists()


def test_list_page_and_version_are_read_only_and_never_log_opens_or_restore(shelf):
    client, home = shelf
    _seed_page(home, "cats", "Cats v1", "First draft about [[missing-cat]].", version=1, written="2026-12-26T01:00:00Z")
    _seed_page(home, "cats", "Cats v2", "Second draft about [[missing-cat]].", version=2, written="2026-12-27T01:00:00Z")
    status_path = home / "wiki" / ".status.jsonl"
    status_path.write_text(
        json.dumps({"slug": "cats", "status": "archived", "at": "2026-12-27T02:00:00Z", "reason": "unused_30d"}) + "\n",
        encoding="utf-8",
    )
    status_before = status_path.read_text(encoding="utf-8")

    # GET /api/wiki omits bodies and reports archived=True.
    res = client.get("/api/wiki")
    assert res.status_code == 200
    pages = res.json()["pages"]
    assert len(pages) == 1
    assert pages[0]["slug"] == "cats"
    assert pages[0]["version"] == 2
    assert pages[0]["archived"] is True
    assert "body" not in pages[0]

    # GET /api/wiki/{slug} returns body, version list, missing links; writes no open and does not restore.
    res = client.get("/api/wiki/cats")
    assert res.status_code == 200
    page = res.json()
    assert page["body"] == "Second draft about [[missing-cat]]."
    assert page["missing"] == ["missing-cat"]
    assert [v["version"] for v in page["versions"]] == [1, 2]
    assert page["archived"] is True

    # GET /api/wiki/{slug}/versions/{n} returns v1 text and v1's own links.
    res = client.get("/api/wiki/cats/versions/1")
    assert res.status_code == 200
    v1 = res.json()
    assert v1["version"] == 1 and "First draft" in v1["body"]
    assert v1["links"] == ["missing-cat"] and v1["missing"] == ["missing-cat"]

    # Proof: Hub reading never created .opens.jsonl and never mutated .status.jsonl.
    assert not (home / "wiki" / ".opens.jsonl").exists()
    assert status_path.read_text(encoding="utf-8") == status_before


def test_bad_slug_missing_page_symlink_corrupt_jsonl_and_unreadable_mount(shelf, monkeypatch, tmp_path):
    client, home = shelf
    assert client.get("/api/wiki/BadSlug").status_code == 400
    assert client.get("/api/wiki/no-such-page").status_code == 404
    assert client.get("/api/wiki/no-such-page/versions/1").status_code == 404
    assert client.get("/api/wiki/cats/versions/0").status_code == 400
    assert client.get("/api/wiki/cats/versions/" + "9" * 300).status_code == 404

    # Symlinks inside wiki/ are ignored/refused, and non-dict JSONL lines never crash the shelf.
    wiki = home / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.md"
    outside.write_text("wiki:link v1 turn:t written:2026-12-27T01:00:00Z\nOut\nSecret.\n", encoding="utf-8")
    (wiki / "link.md").symlink_to(outside)
    (wiki / ".opens.jsonl").write_text("null\n[]\n", encoding="utf-8")
    (wiki / ".status.jsonl").write_text("null\n[]\n", encoding="utf-8")
    assert client.get("/api/wiki").json()["pages"] == []
    assert client.get("/api/wiki/link").status_code == 404

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "missing-mount"))
    assert client.get("/api/wiki").status_code == 503


def test_nested_folder_routes_list_page_versions_and_reject_reserved_or_symlinks(shelf, tmp_path):
    client, home = shelf
    _seed_page(home, "cats", "Cats", "Root page.", version=1, written="2026-12-27T01:00:00Z")
    _seed_page(
        home, "emergence-case-studies/grader-runs", "Grader v1", "V1 body with [[cats]] and [[emergence-case-studies/missing]].",
        version=1, written="2026-12-28T01:00:00Z",
    )
    _seed_page(
        home, "emergence-case-studies/grader-runs", "Grader v2", "V2 body with [[cats]].",
        version=2, written="2026-12-28T02:00:00Z",
    )
    _seed_page(home, "a/b/c/leaf", "Deep Leaf", "Four segments deep.", version=1, written="2026-12-28T03:00:00Z")

    res = client.get("/api/wiki")
    assert res.status_code == 200
    data = res.json()
    assert data["folders"] == ["a/b/c", "emergence-case-studies"]
    by_slug = {p["slug"]: p for p in data["pages"]}
    assert by_slug["cats"]["folder"] == ""
    assert by_slug["emergence-case-studies/grader-runs"]["folder"] == "emergence-case-studies"
    assert by_slug["a/b/c/leaf"]["folder"] == "a/b/c"

    res = client.get("/api/wiki/emergence-case-studies/grader-runs")
    assert res.status_code == 200
    page = res.json()
    assert page["slug"] == "emergence-case-studies/grader-runs"
    assert page["folder"] == "emergence-case-studies"
    assert page["body"] == "V2 body with [[cats]]."
    assert page["missing"] == []
    assert [v["version"] for v in page["versions"]] == [1, 2]

    res = client.get("/api/wiki/emergence-case-studies/grader-runs/versions/1")
    assert res.status_code == 200
    v1 = res.json()
    assert v1["version"] == 1 and v1["folder"] == "emergence-case-studies"
    assert v1["missing"] == ["emergence-case-studies/missing"]

    res = client.get("/api/wiki/a/b/c/leaf/versions/1")
    assert res.status_code == 200 and res.json()["body"] == "Four segments deep."

    assert client.get("/api/wiki/pending").status_code == 400
    assert client.get("/api/wiki/pending/secret").status_code == 400
    assert client.get("/api/wiki/versions").status_code == 400
    assert client.get("/api/wiki/notes/versions").status_code == 400
    assert client.get("/api/wiki/versions/secret").status_code == 400
    assert client.get("/api/wiki/a/versions/x").status_code == 422
    assert client.get("/api/wiki/a/b/c/d/too-deep").status_code == 400

    # Symlinked folder is hidden from list and returns 404 on direct GET.
    outside = tmp_path / "ext"
    outside.mkdir()
    (outside / "p.md").write_text("wiki:sym/p v1 turn:t written:2026-12-28T01:00:00Z\nS\nOut.\n", encoding="utf-8")
    (home / "wiki" / "sym").symlink_to(outside)
    assert "sym/p" not in {p["slug"] for p in client.get("/api/wiki").json()["pages"]}
    assert client.get("/api/wiki/sym/p").status_code == 404
    assert not (home / "wiki" / ".opens.jsonl").exists()


def test_wiki_router_has_no_write_methods_and_hub_wires_it():
    by_path = {getattr(r, "path", None): (getattr(r, "methods", None) or set()) for r in wiki_routes.router.routes}
    assert set(by_path) == {
        "/api/wiki",
        "/api/wiki/ways",
        "/api/wiki/map",
        "/api/wiki/{slug:path}",
        "/api/wiki/{slug:path}/versions/{version}",
        "/api/wiki/{slug:path}/clear",
    }
    assert by_path["/api/wiki"] == {"GET"}
    assert by_path["/api/wiki/ways"] == {"GET"}
    assert by_path["/api/wiki/map"] == {"GET"}
    assert by_path["/api/wiki/{slug:path}"] == {"GET"}
    assert by_path["/api/wiki/{slug:path}/versions/{version}"] == {"GET"}
    assert by_path["/api/wiki/{slug:path}/clear"] == {"POST"}

    main_src = (HUB / "scripts" / "main.py").read_text(encoding="utf-8")
    assert "from scripts.wiki_routes import router as wiki_router" in main_src
    assert "app.include_router(wiki_router)" in main_src
