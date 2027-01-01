"""``orion.dig page`` / ``pages`` talk to Hub and print guarded pages (Swing 5)."""
from __future__ import annotations

from orion.dig.page import PageError, list_pages, open_page


ENV = {"ORION_TURN_CORRELATION_ID": "turn-page-1", "ORION_DIG_HUB_URL": "http://hub.test:8080"}


def test_open_page_posts_the_slug_and_turn_id():
    seen: list[tuple[str, dict]] = []

    def post(url, payload):
        seen.append((url, payload))
        return {
            "ok": True, "concept_id": "page:concept:drag-race", "version": 2,
            "status": "active", "restored": False, "content": "A page about drag racing.",
        }

    lines, data = open_page("drag-race", post=post, environ=ENV)
    assert seen[0][0].endswith("/api/memory-pages/dig/open")
    assert seen[0][1] == {"slug": "drag-race", "turn_id": "turn-page-1"}
    assert lines[0].startswith("page:concept:drag-race v2")
    assert "A page about drag racing." in lines
    assert data["concept_id"] == "page:concept:drag-race"


def test_open_archived_page_says_it_was_restored():
    def post(url, payload):
        return {
            "ok": True, "concept_id": "page:concept:drag-race", "version": 1,
            "status": "active", "restored": True, "content": "Back.",
        }

    lines, _ = open_page("drag-race", post=post, environ=ENV)
    assert "restored to active" in lines[0]


def test_list_pages_hides_nothing_the_hub_already_filtered():
    def post(url, payload):
        assert payload["include_archived"] is False
        return {"ok": True, "pages": [
            {"slug": "juniper", "kind": "core", "version": 3, "status": "active"},
            {"slug": "drag-race", "kind": "concept", "version": 1, "status": "active"},
        ]}

    lines, _ = list_pages(post=post, environ=ENV)
    assert any("juniper" in line for line in lines)
    assert any("drag-race" in line for line in lines)


def test_list_include_archived_asks_hub_for_them():
    seen = {}

    def post(url, payload):
        seen.update(payload)
        return {"ok": True, "pages": [
            {"slug": "old", "kind": "concept", "version": 1, "status": "archived"},
        ]}

    lines, _ = list_pages(include_archived=True, post=post, environ=ENV)
    assert seen["include_archived"] is True
    assert any("[archived]" in line for line in lines)


def test_empty_slug_is_refused():
    try:
        open_page("  ", post=lambda *a, **k: {}, environ=ENV)
    except PageError as exc:
        assert "usage" in str(exc)
    else:
        raise AssertionError("empty slug must fail")
