"""Browser smoke for saved pictures and Delete on the "People Orion knows" card (issue #5753).

The REAL panel markup and the REAL people.js + saved-pictures.js in Chromium, Hub API intercepted. Covers:
nothing is sent before the confirm step; Keep sends nothing; a failure never says "Deleted" and can be
tried again; one picture, everyone, and someone without a name; 360 px. Made-up names.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
THUMB = "ab" * 32


def test_look_confirm_delete() -> None:
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    html = (HUB_ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    m = re.search(r'(<div id="peopleCard".*?<div id="peopleList"[^>]*></div>\s*</div>)', html, re.S)
    assert m
    page_html = ("<!doctype html><html><body>" + m.group(1) + '<script src="/static/js/saved-pictures.js"></script>'
                 '<script src="/static/js/people.js"></script></body></html>')
    evil = '<img src=x onerror="window.__pwned=1">'
    person = {"person_id": "p-1", "name": "Marlow", "status": "active", "days": 3, "clusters": 1, "belongings": 1,
              "image_ref": None, "facts": [], "role": "other", "categories": [], "open_question": None}
    crops = [{"crop_id": f"c{i}", "camera": "cam0", "at": "2026-12-20T10:00:00+00:00", "image_ref": f"thumb:{THUMB}",
              "face_vector": True} for i in range(2)]
    posted: list = []
    answers = [(200, {"ok": True, "pictures_deleted": 2, "face_vectors_deleted": 1, "pictures_kept_shared": 0}),
               (200, {"ok": False, "error": "picture_files_not_deleted:no_confirmation:TimeoutError"}),
               (504, {"detail": "saved_pictures_delete_no_answer_yet"}),
               (200, {"ok": True, "crops_deleted": 3, "pictures_deleted": 4, "face_vectors_deleted": 2,
                      "pictures_kept_shared": 0}),
               (200, {"ok": True, "pictures_deleted": 1, "face_vectors_deleted": 0, "pictures_kept_shared": 0})]

    def handle(route):
        url, js = route.request.url.split("hub.test")[1], None
        if url == "/home":
            return route.fulfill(body=page_html, content_type="text/html")
        if url.startswith("/static/js/"):
            return route.fulfill(body=(HUB_ROOT / url.lstrip("/")).read_text(), content_type="application/javascript")
        if route.request.method == "POST":
            assert route.request.headers.get("x-requested-with") == "orion-hub"
            posted.append(json.loads(route.request.post_data))
            status, body = answers[len(posted) - 1]
            return route.fulfill(status=status, body=json.dumps(body), content_type="application/json")
        counts = {"crops": 2, "pictures": 4, "face_vectors": 2, "individuals": 1}
        if url == "/api/people":
            js = {"ok": True, "people": [person]}
        elif url.startswith("/api/saved-pictures/count"):
            js = {"ok": True, "counts": {"crops": 1, "pictures": 2, "face_vectors": 1, "individuals": 0} if "scope=crop" in url else counts}
        elif url.startswith("/api/saved-pictures/unnamed"):
            js = {"ok": True, "cameras": [{"camera": "carbon", "people": 1, "unsorted": 3}], "next": None,
                  "people": [{"individual_id": "u1", "camera": "carbon", "visits": 2, "last_seen_at": None, "image_ref": None}]}
        elif url.startswith("/api/saved-pictures?"):
            js = {"ok": True, "counts": counts, "crops": crops, "next": None,
                  "belongings": [{"individual_id": "bike", "kind": "bicycle", "label": evil, "camera": "cam0"}] if "scope=person" in url else []}
        if js is None:
            return route.fulfill(status=404, body="")
        return route.fulfill(body=json.dumps(js), content_type="application/json")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 360, "height": 800})
        errors: list = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/home")
        card = '[data-person-id="p-1"]'
        page.click(f'{card} [data-saved-action="toggle"]')
        page.wait_for_selector(f'{card} [data-crop-id="c0"]')
        assert "Saved: 4 picture files and 2 face vectors." in page.inner_text(card)
        assert "not deleted with them: <img src=x" in page.inner_text(card) and page.evaluate("window.__pwned") is None

        # One picture: the count and the warning first, Keep sends nothing.
        tile = f'{card} [data-crop-id="c0"]'
        page.click(f'{tile} [data-saved-action="delete"]')
        page.wait_for_selector(f'{tile} [data-saved-action="confirm"]')
        assert "2 picture files and 1 face vector" in page.inner_text(tile) and "cannot be undone" in page.inner_text(tile)
        page.click(f'{tile} [data-saved-action="keep"]')
        assert posted == []
        page.click(f'{tile} [data-saved-action="delete"]')
        page.click(f'{tile} [data-saved-action="confirm"]')
        page.wait_for_function("document.querySelector('[data-crop-id=c0]').innerText.includes('Deleted:')")
        assert page.locator(f"{tile} img").count() == 0

        # Everything: two failures in a row, neither says it is deleted; the pictures stay on screen.
        everything = f'{card} [data-saved-all]'
        for words in ("Not finished", "No answer yet"):
            page.click(f'{everything} [data-saved-action="delete"]')
            page.click(f'{everything} [data-saved-action="confirm"]')
            page.wait_for_function("w => document.querySelector('[data-saved-all]').innerText.includes(w)", arg=words)
            assert "Deleted:" not in page.inner_text(everything)
            assert page.locator(f'{card} [data-crop-id]').count() == 2
        # A poll must not wipe the open list.
        page.evaluate("document.activeElement.blur()")
        page.click(f'{everything} [data-saved-action="delete"]')
        page.click(f'{everything} [data-saved-action="confirm"]')
        page.wait_for_function("document.querySelector('[data-saved-all]').innerText.includes('Deleted: 4 picture files')")
        assert "That is 1 more sighting than the count you saw." in page.inner_text(everything)     # 3 went, 2 were counted
        assert page.locator(f'{card} [data-crop-id]').count() == 0
        assert "Nothing is saved of Marlow." in page.inner_text(card)

        # Someone nobody named.
        page.click('[data-saved-action="unnamed"]')
        # Old pictures that name nobody: to delete one at a time, never all at once.
        page.click('[data-unsorted="carbon"] [data-saved-action="toggle"]')
        page.wait_for_selector('[data-unsorted="carbon"] [data-crop-id="c0"]')
        assert "3 older pictures" in page.inner_text('[data-unsorted="carbon"]')
        assert page.locator('[data-unsorted="carbon"] [data-saved-all]').count() == 0
        page.click('[data-individual-id="u1"] [data-saved-action="toggle"]')
        page.click('[data-individual-id="u1"] [data-saved-all] [data-saved-action="delete"]')
        page.click('[data-individual-id="u1"] [data-saved-all] [data-saved-action="confirm"]')
        page.wait_for_function("document.querySelector('[data-individual-id=u1] [data-saved-all]').innerText.includes('Deleted:')")
        assert page.evaluate("document.documentElement.scrollWidth") <= 361
        browser.close()
    assert posted == [{"scope": "crop", "id": "c0"}] + [{"scope": "person", "id": "p-1"}] * 3 + [{"scope": "individual", "id": "u1"}]
    assert errors == []
