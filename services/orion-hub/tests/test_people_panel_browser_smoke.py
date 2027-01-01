"""Browser smoke for the "People Orion knows" panel (2026-10-22).

The REAL panel markup (cut out of templates/index.html by its id) and the REAL
static/js/people.js in Chromium, with the Hub API intercepted (no Hub process).
Covers adding a fact, removing one, "Not a person", inert database text, and 360 px.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
JS = HUB_ROOT / "static" / "js" / "people.js"
THUMB = "ab" * 32


def _panel_html() -> str:
    import re

    html = (HUB_ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    m = re.search(r'(<div id="peopleCard".*?<div id="peopleList"[^>]*></div>\s*</div>)', html, re.S)
    assert m, "panel markup not found in index.html"
    return m.group(1)


def test_people_panel_browser_smoke() -> None:
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    page_html = f"<!doctype html><html><body>{_panel_html()}<script src=\"/static/js/people.js\"></script></body></html>"
    script = JS.read_text(encoding="utf-8")
    state = {"facts": [{"fact_id": "f1", "category": "relationship", "label": "Relationship",
                        "value": "<img src=x onerror=\"window.__pwned=1\">"}], "status": "active"}
    posted: list = []

    def people():
        return [{"person_id": "p-sam", "name": "Sam", "status": state["status"], "days": 3, "clusters": 2,
                 "belongings": 0, "image_ref": f"thumb:{THUMB}", "facts": state["facts"], "role": "other",
                 "categories": [{"key": "relationship", "label": "Relationship"}, {"key": "age", "label": "Age"}],
                 "open_question": {"ask_id": "a1", "question": "What pronouns should I use for Sam?"}}]

    def handle(route):
        url = route.request.url
        if url.endswith("/home"):
            return route.fulfill(body=page_html, content_type="text/html")
        if url.endswith("/static/js/people.js"):
            return route.fulfill(body=script, content_type="application/javascript")
        if url.endswith("/api/people") and route.request.method == "GET":
            return route.fulfill(body=json.dumps({"ok": True, "people": people()}), content_type="application/json")
        if route.request.method == "POST":
            body = json.loads(route.request.post_data or "{}")
            if body.get("value") == "server down":
                return route.fulfill(status=503, body=json.dumps({"detail": "ask_store_unavailable"}),
                                     content_type="application/json")
            posted.append((url.split("hub.test")[1], body))
            if url.endswith("/facts"):
                state["facts"] = state["facts"] + [{"fact_id": "f2", "category": body["category"], "label": "Age",
                                                    "value": body["value"]}]
            elif url.endswith("/remove"):
                state["facts"] = [f for f in state["facts"] if f["fact_id"] != "f1"]
            elif url.endswith("/status"):
                state["status"] = body["status"]
            return route.fulfill(body=json.dumps({"ok": True}), content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/home")
        page.wait_for_selector('[data-person-id="p-sam"]')
        assert page.inner_text("#peopleStatus") == "Orion knows 1 person by name."
        card = page.inner_text('[data-person-id="p-sam"]')
        assert "Seen on camera on 3 days" in card and "Orion is asking: What pronouns should I use for Sam?" in card
        assert "<img src=x" in card and page.evaluate("window.__pwned") is None   # database text is inert
        # A failed save says so and keeps what she typed.
        page.fill('[data-person-id="p-sam"] [data-person-field="value"]', "server down")
        page.click('[data-person-id="p-sam"] [data-person-action="add-fact"]')
        page.wait_for_function("document.getElementById('peopleStatus').innerText.includes('did not save')")
        assert page.input_value('[data-person-id="p-sam"] [data-person-field="value"]') == "server down"
        posted.clear()
        page.select_option('[data-person-id="p-sam"] [data-person-field="category"]', "age")
        page.fill('[data-person-id="p-sam"] [data-person-field="value"]', "about ten")
        page.click('[data-person-id="p-sam"] [data-person-action="add-fact"]')
        page.wait_for_function("document.querySelector('[data-person-id=\"p-sam\"]').innerText.includes('Age: about ten')")
        page.click('[data-person-id="p-sam"] [aria-label^="Remove Relationship"]')
        page.wait_for_function("!document.querySelector('[data-person-id=\"p-sam\"]').innerText.includes('Relationship:')")
        page.click('[data-person-id="p-sam"] [data-person-action="status"]')
        page.wait_for_function("document.querySelector('[data-person-id=\"p-sam\"]').innerText.includes('This is a person')")
        assert page.inner_text("#peopleStatus") == "Orion does not know anyone by name yet."
        page.set_viewport_size({"width": 360, "height": 800})
        card_box = page.locator('[data-person-id="p-sam"]').bounding_box()
        assert card_box["x"] + card_box["width"] <= 360 + 1
        browser.close()
    assert posted == [("/api/people/p-sam/facts", {"category": "age", "value": "about ten"}),
                      ("/api/people/p-sam/facts/f1/remove", {}),
                      ("/api/people/p-sam/status", {"status": "not_a_person"})]
    assert errors == []


def test_same_person_join_browser_smoke() -> None:
    """2026-10-29: "Same person as..." joins a first name to a full name; the joined
    name leaves the list and shows as "Also called" on the person kept."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    page_html = f"<!doctype html><html><body>{_panel_html()}<script src=\"/static/js/people.js\"></script></body></html>"
    script = JS.read_text(encoding="utf-8")
    merged: dict = {}
    posted: list = []

    def people():
        out = []
        for pid, name in (("p-full", "Sam Lee"), ("p-first", "Sam")):
            if pid in merged:
                continue
            out.append({"person_id": pid, "name": name, "role": "other", "categories": [], "status": "active", "days": 1, "clusters": 1,
                        "belongings": 0, "image_ref": None, "facts": [], "open_question": None,
                        "also_called": [{"person_id": "p-first", "name": "Sam"}]
                        if pid == "p-full" and "p-first" in merged else []})
        return out

    def handle(route):
        url = route.request.url
        if url.endswith("/home"):
            return route.fulfill(body=page_html, content_type="text/html")
        if url.endswith("/static/js/people.js"):
            return route.fulfill(body=script, content_type="application/javascript")
        if url.endswith("/api/people") and route.request.method == "GET":
            return route.fulfill(body=json.dumps({"ok": True, "people": people()}),
                                 content_type="application/json")
        if route.request.method == "POST" and url.endswith("/same-as"):
            body = json.loads(route.request.post_data or "{}")
            posted.append((url.split("hub.test")[1], body))
            if body["into"] is None:
                merged.pop(url.split("/")[-2], None)
            else:
                merged[url.split("/")[-2]] = body["into"]
            return route.fulfill(body=json.dumps({"ok": True}), content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.set_viewport_size({"width": 360, "height": 800})
        page.goto("http://hub.test/home")
        page.wait_for_selector('[data-person-id="p-first"]')
        first = '[data-person-id="p-first"]'
        # Join with nothing chosen does nothing.
        page.click(f'{first} [data-person-action="same-as"]')
        assert posted == []
        opts = page.locator(f'{first} [data-person-field="same-as"] option').all_inner_texts()
        assert opts == ["Same person as... (joins Sam into them)", "Sam Lee"]
        box = page.locator(f'{first} [data-person-field="same-as"]').bounding_box()
        assert box["x"] + box["width"] <= 360 + 1
        page.select_option(f'{first} [data-person-field="same-as"]', "p-full")
        page.click(f'{first} [data-person-action="same-as"]')
        page.wait_for_selector(first, state="detached")
        assert "Also called Sam" in page.inner_text('[data-person-id="p-full"]')
        assert page.inner_text("#peopleStatus") == "Orion knows 1 person by name."
        # Undo: the joined name is its own person again.
        page.click('[data-person-id="p-full"] [data-person-action="split"]')
        page.wait_for_selector(first)
        assert "Also called" not in page.inner_text('[data-person-id="p-full"]')
        browser.close()
    assert posted == [("/api/people/p-first/same-as", {"into": "p-full"}),
                      ("/api/people/p-first/same-as", {"into": None})]
    assert errors == []


def test_orion_took_a_join_apart_browser_smoke() -> None:
    """Review of PR #6116, 7: Juniper reads it on the card, with the reason, and a refused join says why."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    page_html = f"<!doctype html><html><body>{_panel_html()}<script src=\"/static/js/people.js\"></script></body></html>"
    script, posted, read = JS.read_text(encoding="utf-8"), [], []
    note = {"person_id": "p-b", "name": "Bram", "other": "Sam", "because": "two <b>voices</b>", "facts": ["Age: ten"], "facts_known": True}

    def handle(route):
        url = route.request.url
        if url.endswith("/home"):
            return route.fulfill(body=page_html, content_type="text/html")
        if url.endswith("/static/js/people.js"):
            return route.fulfill(body=script, content_type="application/javascript")
        if url.endswith("/api/people"):
            people = [{"person_id": pid, "name": name, "role": "other", "categories": [], "status": "active", "days": 1, "facts": [], "also_called": [],
                       "orion_says_two": [] if read or pid == "p-c" else [note]} for pid, name in (("p-a", "Sam"), ("p-b", "Bram"), ("p-c", "Cleo"))]
            return route.fulfill(body=json.dumps({"ok": True, "people": people}), content_type="application/json")
        body = json.loads(route.request.post_data or "{}")
        posted.append((url.split("hub.test")[1], body))
        if body["into"]:
            return route.fulfill(status=409, body=json.dumps({"detail": {"code": "orion_said_two_people", "because": "two voices"}}), content_type="application/json")
        read.append(1)
        return route.fulfill(body=json.dumps({"ok": True}), content_type="application/json")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("http://hub.test/**", handle)
        page.set_viewport_size({"width": 360, "height": 800})
        page.goto("http://hub.test/home")
        page.wait_for_selector("[data-orion-says-two]")
        assert page.locator("[data-orion-says-two]").count() == 2
        text = page.inner_text('[data-person-id="p-a"] [data-orion-says-two]')
        assert 'Orion says they are two people: "two <b>voices</b>"' in text and "Age: ten" in text
        page.select_option('[data-person-id="p-b"] [data-person-field="same-as"]', "p-a")
        page.click('[data-person-id="p-b"] [data-person-action="same-as"]')
        page.wait_for_function("document.getElementById('peopleStatus').textContent.startsWith('Not joined. Orion says')")
        page.click('[data-person-id="p-a"] [data-person-action="two-read"]')
        page.wait_for_selector("[data-orion-says-two]", state="detached")
        browser.close()
    assert posted == [("/api/people/p-b/same-as", {"into": "p-a"}), ("/api/people/p-b/same-as", {"into": None})]


def test_animal_card_browser_smoke() -> None:
    """2026-12-17: an animal's card has its own words and menu, no "Not a person" button, and is
    never offered to be joined to a person."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    page_html = f"<!doctype html><html><body>{_panel_html()}<script src=\"/static/js/people.js\"></script></body></html>"
    base = {"status": "active", "clusters": 0, "belongings": 0, "image_ref": None, "facts": [], "open_question": None,
            "also_called": [], "last_seen_at": None}
    people = [
        {**base, "person_id": "p-sam", "name": "Sam", "role": "other", "days": 3,
         "categories": [{"key": "relationship", "label": "Relationship"}]},
        {**base, "person_id": "r-dog", "name": "Biscuit", "role": "animal", "days": 2,
         "categories": [{"key": "animal_kind", "label": "Animal kind"}],
         "also_called": [{"person_id": "r-old", "name": "Rusty"}]},
        {**base, "person_id": "r-cat", "name": "Miso", "role": "animal", "days": 0, "categories": []}]

    def handle(route):
        url = route.request.url
        if url.endswith("/home"):
            return route.fulfill(body=page_html, content_type="text/html")
        if url.endswith("/static/js/people.js"):
            return route.fulfill(body=JS.read_text(encoding="utf-8"), content_type="application/javascript")
        return route.fulfill(body=json.dumps({"ok": True, "people": people}), content_type="application/json")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/home")
        dog = '[data-person-id="r-dog"]'
        page.wait_for_selector(dog)
        assert page.inner_text("#peopleStatus") == "Orion knows 1 person and 2 animals by name."
        text = page.inner_text(dog)
        assert "You named this animal on camera on 2 days" in text and "Also called Rusty" in text
        assert "No camera sighting you confirmed" in page.inner_text('[data-person-id="r-cat"]')
        assert "Not a person" not in text and page.locator(f'{dog} [data-person-action="status"]').count() == 0
        assert page.locator('[data-person-id="p-sam"] [data-person-action="status"]').count() == 1
        options = lambda card, field: page.locator(  # noqa: E731
            f'[data-person-id="{card}"] [data-person-field="{field}"] option').all_inner_texts()
        assert options("r-dog", "category") == ["Animal kind"] and options("p-sam", "category") == ["Relationship"]
        assert options("r-dog", "same-as") == ["Same animal as... (joins Biscuit into them)", "Miso"]
        assert options("p-sam", "same-as") == []            # the only others are animals
        browser.close()
    assert errors == []
