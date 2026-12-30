"""Browser smoke for "Tests on Orion's mind" on the Hub home: the REAL index.html, hub-home.js, self-tests.js and CSS, with the answer built by
the real card_body (orion/self_tests/card.py). Firefox wide and WebKit at phone width, as Juniper uses them. Made-up words only.
"""
from __future__ import annotations

import json
import mimetypes
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
for p in (str(HUB.parents[1]), str(HUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.self_tests.card import card_body  # noqa: E402

T = datetime(2026, 12, 29, 9, 30, tzinfo=timezone.utc)
BAD = 'made-up hunch <img src=x onerror="window.hacked=1"> ' + "and a long word " * 6


def _body(**kw) -> dict:
    row = {"test_id": "feed-1", "losses": 2, "expects": "down", "because": BAD, "added_by": "orion", "size_sd": 0.35, "needs": [], "few": False, "yes_at": None, "started_at": None, "ends_at": None,
           "ended_at": None, "stopped_by": None, "words": None}
    return card_body([{**row, **kw}])


class Api:
    def __init__(self) -> None:
        self.answer, self.status, self.asked, self.sent, self.post_status = _body(), 200, 0, [], 200

    def __call__(self, route):
        path = re.sub(r"^https?://[^/]+", "", route.request.url)
        path, query = (path.split("?") + [""])[:2]
        if path == "/":
            html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{NOTIFY_TOAST_SECONDS}}", "8")
            return route.fulfill(body=re.sub(r"\{\{\w+\}\}", "", html), content_type="text/html")
        if path.startswith("/static/") and (HUB / path[1:]).is_file():
            return route.fulfill(body=(HUB / path[1:]).read_bytes(), content_type=mimetypes.guess_type(path)[0] or "text/plain")
        if path == "/api/session":
            return route.fulfill(body='{"session_id": "smoke"}', content_type="application/json")
        if path == "/api/self-tests":
            self.asked += 1
            return route.fulfill(status=self.status, body=json.dumps(self.answer), content_type="application/json")
        if path.startswith("/api/self-tests/"):
            assert route.request.method == "POST"
            self.sent.append(path + ("?" + query if query else ""))
            if self.post_status == 200:
                self.answer = _body(yes_at=T) if path.endswith("/yes") else _body(ended_at=T, stopped_by="juniper")
            return route.fulfill(status=self.post_status, body='{"ok": true}', content_type="application/json")
        return route.fulfill(status=503, body="{}", content_type="application/json")


@pytest.fixture(params=[("firefox", 1280), ("webkit", 390)], ids=["firefox-wide", "webkit-phone"])
def opened(request):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error, sync_playwright

    name, width = request.param
    with sync_playwright() as p:
        try:
            browser = getattr(p, name).launch()
        except Error as exc:
            pytest.skip(f"{name} cannot start here, so this was NOT run: {' '.join(str(exc).split())[:300]}")
        page = browser.new_page(viewport={"width": width, "height": 1000})
        api = Api()
        page.route_web_socket("**/ws", lambda ws: None)
        page.route(re.compile(r"^(?!http://hub\.test).*"), lambda r: r.continue_() if "cdn.tailwindcss.com" in r.request.url else r.fulfill(status=204, body=""))
        page.route("http://hub.test/**", api)

        def go():
            before = api.asked
            page.goto("http://hub.test/", wait_until="domcontentloaded")
            for _ in range(100):
                if api.asked > before:
                    break
                page.wait_for_timeout(50)
            page.wait_for_timeout(300)

        yield page, api, go
        browser.close()


def test_a_yes_and_a_stop_ask_once_more_and_then_say_what_is_stored(opened):
    from playwright.sync_api import expect

    page, api, go = opened
    go()
    tile = page.locator('[data-hub-tile="selftests"]')
    expect(tile.locator("[data-hub-tile-count]")).to_have_text("1")
    tile.click()
    card = page.locator('[data-self-test-id="feed-1"]')
    # Beside her yes: what it holds back and for how long, and Orion's number.
    for words in ("Your yes also holds something back for eight weeks", "still asked in their own runs", "0.35 of the usual spread", "Orion's hunch", "made-up hunch <img", "Needs your yes", "2 of every 8", "new ideas go down"):
        expect(card).to_contain_text(words)
    card.get_by_role("button", name="Yes, start this test").click()
    assert api.sent == [], "one press sends nothing"
    card.get_by_role("button", name="Back").click()
    card.get_by_role("button", name="Yes, start this test").click()
    card.get_by_role("button", name="Yes, start it").click()
    expect(card).to_contain_text("You said yes on 2026-12-29")
    assert api.sent == ["/api/self-tests/feed-1/yes?size=0.35"]     # with the number she saw
    api.post_status = 503
    card.get_by_role("button", name="Stop this test").click()
    card.get_by_role("button", name=re.compile("Yes, stop it")).click()
    expect(card).to_contain_text("Nobody knows whether it was stored")
    api.post_status = 200
    card.get_by_role("button", name="Stop this test").click()
    card.get_by_role("button", name=re.compile("Yes, stop it")).click()
    expect(card).to_contain_text("Stopped by you on 2026-12-29. There is no answer.")
    assert card.locator("button").count() == 0 and page.evaluate("window.hacked") is None and card.locator("img").count() == 0
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")


def test_a_test_that_lacks_something_says_what_and_offers_no_yes(opened):
    from playwright.sync_api import expect

    page, api, go = opened
    api.answer = _body(size_sd=None, needs=["Orion has not said yet how large a change counts."])
    go()
    page.locator('[data-hub-tile="selftests"]').click()
    card = page.locator('[data-self-test-id="feed-1"]')
    expect(card).to_contain_text("It cannot start yet. Orion has not said yet how large a change counts.")
    expect(card).to_contain_text("Not ready yet")
    assert card.get_by_role("button").all_inner_texts() == ["No"]


def test_running_ended_switched_off_and_unreadable(opened):
    from playwright.sync_api import expect

    page, api, go = opened
    tile, card = page.locator('[data-hub-tile="selftests"]'), page.locator('[data-self-test-id="feed-1"]')
    api.answer = _body(yes_at=T, started_at=T, ends_at=T)
    go()
    expect(card).to_contain_text("hidden until the end, from you too")
    expect(card).not_to_contain_text("Fewer runs")
    api.answer = _body(yes_at=T, started_at=T, ends_at=T, few=True)
    go()
    expect(card).to_contain_text("Fewer runs than expected are taking part.")
    api.answer = _body(ended_at=T, words=json.dumps(["MADE-UP ANSWER"]))
    go()
    expect(card).to_contain_text("MADE-UP ANSWER")
    api.answer, api.status = {"detail": "x"}, 503
    go()
    expect(tile).to_be_visible()
    expect(page.locator("#selfTestsStatus")).to_have_text("Could not load the tests.")
    api.answer, api.status = {"ok": True, "enabled": False}, 200
    go()
    expect(tile).to_be_hidden()
