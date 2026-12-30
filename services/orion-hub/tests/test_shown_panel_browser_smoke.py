"""Browser smoke for "What Orion is shown" on the Hub home: the REAL index.html, hub-home.js, shown.js and CSS, with the answer
built by the real card_body (scripts/shown_desk.py). Juniper uses Firefox on the laptop and Safari on her phone, so it runs in
Firefox (wide) and WebKit (390 px). Made-up choices only.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
for p in (str(HUB.parents[1]), str(HUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.curiosity import shown as S  # noqa: E402
from scripts.shown_desk import card_body  # noqa: E402

T = datetime(2026, 12, 29, 9, 30, tzinfo=timezone.utc)
ENDED = T + timedelta(hours=9)
BAD = "made-up reason <img src=x onerror=\"window.hacked=1\"> " + "and a long word " * 8


def _body(changed: bool) -> dict:
    rows = [{"choice_id": f"act:{i}", "setting": s, "level": lv, "why": why, "set_at": T + timedelta(hours=i),
             "until_at": {"off": S.end_of("2099-01-20"), "short": None}.get(lv) if s == "feed" else ENDED if why == "made-up end" else None}
            for i, (s, lv, why) in enumerate(
        [("feed", "short", "made-up first reason"), ("feed", "off", BAD), ("last_runs", "more", "made-up"), ("last_runs", "normal", None), ("previous_answer", "more", "made-up"),
         ("continue_note", "short", "made-up end")])]
    rows = rows if changed else []
    choices = S.choices_in_force(rows)
    return card_body(rows, choices, {"feed": S.what_happened_since([])})


class Api:
    def __init__(self) -> None:
        self.answer, self.status, self.asked = _body(True), 200, 0

    def __call__(self, route):
        path = re.sub(r"^https?://[^/]+", "", route.request.url).split("?")[0]
        if path == "/":
            html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{NOTIFY_TOAST_SECONDS}}", "8")
            return route.fulfill(body=re.sub(r"\{\{\w+\}\}", "", html), content_type="text/html")
        if path.startswith("/static/") and (HUB / path[1:]).is_file():
            return route.fulfill(body=(HUB / path[1:]).read_bytes(), content_type=mimetypes.guess_type(path)[0] or "text/plain")
        if path == "/api/session":
            return route.fulfill(body='{"session_id": "smoke"}', content_type="application/json")
        if path == "/api/shown":
            assert route.request.method == "GET"
            self.asked += 1
            if self.answer is None:                    # the network failed: no JSON at all
                return route.fulfill(status=502, body="<html>made-up bad gateway</html>", content_type="text/html")
            return route.fulfill(status=self.status, body=json.dumps(self.answer), content_type="application/json")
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

        yield page, api, go, name
        browser.close()


def test_the_choice_the_reason_since_when_and_past_changes_and_nothing_to_press(opened):
    from playwright.sync_api import expect

    page, api, go, name = opened
    go()
    tile = page.locator('[data-hub-tile="shown"]')
    expect(tile.locator("[data-hub-tile-count]")).to_have_text("2")
    tile.click()
    card = page.locator("#shownCard")
    expect(card).to_be_visible()
    assert not page.locator("#wantsCard").is_visible()
    feed = page.locator('[data-shown-id="feed"]')
    for words in ("The feed of what the other organs lived", "Off", "Since 2026-12-29 10:30 UTC", "made-up reason <img", "not read at the start of a run",
                  "no run has started with it yet"):
        expect(feed).to_contain_text(words)
    expect(feed).to_contain_text("Ends by itself at the end of 2099-01-20 in Denver (2099-01-21 00:00 there, 2099-01-21 07:00 UTC)")
    for words in ("Normal", "Short reached the end date Orion gave: the end of 2026-12-29 in Denver (", "Orion's reason for it: “made-up end”"):
        expect(page.locator('[data-shown-id="continue_note"]')).to_contain_text(words)
    expect(page.locator('[data-shown-id="last_runs"]')).to_contain_text("Normal")
    for words in ("Their earlier answer to the same question", "More", "what came of the run that wrote it"):
        expect(page.locator('[data-shown-id="previous_answer"]')).to_contain_text(words)
    assert page.locator("[data-shown-id]").nth(1).get_attribute("data-shown-id") == "feed"      # what is changed now comes first
    expect(page.locator('[data-shown-id="history"] li')).to_have_count(6)
    expect(page.locator('[data-shown-id="history"]')).to_contain_text("Off until the end of 2099-01-20 in Denver (2099-01-21 00:00 there, 2099-01-21 07:00 UTC)")
    expect(page.locator('[data-shown-id="always"]')).to_contain_text("Promises")
    assert page.evaluate("window.hacked") is None and card.locator("img").count() == 0
    assert card.locator("button, a, input, select, textarea, form").count() == 0
    expect(page.locator("#shownStatus")).to_contain_text("To change one, ask Orion.")
    # nothing runs out of its box, and the page does not scroll sideways
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")
    assert page.evaluate("[...document.querySelectorAll('[data-shown-id]')].every(c => c.scrollWidth <= c.clientWidth + 1)")
    if folder := os.getenv("SHOWN_SHOTS"):              # only when asked
        page.locator("#hubDecks").screenshot(path=str(Path(folder) / f"{name}.png"))


def test_nothing_changed_switched_off_and_unreadable_are_three_different_things(opened):
    from playwright.sync_api import expect

    page, api, go, _ = opened
    tile = page.locator('[data-hub-tile="shown"]')
    api.answer = {"ok": True, "enabled": False}
    go()
    expect(tile).to_be_hidden()
    api.answer = _body(False)
    go()
    expect(tile).to_be_visible()
    expect(page.locator("#shownStatus")).to_have_text("0 changed. Orion has not changed anything here.")
    for api.answer, api.status in (({"detail": "shown_choices_unreadable"}, 503), (None, 502)):
        go()
        expect(tile).to_be_visible()
        expect(page.locator("#shownStatus")).to_have_text("Could not load what Orion is shown.")
    assert "0" not in tile.locator("[data-hub-tile-count]").inner_text()
