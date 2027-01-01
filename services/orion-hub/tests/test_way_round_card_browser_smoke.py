"""Browser smoke for "What came back" on the Hub home: the REAL index.html, hub-home.js, way-round.js and CSS, with the answer built by the
real page (orion/way_round/trips.py). Juniper uses Firefox on the laptop and Safari on her phone, so it runs in Firefox (wide) and WebKit
(390 px). Every sentence is invented.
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

from orion.way_round import trips as T  # noqa: E402

NOW = datetime(2026, 12, 31, 18, 0, tzinfo=timezone.utc)
TEA = "prior:tea"
BAD = "Tea cools <img src=x onerror=\"window.hacked=1\"> " + "in a long word " * 8 + "x" * 90


def _body(any_trip: bool) -> dict:
    at = [(NOW - timedelta(hours=h)).isoformat() for h in range(9)]
    bets = [{"run_id": f"r{i}", "prior_ids": ["tea"], "why": BAD, "expected_op": ">", "expected_a": 5.0, "expected_b": None, "observed": 3.0, "settled_at": at[i + 5]}
            for i in range(3)]
    answers = [{"answer_id": f"m{i}", "source_ref": f"curiosity_finding_bet:r{i}", "about_ref": TEA, "run_id": f"run{i}", "shown_count": 1, "answer": word,
                "reason": BAD if word == "change" else "", "pursue": False, "pursuit_id": None, "pursue_refused": None, "answered_at": at[i + 1]}
               for i, word in enumerate(("change", "not_answered"))]
    rows = {"bets": bets, "answers": answers, "asked_acts": [{"source_ref": "act:secret-act", "asked_at": at[8]}],
            "beliefs": [{"node_key": TEA, "words": "Tea cools slowly."}],
            "changes": [{"change_id": "c", "node_key": TEA, "kind": "words", "old_words": BAD, "new_words": "Tea cools slowly.", "new_status": "open", "made_by": "run",
                         "run_id": "run0", "reason": None}]} if any_trip else {}
    told, total = T.trips(rows, now=NOW)
    return {"ok": True, "enabled": True, **T.page(told, total, rows, set())}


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
        if path == "/api/way-round":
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


def test_each_trip_in_order_as_text_with_nothing_to_press(opened):
    from playwright.sync_api import expect

    page, api, go, name = opened
    go()
    tile = page.locator('[data-hub-tile="round"]')
    expect(tile.locator("[data-hub-tile-count]")).to_have_text("4")
    tile.click()
    card = page.locator("#roundCard")
    expect(card).to_be_visible()
    assert not page.locator("#wantsCard").is_visible() and not page.locator("#shownCard").is_visible()
    trips = page.locator("[data-round-id]")
    whole = trips.nth(0).inner_text()
    order = [whole.index(t) for t in ("What happened", "Where it went", "The answer", "Going after it", "What changed", "Where it stopped")]
    assert order == sorted(order)
    for words in ("Tea cools <img", "Change.", 'Now: "Tea cools slowly."', "It went the whole way round"):
        expect(trips.nth(0)).to_contain_text(words)
    expect(trips.nth(1)).to_contain_text("No answer, shown once.")
    expect(trips.nth(2)).to_contain_text("It was not asked about")
    expect(trips.nth(3)).to_contain_text("It was asked if a past act was worth doing. Nothing more about it is shown here.")
    assert "secret-act" not in page.content()
    assert page.evaluate("window.hacked") is None and card.locator("img").count() == 0
    assert card.locator("button, a, input, select, textarea, form").count() == 0
    # every trip has the same colors: none of them means good or bad
    assert page.evaluate("new Set([...document.querySelectorAll('[data-round-id]')].map(c => c.className)).size") == 1
    # nothing runs out of its box, and the page does not scroll sideways
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")
    assert page.evaluate("[...document.querySelectorAll('[data-round-id]')].every(c => c.scrollWidth <= c.clientWidth + 1)")
    if folder := os.getenv("WAY_ROUND_SHOTS"):              # only when asked
        page.locator("#hubDecks").screenshot(path=str(Path(folder) / f"{name}.png"))


def test_nothing_came_back_switched_off_and_unreadable_are_three_different_things(opened):
    from playwright.sync_api import expect

    page, api, go, _ = opened
    tile = page.locator('[data-hub-tile="round"]')
    api.answer = {"ok": True, "enabled": False}
    go()
    expect(tile).to_be_hidden()
    api.answer = None  # one failed poll on the same page does not switch it on
    page.evaluate("OrionWayRound.mount(document, async (...a) => (window.n = (window.n || 0) + 1) > 1 ? fetch(...a) : new Response('{\"ok\": true, \"enabled\": false}')).refresh()")
    page.wait_for_timeout(300)
    expect(tile).to_be_hidden()
    api.answer = _body(False)
    go()
    expect(tile).to_be_visible()
    expect(page.locator("#roundStatus")).to_have_text("Nothing has come back in the last 30 days, so nothing has gone round yet.")
    for api.answer, api.status in (({"detail": "way_round_unreadable"}, 503), (None, 502)):
        go()
        expect(tile).to_be_visible()
        expect(page.locator("#roundStatus")).to_have_text("Could not load what came back.")
        assert tile.locator("[data-hub-tile-count]").inner_text() == "–"
