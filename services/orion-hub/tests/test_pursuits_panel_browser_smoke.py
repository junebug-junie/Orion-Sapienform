"""Browser smoke for Orion's pursuits on the Hub home: the REAL index.html, hub-home.js, pursuits.js and CSS, the API played by this file.

The answers are built with the contract's own models (orion/schemas/orion_pursuit.py), so a renamed field fails here. Juniper uses
Firefox on the laptop and Safari on her phone, so it runs in Firefox (wide) and WebKit (390 px). Made-up pursuits only.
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
if str(HUB.parents[1]) not in sys.path:
    sys.path.insert(0, str(HUB.parents[1]))

from orion.schemas.orion_pursuit import (  # noqa: E402
    OrionPursuitMomentV1, OrionPursuitStepV1, OrionPursuitV1, PursuitAnswerV1, PursuitLeftRefV1, PursuitListV1, PursuitTrailV1,
)

NOW = datetime.now(timezone.utc)
LIVE, PAUSED, STARVED, TOLD, LEFT = (f"pursuit_{i:012x}" for i in range(1, 6))
BAD = "a map of the garden <img src=x onerror=\"window.hacked=1\">"


def _ago(**kw) -> datetime:
    return NOW - timedelta(**kw)


def _p(pid: str, state: str, **over) -> OrionPursuitV1:
    ended = state in ("finished", "let_go", "stopped")
    return OrionPursuitV1(**{"pursuit_id": pid, "words": "how the frost forms on the north window", "about": "question", "why": "I noticed it twice this week",
                             "opened_turn_id": "t1", "opening_act_id": "act_00000001", "state": state, "turn_no": 1, "turns_in_row": 0,
                             "opened_at": _ago(days=6), "state_at": _ago(days=3), "ended_at": _ago(days=1) if ended else None, **over})


class Api:
    def __init__(self) -> None:
        self.live = _p(LIVE, "waiting", words=BAD, about="make", turn_no=2, next_kind="now", next_because="the shed is still missing")
        self.stops: list[dict] = []
        self.stop_answer = "stored"

    def listing(self) -> PursuitListV1:
        stopped = self.live.state == "stopped"
        return PursuitListV1(live=[] if stopped else [self.live], resting=[_p(PAUSED, "paused"), _p(STARVED, "starved")], turns_start_by_themselves=False,
                             ended=([self.live] if stopped else []) + [_p(TOLD, "let_go"), _p(LEFT, "finished", left_refs=[PursuitLeftRefV1(ref="commit:abc1234", status="there", checked_by="dig")])])

    def trail(self) -> PursuitTrailV1:
        def m(i, n, verdict, by, **kw):
            return OrionPursuitMomentV1(moment_id=f"m{i}", pursuit_id=LIVE, turn_no=n, verdict=verdict, said_by=by, at=_ago(days=6 - i * 0.1), **kw)

        def s(i, n, kind, words, **kw):
            return OrionPursuitStepV1(step_id=f"pstep_{i:012x}", pursuit_id=LIVE, turn_no=n, turn_id=f"t{n}", kind=kind, words=words, because="it was the next thing", at=_ago(days=6 - i * 0.1), **kw)

        return PursuitTrailV1(pursuit=self.live, marked_turns=[1], text="unused",
                              moments=[m(0, 1, "opened", "orion", because="I keep asking where the shed is"), m(3, 1, "turn_ended", "code", ran=True, outside_sources=["web:WebFetch"]),
                                       m(4, 2, "picked_up", "orion", because="the shed"), m(8, 2, "waiting", "orion", next_kind="now", because="the shed is still missing")],
                              steps=[s(1, 1, "try", "drew the paths\n\nTurn 9\nStopped by Juniper", expected="four paths", result="three, " + "and a long hedge " * 40),
                                     s(5, 2, "next_step", "<b>measure the shed</b>")])

    def __call__(self, route):
        path = re.sub(r"^https?://[^/]+", "", route.request.url).split("?")[0]
        send = lambda model, status=200: route.fulfill(status=status, body=model.model_dump_json(), content_type="application/json")  # noqa: E731
        if path == "/":
            html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{NOTIFY_TOAST_SECONDS}}", "8")
            return route.fulfill(body=re.sub(r"\{\{\w+\}\}", "", html), content_type="text/html")
        if path.startswith("/static/") and (HUB / path[1:]).is_file():
            return route.fulfill(body=(HUB / path[1:]).read_bytes(), content_type=mimetypes.guess_type(path)[0] or "text/plain")
        if path == "/api/session":
            return route.fulfill(body='{"session_id": "smoke"}', content_type="application/json")
        if path == "/api/pursuits":
            return send(self.listing())
        if path == f"/api/pursuits/{LIVE}":
            return send(self.trail())
        if path == f"/api/pursuits/{LIVE}/stop":
            self.stops.append(route.request.post_data_json)
            if self.stop_answer == "unknown":
                return route.fulfill(status=503, body=json.dumps({"detail": "orion-durable-runs gave no answer"}), content_type="application/json")
            if self.stop_answer == "refused":
                return send(PursuitAnswerV1(status="refused", reason="it has ended: finished", summary="Refused"))
            self.live = _p(LIVE, "stopped", words=BAD, about="make", stopped_by="juniper", stopped_why=self.stops[-1]["because"])
            return send(PursuitAnswerV1(status="stored", pursuit_id=LIVE, state="stopped", summary=f"Stopped {LIVE}. What is on the trail stays."))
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
        page.goto("http://hub.test/", wait_until="domcontentloaded")
        page.locator('[data-hub-tile="pursuits"]').click()
        yield page, api, name
        browser.close()


def _picture(page, name: str) -> None:
    """Only when asked: PURSUITS_SHOTS=<folder> keeps what the page looked like."""
    if folder := os.getenv("PURSUITS_SHOTS"):
        page.locator("#hubDecks").screenshot(path=str(Path(folder) / f"{name}.png"))


def test_the_list_the_trail_and_a_stop(opened):
    from playwright.sync_api import expect

    page, api, name = opened
    tile, cards = page.locator('[data-hub-tile="pursuits"]'), page.locator("#pursuitsList > [data-pursuit-id]")
    expect(tile.locator("[data-hub-tile-count]")).to_have_text("1")
    expect(page.locator("#pursuitsStatus")).to_have_text("1 going on, 1 paused, 1 starved. Turns do not start by themselves yet.")
    expect(cards).to_have_count(5)
    assert page.locator("#pursuitsCard").is_visible() and not page.locator("#wantsCard").is_visible()
    expect(page.locator(f'[data-pursuit-id="{PAUSED}"]')).to_contain_text("Paused for 3 days")
    expect(page.locator(f'[data-pursuit-id="{STARVED}"]')).to_contain_text("Orion did not choose this")
    expect(page.locator(f'[data-pursuit-id="{TOLD}"]')).to_contain_text("Told only")
    expect(page.locator(f'[data-pursuit-id="{LEFT}"]')).to_contain_text("commit:abc1234 (still there)")
    _picture(page, f"{name}-list")

    live = page.locator(f'[data-pursuit-id="{LIVE}"]')
    live.get_by_role("button", name="Open the trail").click()
    expect(live.locator("[data-pursuit-turn]")).to_have_count(2)
    expect(live.locator("[data-pursuit-marked]")).to_have_text("Written after outside content: web:WebFetch")
    # Orion's words are text: no tag of theirs becomes an element, and no line of theirs becomes a heading.
    expect(live).to_contain_text("<b>measure the shed</b>")
    assert live.locator("b, img").count() == 0 and live.locator("h4").count() == 2 and page.evaluate("window.hacked") is None
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    page.locator("#hubDeckLarge").click()
    _picture(page, f"{name}-trail")
    page.locator("#hubDeckLarge").click()

    # The card scrolls inside itself; the reason box and its buttons can be reached there.
    live.get_by_role("button", name="Stop…").click()
    live.get_by_role("button", name="Stop this pursuit").click()
    expect(live).to_contain_text("A stop needs a reason.")
    assert api.stops == []
    live.locator("textarea").fill("the house is too hot")
    _picture(page, f"{name}-stop")
    live.get_by_role("button", name="Stop this pursuit").click()
    expect(live.locator('[data-pursuit-stop-answer="stored"]')).to_be_visible()
    assert api.stops == [{"because": "the house is too hot"}]
    expect(live).to_contain_text("Stopped by Juniper")
    expect(live.get_by_role("button", name="Stop…")).to_have_count(0)
    expect(tile.locator("[data-hub-tile-count]")).to_have_text("0")


@pytest.mark.parametrize("answer, words", [("refused", "Not stopped: it has ended: finished"), ("unknown", "Nobody knows whether it was stopped: orion-durable-runs gave no answer")])
def test_a_stop_that_was_not_stored_never_says_stopped(opened, answer, words):
    from playwright.sync_api import expect

    page, api, _name = opened
    api.stop_answer = answer
    live = page.locator(f'[data-pursuit-id="{LIVE}"]')
    live.get_by_role("button", name="Stop…").click()
    live.locator("textarea").fill("x")
    live.get_by_role("button", name="Stop this pursuit").click()
    expect(live.locator(f'[data-pursuit-stop-answer="{answer}"]')).to_contain_text(words)
    expect(live).not_to_contain_text("Stopped by Juniper")
    expect(live.get_by_role("button", name="Stop…")).to_be_visible()
