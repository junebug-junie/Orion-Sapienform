"""Browser smoke for the sitting: the REAL templates/sitting.html and static/js/sitting.js, the API played by this file.

Juniper uses Firefox on the laptop and Safari on her phone, so it runs in Firefox (keyboard, wide) and WebKit (taps, 390 px).
A run goes: start, answer, undo, "No" and who it was, a failed save, leave and come back, the end.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
PIXEL = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")
GONE = "d" * 64
SETTLE = 350      # sitting.js SETTLE_MS, and a little


class Api:
    """The five routes, as scripts/sitting_routes.py answers them (tests/test_sitting_routes.py pins the real shapes)."""

    def __init__(self, n: int):
        self.cards = [{"check_id": f"{i:032x}", "camera": "Walkway", "when": "Saturday 19 December, 9:12 PM", "name": "Ana <b>x</b>",
                       "pictures": [f"thumb:{i * 10 + k:064x}" for k in range(1, 7)], "answered": False} for i in range(n)]
        self.posts: list[tuple[str, dict]] = []
        self.started = False
        self.last = None
        self.fail_next = False

    def progress(self) -> dict:
        return {"sitting_id": "s1", "total": len(self.cards), "answered": sum(c["answered"] for c in self.cards), "last_answered": self.last}

    def __call__(self, route):
        path = route.request.url.split("http://hub.test", 1)[1].split("?", 1)[0]
        send = lambda body, status=200: route.fulfill(status=status, body=json.dumps(body), content_type="application/json")  # noqa: E731
        if path == "/sitting":
            html = (HUB / "templates" / "sitting.html").read_text(encoding="utf-8").replace("{{HUB_UI_ASSET_VERSION}}", "t")
            return route.fulfill(body=html, content_type="text/html")
        if path == "/static/js/sitting.js":
            return route.fulfill(body=(HUB / path.lstrip("/")).read_bytes(), content_type="application/javascript")
        if path.startswith("/api/vision/crop-thumbs/"):
            return route.fulfill(status=404, body="") if path.endswith(GONE) else route.fulfill(body=PIXEL, content_type="image/gif")
        if path == "/api/sitting":
            if self.started and self.progress()["answered"] < len(self.cards):
                return send({"ok": True, "open": self.progress()})
            return send({"ok": True, "open": None, "ready": len(self.cards), "named_visits": 3, "goal": 60, "last_sitting": None})
        if path == "/api/sitting/start":
            self.started = True
            return send({"ok": True, **self.progress(), "cards": self.cards, "people": [
                {"person_id": "p-ana", "name": "Ana <b>x</b>"}, {"person_id": "p-bo", "name": "Bo"}]})
        m = re.fullmatch(r"/api/sitting/checks/([0-9a-f]{32})/(answer|undo)", path)
        if m:
            if self.fail_next:
                self.fail_next = False
                return send({"detail": "ask_store_unavailable"}, 503)
            self.posts.append((m.group(2), route.request.post_data_json))
            card = next(c for c in self.cards if c["check_id"] == m.group(1))
            card["answered"] = m.group(2) == "answer"
            self.last = m.group(1) if card["answered"] else None
            return send({"ok": True, **self.progress()})
        if path == "/api/sitting/s1/result":
            if self.progress()["answered"] < len(self.cards):
                return send({"detail": "sitting_not_finished"}, 409)
            row = {"camera": "Walkway", "clue": "Face", "right": 2, "wrong": 1, "unsure": 1}
            return send({"ok": True, **self.progress(), "cameras": [
                {**row, "passed": False, "why": "3 of 60 checks over all cameras"}, {**row, "camera": "Laptop", "passed": True, "why": "passed"}],
                "today": [{**row, "clue": "Body only"}]})
        return route.fulfill(status=404, body="")


@pytest.fixture(params=[("firefox", 1280, False), ("webkit", 390, True)], ids=["firefox-keyboard", "webkit-phone"])
def opened(request):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error, sync_playwright

    name, width, phone = request.param
    with sync_playwright() as p:
        try:
            browser = getattr(p, name).launch()
        except Error as exc:
            pytest.skip(f"{name} cannot start here, so this was NOT run: {' '.join(str(exc).split())[:300]}")
        context = browser.new_context(viewport={"width": width, "height": 720}, has_touch=phone)
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        api = Api(4)
        context.route("**/*", api)
        page.goto("http://hub.test/sitting")
        yield page, api, phone
        assert errors == []
        browser.close()


def test_a_whole_sitting(opened):
    from playwright.sync_api import expect

    page, api, phone = opened

    def press(action: str) -> None:
        page.wait_for_timeout(SETTLE)
        if phone:
            page.locator(f"[data-action={action}]").tap()
        else:
            page.keyboard.press({"right": "y", "wrong": "n", "unsure": "t", "undo": "u"}[action])

    def fits() -> None:
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")

    root, count, question = page.locator("#sittingRoot"), page.locator("#sittingCount"), page.locator(".question")
    expect(root).to_contain_text("Nothing Orion hears changes until a camera has passed.")
    expect(root).to_contain_text("There are 4 visits to check. That is fewer than planned")
    fits()
    page.locator("[data-action=start]").click()

    # One card: six pictures, camera, time, the question as text. The answers are in reach without scrolling.
    expect(question).to_have_text("Is this Ana <b>x</b>?")
    expect(count).to_have_text("1 of 4")
    expect(page.locator(".pictures img")).to_have_count(6)
    expect(page.locator(".card")).to_contain_text("Walkway, Saturday 19 December, 9:12 PM")
    assert page.locator("[data-action=undo]").is_disabled()
    box = page.locator("[data-action=unsure]").bounding_box()
    assert box["y"] + box["height"] <= 720 and box["height"] >= 48
    fits()

    assert page.locator(".bar div").bounding_box()["width"] == 0
    press("right")
    expect(count).to_have_text("2 of 4")
    assert page.locator(".bar div").bounding_box()["width"] == pytest.approx(page.locator(".bar").bounding_box()["width"] / 4, abs=1)
    press("undo")
    expect(count).to_have_text("1 of 4")
    assert page.locator("[data-action=undo]").is_disabled()          # one step
    # A double tap answers one card, not two.
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").dblclick()
    expect(count).to_have_text("2 of 4")
    page.wait_for_timeout(200)
    assert [p[0] for p in api.posts] == ["answer", "undo", "answer"]

    # No, and who it was: the name Orion said is not offered.
    press("wrong")
    expect(question).to_have_text("Who was it?")
    assert page.locator("[data-action=person]").all_text_contents() == ["Bo"]
    fits()
    page.wait_for_timeout(SETTLE)
    page.locator("form.typed button").click()
    expect(page.locator(".error")).to_have_text("Please type a name first.")
    page.locator("form.typed input").type("Yuna Tun")                # y, u, n and t are keys here: typing must not answer
    page.locator("form.typed button").click()
    expect(count).to_have_text("3 of 4")
    assert api.posts[-1] == ("answer", {"verdict": "wrong", "who": {"kind": "other", "name": "Yuna Tun"}})
    assert len(api.posts) == 4 and "Yuna" not in page.content()

    # A save that fails says so and keeps the card.
    api.fail_next = True
    press("unsure")
    expect(page.locator(".error")).to_have_text("The database did not answer. Please try again in a moment.")
    expect(count).to_have_text("3 of 4")
    press("unsure")
    expect(count).to_have_text("4 of 4")

    # Leave and come back, with one picture gone since.
    api.cards[3]["pictures"][0] = "thumb:" + GONE
    page.reload()
    expect(root).to_contain_text("You have checked 3 of 4 visits.")
    page.locator("[data-action=start]").click()
    expect(count).to_have_text("4 of 4")
    expect(page.locator(".pictures img")).to_have_count(5)
    press("wrong")
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=person]").click()

    # The end: per camera, and whether it passed.
    expect(root).to_contain_text("You checked 4 visits.")
    walkway, laptop = page.locator("[data-camera=Walkway]"), page.locator("[data-camera=Laptop]")
    expect(walkway).to_contain_text("Walkway (face): not yet")
    expect(walkway).to_contain_text("2 right, 1 wrong, 1 can't tell")
    expect(walkway).to_contain_text("3 of 60 checks over all cameras")
    expect(laptop).to_contain_text("Laptop (face): passed")
    fits()
    page.locator("[data-action=undo]").click()
    expect(count).to_have_text("4 of 4")
    expect(question).to_have_text("Is this Ana <b>x</b>?")


def test_missing_tables_are_said_in_words(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.context.route("**/api/sitting", lambda r: r.fulfill(status=503, body='{"detail": "ask_schema_missing"}', content_type="application/json"))
    page.reload()
    expect(page.locator(".error")).to_contain_text("its database tables have not been added")
    expect(page.locator("[data-action=retry]")).to_be_visible()
    assert page.locator("[data-action=start]").count() == 0


def test_answers_from_another_device_are_picked_up(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    count = page.locator("#sittingCount")
    expect(count).to_have_text("1 of 4")
    back = lambda: page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")  # noqa: E731
    # Two cards answered on the phone: coming back here goes on with the third, and nothing is asked twice.
    for c in api.cards[:2]:
        c["answered"] = True
    api.last = api.cards[1]["check_id"]
    back()
    expect(count).to_have_text("3 of 4")
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[2]["check_id"])
    assert api.posts == []
    # The first one is undone over there while this page answers the rest: it comes up again, not "all saved".
    api.cards[0]["answered"] = False
    for _ in range(2):
        page.wait_for_timeout(SETTLE)
        page.locator("[data-action=right]").click()
    expect(page.locator("h1")).to_have_text("One card is open again.")
    page.locator("[data-action=start]").click()
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[0]["check_id"])
    # Finished elsewhere: the result, and no new sitting.
    api.cards[0]["answered"] = True
    api.started = True
    back()
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
