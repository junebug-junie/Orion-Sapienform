"""Browser smoke for the sitting: the REAL templates/sitting.html and static/js/sitting.js, the API played by this file.

Juniper uses Firefox on the laptop and Safari on her phone, so it runs in Firefox (keyboard, wide) and WebKit (taps, 390 px).
A run goes: start, answer, undo, "No" and who it was, a failed save, leave and come back, the end. Then the same page with more than one
person on a card, "Who is this?" cards, and looking again at a finished sitting.
"""
from __future__ import annotations

import json
import mimetypes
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
                       "pictures": [{"crop_id": f"crop-{i}-{k}", "refs": [f"thumb:{i * 100 + k * 10 + r:064x}" for r in range(1 + k % 2)]} for k in range(6)],
                       "answered": False} for i in range(n)]
        self.look_again: list[str] = []
        self.by_picture = True
        self.posts: list[tuple[str, dict]] = []
        self.started = False
        self.people = [{"person_id": "p-ana", "name": "Ana <b>x</b>"}, {"person_id": "p-bo", "name": "Bo"}]
        self.order: list[str] = []     # answered cards, oldest first
        self.fail_next = False
        self.new_sittings = 0
        self.before_result = lambda: None

    def elsewhere(self, i: int, answered: bool) -> None:
        """Her phone answers a card, or takes its answer back."""
        cid = self.cards[i]["check_id"]
        self.cards[i]["answered"] = answered
        self.order = [c for c in self.order if c != cid] + [cid] * answered

    def progress(self) -> dict:
        return {"sitting_id": "s1", "total": len(self.cards), "answered": sum(c["answered"] for c in self.cards), "last_answered": self.order[-1] if self.order else None}

    def __call__(self, route):
        path = route.request.url.split("http://hub.test", 1)[1].split("?", 1)[0]
        send = lambda body, status=200: route.fulfill(status=status, body=json.dumps(body), content_type="application/json")  # noqa: E731
        if path == "/sitting":
            html = (HUB / "templates" / "sitting.html").read_text(encoding="utf-8").replace("{{HUB_UI_ASSET_VERSION}}", "t")
            return route.fulfill(body=html, content_type="text/html")
        if path == "/":
            html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{NOTIFY_TOAST_SECONDS}}", "8")
            return route.fulfill(body=re.sub(r"\{\{\w+\}\}", "", html), content_type="text/html")
        if path.startswith("/static/") and (HUB / path[1:]).is_file():
            return route.fulfill(body=(HUB / path[1:]).read_bytes(), content_type=mimetypes.guess_type(path)[0] or "text/plain")
        if path.startswith("/api/vision/crop-thumbs/"):
            return route.fulfill(status=404, body="") if path.endswith(GONE) else route.fulfill(body=PIXEL, content_type="image/gif")
        if path == "/api/sitting":
            if self.started and self.progress()["answered"] < len(self.cards):
                return send({"ok": True, "open": self.progress()})
            return send({"ok": True, "open": None, "ready": len(self.cards), "named_visits": 3, "goal": 60, "last_sitting": None})
        if path == "/api/sitting/start":
            if not (route.request.post_data_json or {}).get("sitting_id") and (
                    not self.started or self.progress()["answered"] == len(self.cards)):
                self.new_sittings += 1
            self.started = True
            return send({"ok": True, **self.progress(), "cards": self.cards, "people": self.people, "by_picture": self.by_picture})
        m = re.fullmatch(r"/api/sitting/checks/([0-9a-f]{32})/(answer|undo)", path)
        if m:
            if self.fail_next:
                self.fail_next = False
                return send({"detail": "ask_store_unavailable"}, 503)
            card = next(c for c in self.cards if c["check_id"] == m.group(1))
            if m.group(2) == "answer" and card["answered"] and not route.request.post_data_json.get("again"):
                return send({"detail": "already_answered"}, 409)
            self.posts.append((m.group(2), route.request.post_data_json))
            who = (route.request.post_data_json or {}).get("who") or {}
            if who.get("kind") == "other":
                self.people = [*self.people, {"person_id": "p-new", "name": who["name"]}]
            self.elsewhere([c["check_id"] for c in self.cards].index(m.group(1)), m.group(2) == "answer")
            return send({"ok": True, **self.progress(), "answered_ids": self.order, "people": self.people})
        if path == "/api/sitting/s1/result":
            self.before_result()
            if self.progress()["answered"] < len(self.cards):
                return send({"detail": "sitting_not_finished"}, 409)
            row = {"camera": "Walkway", "clue": "Face", "right": 2, "wrong": 1, "unsure": 1}
            return send({"ok": True, **self.progress(), "cameras": [
                {**row, "passed": False, "why": "3 of 60 checks over all cameras"}, {**row, "camera": "Laptop", "passed": True, "why": "passed"}],
                "today": [{**row, "clue": "Body only"}], "look_again": self.look_again,
                "who": {"named": sum(c.get("who", False) for c in self.cards), "stranger": 0, "mixed": 0, "unsure": 0}})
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
        page.on("pageerror", lambda e: errors.append(f"{e} {e.stack}"))
        api = Api(4)
        context.route("**/*", api)
        page.goto("http://hub.test/sitting")
        yield page, api, phone
        if not page.url.endswith("/sitting"):       # other scripts of the Hub home miss their libraries and settings here
            errors = [e for e in errors if "/sitting.js" in e or "/hub-home.js" in e]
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
    expect(page.locator(".shot")).to_have_count(6)                   # six pictures: a close-up and the whole figure are one
    expect(page.locator(".pictures img")).to_have_count(9)
    pair = [i.bounding_box() for i in page.locator(".shot").nth(1).locator("img").all()]
    assert len(pair) == 2 and pair[0]["y"] == pair[1]["y"] and pair[0]["x"] + pair[0]["width"] <= pair[1]["x"]
    expect(page.locator(".card")).to_contain_text("Walkway, Saturday 19 December, 9:12 PM")
    assert page.locator("[data-action=undo]").is_disabled()
    for action in ("unsure", "mixed"):
        box = page.locator(f"[data-action={action}]").bounding_box()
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

    # The name she typed is a button from the next card on, without a reload.
    press("wrong")
    assert page.locator("[data-action=person]").all_text_contents() == ["Bo", "Yuna Tun"]
    page.locator("[data-action=back]").click()

    # Leave and come back, with one picture gone since.
    api.cards[3]["pictures"][0]["refs"] = ["thumb:" + GONE]
    page.reload()
    expect(root).to_contain_text("You have checked 3 of 4 visits.")
    page.locator("[data-action=start]").click()
    expect(count).to_have_text("4 of 4")
    expect(page.locator(".shot")).to_have_count(5)
    press("wrong")
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=person]").first.click()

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
    api.elsewhere(0, True), api.elsewhere(1, True)
    back()
    expect(count).to_have_text("3 of 4")
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[2]["check_id"])
    assert api.posts == []
    # The first one is undone over there while this page answers the third: it comes up again, before the fourth.
    api.elsewhere(0, False)
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[0]["check_id"])
    expect(count).to_have_text("3 of 4")
    # Finished elsewhere: the result, and no new sitting.
    api.elsewhere(0, True), api.elsewhere(3, True)
    back()
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    # "Undo my last answer" takes back the last one she gave anywhere, and asks nothing else again.
    page.locator("[data-action=undo]").click()
    expect(page.locator(".question")).to_be_visible()
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[3]["check_id"])
    expect(count).to_have_text("4 of 4")
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    assert api.new_sittings == 1


def _answer(page, times: int) -> None:
    for _ in range(times):
        page.wait_for_timeout(SETTLE)
        page.locator("[data-action=right]").click()


def test_going_on_with_a_card_answered_elsewhere_starts_no_new_sitting(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    _answer(page, 3)
    expect(page.locator("#sittingCount")).to_have_text("4 of 4")
    api.before_result = lambda: api.elsewhere(0, False)              # undone on the phone at the very last moment
    _answer(page, 1)
    expect(page.locator("h1")).to_have_text("One card is open again.")
    api.before_result = lambda: None
    api.elsewhere(0, True)
    page.locator("[data-action=start]").click()
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    assert api.new_sittings == 1

    # The same screen, and she comes back to it instead of pressing "Go on".
    page.locator("[data-action=undo]").click()
    api.before_result = lambda: api.elsewhere(1, False)
    _answer(page, 1)
    expect(page.locator("h1")).to_have_text("One card is open again.")
    api.before_result = lambda: None
    api.elsewhere(1, True)
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    assert api.new_sittings == 1


def test_one_answered_and_one_taken_back_elsewhere_is_seen_though_the_count_is_the_same(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    _answer(page, 2)
    expect(page.locator("#sittingCount")).to_have_text("3 of 4")
    api.elsewhere(0, False), api.elsewhere(3, True)
    _answer(page, 1)
    expect(page.locator("#sittingCount")).to_have_text("4 of 4")
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[0]["check_id"])


def test_an_undo_whose_cards_do_not_come_back_is_not_shown_as_done_for_good(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    _answer(page, 4)
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    page.context.route("**/api/sitting/start", lambda r: r.fulfill(status=503, body='{"detail": "x"}', content_type="application/json"))
    page.locator("[data-action=undo]").click()
    expect(page.locator(".error")).to_contain_text("Please try again")
    page.context.unroute("**/api/sitting/start")
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator(".question")).to_be_visible()
    expect(page.locator(".card")).to_have_attribute("data-check-id", api.cards[3]["check_id"])


def test_a_key_answers_nothing_when_no_card_is_shown(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")
    for i in range(4):
        api.elsewhere(i, True)
    page.context.route("**/api/sitting/s1/result", lambda r: r.fulfill(status=503, body='{"detail": "x"}', content_type="application/json"))
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("h1")).to_have_text("All your answers are saved.")
    page.wait_for_timeout(SETTLE)
    page.keyboard.press("y")
    page.wait_for_timeout(200)
    assert api.posts == []


def test_nothing_can_be_pressed_while_the_page_catches_up(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")
    held = []
    page.context.route("**/api/sitting/start", lambda r: held.append(r))
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    expect(page.locator("[data-action=right]")).to_be_disabled()
    api(held[0])
    expect(page.locator("[data-action=right]")).to_be_enabled()
    assert page.locator("[data-action=undo]").is_disabled()          # nothing to undo yet: that has not changed


def _press(page, action: str) -> None:
    page.wait_for_timeout(SETTLE)
    page.locator(f"[data-action={action}]").click()


def test_more_than_one_person_asks_about_each_picture(opened):
    from playwright.sync_api import expect

    page, api, phone = opened
    api.cards[0]["pictures"] = api.cards[0]["pictures"][:4]
    api.cards[0]["pictures"][2]["refs"] = ["thumb:" + GONE]          # she cannot see this one, so she cannot tell
    page.locator("[data-action=start]").click()
    expect(page.locator(".shot")).to_have_count(3)
    _press(page, "mixed")
    question, card = page.locator(".question"), page.locator(".card")
    expect(question).to_have_text("Who is in this picture?")
    expect(card).to_contain_text("Picture 1 of 3")
    expect(page.locator(".shot")).to_have_count(1)
    expect(page.locator("[data-action=said]")).to_have_text("Ana <b>x</b>")
    assert page.locator("[data-action=person]").all_text_contents() == ["Bo"]
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    for action in ("said", "stranger", "unsure"):                    # in reach of a thumb, without scrolling
        box = page.locator(f"[data-action={action}]").bounding_box()
        assert box["y"] + box["height"] <= 720 and box["height"] >= 48
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=said]").dblclick()                    # answers one picture, not two
    expect(card).to_contain_text("Picture 2 of 3")
    page.keyboard.press("y")                                         # a key is for the whole card, and does nothing here
    _press(page, "stranger")
    expect(card).to_contain_text("Picture 3 of 3")
    _press(page, "back")
    expect(card).to_contain_text("Picture 2 of 3")
    _press(page, "person")
    page.locator("form.typed input").type("Yuna Tun")
    page.wait_for_timeout(SETTLE)
    api.fail_next = True
    page.locator("form.typed button").click()
    expect(page.locator(".error")).to_contain_text("The database did not answer.")
    assert api.posts == []
    page.locator("form.typed button").click()
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")
    assert api.posts == [("answer", {"verdict": "mixed", "pictures": [
        {"crop_id": "crop-0-0", "kind": "said"}, {"crop_id": "crop-0-1", "kind": "known", "person_id": "p-bo"},
        {"crop_id": "crop-0-3", "kind": "other", "name": "Yuna Tun"}, {"crop_id": "crop-0-2", "kind": "unsure"}]})]
    # All the way back gives the card again, and undo takes the whole card back.
    _press(page, "mixed")
    _press(page, "back")
    expect(question).to_have_text("Is this Ana <b>x</b>?")
    _press(page, "undo")
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")
    # One picture, or no place to keep the answers: nothing to choose between.
    api.cards[0]["pictures"] = api.cards[0]["pictures"][:1]
    page.reload()
    page.locator("[data-action=start]").click()
    expect(question).to_be_visible()
    assert page.locator("[data-action=mixed]").count() == 0
    api.by_picture = False
    api.cards[0]["pictures"] = api.cards[1]["pictures"]
    page.reload()
    page.locator("[data-action=start]").click()
    expect(page.locator(".shot")).to_have_count(6)
    assert page.locator("[data-action=mixed]").count() == 0


def test_who_is_this_cards_look_different_and_take_a_name(opened):
    from playwright.sync_api import expect

    page, api, phone = opened
    for c in api.cards[1:]:
        c.pop("name")
        c["who"] = True
    page.locator("[data-action=start]").click()
    expect(page.locator(".card.who")).to_have_count(0)
    _answer(page, 1)
    expect(page.locator(".question")).to_have_text("Who is this?")
    expect(page.locator(".card.who")).to_contain_text("No name yet")
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")
    assert "undefined" not in page.content() and page.locator("[data-action=right]").count() == 0
    assert page.locator("[data-action=person]").all_text_contents() == ["Ana <b>x</b>", "Bo"]
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    box = page.locator("[data-action=unsure]").bounding_box()
    assert box["y"] + box["height"] <= 720
    page.wait_for_timeout(SETTLE)
    page.keyboard.press("y"), page.keyboard.press("n")               # there is no yes or no to this question
    page.wait_for_timeout(100)
    assert len(api.posts) == 1
    page.locator("[data-action=person]").nth(1).click()
    expect(page.locator("#sittingCount")).to_have_text("3 of 4")
    assert api.posts[-1] == ("answer", {"verdict": "who", "who": {"kind": "known", "person_id": "p-bo"}})
    _press(page, "undo")
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")
    _press(page, "stranger")
    expect(page.locator("#sittingCount")).to_have_text("3 of 4")
    page.wait_for_timeout(SETTLE)
    page.keyboard.press("t")
    expect(page.locator("#sittingCount")).to_have_text("4 of 4")
    assert api.posts[-1][1]["verdict"] == "unsure"
    _press(page, "mixed")
    expect(page.locator(".question")).to_have_text("Who is in this picture?")
    assert page.locator("[data-action=said]").count() == 0
    for _ in range(6):
        page.wait_for_timeout(SETTLE)
        page.locator("[data-action=person]").first.click()
    root = page.locator("#sittingRoot")
    expect(root).to_contain_text("You checked 1 visit.")             # the ones without a name are apart
    expect(page.locator("[data-who]")).to_contain_text("Of 3 visits: you named 3")
    expect(page.locator("[data-who]")).to_contain_text("These count for no camera.")


def test_looking_again_takes_nothing_back(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    api.look_again = [api.cards[1]["check_id"], api.cards[3]["check_id"]]
    page.locator("[data-action=start]").click()
    _answer(page, 4)
    expect(page.locator("#sittingRoot")).to_contain_text("teaches Orion faces and does not change the score")
    page.locator("[data-action=again]").click()
    expect(page.locator("#sittingRoot")).to_contain_text("teaches Orion faces and does not change the score")
    count, card = page.locator("#sittingCount"), page.locator(".card")
    expect(count).to_have_text("Looking again: 1 of 2")
    expect(card).to_have_attribute("data-check-id", api.look_again[0])
    assert page.locator("[data-action=undo]").is_disabled()
    _press(page, "right")
    expect(count).to_have_text("Looking again: 2 of 2")
    # Coming back to the page does not throw her out, and undo only shows the card again.
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    _press(page, "undo")
    expect(count).to_have_text("Looking again: 1 of 2")
    expect(card).to_have_attribute("data-check-id", api.look_again[0])
    _press(page, "unsure")
    _press(page, "stop")
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    # The last answer was one of those: undo shows its card, and does not take it back.
    page.wait_for_timeout(SETTLE)
    page.keyboard.press("u")
    expect(count).to_have_text("Looking again: 1 of 1")
    expect(card).to_have_attribute("data-check-id", api.look_again[0])
    _press(page, "right")
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    assert [p[0] for p in api.posts] == ["answer"] * 7 and api.new_sittings == 1
    # On another day, from the start page. Nothing was answered there, so there is nothing to undo.
    page.context.route("**/api/sitting", lambda r: r.fulfill(body=json.dumps({"ok": True, "open": None, "ready": 0, "who": 0, "last_sitting": "s1"}),
                                                             content_type="application/json"))
    page.reload()
    page.locator("[data-action=last]").click()
    page.locator("[data-action=again]").click()
    expect(count).to_have_text("Looking again: 1 of 2")
    _press(page, "stop")
    expect(page.locator("h1")).to_have_text("Done. Thank you.")
    page.wait_for_timeout(SETTLE)
    page.keyboard.press("u")
    page.wait_for_timeout(100)
    assert page.locator("[data-action=undo]").count() == 0 and "undo" not in [p[0] for p in api.posts]


def test_an_answer_to_a_card_answered_elsewhere_is_refused_and_told(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    page.locator("[data-action=start]").click()
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")
    api.elsewhere(0, True)                                           # on the phone, while this page still shows the card
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")
    expect(page.locator(".error")).to_contain_text("That card already has an answer")
    assert api.posts == []
    _answer(page, 1)                                                 # and it goes on as usual
    expect(page.locator("#sittingCount")).to_have_text("3 of 4")
    expect(page.locator(".error")).to_have_text("")


# --- in the Hub home ---------------------------------------------------------------------------------------

def _home(page) -> None:
    """The real Hub home. Tailwind is its layout; nothing else outside is reached."""
    page.context.route(re.compile(r"^https?://(?!hub\.test)"), lambda r: r.continue_() if "cdn.tailwindcss.com" in r.request.url
                       else r.fulfill(status=204, body=""))
    page.route_web_socket("**/ws", lambda ws: None)
    page.goto("http://hub.test/", wait_until="domcontentloaded")


def test_the_sitting_is_a_tile_and_a_pop_up_on_the_hub_home(opened):
    from playwright.sync_api import expect

    page, api, phone = opened
    _home(page)
    tile, pop, count = page.locator('[data-hub-tile="sitting"]'), page.locator("#hubPopSitting"), page.locator("#sittingCount")
    number = tile.locator("[data-hub-tile-count]")
    expect(number).to_have_text("4")
    assert not api.started and not pop.is_visible() and page.locator('a[href="/sitting"]').count() == 0

    tile.click()
    expect(page.locator("#sittingStatus")).to_have_text("4 to check.")
    page.locator("#sittingOpen").click()
    expect(pop).to_be_visible()
    expect(pop).to_contain_text("There are 4 visits to check.")
    assert pop.get_by_text("Who was it?", exact=True).locator("visible=true").count() == 1        # one title, not two
    page.locator("[data-action=start]").click()
    expect(count).to_have_text("1 of 4")
    expect(page.locator(".shot")).to_have_count(6)
    # The answers are in reach without scrolling, and nothing sticks out at the side.
    for action in ("unsure", "mixed"):
        box = page.locator(f"[data-action={action}]").bounding_box()
        assert box["y"] + box["height"] <= 720 and box["height"] >= 48, action
    assert page.evaluate("() => { const p = document.querySelector('#hubPopSitting .hub-pop__panel'); return p.scrollWidth <= p.clientWidth; }")
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    expect(count).to_have_text("2 of 4")

    # Closed: the keys that answer a card answer nothing, and the tile says what is left.
    page.keyboard.press("Escape")
    expect(pop).to_be_hidden()
    expect(number).to_have_text("3")
    expect(page.locator("#sittingStatus")).to_have_text("3 left to check. You have done 1 of 4.")
    expect(page.locator("#sittingOpen")).to_have_text("Go on")
    page.wait_for_timeout(SETTLE)
    for key in "yntu":
        page.keyboard.press(key)
    assert len(api.posts) == 1

    # One more on the phone meanwhile. Opened again, it goes on with the card after that.
    api.elsewhere(1, True)
    page.locator("#sittingOpen").click()
    expect(count).to_have_text("3 of 4")
    if not phone:
        page.wait_for_timeout(SETTLE)
        page.keyboard.press("n")
        expect(page.locator("#sittingRoot .question")).to_have_text("Who was it?")
        page.keyboard.press("Escape")                                # closes; the card and its question stay as they were
        expect(pop).to_be_hidden()
        page.locator("#sittingOpen").click()
        expect(page.locator("#sittingRoot .question")).to_have_text("Who was it?")
        page.locator("[data-action=back]").click()
    _answer(page, 2)
    expect(pop).to_contain_text("Done. Thank you.")
    pop.locator("#sittingRoot [data-hub-pop-close]").click()
    expect(pop).to_be_hidden()
    assert api.new_sittings == 1
    # After the end it opens on the start page, not on the old result, and U there takes nothing back.
    page.locator("#sittingOpen").click()
    expect(page.locator("[data-action=start]")).to_be_visible()
    posts = len(api.posts)
    page.keyboard.press("u")
    page.wait_for_timeout(300)
    assert len(api.posts) == posts and page.locator("[data-action=start]").is_visible()


def _open_first_card(page) -> None:
    _home(page)
    page.locator('[data-hub-tile="sitting"]').click()
    page.locator("#sittingOpen").click()
    page.locator("[data-action=start]").click()
    page.locator("#sittingCount").wait_for()


def test_a_double_tap_on_go_on_answers_nothing(opened):
    page, api, _ = opened
    _open_first_card(page)
    page.wait_for_timeout(SETTLE)
    # Closed, opened, and an answer pressed at once, by the page itself: no waiting between them.
    tap = """(action) => { document.querySelector('#hubPopSitting [data-hub-pop-close]').click(); document.getElementById('sittingOpen').click();
        return new Promise(done => setTimeout(() => { document.querySelector('[data-action=' + action + ']').click(); done(); }, 120)); }"""
    page.evaluate(tap, "right")
    page.locator("[data-action=wrong]").click(delay=0)           # inside the pause as well, or it only opens the names
    page.wait_for_timeout(SETTLE)
    if page.locator("[data-action=person]").count() == 0:
        page.locator("[data-action=wrong]").click()
    page.wait_for_timeout(SETTLE)
    page.evaluate(tap, "person")
    page.wait_for_timeout(300)
    assert api.posts == []
    # Nor does it take back an answer she gave before.
    page.locator("[data-action=back]").click()
    _answer(page, 1)
    page.wait_for_timeout(SETTLE)
    page.evaluate(tap, "undo")
    page.wait_for_timeout(300)
    assert [p[0] for p in api.posts] == ["answer"]
    page.locator("[data-action=undo]").click()
    page.wait_for_timeout(300)
    assert [p[0] for p in api.posts] == ["answer", "undo"]


def test_an_answer_that_ends_after_closing_is_counted_and_a_failed_one_is_told(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    _open_first_card(page)
    held = []
    page.context.route("**/api/sitting/checks/*/answer", lambda r: held.append(r))
    close = lambda: page.locator("#hubPopSitting .hub-pop__head [data-hub-pop-close]").click()  # noqa: E731
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    close()
    expect(page.locator("#sittingStatus")).to_have_text("4 left to check. You have done 0 of 4.")
    page.wait_for_timeout(200)
    api(held.pop())
    expect(page.locator("#sittingStatus")).to_have_text("3 left to check. You have done 1 of 4.")
    page.locator("#sittingOpen").click()
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")
    page.wait_for_timeout(SETTLE)
    page.locator("[data-action=right]").click()
    close()
    page.wait_for_timeout(200)
    api.fail_next = True
    api(held.pop())
    page.wait_for_timeout(200)
    page.locator("#sittingOpen").click()
    expect(page.locator("#sittingRoot .error")).to_have_text("The database did not answer. Please try again in a moment.")
    expect(page.locator("#sittingCount")).to_have_text("2 of 4")


def test_a_start_page_that_comes_late_does_not_cover_a_card(opened):
    from playwright.sync_api import expect

    page, api, _ = opened
    _home(page)
    page.locator('[data-hub-tile="sitting"]').click()
    expect(page.locator("#sittingStatus")).to_have_text("4 to check.")
    held = []
    page.context.route("**/api/sitting", lambda r: held.append(r))
    page.locator("#sittingOpen").click()
    page.locator("#hubPopSitting .hub-pop__head [data-hub-pop-close]").click()
    page.locator("#sittingOpen").click()
    page.wait_for_timeout(300)
    assert len(held) == 3                                             # the start page, the tile's line, the start page again
    api(held[0])
    page.locator("[data-action=start]").click()
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")
    api(held[2]), api(held[1])
    page.wait_for_timeout(300)
    expect(page.locator("#sittingCount")).to_have_text("1 of 4")


def test_a_hub_that_cannot_read_the_sitting_says_so_and_shows_no_number(opened):
    from playwright.sync_api import expect

    page, _, _ = opened
    page.context.route("**/api/sitting", lambda r: r.fulfill(status=503, body='{"detail": "ask_schema_missing"}', content_type="application/json"))
    _home(page)
    expect(page.locator("#sittingStatus")).to_contain_text("Could not load this. This page has no place to keep your answers yet")
    assert page.locator('[data-hub-tile="sitting"] [data-hub-tile-count]').text_content() == "–"
