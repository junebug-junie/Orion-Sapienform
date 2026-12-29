"""Browser smoke for the sealed guess on the card and the page "Questions between us" (2026-12-29): the REAL panel markup,
templates/between_us.html, vision-asks.js and between-us.js, with the API played by this file.

Juniper uses Firefox on the laptop and Safari on her phone, so it runs in Firefox (wide) and WebKit (taps, 390 px)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_orion_is_asking_browser_smoke import _panel_html

HUB = Path(__file__).resolve().parents[1]
BOLD = "<img src=x onerror=\"window.__pwned=1\">"
MINE, THEIRS = f"You'll say the blue one {BOLD}.", "You'll say the loud one."


class Api:
    """As scripts/ask_routes.py and juniper_guess_routes.py answer (tests/test_juniper_guess_routes_pg.py pins the real shapes)."""

    def __init__(self, alone: bool = False):
        self.alone, self.fail_next, self.posts, self.older, self.marks = alone, False, [], [], True
        self.card = {"ask_id": "q1", "kind": "curiosity_question", "asked_at": "2026-12-28T02:00:00+00:00", "forgotten": False,
                     "question": f"Which kettle? {BOLD}", "answer": None, "guesses": None, "pick": None, "took": None, "correction": None}

    def page(self):
        old = {"ask_id": "q0", "kind": "wonder_question", "asked_at": "2026-12-20T18:00:00+00:00", "forgotten": True, "forgotten_at": None}
        counts = dict.fromkeys(("orion", "stranger", "both", "neither", "skipped", "no_stranger", "not_tapped", "pairs"), 0)
        if self.card.get("pick") == "orion":
            counts |= {"orion": 1, "pairs": 1}
        return {"ok": True, "cards": [self.card, old] if self.card.get("answer") or self.card["forgotten"] else [old], "counts": counts, "look_at": 40,
                "marks": self.marks, "marks_asked": [{"day": "2027-01-03", "asks": 12, "held": 1, "refused": 0, "hub_asks": 4, "hub_held": 0}]}

    def __call__(self, route):
        path = route.request.url.split("http://hub.test", 1)[1]
        send = lambda body, status=200: route.fulfill(status=status, body=json.dumps(body), content_type="application/json")  # noqa: E731
        if path == "/":
            head = '<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1"><body>'
            return route.fulfill(body=head + _panel_html() + '<script src="/static/js/vision-asks.js"></script>', content_type="text/html")
        if path == "/questions-between-us":
            return route.fulfill(body=(HUB / "templates/between_us.html").read_text(encoding="utf-8"), content_type="text/html")
        if path.startswith("/static/js/"):
            return route.fulfill(body=(HUB / path.lstrip("/").split("?")[0]).read_bytes(), content_type="application/javascript")
        if path == "/api/asks?status=open":
            checks = [{"ask_id": "v1", "question": "Who is this?", "source_kind": "vision_individual", "source_ref": "i", "evidence_refs": []}]
            mine = [{"ask_id": "q1", "question": self.card["question"], "source_kind": "curiosity_question", "source_ref": "curiosity_run:r",
                     "why": "I only have the picture.", "found": "", "has_guess": True, "evidence_refs": []}]
            return send({"ok": True, "asks": checks + (mine if self.card["answer"] is None else [])})
        if path.startswith("/api/asks/between-us?offset="):
            start = int(path.rsplit("=", 1)[1])
            page = self.page()
            cards = page["cards"] + self.older
            return send({**page, "cards": cards[start:start + 2], "more": len(cards) > start + 2})
        ask_id, what = re.fullmatch(r"/api/asks/(\w+)/(\w+)", path).groups()
        body = route.request.post_data_json
        if ask_id != "q1":      # an older one, taken back
            old = next(c for c in self.older if c["ask_id"] == ask_id)
            self.posts.append((what, ask_id))
            old.update({"forgotten": True, "question": None, "answer": None})
            return send({"ok": True, "marks_kept": False})
        if self.fail_next:
            self.fail_next = False
            return send({"detail": "ask_store_unavailable"}, 503)
        self.posts.append((what, body, route.request.headers.get("x-requested-with")))
        if what == "answer":
            self.card["answer"] = body["answer"]
            self.card["guesses"] = {"orion": MINE, "alone": True} if self.alone else {"left": THEIRS, "right": MINE}
            return send({"ok": True, "guesses": self.card["guesses"]})
        if what == "closer":
            self.card |= {"pick": {"left": "stranger", "right": "orion"}.get(body["pick"], body["pick"]), "left_is": "stranger",
                          "because": "It is on the shelf.", "took": "A made-up line."}
            return send({"ok": True, "pick": self.card["pick"], "left_is": "stranger"})
        if what == "correct":
            self.card["correction"] = body["words"]
        if what == "forget":
            self.card = {"ask_id": "q1", "kind": "curiosity_question", "asked_at": self.card["asked_at"], "forgotten": True, "forgotten_at": None}
        return send({"ok": True})


@pytest.fixture(params=[("firefox", 1280, False), ("webkit", 390, True)], ids=["firefox-wide", "webkit-phone"])
def browser(request):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error, sync_playwright

    name, width, phone = request.param
    with sync_playwright() as p:
        try:
            started = getattr(p, name).launch()
        except Error as exc:
            pytest.skip(f"{name} cannot start here, so this was NOT run: {' '.join(str(exc).split())[:300]}")
        errors: list[str] = []

        def open_page(api, path):
            context = started.new_context(viewport={"width": width, "height": 800}, has_touch=phone)
            context.route("**/*", api)
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("http://hub.test" + path)
            return page

        yield open_page
        assert errors == []
        started.close()


def _fits(page):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "the page scrolls sideways"
    assert page.evaluate("window.__pwned") is None


def test_answer_first_then_the_guesses_then_the_names(browser):
    from playwright.sync_api import expect

    api = Api()
    page = browser(api, "/")
    card = page.locator('[data-ask-id="q1"]')
    expect(card).to_contain_text("Orion has a guess. It opens after you answer.")
    assert page.locator('#ownQuestionsList [data-ask-id="q1"]').count() == 1 and page.locator('#visionAsksList [data-ask-id="v1"]').count() == 1
    assert card.bounding_box()["y"] < page.locator('[data-ask-id="v1"]').bounding_box()["y"]
    assert "blue one" not in page.content() and "loud one" not in page.content()

    card.locator("textarea").fill("The tin one.\nIt rattles.")
    card.get_by_role("button", name="Answer").click()
    envelope = page.locator('[data-guess-envelope="q1"]')
    expect(envelope).to_contain_text("Which guess came closer?")
    assert "Orion" not in envelope.inner_text() and "stranger" not in envelope.inner_text()
    expect(page.locator('[data-ask-id="q1"]')).to_have_count(0)
    _fits(page)

    api.fail_next = True
    envelope.locator('[data-guess-pick="right"]').click()
    expect(envelope).to_contain_text("Can't reach the question store right now.")
    envelope.locator('[data-guess-pick="right"]').click()
    expect(envelope).to_contain_text("That was Orion. This one counts for them.")
    assert "The stranger" in envelope.inner_text()
    page.evaluate("OrionVisionAsks")  # the module is there; its minute poll must not throw the open card away
    envelope.get_by_role("button", name="Done").click()
    expect(envelope).to_have_count(0)
    assert [p[:2] for p in api.posts] == [("answer", {"answer": "The tin one.\nIt rattles."}), ("closer", {"pick": "right"})]


def test_the_guesses_open_even_when_the_list_cannot_be_read_again(browser):
    from playwright.sync_api import expect

    page = browser(Api(), "/")
    page.locator('[data-ask-id="q1"] textarea').fill("The tin one.")
    page.route("**/api/asks?status=open", lambda route: route.fulfill(status=503, body="{}", content_type="application/json"))
    page.locator('[data-ask-id="q1"]').get_by_role("button", name="Answer").click()
    expect(page.locator('[data-guess-envelope="q1"]')).to_contain_text("Which guess came closer?")
    expect(page.locator('[data-ask-id="q1"]')).to_have_count(0)


def test_one_guess_alone_asks_for_no_tap(browser):
    from playwright.sync_api import expect

    page = browser(Api(alone=True), "/")
    page.locator('[data-ask-id="q1"] textarea').fill("The tin one.")
    page.locator('[data-ask-id="q1"]').get_by_role("button", name="Answer").click()
    envelope = page.locator('[data-guess-envelope="q1"]')
    expect(envelope).to_contain_text("nothing to compare")
    assert envelope.locator("[data-guess-pick]").count() == 0


def test_the_page_tap_correct_and_forget_with_a_second_look_first(browser):
    from playwright.sync_api import expect

    api = Api()
    api.card |= {"answer": "The tin one.\nIt rattles.", "guesses": {"left": THEIRS, "right": MINE}}
    page = browser(api, "/questions-between-us")
    card = page.locator('[data-between-us="q1"]')
    expect(card).to_contain_text("Sunday, December 27, 2026")  # her clock, not UTC
    expect(page.locator('[data-between-us="q0"]')).to_contain_text("Forgotten. Orion knows something was asked and taken back, but not what.")
    assert "The stranger" not in card.inner_text() and "Orion's" not in card.inner_text()
    card.get_by_role("button", name="Correct this").click()
    card.get_by_label("Your correction").fill("half a tho")
    card.locator('[data-do="right"]').click()
    expect(card).to_contain_text("Orion was closer")
    assert card.get_by_label("Your correction").input_value() == "half a tho"  # the redraw kept what she was writing
    card.get_by_role("button", name="Cancel").click()
    expect(card).to_contain_text("A made-up line.")
    expect(page.locator("#betweenUsRoot")).to_contain_text("Orion was closer in 1 of 1.")
    expect(page.locator("#betweenUsRoot")).to_contain_text("A pair counts only when the same model made both guesses.")
    expect(page.locator("#betweenUsRoot")).to_contain_text("0 taps removed by Forget.")
    _fits(page)

    card.get_by_role("button", name="Correct this").click()
    card.get_by_label("Your correction").fill("It is the NOISE.")
    card.get_by_role("button", name="Save correction").click()
    expect(card).to_contain_text("It is the NOISE.")

    card.get_by_role("button", name="Forget this").click()
    expect(card).to_contain_text("This can't be undone.")
    expect(card).to_contain_text("keeps one-way marks of your answer and corrections, so they still stay off GitHub, and of the question, so Orion doesn't ask it again")
    expect(card).to_contain_text("a text that is held back is a yes")
    expect(page.locator("#betweenUsRoot")).to_contain_text("on 2027-01-03: 12, held back 1")
    expect(card).to_contain_text("A sentence of under six words, or one that is almost only a link, gets no mark.")
    assert not [p for p in api.posts if p[0] == "forget"]
    card.get_by_role("button", name="Keep it").click()
    expect(card.get_by_role("button", name="Forget this")).to_be_visible()
    card.get_by_role("button", name="Forget this").click()
    card.get_by_role("button", name="Yes, forget it").click()
    expect(card).to_contain_text("Forgotten.")
    expect(page.get_by_role("alert")).to_have_count(0)
    assert "tin one" not in page.content()
    assert api.posts[-1] == ("forget", {}, "orion-hub")


def test_an_old_exchange_can_still_be_forgotten(browser):
    from playwright.sync_api import expect

    api = Api()
    api.older = [{"ask_id": f"old{i}", "kind": "curiosity_question", "asked_at": "2026-11-02T18:00:00+00:00", "forgotten": False,
                  "question": f"Old question {i}?", "answer": f"Old answer {i}.", "guesses": None, "pick": None, "took": None,
                  "correction": None} for i in range(4)]
    page = browser(api, "/questions-between-us")
    older = page.get_by_role("button", name="Show older questions")
    expect(page.locator("[data-between-us]")).to_have_count(2)
    older.click()
    expect(page.locator("[data-between-us]")).to_have_count(4)
    older.click()
    expect(page.locator("[data-between-us]")).to_have_count(5)
    expect(older).to_have_count(0)
    last = page.locator('[data-between-us="old3"]')
    last.get_by_role("button", name="Forget this").click()
    last.get_by_role("button", name="Yes, forget it").click()
    expect(last).to_contain_text("Forgotten.")
    expect(page.get_by_role("alert")).to_contain_text("the marks could not be saved")   # nothing else would tell her
    expect(page.locator("[data-between-us]")).to_have_count(5)   # still on the page she had opened
    assert api.posts == [("forget", "old3")]
    _fits(page)


def test_with_marks_switched_off_the_page_says_none_are_kept(browser):
    from playwright.sync_api import expect

    api = Api()
    api.card |= {"answer": "It is the noise."}
    api.marks = False
    page = browser(api, "/questions-between-us")
    card = page.locator('[data-between-us="q1"]')
    card.get_by_role("button", name="Forget this").click()
    expect(card).to_contain_text("No marks of your words are kept. So nothing stops a copy Orion still has from going on GitHub")
    expect(card).not_to_contain_text("one-way marks")
    _fits(page)
