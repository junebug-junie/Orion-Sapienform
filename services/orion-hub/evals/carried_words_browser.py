"""Real-browser smoke for "Bring someone's words" in the Hub chat box, in Firefox and in WebKit at phone size.

Loads the real templates/index.html, carried-words.js and app.js with every /api/* call and the chat websocket answered here
(no Hub, bus or database). WebKit here is the engine of Safari, not Safari itself on a phone.

    python services/orion-hub/evals/carried_words_browser.py            firefox and webkit, whichever is installed
    python services/orion-hub/evals/carried_words_browser.py firefox

Exit 0 on pass, 1 on a failed check, 2 when none of the asked browsers could start.
"""
from __future__ import annotations

import importlib.util
import json
import mimetypes
import sys
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("claude_address_browser", HUB / "evals" / "claude_address_browser.py")
_claude = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_claude)
SIZES = {"firefox": {"width": 1440, "height": 1000}, "webkit": {"width": 390, "height": 844}, "chromium": {"width": 1440, "height": 1000}}


def _one(browser, name: str) -> list:
    failures: list = []
    sent: list = []
    invites: list = []
    sockets: list = []
    index_html = _claude.render_index()

    def check(cond: bool, label: str) -> None:
        print(f"{'PASS' if cond else 'FAIL'} {name}: {label}")
        if not cond:
            failures.append(label)

    def handle(route, request):
        if not request.url.startswith("http://hub.smoke"):
            return route.continue_() if "tailwindcss.com" in request.url else route.abort()
        path = "/" + request.url.split("://", 1)[1].partition("/")[2].split("?", 1)[0]
        if path == "/":
            return route.fulfill(status=200, body=index_html, content_type="text/html")
        file = HUB / path.lstrip("/")
        if path.startswith("/static/") and file.is_file():
            return route.fulfill(status=200, body=file.read_bytes(), content_type=mimetypes.guess_type(str(file))[0] or "text/plain")
        if path == "/api/room/claude/invite":
            invites.append(request.post_data)
        body = {"session_id": "sess-smoke"} if path == "/api/session" else [] if request.method == "GET" else {}
        return route.fulfill(status=200 if path.startswith("/api/") else 404, body=json.dumps(body), content_type="application/json")

    def on_message(message) -> None:
        frame = json.loads(message)
        if frame.get("type") != "session_hello":
            sent.append(frame)

    def mock_ws(ws) -> None:
        sockets.append(ws)
        ws.on_message(on_message)

    page = browser.new_page(viewport=SIZES[name])
    errors: list = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route_web_socket("**/ws", mock_ws)
    page.route("**/*", handle)
    page.goto("http://hub.smoke/")
    page.wait_for_selector("#chatInput", state="visible", timeout=20000)
    page.wait_for_timeout(1000)
    button, panel, box = page.locator("#carriedButton"), page.locator("#carriedPanel"), page.locator("#chatInput")

    def ready(**kw) -> None:
        sockets[-1].send(json.dumps({"type": "connection_ready", "connection_id": "c", "turn_closed_frames": True,
                                     "turns_resumed_frames": True, "surfaces": ["hub_desktop"], **kw}))
        page.wait_for_timeout(200)

    ready()
    check(not button.is_visible(), "a Hub that does not offer it shows no button")
    box.fill("an ordinary message")
    box.press("Enter")
    page.wait_for_timeout(300)
    check(len(sent) == 1 and "carried" not in sent[0], "an ordinary message goes out without a trace of this")
    ready(carried_words=True)
    check(button.is_visible() and not panel.is_visible(), "Hub offers it: the button shows and the panel stays closed")

    # Two people from one thread.
    button.click()
    check(panel.is_visible(), "the button opens the panel")
    rows = panel.locator(".cw-row")
    rows.nth(0).get_by_label("Who said it").fill("pear_fan")
    rows.nth(0).get_by_label("Where they said it").select_option(label="Reddit")
    rows.nth(0).get_by_label("Are these their exact words").select_option(label="Their exact words")
    rows.nth(0).get_by_label("Their words").fill("Pears rot from the inside.\nTrust me.")
    panel.get_by_role("button", name="Add another person").click()
    rows.nth(1).get_by_label("Their words").fill("Figs are better.")
    size = rows.nth(0).get_by_label("Their words").evaluate("e => parseFloat(getComputedStyle(e).fontSize)")
    check(size >= 16, f"fields are 16px or more, so phone Safari does not zoom ({size})")
    check(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1") or name != "webkit"
          or panel.evaluate("e => e.getBoundingClientRect().right <= innerWidth + 1"), "the panel fits a phone screen")
    heights = [rows.nth(0).locator(sel).evaluate("e => e.getBoundingClientRect().height") for sel in ("input", "button")]
    check(min(heights) >= 44, f"touch targets are 44px or more ({heights})")

    frame = page.locator(".hub-chat-frame").bounding_box()
    for sel in ("#sendButton", "#chatInput"):
        here = page.locator(sel).bounding_box()
        check(here["y"] + here["height"] <= frame["y"] + frame["height"] + 1, f"{sel} stays in sight beside the open panel")
    colors = rows.nth(0).locator("select").first.evaluate("e => [getComputedStyle(e).appearance, getComputedStyle(e).backgroundColor]")
    check(colors == ["none", "rgb(31, 41, 55)"], f"the menus keep our dark background ({colors})")
    beside = [page.locator(sel).bounding_box()["y"] for sel in ("#attachButton", "#carriedButton")]
    check(abs(beside[0] - beside[1]) < 2, "the button stands beside the paper clip")

    # Without a line of hers it stays, and the page says why, from both boxes.
    note = panel.locator(".cw-status")
    box.fill("")
    page.locator("#sendButton").click()
    page.wait_for_timeout(200)
    check(len(sent) == 1 and "line of your own" in note.inner_text() and note.is_visible(), f"Send on an empty box says what is missing ({note.inner_text()!r})")
    page.locator("#chatInputExpandButton").click()
    page.locator("#chatInputExpandModalSend").click()
    page.wait_for_timeout(200)
    check(len(sent) == 1 and "line of your own" in note.inner_text() and note.is_visible()
          and not page.locator("#chatInputExpandModalRoot").is_visible(), "and so does Send in the big box, which steps aside")
    box.fill("@claude look at this")
    box.press("Enter")
    page.wait_for_timeout(300)
    check(len(sent) == 1 and not invites and "cannot go to Claude" in panel.inner_text(), "the words do not go to Claude")
    note, there = panel.locator(".cw-status").bounding_box(), panel.bounding_box()
    check(there["y"] - 1 <= note["y"] and note["y"] + note["height"] <= there["y"] + there["height"] + 1, "and the reason is in sight")
    box.fill("What do you make of this?")
    box.press("Enter")
    page.wait_for_timeout(300)
    check(len(sent) == 2, f"one message goes out ({len(sent)})")
    if len(sent) == 2:
        check(sent[1]["text_input"] == "What do you make of this?", "her message is her line alone")
        check(sent[1].get("carried") == {"parts": [
            {"platform": "reddit", "handle": "pear_fan", "words": "own", "text": "Pears rot from the inside.\nTrust me."},
            {"platform": "reddit", "handle": "", "words": "not_said", "text": "Figs are better."}]}, f"one part per person ({sent[1].get('carried')})")
    who = page.locator("#conversation .cw-who").all_inner_texts()
    check(who == ["You brought words from reddit:pear_fan (their exact words)", "You brought words from someone, not known who (not sure if exact)"],
          f"her message shows who said what ({who})")
    check(not panel.is_visible() and box.input_value() == "", "the panel and the box are empty again")
    box.fill("and another")
    box.press("Enter")
    page.wait_for_timeout(300)
    check(len(sent) == 3 and "carried" not in sent[2], "the next message carries nothing")
    check(not errors, f"no page errors ({errors[:2]})")
    page.close()
    return failures


def run(names=("firefox", "webkit")) -> int:
    from playwright.sync_api import Error, sync_playwright

    failures, started = [], 0
    with sync_playwright() as p:
        for name in names:
            try:
                browser = getattr(p, name).launch()
            except Error as exc:
                print(f"NOT RUN {name}: {str(exc).splitlines()[0]}")
                continue
            started += 1
            failures += _one(browser, name)
            browser.close()
    print(f"{started} browser(s), {len(failures)} failed check(s)")
    return 2 if not started else 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run(tuple(sys.argv[1:]) or ("firefox", "webkit")))
