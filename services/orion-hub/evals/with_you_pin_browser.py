"""Real-browser smoke for the red with-you pin in Hub chat.

Loads the real templates/index.html, app.js, consult.js and with-you.js in headless Chromium.
Every /api/* call is answered here, so no Hub, bus or database is touched.

Checks:
  1. The pin is visible and red.
  2. Reply, Yes and No are on the card.
  3. A waiting consult brief stays amber beside the red pin.

Run:
    python services/orion-hub/evals/with_you_pin_browser.py
"""
from __future__ import annotations

import json
import mimetypes
import sys
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

ASK = {
    "ask_id": "with_aaaaaaaaaaaa",
    "words": "play the guessing game",
    "why_juniper": "it needs you",
    "source_kind": "want",
    "source_ref": "want:want_9b6f1ddff16a",
    "want_id": "want_9b6f1ddff16a",
    "try_event_id": None,
    "try_open": False,
    "status": "waiting",
    "pin_held": True,
    "pin_stale_at": None,
    "reply_text": None,
}


def render_index() -> str:
    from claude_address_browser import render_index as _render

    return _render()


def _rgb(value: str) -> tuple[int, int, int]:
    inner = value[value.find("(") + 1 : value.find(")")]
    parts = [int(float(p.strip())) for p in inner.split(",")[:3]]
    return parts[0], parts[1], parts[2]


def run() -> int:
    from playwright.sync_api import sync_playwright

    failures: list = []
    index_html = render_index()

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + label)
        if not cond:
            failures.append(label)

    def handle(route, request):
        url = request.url
        if url.startswith("https://cdn.tailwindcss.com") or url.startswith("https://fonts."):
            return route.continue_()
        if not url.startswith("http://hub.smoke"):
            return route.abort()
        rest = url.split("://", 1)[1]
        path = "/" + rest.split("/", 1)[1] if "/" in rest else "/"
        path_only = path.split("?", 1)[0]
        if path_only in ("/", "/index.html"):
            return route.fulfill(status=200, body=index_html, content_type="text/html")
        if path_only.startswith("/static/"):
            file = HUB / path_only.lstrip("/")
            if file.is_file():
                ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
                return route.fulfill(status=200, body=file.read_bytes(), content_type=ctype)
            return route.fulfill(status=404, body="")
        if path_only == "/api/with-you":
            return route.fulfill(
                status=200,
                body=json.dumps({"enabled": True, "asks": [ASK]}),
                content_type="application/json",
            )
        if path_only.startswith("/api/with-you/") and request.method == "POST":
            return route.fulfill(status=200, body=json.dumps({"ok": True, "ask": ASK}), content_type="application/json")
        if path_only == "/api/consults" and "recent_hours=" in path:
            body = {"consults": [{
                "consult_id": "b1", "status": "brief_sent", "decision": None,
                "brief_text": "Claude and I need a yes on the lease.",
                "question": "the lease", "created_at": "2026-12-09T01:00:00Z",
            }]}
            return route.fulfill(status=200, body=json.dumps(body), content_type="application/json")
        if path_only == "/api/session":
            return route.fulfill(status=200, body=json.dumps({"session_id": "sess-smoke"}), content_type="application/json")
        if path_only.startswith("/api/"):
            return route.fulfill(status=200, body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    def mock_ws(ws) -> None:
        ws.on_message(lambda _message: None)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.route_web_socket("**/ws", mock_ws)
        page.route("**/*", handle)
        page.goto("http://hub.smoke/")
        page.wait_for_selector("#chatInput", state="visible", timeout=20000)
        page.wait_for_function("() => !!window.OrionWithYou", timeout=20000)
        page.wait_for_selector("#withYouPin:not([hidden])", timeout=20000)
        pin = page.locator("#withYouPin")
        check(pin.is_visible(), "pin visible")
        color = page.eval_on_selector("#withYouPin", "el => getComputedStyle(el).borderTopColor")
        r, g, b = _rgb(color)
        check(r > g + 40 and r > b + 40, f"pin border is red ({color})")
        texts = pin.locator("button").all_text_contents()
        check(any(t.startswith("Reply") for t in texts), "Reply button")
        check(any(t == "Yes" for t in texts), "Yes button")
        check(any(t == "No" for t in texts), "No button")
        check("ref with-you with_aaaaaaaaaaaa" in pin.inner_text(), "pin names the ask")
        brief = page.locator('[data-role="consult-brief"]')
        check(brief.count() == 1, "consult brief still shown")
        if brief.count() == 1:
            border = brief.evaluate("el => getComputedStyle(el).borderTopColor")
            br, bg, bb = _rgb(border)
            check(br > 150 and bg > 80 and bb < 120, f"consult brief stays amber ({border})")
        pin.locator("button", has_text="Reply").click()
        check(pin.locator("textarea.with-you-reply-box").count() == 1, "Reply opens a box")
        posted = []

        def on_request(req):
            if req.method == "POST" and "/api/with-you/" in req.url and req.url.endswith("/decision"):
                posted.append(req.post_data)

        page.on("request", on_request)
        pin.locator("button", has_text="Yes").click()
        page.wait_for_timeout(300)
        check(any(p and '"yes"' in p for p in posted), "Yes posts a yes")
        browser.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run())
