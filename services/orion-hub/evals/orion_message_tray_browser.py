"""Real-browser smoke for Orion's messages in the notification tray.

Loads the real templates/index.html, the real orion-message-tray.js and the
real app.js in headless Chromium. Every /api/* call is answered by this script,
so no Hub, bus or database is touched. Checks the changed interactions, not
just page load:

  1. Two open Orion messages pin at the top; the header badge says "Orion 2".
  2. A flapping raise/clear alert pair is folded away; "self-cleared" note shows.
  3. Reply switches the chat session, shows the message in the chat, focuses
     the input, and saves `opened` + `dismissed` receipts.
  4. Dismiss saves a `dismissed` receipt; the badge hides at zero.
  5. After a reload, dismissed messages stay gone even though Hub's in-memory
     cache still holds their live in-app events.
  6. With more open messages than one page, the badge says "100+", "Show older" reaches the
     rest once each, and an older open message that is still in Hub's cache is not hidden. A failed
     page says so and can be tried again. A server that ignores the cursor cannot loop the tray.
  7. Reply on a daydream message draws its picture from the reverie route, and a
     click opens it full size.

Run (needs the `playwright` Python package and a Chromium for it):

    python services/orion-hub/evals/orion_message_tray_browser.py [--screenshot out.png]

Exit 0 on pass, 1 on any failed check.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path
from urllib.parse import parse_qsl

HUB = Path(__file__).resolve().parents[1]

SESSION = "sess-outreach-1"
PICTURE_SHA = "ab" * 32
BROKEN_SHA = "cd" * 32  # the route answers 503 for this one, as when Hub's own lookup fails
# 1x1 PNG, unless --picture names a real one.
PICTURE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
MESSAGES = [
    {
        "message_id": "11111111-1111-4111-8111-111111111111",
        "session_id": SESSION,
        "correlation_id": "22222222-2222-4222-8222-222222222222",
        "title": "Orion reached out",
        "preview_text": "I noticed the cabinet ran hot again while you were out.",
        "full_text": "I noticed the cabinet ran hot again while you were out. Want to look at it together?",
        "created_at": "2026-10-28T16:42:00Z",
        "tags": ["endogenous_outreach"],
        "status": "seen",
        "attachments": [{"origin": "daydream", "sha256": PICTURE_SHA, "caption": "A warm cabinet at night"}],
    },
    {
        "message_id": "33333333-3333-4333-8333-333333333333",
        "session_id": SESSION,
        "correlation_id": "44444444-4444-4444-8444-444444444444",
        "title": "Orion reached out",
        "preview_text": "Something from the reading earlier stuck with me.",
        "full_text": "Something from the reading earlier stuck with me.",
        "created_at": "2026-10-28T14:15:00Z",
        "tags": ["endogenous_outreach"],
        "status": "seen",
    },
]
NOTIFICATIONS = [
    {"event_kind": "execution_dispatch_all_refused", "severity": "warning", "title": "Dispatch refused",
     "created_at": "2026-10-28T10:00:00Z", "source_service": "orion-execution-dispatch-runtime"},
    {"event_kind": "execution_dispatch_all_refused_cleared", "severity": "info", "title": "Dispatch admitting",
     "created_at": "2026-10-28T10:05:00Z", "source_service": "orion-execution-dispatch-runtime"},
    {"event_kind": "orion_day.letter", "severity": "info", "title": "Orion's day",
     "created_at": "2026-10-28T09:00:00Z", "source_service": "orion-hub", "body_text": "Letter body"},
] + [
    # The live in-app events orion-notify published for the same messages.
    # Hub's cache keeps them after a dismiss; a reload must not revive them.
    {"event_kind": "orion.chat.message", "notification_type": "endogenous_outreach", "severity": "info",
     "title": m["title"], "body_text": m["full_text"], "message_id": m["message_id"],
     "session_id": m["session_id"], "correlation_id": m["correlation_id"], "tags": m["tags"],
     "created_at": m["created_at"], "received_at": m["created_at"]}
    for m in MESSAGES
]


# 150 more open messages, newest first; each pair shares one created_at.
MANY = [
    {"message_id": f"many-{999 - i}", "session_id": SESSION, "correlation_id": f"many-corr-{i}",
     "title": "Orion reached out", "preview_text": f"Open message {i}", "full_text": f"Open message {i}",
     "created_at": f"2026-10-{20 - i // 48:02d}T{23 - (i // 2) % 24:02d}:30:00.123456",
     "tags": ["endogenous_outreach"], "status": "seen"}
    for i in range(150)
]


def message_page(rows: list, query: dict) -> list:
    """The cursor as orion-sql-writer reads it."""
    before, before_id = query.get("before"), query.get("before_id", "")
    if before:
        rows = [m for m in rows if (m["created_at"], m["message_id"]) < (before, before_id)]
    return rows[:int(query.get("limit", 50))]


def render_index() -> str:
    html = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    subs = {
        "{{HUB_UI_ASSET_VERSION}}": "smoke",
        "{{NOTIFY_TOAST_SECONDS}}": "8",
        "{{HUB_MEMORY_STORE_READY}}": "false",
        "{{HUB_MEMORY_STORE_BANNER_TEXT}}": "",
        "{{HUB_MEMORY_STORE_BANNER_CLASS}}": "hidden",
        "{{HUB_CFG}}": "{}",
        "{{HUB_AUTONOMY_SUBJECT_DISPLAY}}": "Orion",
        "{{HUB_AITOWN_TAB_NAV}}": "",
        "{{HUB_AITOWN_PANEL}}": "",
    }
    for key, value in subs.items():
        html = html.replace(key, value)
    # Offline fallback for the one Tailwind rule the hidden modals rely on.
    return html.replace("</head>", "<style>.hidden{display:none!important}</style></head>", 1)


def run(screenshot: str | None, chat_screenshot: str | None = None) -> int:
    from playwright.sync_api import sync_playwright

    receipts: list = []
    failures: list = []
    index_html = render_index()
    connected = 0
    during_fetch: list = []  # a live event pushed while the next message page is on its way
    many = {"on": False, "fail_older": False, "ignore_cursor": False}

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + label)
        if not cond:
            failures.append(label)

    def handle(route, request):
        url = request.url
        if url.startswith("https://cdn.tailwindcss.com"):
            return route.continue_()
        if not url.startswith("http://hub.smoke"):
            return route.abort()
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "/" in url.split("://", 1)[1] else "/"
        path_only = path.split("?", 1)[0]
        if path_only in ("/", "/index.html"):
            return route.fulfill(status=200, body=index_html, content_type="text/html")
        if path_only.startswith("/static/"):
            file = HUB / path_only.lstrip("/")
            if file.is_file():
                ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
                return route.fulfill(status=200, body=file.read_bytes(), content_type=ctype)
            return route.fulfill(status=404, body="")
        if path_only == "/api/notifications":
            # Hub's cache still holds the live event of one message that sits on page two.
            old = {**MANY[120], "event_kind": "orion.chat.message", "notification_type": "endogenous_outreach"}
            return route.fulfill(status=200, body=json.dumps(NOTIFICATIONS + ([old] if many["on"] else [])),
                                 content_type="application/json")
        if path_only == "/api/chat/messages":
            query = dict(parse_qsl(path.partition("?")[2]))
            if during_fetch:
                while len(sockets) <= connected:
                    page.wait_for_timeout(50)
                page.wait_for_timeout(200)
                sockets[-1].send(json.dumps(during_fetch.pop()))
                page.wait_for_timeout(300)
            if many["fail_older"] and "before" in query:
                return route.fulfill(status=502, body="{}", content_type="application/json")
            if many["ignore_cursor"]:
                query.pop("before", None)
            open_rows = [m for m in MESSAGES + (MANY if many["on"] else []) if m["message_id"] not in {r["id"] for r in receipts if r["type"] == "dismissed"}]
            return route.fulfill(status=200, body=json.dumps(message_page(open_rows, query)), content_type="application/json")
        if path_only.startswith("/api/chat/message/") and path_only.endswith("/receipt"):
            body = json.loads(request.post_data or "{}")
            receipts.append({"id": path_only.split("/")[4], "type": body.get("receipt_type"), "session": body.get("session_id")})
            return route.fulfill(status=200, body="{}", content_type="application/json")
        if path_only == f"/api/reverie/visual/image/{PICTURE_SHA}":
            return route.fulfill(status=200, body=PICTURE, content_type="image/png")
        if path_only == f"/api/reverie/visual/image/{BROKEN_SHA}":
            return route.fulfill(status=503, body='{"detail":"reverie_visual_query_failed"}', content_type="application/json")
        if path_only == "/api/chat" and request.method == "POST":
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "type": "final", "llm_response": "Sent without a socket.", "mode": "orion", "finalize_ran": True,
                "correlation_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                "attachments": [{"origin": "daydream", "sha256": PICTURE_SHA, "caption": "A lamp on a desk"}]}))
        if path_only == "/api/session":
            return route.fulfill(status=200, body=json.dumps({"session_id": "sess-current"}), content_type="application/json")
        if path_only.startswith("/api/"):
            return route.fulfill(status=200, body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1100})
        errors: list = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("**/*", handle)
        sockets: list = []
        offline: list = []  # non-empty: every new socket is closed at once, so the page falls back to HTTP
        page.route_web_socket("**/*", lambda ws: ws.close() if offline else sockets.append(ws))
        page.goto("http://hub.smoke/")
        # The tray is a pop-up behind the bell in the top bar (2026-12-22); the badge sits on the bell.
        bell = page.locator('[data-hub-pop-open="hubPopNotifications"]')
        page.wait_for_selector("#notificationList .om-orion-msg", state="attached", timeout=20000)
        check(page.locator("#orionMessagesBadge").is_visible(), "badge shows with the tray closed")
        bell.click()
        page.wait_for_selector("#notificationList .om-orion-msg", timeout=20000)

        rows = page.locator("#notificationList .om-orion-msg")
        check(rows.count() == 2, "two open Orion messages pinned")
        first_id = rows.nth(0).get_attribute("data-message-id")
        check(first_id == MESSAGES[0]["message_id"], "newest Orion message is first")
        badge = page.locator("#orionMessagesBadge")
        check(badge.is_visible() and badge.inner_text().strip() == "Orion 2", "badge reads 'Orion 2'")
        tray_text = page.locator("#notificationList").inner_text()
        check("Dispatch refused" not in tray_text and "Dispatch admitting" not in tray_text,
              "flapping raise/clear pair folded away")
        check("Orion's day" in tray_text, "ordinary notification still shown")
        check("2 self-cleared alerts hidden" in tray_text, "self-cleared note shown")
        if screenshot:
            page.locator("#hubNotificationsPanel").screenshot(path=screenshot)

        rows.nth(0).locator(".om-orion-reply").click()
        page.wait_for_function("() => document.querySelectorAll('#notificationList .om-orion-msg').length === 1")
        sid = page.evaluate("() => localStorage.getItem('orion_sid')")
        check(sid == SESSION, "Reply switched the chat session")
        bubble_text = page.locator("#conversation").inner_text()
        check("ran hot again" in bubble_text, "Reply put the message in the chat window")
        page.wait_for_function(
            "() => { const i = document.querySelector('#conversation .om-orion-picture img');"
            " return i && i.complete && i.naturalWidth > 0; }", timeout=5000)
        check(True, "Reply drew the daydream picture in the chat")
        if chat_screenshot:
            page.locator("#conversation").screenshot(path=chat_screenshot)
        focused = page.evaluate("() => document.activeElement && document.activeElement.id")
        check(focused == "chatInput", "Reply focused the chat input")
        check(not page.locator("#hubPopNotifications").is_visible(), "Reply closed the tray, so the chat is in sight")
        page.locator("#conversation .om-orion-picture img").click()
        full = page.locator("#imageLightboxImg")
        check(full.is_visible() and full.get_attribute("src").endswith(PICTURE_SHA), "click opened the picture full size")
        page.keyboard.press("Escape")
        check(page.locator("#conversation .om-msg-thumb").count() == 0, "the picture is not also drawn as an upload")
        page.locator("#conversation button[aria-label='Expand Orion message']").last.dispatch_event("click")
        big = page.locator("#chatMessageExpandModalBody .om-orion-picture img")
        check(big.count() == 1 and not big.get_attribute("title"), "Expand shows the picture, with no dead click")
        big.dispatch_event("error")
        check(page.locator("#chatMessageExpandModalBody .om-orion-picture").inner_text().endswith("(the picture did not load)"),
              "a failed picture in the Expand window becomes words")
        page.locator("#chatMessageExpandModalClose").click()
        page.wait_for_timeout(300)
        kinds = sorted(r["type"] for r in receipts if r["id"] == MESSAGES[0]["message_id"])
        check("opened" in kinds and "dismissed" in kinds, "Reply saved opened + dismissed receipts")
        check(badge.inner_text().strip() == "Orion 1", "badge dropped to 'Orion 1'")

        bell.click()
        page.locator("#notificationList .om-orion-msg .om-orion-dismiss").first.click()
        page.wait_for_function("() => document.querySelectorAll('#notificationList .om-orion-msg').length === 0")
        page.wait_for_timeout(300)
        check(any(r["id"] == MESSAGES[1]["message_id"] and r["type"] == "dismissed" for r in receipts),
              "Dismiss saved a dismissed receipt")
        check(not badge.is_visible(), "badge hidden at zero")

        page.reload()
        page.wait_for_selector("#notificationList", state="attached", timeout=20000)
        bell.click()
        page.wait_for_function("() => document.body.innerText.includes(\"Orion's day\")", timeout=20000)
        page.wait_for_timeout(500)
        check(page.locator("#notificationList .om-orion-msg").count() == 0,
              "after reload, dismissed messages stay gone")
        check(not page.locator("#orionMessagesBadge").is_visible(), "after reload, badge still hidden")

        # More open messages than one page holds.
        def reload_many() -> None:
            page.reload()
            page.wait_for_selector("#notificationList .om-orion-older", state="attached", timeout=20000)
            bell.click()

        def shown_ids() -> list:
            return page.eval_on_selector_all("#notificationList .om-orion-msg", "els => els.map(e => e.dataset.messageId)")

        many["on"] = True
        reload_many()
        badge = page.locator("#orionMessagesBadge")
        check(badge.inner_text().strip() == "Orion 101+", f"a full page is not the whole count ({badge.inner_text()!r})")
        check(MANY[120]["message_id"] in shown_ids(), "an older open message in Hub's cache is not hidden")
        many["fail_older"] = True
        page.locator("#notificationList .om-orion-older").click()
        page.wait_for_function("() => (document.querySelector('.om-orion-older') || {}).textContent"
                               " === 'Could not load older messages from Orion. Try again'", timeout=5000)
        check(badge.inner_text().strip() == "Orion 101+" and page.locator(".om-orion-older").is_enabled(),
              "a failed page keeps the list and can be tried again")
        many["fail_older"] = False
        page.locator("#notificationList .om-orion-older").click()
        page.wait_for_function("() => !document.querySelector('#notificationList .om-orion-older')", timeout=5000)
        check(shown_ids() == [m["message_id"] for m in MANY], "Show older reached every open message once, in order")
        check(page.locator("#hubPopNotifications").is_visible(), "Show older leaves the tray open")
        check(badge.inner_text().strip() == "Orion 150", "the badge drops the + at the true count")
        many["ignore_cursor"] = True
        reload_many()
        page.locator("#notificationList .om-orion-older").click()
        page.wait_for_selector("#notificationList .om-orion-older-stuck", timeout=5000)
        check(badge.inner_text().strip() == "Orion 101+" and page.locator("#notificationList .om-orion-older").count() == 0,
              "a server that ignores the cursor stops the paging and keeps the +")
        many.update(on=False, ignore_cursor=False)

        # A message that lands while page one is loading is not in the page, and must not be taken for a closed one.
        connected = len(sockets)
        during_fetch.append({"kind": "notification", "notification": {
            **MANY[0], "message_id": "just-arrived", "body_text": "Just arrived", "created_at": "2026-10-29T00:00:00",
            "event_kind": "orion.chat.message", "notification_type": "endogenous_outreach"}})
        page.reload()
        page.wait_for_selector("#notificationList", state="attached", timeout=20000)
        bell.click()
        page.wait_for_function("() => document.body.innerText.includes(\"Orion's day\")", timeout=20000)
        page.wait_for_timeout(1500)
        check(not during_fetch and "just-arrived" in shown_ids(), "a message that arrives during the first load stays in the tray")

        # The live path: the frame Hub pushes when Orion speaks first, with no reload and no tray.
        check(page.locator("#conversation .om-orion-picture").count() == 0, "no picture in the chat before the live message")
        sockets[-1].send(json.dumps({
            "kind": "orion_outreach", "llm_response": "I keep picturing the brass orrery.", "mode": "orion",
            "correlation_id": "55555555-5555-4555-8555-555555555555",
            "message_id": "66666666-6666-4666-8666-666666666666",
            "attachments": [{"origin": "daydream", "sha256": PICTURE_SHA, "caption": "A brass orrery"}]}))
        page.wait_for_function(
            "() => { const i = document.querySelector('#conversation .om-orion-picture img');"
            " return i && i.complete && i.naturalWidth > 0; }", timeout=5000)
        check(True, "a live message drew its picture")
        sockets[-1].send(json.dumps({
            "kind": "orion_outreach", "llm_response": "And the harbour one.", "mode": "orion",
            "correlation_id": "77777777-7777-4777-8777-777777777777",
            "message_id": "88888888-8888-4888-8888-888888888888",
            "attachments": [{"origin": "daydream", "sha256": BROKEN_SHA, "caption": "A quiet harbour"}]}))
        failed = page.locator("#conversation .om-orion-picture-gone")
        failed.wait_for(timeout=5000)
        # The exact words: the browser cannot tell a missing file from a database error, so they must not claim either.
        check(failed.inner_text() == "A quiet harbour (the picture did not load)", "a failed picture says only that it did not load")

        # An ordinary reply Orion put an old picture under (the daydream_pictures tool). A draft bubble is
        # already on the page: the final frame replaces it, and the picture must survive that.
        reply = {"type": "final", "llm_response": "This is the one with the lamp.", "mode": "orion",
                 "finalize_ran": True, "correlation_id": "99999999-9999-4999-8999-999999999999"}
        before = page.locator("#conversation .om-orion-picture img").count()
        sockets[-1].send(json.dumps({"type": "draft_preview", "correlation_id": reply["correlation_id"],
                                     "draft_text": "This is the one with a lamp."}))
        page.wait_for_function("() => document.querySelector('#conversation').innerText.includes('with a lamp')", timeout=5000)
        check(page.locator("#conversation .om-orion-picture img").count() == before, "a draft shows no picture")
        sockets[-1].send(json.dumps({**reply, "attachments": [
            {"origin": "daydream", "sha256": PICTURE_SHA, "caption": "A lamp on a desk"}]}))
        page.wait_for_function(
            "(n) => { const i = document.querySelectorAll('#conversation .om-orion-picture img');"
            " return i.length === n + 1 && i[n].complete && i[n].naturalWidth > 0; }", arg=before, timeout=5000)
        check("with the lamp" in page.locator("#conversation").inner_text(), "an ordinary reply drew the picture Orion chose to show")
        sockets[-1].send(json.dumps({**reply, "correlation_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                                     "llm_response": "No picture this time."}))
        page.wait_for_function("() => document.querySelector('#conversation').innerText.includes('No picture this time')", timeout=5000)
        check(page.locator("#conversation .om-orion-picture img").count() == before + 1, "a reply without a picture draws none")

        # The same over HTTP, which the page uses when its socket stays down for 15 s.
        offline.append(True)
        sockets[-1].close()
        page.locator("#chatInput").fill("show me the lamp again")
        page.locator("#chatInput").press("Enter")
        page.wait_for_function("() => document.querySelector('#conversation').innerText.includes('Sent without a socket')", timeout=40000)
        page.wait_for_function(
            "(n) => { const i = document.querySelectorAll('#conversation .om-orion-picture img');"
            " return i.length === n + 2 && i[n + 1].complete && i[n + 1].naturalWidth > 0; }", arg=before, timeout=5000)
        check(True, "a reply that came over HTTP drew its picture")

        tray_errors = [e for e in errors if "OrionMessageTray" in e or "renderNotifications" in e or "Orion" in e]
        check(not tray_errors, f"no tray page errors ({tray_errors[:2]})")
        browser.close()

    print(json.dumps({"receipts": receipts, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot", default=None)
    parser.add_argument("--chat-screenshot", default=None)
    parser.add_argument("--picture", default=None, help="a real PNG to serve instead of the 1x1 one")
    args = parser.parse_args()
    if args.picture:
        PICTURE = Path(args.picture).read_bytes()
    sys.exit(run(args.screenshot, args.chat_screenshot))
