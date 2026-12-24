"""Real-browser smoke for folding a consult in Hub chat.

Loads the real templates/index.html, app.js and consult.js in headless Chromium, Firefox or WebKit. Every /api/* call
is answered here, and the chat websocket is a mock, so no Hub, bus or database is touched. The
page-load summary comes from a mocked GET /api/consults?recent_hours=48; the live consult arrives
as consult_turn frames on the mock socket, the same rail a real consult uses.

For the page-load summary line, a live 40-turn consult and a session thread, it checks:

  1. A click on the line opens the text; the line then pins to the top of the thread while the
     text scrolls under it.
  2. A click in the text folds at once, and the folded line is in view.
  3. A drag keeps the text open and selects words.
  4. On a page-load summary, a drag that is released outside the row, then Enter on the line, folds it.
  5. A double-click folds on the first click. Its second click is dropped before any element sees it.

For a brief, it checks that a click in its words, and in its opened conversation, folds that text,
leaves the line in view and keeps the answer buttons.

It also checks that nothing which lands in chat moves the text she is reading when she has scrolled
up, and that chat still follows when she is at the bottom (chat-scroll.js; issue #4953).

Run (needs the `playwright` Python package and a Chromium for it; Tailwind comes from its CDN):

    python services/orion-hub/evals/consult_fold_browser.py

Set CHAT_SCROLL_BROWSER to firefox or webkit to run it there (default chromium). CI runs all three.
For Firefox put xvfb-run -a in front: without a screen its scrollbar has no width and one check fails.

Exit 0 on pass, 1 on any failed check.
"""

from __future__ import annotations

import http.server
import json
import mimetypes
import os
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

TURNS = 40


def render_index() -> str:
    from claude_address_browser import render_index as _render

    return _render()


def _turns(prefix: str) -> list:
    return [
        {"turn_no": i + 1, "speaker": "Claude" if i % 2 else "Orion",
         "text": f"{prefix} turn {i + 1} sentence one. " + "Words to read and copy in this consult. " * 8}
        for i in range(TURNS)
    ]


def slow_picture_url() -> str:
    """A 400x500 PNG that stops halfway for 1.5 s: the page knows its height long before it has loaded."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\0" + os.urandom(400 * 3) for _ in range(500))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 400, 500, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png[: len(png) // 2])
            self.wfile.flush()
            time.sleep(1.5)
            self.wfile.write(png[len(png) // 2:])

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/slow.png"


# Reports what page code does to the chat thread's scroll outside chat-scroll.js, a fold's line
# (keepLineInView in consult.js) and Reply (replyToOrionMessage in app.js): a write to scrollTop however it
# is spelled, the scroll methods, a focus() in the thread that moves it, and a hash change that names a row.
# A scroll that the browser itself calls, such as setTimeout(row.scrollIntoView.bind(row)), has no page file on
# its stack and counts too (Firefox names the file that set the timer, so there one set by an allowed file passes); this check's own writes are known by Playwright's frame. armed() below makes one
# jump of each kind on every page, so a trap that is not there fails. Not seen: in WebKit, a focus()
# with an allowed scroll in the same moment, before WebKit has moved, or one that moves chat later than two frames; a scroll setter borrowed from another
# frame's prototype, reportValidity(), a second click on a link to the same #row, a page that loads with #row.
TRAP = """(() => {
  const thread = () => document.getElementById('conversation');
  let late = null;   // the last focus() in the thread, until its scroll has had time to come
  function lookLate() {
    const f = late;
    late = null;
    if (f && f.t.clientHeight && f.t.scrollTop !== f.was) console.error('CHAT-JUMP ' + f.by.trim());
  }
  function look() {
    lookLate();   // this runs before the new scroll, so a move already made is the focus()'s
    // Only the innermost page file counts, on purpose: a new file that does the scrolling must be named here.
    const stack = new Error().stack.split('\\n');
    const from = stack.find(l => l.includes('hub.smoke'));
    const ours = /\\/chat-scroll\\.js[?:]|\\bkeepLineInView\\b.*\\/consult\\.js[?:]|\\breplyToOrionMessage\\b.*\\/app\\.js[?:]/;
    const check = stack.some(l => /UtilityScript|\\bevaluate@/.test(l));
    if (from ? !ours.test(from) : !check) console.error('CHAT-JUMP ' + (from || 'called by the browser, no page file').trim());
  }
  const top = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
  Object.defineProperty(Element.prototype, 'scrollTop', { ...top,
    set(v) { if (this === thread()) look(); top.set.call(this, v); } });
  for (const name of ['scroll', 'scrollTo', 'scrollBy', 'scrollIntoView', 'scrollIntoViewIfNeeded']) {
    const real = Element.prototype[name];
    if (!real) continue;   // Firefox has no scrollIntoViewIfNeeded
    Element.prototype[name] = function (...a) {
      const t = thread();
      if (t && (name.startsWith('scrollIntoView') ? t.contains(this) : this === t)) look();
      return real.apply(this, a);
    };
  }
  // A focus() that leaves the thread where it was is not a jump (the reason box under a brief's buttons).
  for (const proto of [HTMLElement.prototype, SVGElement.prototype]) {
    const focus = proto.focus;
    if (!focus) continue;
    proto.focus = function (...a) {
      const t = thread();
      const was = t && t.contains(this) ? t.scrollTop : null;
      if (was !== null) lookLate();   // an earlier focus() answers for its own move
      const out = focus.apply(this, a);
      if (was === null) return out;
      if (t.scrollTop !== was) { look(); return out; }
      // WebKit scrolls to the focused row a moment after focus() returns. If chat has moved two frames on, or by
      // the next scroll anything asks for, this focus did it.
      const stack = new Error().stack.split('\\n');
      const by = stack.find(l => l.includes('hub.smoke')) || (!stack.some(l => /UtilityScript|\\bevaluate@/.test(l)) && 'called by the browser, no page file');
      if (!by) return out;
      const mine = late = { t, was, by };
      requestAnimationFrame(() => requestAnimationFrame(() => { if (late === mine) lookLate(); }));
      return out;
    };
  }
  addEventListener('hashchange', () => {
    const t = thread();
    let row = null;
    try { row = document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch (e) { /* a hash that is not an id */ }
    if (t && row && t.contains(row)) console.error('CHAT-JUMP a hash that names a chat row: ' + location.hash);
  });
})()"""


# Served as a page file: one stray jump of each kind the trap must report.
JUMPS = """window.smokeJumps = (() => {
  const t = document.getElementById('conversation');
  const box = document.createElement('div');
  box.innerHTML = '<div style="height:6000px"></div><button id="smoke-row">x</button><svg tabindex="0" width="9" height="9"></svg>';
  t.appendChild(box);
  const row = box.children[1];
  const all = {
    scrollTop: () => { t.scrollTop = 50; },
    scroll: () => t.scroll(0, 50),
    scrollTo: () => t.scrollTo(0, 50),
    scrollBy: () => t.scrollBy(0, 50),
    scrollIntoView: () => row.scrollIntoView(),
    scrollIntoViewIfNeeded: () => row.scrollIntoViewIfNeeded(),
    focus: () => row.focus(),
    'focus on an SVG': () => box.children[2].focus(),
    'a hash': () => { location.hash = row.id; },
    'called by the browser': () => { setTimeout(t.scrollTo.bind(t, 0, 50), 0); },
    // Two reports: the focus's, and the scroll's that puts chat back before the trap's second frame.
    'a focus, then a scroll back': () => { row.focus(); requestAnimationFrame(() => setTimeout(() => { t.scrollTop = 0; }, 0)); },
    // One report, for the scroll. Hiding chat sets its scrollTop to 0, and that is not the focus's doing.
    'a focus, then chat is hidden': () => {
      t.scrollTop = 50; row.focus({ preventScroll: true });
      const shown = t.style.display; t.style.display = 'none';
      const back = n => (n ? requestAnimationFrame(() => back(n - 1)) : (t.style.display = shown));
      back(4);
    },
  };
  window.smokeJumpsTwice = ['a focus, then a scroll back'];
  if (!row.scrollIntoViewIfNeeded) delete all.scrollIntoViewIfNeeded;   // Firefox
  if (!box.children[2].focus) delete all['focus on an SVG'];
  window.smokeJumpsOver = () => { box.remove(); history.replaceState(null, '', location.pathname); };
  return all;
})();"""


def run(engine: str = "chromium") -> int:
    if engine not in ("chromium", "firefox", "webkit"):
        raise SystemExit(f"the browser must be chromium, firefox or webkit, not {engine!r}")
    from playwright.sync_api import sync_playwright

    # Newer Chromium refuses to let this page, which is not https, load the slow picture from 127.0.0.1.
    local_ok = ["--disable-features=LocalNetworkAccessChecks"]
    failures: list = []
    index_html = render_index()
    slow_picture = slow_picture_url()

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
        if path_only == "/api/chat/attachments/smoke-slow":
            return route.continue_(url=slow_picture)
        if path_only == "/api/chat/attachments/smoke-late":
            time.sleep(0.3)   # after the message is on the page
            return route.fulfill(status=200, content_type="image/svg+xml",
                                 body='<svg xmlns="http://www.w3.org/2000/svg" width="400" height="500"><rect width="400" height="500"/></svg>')
        if path_only == "/static/js/smoke-jumps.js":
            return route.fulfill(status=200, body=JUMPS, content_type="text/javascript")
        if path_only.startswith("/static/"):
            file = HUB / path_only.lstrip("/")
            if file.is_file():
                ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
                return route.fulfill(status=200, body=file.read_bytes(), content_type=ctype)
            return route.fulfill(status=404, body="")
        if path_only == "/api/consults" and "recent_hours=48" in path:
            body = {"consults": [{"consult_id": "s1", "status": "answered", "answer": "by design",
                                  "question": "why does the lease stall?", "created_at": "2026-12-09T01:00:00Z"}]}
            return route.fulfill(status=200, body=json.dumps(body), content_type="application/json")
        if path_only == "/api/consults/mid1":
            return late.append(route)   # answered by the check, once she has opened it
        if path_only == "/api/consults/s1":
            return route.fulfill(status=200, body=json.dumps({"turns": _turns("Summary")}),
                                 content_type="application/json")
        if path_only == "/api/consults/b1":
            return route.fulfill(status=200, body=json.dumps({"turns": _turns("Brief")}), content_type="application/json")
        if request.method == "POST" and path_only.startswith("/api/consults/"):
            posts.append((path_only, request.post_data_json))
            return route.fulfill(status=200, body="{}", content_type="application/json")
        if path_only == "/api/session-threads" and threads_down["on"]:
            return route.fulfill(status=503, body="")
        if path_only == "/api/session-threads" and many_threads["on"]:
            return late.append(route)   # answered by the check, after everything else has landed
        if path_only == "/api/session-threads":
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"threads": [
                {"thread_id": "t1", "title": "feat: a long review", "session_name": "wt-a", "status": "asked",
                 "pr_number": 12, "updated_at": "2026-12-09T01:00:00Z"}]}))
        if path_only == "/api/session-threads/t1":
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"turns": [
                {"turn_id": f"u{t['turn_no']}", "speaker": "orion", "body": t["text"], "meta": {}} for t in _turns("Thread")]}))
        if path_only == "/api/session":
            return route.fulfill(status=200, body=json.dumps({"session_id": "sess-smoke"}), content_type="application/json")
        if path_only.startswith("/api/"):
            return route.fulfill(status=200, body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    sockets: list = []
    posts: list = []
    late: list = []
    threads_down = {"on": False}
    many_threads = {"on": False}

    with sync_playwright() as p:
        browser = getattr(p, engine).launch(args=local_ok if engine == "chromium" else [])
        print(f"INFO browser: {engine} {browser.version}")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list = []
        jumps: list = []

        def trap(pg) -> None:
            pg.add_init_script(TRAP)
            pg.on("console", lambda m: jumps.append(m.text) if m.text.startswith("CHAT-JUMP") else None)

        def wait(ms: int) -> None:
            # A scroll event, a resize and a hidden tab are only noticed when the browser draws. An overloaded machine
            # can take longer than ms to draw, so also wait for two frames.
            page.wait_for_timeout(ms)
            drawn = page.evaluate("""() => new Promise(done => {
                setTimeout(() => done(false), 20000);
                requestAnimationFrame(() => requestAnimationFrame(() => done(true))); })""")
            if not drawn:   # every later wait would hang too, so stop here
                check(False, "the browser draws a frame within 20 s")
                raise SystemExit(1)

        def armed(pg, name: str) -> None:
            # Without this, a trap that failed to install reports no jumps and every check on it passes.
            before = len(jumps)
            pg.add_script_tag(url="http://hub.smoke/static/js/smoke-jumps.js")
            missed, reported = [], 0
            for kind in pg.evaluate("() => Object.keys(window.smokeJumps)"):
                pg.evaluate("() => { document.activeElement.blur(); document.getElementById('conversation').scrollTop = 0; }")
                wait(50)
                was = len(jumps)
                want = 2 if pg.evaluate("(kind) => window.smokeJumpsTwice.includes(kind)", kind) else 1
                pg.evaluate("(kind) => window.smokeJumps[kind]()", kind)
                for _ in range(40):   # a slow machine reports late, and one page holds timers back 80 ms
                    if len(jumps) >= was + want:
                        break
                    wait(50)
                wait(100)   # one report too many would be wrong too
                reported += len(jumps) - was
                # The report must name the file that scrolled, or say that no page file did.
                # Firefox names it even for a scroll that the browser calls: it remembers who set the timer.
                says = {"a hash": "a hash that names a chat row"}.get(kind, "/smoke-jumps.js:")
                if kind == "called by the browser" and engine != "firefox":
                    says = "no page file"
                unnamed = [j for j in jumps[was:] if says not in j]
                if unnamed:
                    missed.append(f"{kind}: reported as {unnamed}")
                if len(jumps) != was + want:
                    missed.append(f"{kind}: {len(jumps) - was} of {want}")
            other = len(jumps) - before - reported   # reported while nothing was planted
            del jumps[before:]   # planted here, not the page's
            pg.evaluate("() => window.smokeJumpsOver()")
            check(not missed and not other, f"{name}: the scroll trap reports each kind of stray jump and names its file (wrong: {missed}, not planted: {other})")

        trap(page)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route_web_socket("**/ws", lambda ws: sockets.append(ws))
        page.route("**/*", handle)

        def frame(obj: dict) -> None:
            sockets[-1].send(json.dumps(obj))

        def say(text: str) -> None:
            frame({"kind": "room_claude_utterance", "speaker": "Claude", "llm_response": text, "ok": True,
                   "correlation_id": "c-" + text[:6], "request_id": "r-" + text[:6], "message_id": "m-" + text[:12]})

        def load() -> None:
            # A fresh page each scenario, so one scenario's clicks do not leak into the next.
            sockets.clear()
            page.goto("http://hub.smoke/")
            page.wait_for_selector("#conversation", state="visible", timeout=20000)
            page.wait_for_selector('#conversation [data-role="consult-summary"]', timeout=20000)
            wait(1000)
            check(bool(sockets), "chat socket connected to the mock")
            # Every click that reaches an element (not dropped by the thread's guard) bubbles to document.
            page.evaluate("""() => { window.reached = []; document.addEventListener('click',
                e => window.reached.push({detail: e.detail, cls: String(e.target.className || '').slice(0, 40)})); }""")
            for i in range(3):
                say(f"Chat bubble before {i}. " + "Plain chat text. " * 10)
            for t in _turns("Live"):
                frame({"kind": "consult_turn", "consult_id": "c1", "speaker": t["speaker"], "turn_no": t["turn_no"],
                       "llm_response": t["text"]})
            for i in range(8):
                say(f"Chat bubble after {i}. " + "Plain chat text. " * 10)
            page.wait_for_function("() => document.querySelectorAll('#conversation [data-role=\"consult-chain\"] [data-role=\"consult\"]').length === %d" % TURNS)

        geo = """([root, lineSel, detailSel]) => {
            const conv = document.getElementById('conversation');
            const c = conv.getBoundingClientRect();
            const r = document.querySelector(root);
            const line = r.querySelector(lineSel); const detail = r.querySelector(detailSel);
            const l = line.getBoundingClientRect();
            let point = null;
            if (detail.style.display !== 'none') {
              for (const b of detail.querySelectorAll('div')) {
                const br = b.getBoundingClientRect();
                if (!b.children.length && b.textContent.length > 40 && br.top > l.bottom + 4 && br.bottom < c.bottom - 4) {
                  point = {x: br.left + 30, y: br.top + Math.min(8, br.height / 2)}; break; }
              }
            }
            return {open: detail.style.display !== 'none', lineTop: l.top - c.top, lineBottom: l.bottom - c.top,
                    height: c.height, pos: getComputedStyle(line).position, point,
                    inView: l.bottom > c.top && l.top < c.bottom};
        }"""

        def scenario(name: str, root: str, line_sel: str, detail_sel: str) -> None:
            args = [root, line_sel, detail_sel]
            g = lambda: page.evaluate(geo, args)  # noqa: E731

            def open_and_scroll() -> dict:
                page.evaluate("([root, s]) => document.querySelector(root).querySelector(s).scrollIntoView({block: 'start'})", [root, line_sel])
                wait(100)
                if not g()["open"]:
                    page.locator(root).locator(line_sel).click()
                wait(400)
                page.evaluate("() => { document.getElementById('conversation').scrollTop += 600; }")
                wait(150)
                return g()

            s = open_and_scroll()
            check(s["open"], f"{name}: a click on the line opens the text")
            check(s["pos"] == "sticky" and abs(s["lineTop"]) <= 2, f"{name}: the open line pins to the thread top ({s['pos']}, top {s['lineTop']:.0f})")
            check(bool(s["point"]), f"{name}: found visible text to click")
            if not s["point"]:
                return
            x, y = s["point"]["x"], s["point"]["y"]

            page.evaluate("""() => {
              window.tapDelta = null; window._down = null;
              document.addEventListener('mousedown', e => { window._down = {x: e.clientX, y: e.clientY}; }, true);
              document.addEventListener('click', e => {
                if (!window._down) return;
                window.tapDelta = {dx: e.clientX - window._down.x, dy: e.clientY - window._down.y};
              }, true);
            }""")
            page.mouse.click(x, y)
            wait(50)
            f = g()
            delta = page.evaluate("() => window.tapDelta")
            print(f"INFO {name}: stationary click delta {delta} ({engine} driven by a script, not her trackpad)")
            check(not f["open"] and f["inView"], f"{name}: a click in the text folds at once and the line is in view (top {f['lineTop']:.0f})")

            s = open_and_scroll()
            x, y = s["point"]["x"], s["point"]["y"]
            page.evaluate("() => getSelection().removeAllRanges()")
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 80, y, steps=12)
            page.mouse.up()
            wait(50)
            sel = page.evaluate("() => String(getSelection())").strip()
            check(g()["open"] and bool(sel), f"{name}: a drag keeps the text open and selects words ({sel[:24]!r})")

            if line_sel == "button":
                outside = page.evaluate("""(root) => {
                  const r = document.querySelector(root).getBoundingClientRect();
                  return {x: Math.min(window.innerWidth - 8, r.right + 48), y: r.top + 8};
                }""", root)
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(outside["x"], outside["y"])
                page.mouse.up()
                page.locator(root).locator(line_sel).focus()
                page.keyboard.press("Enter")
                wait(50)
                check(not g()["open"], f"{name}: Enter after a drag released outside folds the line")

            s = open_and_scroll()
            x, y = s["point"]["x"], s["point"]["y"]
            page.evaluate("() => { window.reached = []; }")
            page.mouse.move(x, y)
            page.mouse.down(click_count=1)
            page.mouse.up(click_count=1)
            page.wait_for_timeout(40)   # not wait(): the second click must come within 1 s
            folded = not g()["open"]
            page.mouse.down(click_count=2)
            page.mouse.up(click_count=2)
            wait(40)
            reached = page.evaluate("() => window.reached")
            check(folded, f"{name}: a double-click's first click folds")
            check([r["detail"] for r in reached] == [1], f"{name}: its second click is dropped before any element sees it ({reached})")

        load()
        scenario("page-load summary", '#conversation [data-role="consult-summary"]', "button", "div[data-consult-detail], :scope > div:last-child")
        load()
        scenario("live consult", '#conversation [data-role="consult-chain"]', "[data-consult-preview]", "[data-consult-detail]")

        load()
        scenario("session thread", '#conversation [data-role="session-thread"]', "button", ":scope > div:last-child")

        # A brief: its words are one long block, and its conversation opens under its buttons.
        load()
        frame({"kind": "consult_brief", "consult_id": "b1", "llm_response": "Fix the lease. " + "Words of the brief. " * 1500})
        page.wait_for_selector('[data-role="consult-brief"]')
        # Chat below the brief, so the browser's own scroll limit cannot bring the line back by itself.
        for i in range(14):
            say(f"Chat bubble below {i}. " + "Plain chat text. " * 10)
        wait(200)
        page.locator('[data-role="consult-brief"]').evaluate("e => e.scrollIntoView({block: 'start'})")
        page.evaluate("() => { document.getElementById('conversation').scrollTop += 600; }")
        wait(150)

        def click_mid_thread() -> None:
            box = page.locator("#conversation").bounding_box()
            page.mouse.click(box["x"] + 80, box["y"] + box["height"] / 2)
            wait(100)

        in_view = """(e) => { const c = document.getElementById('conversation').getBoundingClientRect();
            const r = e.getBoundingClientRect(); return r.bottom > c.top && r.top < c.bottom; }"""
        # The pin inside the card: at the thread's top edge, with no text showing in a strip above it.
        pin = """(sel) => { const c = document.getElementById('conversation').getBoundingClientRect();
            const l = document.querySelector(sel); const r = l.getBoundingClientRect();
            const at = document.elementFromPoint(r.left + 40, c.top + 3);
            return {top: r.top - c.top, first: at === l, at: at && at.tagName + '.' + at.className}; }"""
        # scrollIntoView moved the thread's top under Hub's fixed header; put the whole thread in the window.
        page.evaluate("() => document.getElementById('conversation').scrollIntoView({block: 'center'})")
        p1 = page.evaluate(pin, "[data-brief-line]")
        page.evaluate("() => { document.getElementById('conversation').scrollTop += 300; }")
        wait(100)
        p2 = page.evaluate(pin, "[data-brief-line]")
        check(abs(p1["top"]) <= 2 and abs(p2["top"]) <= 2 and p1["first"] and p2["first"],
              f"brief: its line stays pinned while its words scroll, nothing above it ({p1}, {p2})")
        click_mid_thread()
        check(not page.locator("[data-brief-detail]").is_visible(), "brief: a click in its words folds them")
        check(page.locator("[data-brief-line]").evaluate(in_view), "brief: its line is in view after the fold")
        check(page.get_by_role("button", name="Yes", exact=True).is_visible(), "brief: its buttons stay")
        check(page.evaluate("""() => document.querySelector('[data-role="consult-brief"] [data-consult-ref]').getBoundingClientRect().top
            >= document.querySelector('[data-brief-line]').getBoundingClientRect().bottom - 1"""), "brief: its ref id is not covered by the line")
        page.get_by_role("button", name="Show the conversation").click()
        talk = page.get_by_role("button", name="Conversation · 40 turns")
        talk.wait_for()
        talk.evaluate("e => e.scrollIntoView({block: 'start'})")
        page.evaluate("() => { document.getElementById('conversation').scrollTop += 600; }")
        wait(150)
        top = talk.evaluate("e => e.getBoundingClientRect().top - document.getElementById('conversation').getBoundingClientRect().top")
        check(abs(top) <= 2, f"brief conversation: its line stays pinned while it scrolls (top {top:.0f})")
        click_mid_thread()
        check(not talk.locator("xpath=following-sibling::div").is_visible(), "brief conversation: a click in its text folds it")
        check(talk.evaluate(in_view), "brief conversation: its line is in view after the fold")

        page.locator("[data-brief-line]").focus()
        page.keyboard.press("Enter")
        check(page.locator("[data-brief-detail]").is_visible(), "brief: Enter on its line opens it")

        # Her answer lands from an open brief and from a folded one (mocked API: no real consult is answered).
        page.get_by_role("button", name="Yes", exact=True).click()
        wait(200)
        frame({"kind": "consult_brief", "consult_id": "b2", "llm_response": "Second brief. " + "Words of it. " * 200})
        page.wait_for_selector('[data-brief-line="b2"]')
        page.locator('[data-brief-line="b2"]').click()
        check(not page.locator('[data-brief-detail="b2"]').is_visible(), "brief: a click on its line folds it")
        # "No, because…" opens a box and puts the cursor in it. That is not a chat jump.
        top_now = "() => Math.round(document.getElementById('conversation').scrollTop)"
        was = page.evaluate(top_now)
        page.get_by_role("button", name="No, because…", exact=True).click()
        boxed = page.evaluate("() => /^(TEXTAREA|INPUT)$/.test(document.activeElement.tagName) && document.getElementById('conversation').contains(document.activeElement)")
        check(boxed and page.evaluate(top_now) == was and not jumps,
              f"brief: the reason box takes the cursor and chat stays put (top {was} -> {page.evaluate(top_now)}, jumps {len(jumps)})")
        page.get_by_role("button", name="No", exact=True).click()
        wait(200)
        want = [("/api/consults/b1/decision", {"decision": "yes", "reason": None}),
                ("/api/consults/b2/decision", {"decision": "no", "reason": None})]
        check(posts == want, f"brief: Yes from an open brief and No from a folded one are posted ({posts})")

        # The thread list fails: the notice sits above the chat and stays while messages arrive.
        threads_down["on"] = True
        load()
        for i in range(12):
            say(f"Chat bubble later {i}. " + "Plain chat text. " * 10)
        wait(300)
        notice = page.locator('[data-role="session-thread-error"]')
        check(notice.count() == 1 and notice.evaluate("""e => { const r = e.getBoundingClientRect();
            const c = document.getElementById('conversation').getBoundingClientRect();
            return r.height > 0 && r.bottom <= c.top + 1 && !e.closest('#conversation'); }"""),
              "session threads down: the notice stays above the chat after 12 new messages")
        threads_down["on"] = False

        load()
        # A chat message right after a fold leaves the folded line where it is (issue #4953).
        root, line_sel, detail_sel = '#conversation [data-role="consult-chain"]', "[data-consult-preview]", "[data-consult-detail]"
        page.evaluate("([root, s]) => document.querySelector(root).querySelector(s).scrollIntoView({block: 'start'})", [root, line_sel])
        if not page.evaluate(geo, [root, line_sel, detail_sel])["open"]:
            page.locator(root).locator(line_sel).click()
        wait(300)
        page.evaluate("() => { document.getElementById('conversation').scrollTop += 600; }")
        wait(150)
        s = page.evaluate(geo, [root, line_sel, detail_sel])
        page.mouse.click(s["point"]["x"], s["point"]["y"])
        wait(100)
        # Chat below the folded line, so she is not at the bottom of the thread after the fold.
        before = page.evaluate(geo, [root, line_sel, detail_sel])
        say("A chat message that lands right after the fold. " + "Plain chat text. " * 10)
        wait(300)
        after = page.evaluate(geo, [root, line_sel, detail_sel])
        check(before["inView"] and after["inView"] and abs(after["lineTop"] - before["lineTop"]) <= 2,
              f"chat message after a fold: the folded line stays put (top {before['lineTop']:.0f} -> {after['lineTop']:.0f})")

        # Everything that lands in chat: scrolled up, the text she reads does not move; at the bottom, chat follows.
        gap = "() => { const c = document.getElementById('conversation'); return Math.round(c.scrollHeight - c.scrollTop - c.clientHeight); }"

        mark = """() => { const c = document.getElementById('conversation'); const top = c.getBoundingClientRect().top;
            window.readRow = Array.from(c.children).find(n => n.getBoundingClientRect().top >= top + 5); }"""
        row_top = "() => Math.round(window.readRow.getBoundingClientRect().top)"
        long = "Plain chat text. " * 60
        step = {"type": "assistant", "message": {"content": [{"type": "text", "text": "Looking at it."}]}}

        def final(corr: str) -> None:
            frame({"type": "final", "kind": "final", "correlation_id": corr, "llm_response": "The answer. " + long, "mode": "orion"})

        arrivals = [
            ("a chat message", lambda n: say(f"{n} arrives. " + long)),
            ("a live harness step", lambda n: [frame({"kind": "claude_step", "correlation_id": f"live{n}", "step": step}) for _ in range(6)]),
            ("the reply after its steps", lambda n: final(f"live{n}")),
            ("a draft preview", lambda n: frame({"type": "draft_preview", "correlation_id": f"d{n}", "draft_text": "A draft. " + long})),
            ("the reply that replaces the draft", lambda n: final(f"d{n}")),
            ("a consult turn", lambda n: frame({"kind": "consult_turn", "consult_id": "c1", "speaker": "Orion", "turn_no": 41 + n,
                                                "llm_response": "One more turn."})),
            ("a brief", lambda n: frame({"kind": "consult_brief", "consult_id": f"late{n}", "llm_response": "A brief. " + long})),
            ("Orion's turn in a session thread", lambda n: frame({"kind": "session_thread_turn", "thread_id": "t1", "title": "feat: a long review",
                                                                  "status": "asked", "speaker": "orion", "turn_id": f"late{n}", "text": "Why?"})),
        ]
        load()
        for i in range(12):
            say(f"Row {i}. " + "Plain chat text. " * 20)
        wait(300)
        check(page.evaluate(gap) <= 1, f"page load and first messages end at the bottom (gap {page.evaluate(gap)})")
        for n, up in enumerate((True, False)):
            for name, send in arrivals:
                page.evaluate("(up) => { const c = document.getElementById('conversation'); c.scrollTop = up ? c.scrollHeight * 0.45 : c.scrollHeight; }", up)
                wait(100)
                page.evaluate(mark)
                was = page.evaluate(row_top) if up else 0
                send(n)
                wait(250)
                if up:
                    now = page.evaluate(row_top)
                    check(abs(now - was) <= 2 and page.evaluate(gap) > 40, f"scrolled up: {name} does not move her text ({was} -> {now})")
                else:
                    check(page.evaluate(gap) <= 1, f"at the bottom: {name} is followed (gap {page.evaluate(gap)})")

        # Reading inside an open consult when its next turn arrives: the consult is not pulled out from under her.
        chain = '#conversation [data-role="consult-chain"]'
        say("Below the consult. " + long)
        page.locator(chain).evaluate("e => e.scrollIntoView({block: 'start'})")
        if not page.locator("[data-consult-detail]").is_visible():
            page.locator("[data-consult-preview]").click()
        page.evaluate("() => { document.getElementById('conversation').scrollTop += 900; }")
        wait(150)
        page.evaluate("""() => { const c = document.getElementById('conversation').getBoundingClientRect();
            window.readRow = Array.from(document.querySelectorAll('[data-consult-detail] > div')).find(n => n.getBoundingClientRect().top >= c.top + 40); }""")
        was = page.evaluate(row_top)
        frame({"kind": "consult_turn", "consult_id": "c1", "speaker": "Claude", "turn_no": 90, "llm_response": "A turn while she reads."})
        wait(250)
        now = page.evaluate(row_top)
        check(abs(now - was) <= 2, f"reading inside a consult: its next turn does not move her text ({was} -> {now})")

        # Her own message goes to the bottom from anywhere.
        page.evaluate("() => { document.getElementById('conversation').scrollTop = 200; }")
        page.locator("#chatInput").fill("My own words.")
        page.locator("#sendButton").click()
        page.locator('#conversation [data-role="user"]').last.wait_for()
        wait(200)
        check(page.evaluate(gap) <= 1, f"her own message goes to the bottom (gap {page.evaluate(gap)})")

        # Another Hub tab hides the chat while a message lands. The rule holds when she comes back.
        for up in (False, True):
            page.evaluate("(up) => { const c = document.getElementById('conversation'); c.scrollTop = up ? 300 : c.scrollHeight; }", up)
            wait(100)
            page.evaluate(mark)
            top = page.evaluate("() => document.getElementById('conversation').scrollTop")
            page.evaluate("() => { location.hash = '#service-logs'; }")
            page.locator("#conversation").wait_for(state="hidden")
            say(f"While away {up}. " + long)
            wait(200)
            page.evaluate("() => { location.hash = '#hub'; }")
            page.locator("#conversation").wait_for(state="visible")
            wait(200)
            g = page.evaluate(gap)
            back = page.evaluate("() => document.getElementById('conversation').scrollTop")
            check(abs(back - top) <= 2 if up else g <= 1,
                  f"back from another tab, {'scrolled up: same place' if up else 'at the bottom: the new message is in view'} (top {top:.0f} -> {back:.0f}, gap {g})")

        # A picture has no height until it loads. Chat stays at the bottom after it does.
        page.evaluate("() => { const c = document.getElementById('conversation'); c.scrollTop = c.scrollHeight; }")
        frame({"kind": "orion_paint", "correlation_id": "p1", "llm_response": "Painted.\n\n![painted](/api/chat/attachments/smoke-late)"})
        page.wait_for_function("() => Array.from(document.querySelectorAll('#conversation img')).some(i => i.complete && i.naturalHeight > 0)")
        wait(200)
        check(page.evaluate(gap) <= 1, f"at the bottom: a picture that loads late is followed (gap {page.evaluate(gap)})")

        # The composer takes height as she types a long message.
        page.evaluate("() => { const c = document.getElementById('conversation'); c.scrollTop = c.scrollHeight; }")
        wait(100)
        tall = page.evaluate("() => document.getElementById('conversation').clientHeight")
        page.evaluate("() => { document.getElementById('chatInput').style.height = '260px'; }")
        wait(200)
        less = page.evaluate("() => document.getElementById('conversation').clientHeight")
        check(less < tall - 40 and page.evaluate(gap) <= 1,
              f"at the bottom: a taller composer keeps the bottom in view (thread {tall} -> {less} px, gap {page.evaluate(gap)})")

        def fresh() -> None:
            page.set_viewport_size({"width": 1440, "height": 1000})
            load()
            for i in range(12):
                say(f"Row {i}. " + "Plain chat text. " * 20)
            wait(300)

        scroll_top = "() => Math.round(document.getElementById('conversation').scrollTop)"

        # A narrower window rewraps the text taller. Chat stays at the bottom and still follows.
        fresh()
        page.set_viewport_size({"width": 1000, "height": 1000})
        wait(300)
        g = page.evaluate(gap)
        say("After the resize. " + long)
        wait(200)
        check(g <= 1 and page.evaluate(gap) <= 1, f"at the bottom: a narrower window keeps the bottom and chat still follows (gap {g}, then {page.evaluate(gap)})")

        # Reading an open page-load summary when that consult goes live: the summary is not taken away.
        for name, live in (("turn", {"kind": "consult_turn", "speaker": "Claude", "turn_no": 41}), ("brief", {"kind": "consult_brief"})):
            fresh()
            summary = page.locator('#conversation [data-role="consult-summary"]')
            summary.evaluate("e => e.scrollIntoView({block: 'start'})")
            summary.locator("button").first.click()
            wait(400)
            page.evaluate("() => { document.getElementById('conversation').scrollTop += 900; }")
            wait(150)
            page.evaluate("""() => { const c = document.getElementById('conversation').getBoundingClientRect();
                window.readRow = Array.from(document.querySelectorAll('[data-role="consult-summary"] > div > div')).find(n => n.getBoundingClientRect().top >= c.top + 40); }""")
            was = page.evaluate(row_top)
            frame({**live, "consult_id": "s1", "llm_response": "News while she reads."})
            wait(300)
            now = page.evaluate(row_top)
            landed = page.locator(f'#conversation > [data-role="consult-{"chain" if name == "turn" else "brief"}"][data-consult-id="s1"]').count()
            check(page.evaluate("() => window.readRow.isConnected") and abs(now - was) <= 2 and landed == 1,
                  f"reading a page-load summary: its live {name} does not take it away ({was} -> {now}, live rows {landed})")
            if name == "turn":
                page.evaluate("() => { const c = document.getElementById('conversation'); c.scrollTop = c.scrollHeight; }")
                wait(100)
                frame({**live, "consult_id": "s1", "turn_no": 42, "llm_response": "The next turn."})
                wait(200)
                check(summary.count() == 0, "a page-load summary she has left goes at the consult's next live turn")

        # That consult goes live, and harness steps land, while another Hub tab hides chat.
        for up in (False, True):
            fresh()
            page.evaluate("(up) => { const c = document.getElementById('conversation'); c.scrollTop = up ? 300 : c.scrollHeight; }", up)
            wait(100)
            page.evaluate("() => { location.hash = '#service-logs'; }")
            page.locator("#conversation").wait_for(state="hidden")
            turn = {"kind": "consult_turn", "speaker": "Claude", "consult_id": "s1"}
            frame({**turn, "turn_no": 41, "llm_response": "News while she is away."})
            for _ in range(3):
                frame({"kind": "claude_step", "correlation_id": "away", "step": step})
            wait(200)
            page.evaluate("() => { location.hash = '#hub'; }")
            page.locator("#conversation").wait_for(state="visible")
            wait(200)
            steps = page.locator("#claude-live-away .agent-live-trace__step").count()
            check(steps == 3, f"harness steps that land while another tab hides chat are all there on return ({steps} of 3)")
            head = page.locator("#claude-live-away .agent-live-trace__heading").inner_text()
            check(head.lower().endswith("3 steps"), f"the harness card counts the rows it shows ({head!r})")
            kept = page.locator('#conversation [data-role="consult-summary"]').count()
            if up:
                page.evaluate("() => { const c = document.getElementById('conversation'); c.scrollTop = c.scrollHeight; }")
                wait(100)
                frame({**turn, "turn_no": 42, "llm_response": "The next turn."})
                wait(200)
            left = page.locator('#conversation [data-role="consult-summary"]').count()
            check(kept == int(up) and left == 0,
                  f"a consult goes live behind another tab, {'scrolled up: its old summary goes at the next turn' if up else 'at the bottom: its old summary is gone on return'} ({kept}, then {left})")

        # The thread is not on the page for two steps, then back for one. The card must count the one row it shows.
        fresh()
        page.evaluate("() => { const c = document.getElementById('conversation'); window.heldThread = [c, c.parentNode, c.nextSibling]; c.remove(); }")
        for _ in range(2):
            frame({"kind": "claude_step", "correlation_id": "gone", "step": step})
        wait(200)
        page.evaluate("() => { const [c, parent, next] = window.heldThread; parent.insertBefore(c, next); }")
        frame({"kind": "claude_step", "correlation_id": "gone", "step": step})
        wait(200)
        rows = page.locator("#claude-live-gone .agent-live-trace__step")
        head = page.locator("#claude-live-gone .agent-live-trace__heading").inner_text() if rows.count() else ""
        first = rows.first.inner_text() if rows.count() else ""
        check(rows.count() == 1 and head.lower().endswith("1 step") and first.startswith("#0 "),
              f"two harness steps with no thread, then one with it: the card counts the row it shows ({rows.count()} row, {head!r}, {first[:12]!r})")

        # She presses Clear while a turn is running. The thread stays on the page, empty; the next step starts a new card.
        fresh()
        for _ in range(2):
            frame({"kind": "claude_step", "correlation_id": "wiped", "step": step})
        rows = page.locator("#claude-live-wiped .agent-live-trace__step")
        wait(200)
        had = rows.count()
        page.evaluate("() => document.getElementById('clearButton').click()")   # it sits in a dialog that is closed here
        left = page.evaluate("() => document.getElementById('conversation').children.length")
        frame({"kind": "claude_step", "correlation_id": "wiped", "step": step})
        wait(200)
        head = page.locator("#claude-live-wiped .agent-live-trace__heading").inner_text() if rows.count() else ""
        first = rows.first.inner_text() if rows.count() else ""
        check(had == 2 and left == 0 and rows.count() == 1 and head.lower().endswith("1 step") and first.startswith("#0 "),
              f"Clear pressed mid-turn: the next step's card counts the row it shows ({had} rows, {left} left, then {rows.count()} row, {head!r}, {first[:12]!r})")

        # She opens a thread at the bottom and reads from its top. A late picture or a tab switch must not carry her to the end.
        for name in ("a late picture", "a message while another tab was open"):
            fresh()
            frame({"kind": "session_thread_turn", "thread_id": "t1", "title": "feat: a long review", "status": "asked",
                   "speaker": "orion", "turn_id": "z1", "text": "Why?"})
            wait(200)
            page.locator('#conversation [data-role="session-thread"] button').first.click()
            wait(500)
            top = page.evaluate(scroll_top)
            if name == "a late picture":
                frame({"kind": "orion_paint", "correlation_id": "p2", "llm_response": "Painted.\n\n![painted](/api/chat/attachments/smoke-late)"})
                page.wait_for_function("() => Array.from(document.querySelectorAll('#conversation img')).some(i => i.complete && i.naturalHeight > 0)")
            else:
                page.evaluate("() => { location.hash = '#service-logs'; }")
                page.locator("#conversation").wait_for(state="hidden")
                say("While away. " + long)
                wait(200)
                page.evaluate("() => { location.hash = '#hub'; }")
                page.locator("#conversation").wait_for(state="visible")
            wait(300)
            now, g = page.evaluate(scroll_top), page.evaluate(gap)
            check(abs(now - top) <= 2 and g > 1000, f"reading a thread she opened at the bottom: {name} does not move her (top {top} -> {now}, gap {g})")

        # A review she asked for opens by itself and its turns load after it. Chat follows them.
        fresh()
        frame({"kind": "session_thread_turn", "thread_id": "t1", "title": "feat: a long review", "status": "asked", "speaker": "orion",
               "turn_id": "z2", "text": "Why?", "meta": {"open_in_chat": True}})
        page.wait_for_function("() => document.querySelectorAll('[data-role=\"session-thread-turn\"]').length >= 40")
        wait(200)
        g = page.evaluate(gap)
        say("After the review. " + long)
        wait(200)
        check(g <= 1 and page.evaluate(gap) <= 1, f"at the bottom: a review she asked for is followed, and so is the next message (gap {g}, then {page.evaluate(gap)})")

        # Something happens while a picture is halfway: it has its height but has not loaded.
        for name in ("a live harness step", "a click in the chat"):
            fresh()
            frame({"kind": "orion_paint", "correlation_id": "p3", "llm_response": "Painted.\n\n![painted](/api/chat/attachments/smoke-slow)"})
            page.wait_for_function("() => { window.pic = document.querySelector('#conversation img'); return window.pic && window.pic.naturalHeight === 500; }")
            # Off the bottom, because the picture took its height, and not by her doing.
            halfway = page.evaluate("() => !window.pic.complete") and page.evaluate(gap) > 40
            if name == "a click in the chat":
                page.evaluate("() => document.querySelector('#conversation').lastElementChild.click()")
            else:
                frame({"kind": "claude_step", "correlation_id": "slow", "step": step})
            page.wait_for_function("() => window.pic.complete")
            wait(200)
            g = page.evaluate(gap)
            say("After the picture. " + long)
            wait(200)
            check(halfway and g <= 1 and page.evaluate(gap) <= 1,
                  f"at the bottom: {name} while a picture is halfway does not stop chat following (gap {g}, then {page.evaluate(gap)})")

        def last_chain() -> None:
            # A row each time she is at the bottom puts the live consult at the end of the thread.
            fresh()
            frame({"kind": "consult_turn", "consult_id": "c1", "speaker": "Orion", "turn_no": TURNS + 1, "llm_response": "The newest turn."})
            wait(300)

        line = page.locator("[data-consult-preview]")

        # She opens the consult at the bottom and folds it again. She is back at the bottom, so chat follows.
        for name in ("another tab", "a taller composer"):
            last_chain()
            line.click()
            wait(700)   # past the double-click guard
            opened = page.evaluate(gap)
            line.click()
            wait(300)
            closed = page.evaluate(gap)
            if name == "another tab":
                page.evaluate("() => { location.hash = '#service-logs'; }")
                page.locator("#conversation").wait_for(state="hidden")
                say("While away. " + long)
                wait(200)
                page.evaluate("() => { location.hash = '#hub'; }")
                page.locator("#conversation").wait_for(state="visible")
            else:
                page.evaluate("() => { document.getElementById('chatInput').style.height = '260px'; }")
                wait(200)
                say("After the composer. " + long)
            wait(300)
            check(opened > 1000 and closed <= 1 and page.evaluate(gap) <= 1,
                  f"a consult opened and folded at the bottom, then {name}: chat still follows (gap {opened}, {closed}, then {page.evaluate(gap)})")

        # A live step handled in the same moment as the click that opens the consult.
        last_chain()
        top = page.evaluate(scroll_top)
        page.evaluate("""(step) => { document.querySelector('[data-consult-preview]').click(); window.appendLiveClaudeStep('same', step); }""", step)
        wait(300)
        check(page.evaluate(gap) > 1000 and abs(page.evaluate(scroll_top) - top) <= 2,
              f"a live step in the same moment as her click does not carry her past what she opened (top {top} -> {page.evaluate(scroll_top)})")

        # She opens a consult joined midway before its earlier turns are in, in a chat short enough to fit.
        page.set_viewport_size({"width": 1440, "height": 1000})
        sockets.clear()
        page.goto("http://hub.smoke/")
        page.wait_for_selector('#conversation [data-role="consult-summary"]', timeout=20000)
        wait(1000)
        frame({"kind": "consult_turn", "consult_id": "mid1", "speaker": "Claude", "turn_no": TURNS + 1, "llm_response": "The newest turn."})
        line.wait_for()
        line.click()
        wait(200)
        fits = page.evaluate(gap)
        late.pop().fulfill(status=200, body=json.dumps({"turns": _turns("Mid")}), content_type="application/json")
        page.wait_for_function("() => document.querySelectorAll('[data-consult-detail] [data-role=\"consult\"]').length > 40")
        wait(200)
        top = page.evaluate(scroll_top)
        say("The next message. " + long)
        wait(300)
        check(fits == 0 and page.evaluate(gap) > 1000 and abs(page.evaluate(scroll_top) - top) <= 2,
              f"a consult she opened before its earlier turns came: the next message does not carry her to its end (top {top} -> {page.evaluate(scroll_top)})")

        # More page-load threads than fit: the page opens at the newest. Their list comes last, so no later row
        # can bring her to the end for it.
        many_threads["on"] = True
        page.goto("http://hub.smoke/")
        page.wait_for_selector('#conversation [data-role="consult-summary"]', timeout=20000)
        wait(1000)
        late.pop().fulfill(status=200, content_type="application/json", body=json.dumps({"threads": [
            {"thread_id": f"m{i}", "title": f"feat: review {i}", "session_name": "wt-a", "status": "asked",
             "updated_at": f"2026-12-09T01:00:{i:02d}Z"} for i in range(40)]}))
        page.wait_for_function("() => document.querySelectorAll('[data-role=\"session-thread\"]').length === 40")
        wait(300)
        tall = page.evaluate("() => { const c = document.getElementById('conversation'); return c.scrollHeight - c.clientHeight; }")
        check(tall > 200 and page.evaluate(gap) <= 1, f"page load with 40 threads opens at the newest (thread overflows by {tall} px, gap {page.evaluate(gap)})")

        armed(page, "main page")

        # With a scrollbar that has a width, opening a consult in a short chat brings one in,
        # which narrows the thread. She must stay at the top of what she opened.
        many_threads["on"] = False
        # Playwright hides scrollbars or draws them over the text. Each browser needs its own way to a real one:
        # Firefox a window on a screen (xvfb-run in CI) and WebKit a style rule. Without one this must fail, not skip.
        screen = bool(os.environ.get("DISPLAY"))
        how = {"chromium": {"args": local_ok, "ignore_default_args": ["--hide-scrollbars"]},
               "firefox": {"headless": not screen, "firefox_user_prefs": {"ui.useOverlayScrollbars": 0, "widget.gtk.overlay-scrollbars.enabled": False}},
               "webkit": {}}[engine]
        if engine == "firefox" and not screen:
            print("INFO no DISPLAY: Firefox has no scrollbar with a width, so the check of it fails. Put xvfb-run -a in front.")
        wide = getattr(p, engine).launch(**how)
        page = wide.new_page(viewport={"width": 1440, "height": 1000})
        trap(page)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        # The resize and the click's own look race. Hold the look back, so the resize always comes first.
        page.add_init_script("const later = window.setTimeout; window.setTimeout = (f, ms, ...a) => later(f, ms || 80, ...a);")
        page.route_web_socket("**/ws", lambda ws: sockets.append(ws))
        page.route("**/*", handle)
        sockets.clear()
        page.goto("http://hub.smoke/")
        page.wait_for_selector('#conversation [data-role="consult-summary"]', timeout=20000)
        wait(1000)
        for t in _turns("Live"):
            frame({"kind": "consult_turn", "consult_id": "c1", "speaker": t["speaker"], "turn_no": t["turn_no"], "llm_response": t["text"]})
        wait(300)
        width = "() => document.getElementById('conversation').clientWidth"
        size = page.evaluate("() => [innerWidth, innerHeight]")   # a window can be cut to its screen
        check(size == [1440, 1000], f"the page with real scrollbars has the size asked for ({size[0]} x {size[1]})")
        if engine == "webkit":
            page.add_style_tag(content="::-webkit-scrollbar { width: 15px; }")
            wait(50)
        w, g = page.evaluate(width), page.evaluate(gap)
        page.locator("[data-consult-preview]").click()
        wait(300)
        check(g == 0 and page.evaluate(width) < w and page.evaluate(scroll_top) == 0,
              f"opening a consult in a short chat: the scrollbar it brings does not move her (width {w} -> {page.evaluate(width)}, top {page.evaluate(scroll_top)})")
        armed(page, "page with real scrollbars")
        wide.close()

        # Without chat-scroll.js her message to Orion never leaves the page. The page must say so, not just keep it in the box.
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        trap(page)
        sent: list = []
        page.route_web_socket("**/ws", lambda ws: ws.on_message(lambda m: sent.append(str(m))))
        page.route("**/*", handle)
        page.route("**/chat-scroll.js*", lambda route: route.fulfill(status=404, body=""))
        page.goto("http://hub.smoke/")
        page.wait_for_selector("#conversation", state="visible", timeout=20000)
        wait(1000)
        page.fill("#chatInput", "zebra")
        page.press("#chatInput", "Enter")
        wait(500)
        page.evaluate("() => { document.getElementById('clearButton').click(); }")   # Clear empties the thread, not the notice
        notice = page.locator('[data-role="chat-broken"]')
        shown = notice.inner_text() if notice.is_visible() else ""
        check("Reload the page" in shown and page.input_value("#chatInput") == "zebra" and not any("zebra" in m for m in sent),
              f"chat-scroll.js did not load: chat says to reload, and her words stay in the box ({shown[:60]!r})")

        armed(page, "page without chat-scroll.js")
        check(not jumps, f"only chat-scroll.js and her own fold or Reply scroll the chat ({len(jumps)} others: {sorted(set(jumps))[:3]})")
        check(not errors, f"no page errors ({errors[:2]})")
        browser.close()

    print("ok" if not failures else f"{len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(run(os.environ.get("CHAT_SCROLL_BROWSER", "").strip() or "chromium"))
