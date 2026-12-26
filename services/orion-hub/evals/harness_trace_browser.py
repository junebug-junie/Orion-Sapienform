"""Real-browser smoke for the live harness card in Hub chat (static/js/agent-claude-trace.js).

The real index.html, app.js and style.css in headless Chromium, with /api/* answered here and a mock chat websocket:
no Hub, bus or database. Frames have the shape HarnessStepRelay sends. It checks a click on a long Bash step, an
Agent's child steps under the Agent, the line for lost steps, a dropped socket, and the same card behind the reply's Harness button.

    python services/orion-hub/evals/harness_trace_browser.py     # exit 0 on pass, 1 on any failed check
"""

from __future__ import annotations

import json
import mimetypes
import sys
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
CORR = "turn-smoke"
LONG = "docker inspect orion-athena-hub --format " + "'{{.State.StartedAt}}' " * 20 + "| tail -1"


def _blocks(kind: str, *blocks: dict, **raw) -> dict:
    return {"type": kind, "raw": {"type": kind, "message": {"content": list(blocks)}, **raw}}


STEPS = {
    0: _blocks("assistant", {"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": LONG}}),
    1: _blocks("assistant", {"type": "tool_use", "id": "a1", "name": "Agent",
                             "input": {"description": "Check the lease", "prompt": "Read the lease code."}}),
    2: _blocks("user", {"type": "text", "text": "Read the lease code."}, parent_tool_use_id="a1"),
    5: _blocks("assistant", {"type": "text", "text": "Done looking."}),
}


def run() -> int:
    from claude_address_browser import render_index
    from playwright.sync_api import sync_playwright

    failures: list = []
    index_html = render_index()

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + label)
        if not cond:
            failures.append(label)

    def handle(route, request):
        if not request.url.startswith("http://hub.smoke/"):
            return route.abort()
        path = "/" + request.url.split("/", 3)[3].split("?", 1)[0]
        if path == "/":
            return route.fulfill(body=index_html, content_type="text/html")
        file = HUB / path.lstrip("/")
        if path.startswith("/static/") and file.is_file():
            return route.fulfill(body=file.read_bytes(),
                                 content_type=mimetypes.guess_type(str(file))[0] or "application/octet-stream")
        if path == "/api/session":
            return route.fulfill(body=json.dumps({"session_id": "sess-smoke"}), content_type="application/json")
        if path.startswith("/api/"):
            return route.fulfill(body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    sockets: list = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", handle)
        page.route_web_socket("**/ws*", lambda ws: sockets.append(ws))
        page.goto("http://hub.smoke/")
        page.wait_for_function("() => typeof window.appendLiveClaudeStep === 'function'")
        page.wait_for_timeout(1000)
        if not sockets:
            check(False, "the page opened its chat websocket")
            return 1

        def frame(body: dict) -> None:
            sockets[-1].send(json.dumps(body))

        for index, step in STEPS.items():   # 3 and 4 are lost on the way
            frame({"kind": "claude_step", "mode": "orion", "correlation_id": CORR, "step_index": index, "step": step})
        card = f"#claude-live-{CORR}"
        page.wait_for_function("(s) => document.querySelectorAll(s).length === 4", arg=f"{card} .agent-live-trace__step")

        def looks_right(root: str, where: str, numbers: list) -> None:
            top = page.locator(f"{root} .agent-live-trace__steps > *")
            texts = [t.strip() for t in top.locator("> .agent-live-trace__step-line").all_inner_texts()]
            check([t.split(" ", 1)[0] for t in texts] == numbers, f"{where}: top rows carry the motor's numbers ({texts})")
            notes = page.locator(f"{root} .agent-live-trace__note").all_inner_texts()
            check("Steps #3 to #4 are not in this card (2 steps)." in notes, f"{where}: the lost steps are named ({notes})")
            child = page.locator(f"{root} .agent-live-trace__children .agent-live-trace__step-line").all_inner_texts()
            check(bool(child) and child[0].startswith("#2 "), f"{where}: the Agent's child sits under it ({child})")
            bash = top.nth(0)
            body = bash.locator("> .agent-live-trace__step-detail")
            before = body.is_visible()
            bash.locator("> .agent-live-trace__step-line").click()
            check(not before and body.is_visible() and LONG in body.inner_text(), f"{where}: a click opens the whole Bash command")
            bash.locator("> .agent-live-trace__step-line").click()
            check(not body.is_visible(), f"{where}: a second click closes it")

        looks_right(card, "live card", ["#0", "#1", "#5"])

        # The socket drops mid-turn; #6 goes to nobody. The page connects again and the same card goes on.
        sockets[-1].close()
        for _ in range(100):
            if len(sockets) > 1:
                break
            page.wait_for_timeout(100)
        check(len(sockets) > 1, "the page connects again after the socket drops")
        frame({"kind": "claude_step", "mode": "orion", "correlation_id": CORR, "step_index": 7,
               "step": _blocks("tool_progress", tool_name="Agent", parent_tool_use_id="a1")})
        page.wait_for_function("(s) => document.querySelectorAll(s).length === 5", arg=f"{card} .agent-live-trace__step")
        notes = page.locator(f"{card} .agent-live-trace__note").all_inner_texts()
        child = page.locator(f"{card} .agent-live-trace__children .agent-live-trace__step-line").all_inner_texts()
        check("Step #6 is not in this card." in notes and len(child) == 2 and child[1].startswith("#7 "),
              f"after a reconnect the earlier steps stay, the lost one is named and a child still nests ({notes}, {child})")
        frame({"type": "final", "correlation_id": CORR, "mode": "orion", "llm_response": "The lease is fine.",
               "finalize_ran": True, "harness_step_count": 10})
        button = page.locator('#conversation button[aria-label="Open FCC harness trace"]')
        button.wait_for(state="attached")
        check(page.locator(f"#conversation {card}").count() == 0, "the card leaves the thread when the reply lands")
        button.evaluate("(b) => b.click()")
        page.locator("#chatMessageExpandModalBody .agent-live-trace").wait_for(state="visible")
        looks_right("#chatMessageExpandModalBody", "Harness button", ["#0", "#1", "#5"])
        notes = page.locator("#chatMessageExpandModalBody .agent-live-trace__note").all_inner_texts()
        check("Steps #8 to #9 are not in this card (2 steps)." in notes, f"steps lost at the end are named ({notes})")
        check(not errors, f"no page errors ({errors})")
        browser.close()
    print(f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run())
