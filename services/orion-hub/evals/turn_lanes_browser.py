"""Real-browser check for several chat turns at once in Hub chat.

Loads the real templates/index.html and app.js in headless Chromium. Every /api/* call is answered here
and the chat websocket is a mock, so no Hub, bus or database is touched. The frames sent on the mock are
the ones Hub sends (turn_started, a final frame with state "idle", turn_closed); that Hub really sends
them is pinned by tests/test_turn_lanes.py.

It checks:

  1. One click picks Agent + Deep, one click goes back to Orion + Chat, and a send really uses that pair.
     When the deep route is not in the list, the button changes nothing and the status line says so.
     When it is down, the click says that too.
  2. With a deep and a chat turn running, each message has its own clock, Stop and Cockpit.
  3. The chat reply ends only the chat turn. The deep clock keeps going and Stop stays.
  4. A message's own Stop asks to stop that one message, "Stop all" asks for all of them, and the status
     line does not stay on "Stopping..." when the closing frame comes first.
  5. A crash that was already reported is not shown twice, and the message that failed says so.
  6. A spoken message gets its clock when its transcript arrives. When a reply has been spoken, the status
     line stops saying "Speaking..." while another turn still runs.
  7. When the socket drops, a message Hub has named waits ("reconnecting") and one Hub never named is lost, and both
     clocks freeze. A voice message with no transcript yet has no line of its own, so the page says what may have
     happened to it. After the reconnect the page names its open messages, the ones Hub gives back go on, the others
     are lost, and a message of this chat that the page did not have is drawn with the time she sent it.
     Stop on a message that was given back names it by its message id.
  7b. An attempt that gave no reply shows one line and takes its draft away. A reply Hub sends twice is drawn once.
  7c. Stop while the page reconnects asks the old connection at once, and the new one when Hub did not take it. A turn Hub
      stopped that way ends as stopped, not as lost. A Stop Hub refused is said. A service that is away is one line.
  8. The HTTP path keeps its own clock.
  6c. Sounds around the voice: a pulse repeats while a spoken reply is on its way, a slow reply is held until
     the rest can keep up, a chime comes just before the first words and only there, and the pulse is silent
     over the voice and after it. With TTS off there is no pulse, and a reply still held is dropped.
  9. A Hub from before turn_closed (it does not say "turn_closed_frames" when the socket opens) still ends
     a turn on its idle frame. The page is served from the checkout, so after a pull it can be newer than Hub.

Run (needs the `playwright` Python package and a Chromium for it; Tailwind comes from its CDN):

    python services/orion-hub/evals/turn_lanes_browser.py [--shot FILE.png]

Exit 0 on pass, 1 on any failed check.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import sys
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# localhost, because a page may only use the microphone on a secure origin.
ORIGIN = "http://localhost:59999"
DEEP = "deep.thinker.v1"


def run(shot: str | None = None) -> int:
    from claude_address_browser import render_index
    from playwright.sync_api import sync_playwright

    failures: list = []
    index_html = render_index()
    sockets: list = []
    sent: list = []
    cancels: list = []
    hellos: list = []
    state = {"routes": ["chat", "quick", "agent", DEEP], "cancel_closes_first": False, "refuses": 0}

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + label)
        if not cond:
            failures.append(label)

    def frame(obj: dict) -> None:
        sockets[-1].send(json.dumps(obj))

    def handle(route, request):
        url = request.url
        if url.startswith("https://cdn.tailwindcss.com") or url.startswith("https://fonts."):
            return route.continue_()
        if not url.startswith(ORIGIN):
            return route.abort()
        path = url[len(ORIGIN):].split("?", 1)[0] or "/"
        if path == "/":
            return route.fulfill(status=200, body=index_html, content_type="text/html")
        if path.startswith("/static/"):
            file = HUB / path.lstrip("/")
            if file.is_file():
                ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
                return route.fulfill(status=200, body=file.read_bytes(), content_type=ctype)
            return route.fulfill(status=404, body="")
        if path == "/api/llm-routes":
            body = {"default_route": "chat", "routes": [
                {"id": rid, "status": state.get("status", {}).get(rid, "up"), "served_by": "smoke", "backend": "smoke"} for rid in state["routes"]]}
            return route.fulfill(status=200, body=json.dumps(body), content_type="application/json")
        if path == "/api/chat/turn/cancel":
            body = request.post_data_json
            cancels.append(body)
            if state["cancel_closes_first"]:
                frame({"kind": "turn_closed", "client_turn_id": body.get("client_turn_id"), "stopped": True})
                time.sleep(0.2)
            took = state["refuses"] <= 0
            state["refuses"] -= 1
            return route.fulfill(status=200, content_type="application/json",
                                 body=json.dumps({"cancelled": took, "correlation_id": None, "stopped": int(took),
                                                  "stopped_ids": [body.get("client_turn_id")] if took else []}))
        if path == "/api/chat":
            time.sleep(0.5)
            return route.fulfill(status=200, content_type="application/json",
                                 body=json.dumps({"llm_response": "Answer over HTTP.", "correlation_id": "corr-http"}))
        if path == "/api/session":
            return route.fulfill(status=200, body=json.dumps({"session_id": "sess-smoke"}), content_type="application/json")
        if path.startswith("/api/"):
            return route.fulfill(status=200, body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    def on_socket(ws) -> None:
        sockets.append(ws)

        def on_message(raw) -> None:
            data = json.loads(raw)
            if data.get("type") != "session_hello":
                sent.append(data)
                return
            hellos.append(data)
            if not state.get("old_hub"):
                ws.send(json.dumps({"kind": "turns_resumed", "turns": state.get("resume", [])}))

        ws.on_message(on_message)
        ready = {"type": "connection_ready", "connection_id": f"conn-{len(sockets)}"}
        if not state.get("old_hub"):
            ready["turn_closed_frames"] = ready["turns_resumed_frames"] = True
        ws.send(json.dumps(ready))

    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
        page = browser.new_context(viewport={"width": 1440, "height": 1000}, permissions=["microphone"]).new_page()
        errors: list = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda dialog: (errors.append(f"dialog: {dialog.message}"), dialog.dismiss()))
        page.route_web_socket("**/ws", on_socket)
        page.route("**/*", handle)

        def load() -> None:
            sockets.clear(), sent.clear(), cancels.clear(), hellos.clear()
            page.goto(ORIGIN + "/")
            page.wait_for_selector("#conversation", state="visible", timeout=20000)
            page.wait_for_function("() => document.querySelectorAll('#hubComputeSelect option').length >= 3")
            page.wait_for_timeout(500)

        def send(text: str) -> dict:
            before = len(sent)
            page.fill("#chatInput", text)
            page.click("#sendButton")
            deadline = time.time() + 5
            while len(sent) == before and time.time() < deadline:
                page.wait_for_timeout(50)
            return sent[-1]

        def speak() -> dict:
            before = len(sent)
            page.dispatch_event("#recordButton", "pointerdown", {"pointerId": 1, "button": 0})
            page.wait_for_timeout(1500)
            page.dispatch_event("#recordButton", "pointerup", {"pointerId": 1, "button": 0})
            page.wait_for_timeout(1500)
            return sent[-1] if len(sent) > before else {}

        def message(text: str):
            return page.locator('#conversation [data-role="user"]', has_text=text)

        def clock(text: str) -> str:
            return message(text).locator(".om-turn-clock").inner_text()

        def ticking(text: str) -> bool:
            first = clock(text)
            page.wait_for_timeout(350)
            return clock(text) != first

        def pressed(mode: str) -> bool:
            return page.get_attribute(f'[data-hub-pair][data-mode="{mode}"]', "aria-pressed") == "true"

        def status() -> str:
            return page.inner_text("#status")

        def close(turn: dict, corr: str | None, stopped: bool = False) -> None:
            frame({"kind": "turn_closed", "client_turn_id": turn["client_turn_id"], "correlation_id": corr,
                   "stopped": stopped})
            page.wait_for_timeout(100)

        # 1 and 2
        load()
        page.click('[data-hub-pair][data-mode="agent"]')
        check(pressed("agent") and not pressed("orion"), "one click lights Agent + Deep")
        deep = send("Deep question")
        check(deep["mode"] == "agent" and deep["llm_route"] == DEEP, "that send goes to Agent on the deep thinker")
        page.click('[data-hub-pair][data-mode="orion"]')
        check(pressed("orion") and not pressed("agent"), "one click goes back to Orion + Chat")
        chat = send("Chat question")
        check(chat["mode"] == "orion" and chat["llm_route"] == "chat", "that send goes to Orion on chat")
        check(bool(deep["client_turn_id"]) and deep["client_turn_id"] != chat["client_turn_id"], "each send has its own id")
        check(not message("Deep question").get_by_role("button", name="Cockpit").is_visible(),
              "no Cockpit before the turn has a name")
        frame({"kind": "turn_started", "correlation_id": "corr-deep", "client_turn_id": deep["client_turn_id"], "mode": "agent"})
        frame({"kind": "turn_started", "correlation_id": "corr-chat", "client_turn_id": chat["client_turn_id"], "mode": "orion"})
        page.wait_for_timeout(100)
        for text in ("Deep question", "Chat question"):
            check(ticking(text), f"{text}: its own clock runs")
            check(message(text).get_by_role("button", name="Stop").is_visible()
                  and message(text).get_by_role("button", name="Cockpit").is_visible(), f"{text}: its own Stop and Cockpit")
        check(page.inner_text("#stopButton") == "Stop all", "the top button reads Stop all")
        if shot:
            page.screenshot(path=shot)

        # 3
        frame({"type": "final", "llm_response": "The chat answer.", "correlation_id": "corr-chat", "mode": "orion", "state": "idle"})
        page.wait_for_timeout(100)
        check(status() == "Working on 2 messages...", f"an idle frame does not say Ready while turns run ({status()!r})")
        close(chat, "corr-chat")
        check(not ticking("Chat question"), "the finished chat clock stands still")
        check(message("Chat question").get_by_role("button", name="Stop").count() == 0, "the finished message lost its Stop")
        check(ticking("Deep question"), "the deep clock keeps running")
        check(page.is_visible("#stopButton") and page.inner_text("#stopButton") == "Stop", "the top button is Stop again")

        # 4
        message("Deep question").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(200)
        check(cancels[-1] == {"connection_id": "conn-1", "client_turn_id": deep["client_turn_id"], "correlation_id": "corr-deep"},
              "Stop names its own message")
        check(status() == "Stopping...", f"the status line says Stopping ({status()!r})")
        close(deep, "corr-deep", stopped=True)
        check("stopped" in clock("Deep question"), "the clock says the turn was stopped")
        check(status() == "Ready." and not page.is_visible("#stopButton"), f"nothing runs any more ({status()!r})")
        state["cancel_closes_first"] = True
        send("Stopped at once")
        message("Stopped at once").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(500)
        check(status() == "Stopped.", f"closing frame first: the line does not stay on Stopping ({status()!r})")
        state["cancel_closes_first"] = False
        first, second = send("Waiting one"), send("Waiting two")
        page.click("#stopButton")
        page.wait_for_timeout(200)
        check(cancels[-1] == {"connection_id": "conn-1"}, "Stop all names no message, so Hub stops every one")
        close(first, None, stopped=True), close(second, None, stopped=True)

        # 5
        crashed = send("Crashing question")
        frame({"type": "turn_error", "phase": "harness", "error": "it broke", "correlation_id": "corr-crash"})
        frame({"type": "turn_error", "phase": "hub", "error": "hub_turn_failed", "correlation_id": "corr-crash", "state": "idle"})
        close(crashed, "corr-crash")
        check(page.locator("#conversation", has_text="it broke").count() == 1
              and "hub_turn_failed" not in page.inner_text("#conversation"), "a crash shows one error line")
        failed = send("Failing question")
        frame({"kind": "turn_started", "correlation_id": "corr-failed", "client_turn_id": failed["client_turn_id"], "mode": "orion"})
        frame({"type": "turn_error", "phase": "harness", "error": "no answer", "correlation_id": "corr-failed"})
        close(failed, "corr-failed")
        check("failed" in clock("Failing question"), "the message that failed says so")
        frame({"type": "turn_error", "phase": "hub", "error": "hub_turn_failed", "correlation_id": "corr-crash-2", "state": "idle"})
        page.wait_for_timeout(100)
        check("hub_turn_failed" in page.inner_text("#conversation"), "a crash nothing else reported is shown")

        # 6
        spoken = speak()
        check(bool(spoken.get("audio")) and bool(spoken.get("client_turn_id")), "a spoken message is sent with its own id")
        if spoken.get("client_turn_id"):
            check(page.is_visible("#stopButton"), "it can be stopped before it has a line on the page")
            frame({"transcript": "Spoken question", "is_text_input": False, "client_turn_id": spoken["client_turn_id"]})
            page.wait_for_timeout(100)
            check(ticking("Spoken question"), "its clock appears with the transcript")
            close(spoken, "corr-voice")

        # 6b, speech ends while another turn runs
        slow = send("Slow question")
        clip = io.BytesIO()
        with wave.open(clip, "wb") as out:
            out.setnchannels(1), out.setsampwidth(2), out.setframerate(8000), out.writeframes(b"\0\0" * 4000)
        frame({"state": "speaking", "audio_response": base64.b64encode(clip.getvalue()).decode()})
        page.wait_for_timeout(150)
        check(status() == "Speaking...", f"a spoken reply says Speaking ({status()!r})")
        page.wait_for_timeout(2500)
        check(status() == "Processing...", f"after the speech the line is about the running turn ({status()!r})")
        close(slow, None)

        # 6c, the sounds around the voice
        page.evaluate("""() => {
            window.__sounds = [];
            const note = (kind, node, at) => window.__sounds.push({kind, at: Math.max(at || 0, node.context.currentTime),
                freq: node.frequency ? Math.round(node.frequency.value) : 0});
            const osc = AudioScheduledSourceNode.prototype.start, buf = AudioBufferSourceNode.prototype.start;
            OscillatorNode.prototype.start = function (at) { note('note', this, at); return osc.call(this, at); };
            AudioBufferSourceNode.prototype.start = function (at) { note('voice', this, at); return buf.call(this, at); };
        }""")

        def sounds(kind: str, *freqs: int) -> list:
            return [s["at"] for s in page.evaluate("() => window.__sounds")
                    if s["kind"] == kind and (not freqs or s["freq"] in freqs)]

        def part(corr: str, index: int, render_ms: int) -> None:
            frame({"state": "speaking", "correlation_id": corr, "audio_response": base64.b64encode(clip.getvalue()).decode(),
                   "tts_meta": {"duration_sec": 0.5, "metadata": {"synthesis_ms": render_ms}},
                   "chunk_index": index, "chunk_total": 3, "chunk_chars": [10, 10, 10]})

        def read_aloud(on: bool) -> None:  # the switch sits in a closed panel
            page.evaluate("""on => { const box = document.getElementById('textToSpeechToggle');
                if (box.checked !== on) { box.checked = on; box.dispatchEvent(new Event('change', {bubbles: true})); } }""", on)

        read_aloud(True)
        aloud = send("Say it aloud")
        page.wait_for_timeout(6000)
        pulse = sounds("note", 392, 440)
        check(len(pulse) == 6 and 0.6 < pulse[2] - pulse[0] < 0.8 and 3.5 < pulse[3] - pulse[0] < 4.5,
              f"a pulse of three notes repeats every 4 s while Orion works {[round(t - pulse[0], 2) for t in pulse]}")
        frame({"kind": "tts_pending", "correlation_id": "corr-aloud"})
        close(aloud, "corr-aloud")
        part("corr-aloud", 0, 8000)
        page.wait_for_timeout(300)
        check(not sounds("voice") and status() == "Getting the voice ready...",
              f"a voice made slower than it plays is held, and the line says so ({status()!r})")
        page.wait_for_timeout(4000)
        check(len(sounds("note", 392, 440)) > 6, "the pulse goes on while the voice is being made")
        part("corr-aloud", 1, 8000), part("corr-aloud", 2, 8000)
        frame({"kind": "tts_finished", "correlation_id": "corr-aloud"})
        page.wait_for_timeout(5000)
        voice, chime, pulse = sounds("voice"), sounds("note", 523, 784), sounds("note", 392, 440)
        check(len(voice) == 3 and voice[-1] - voice[0] < 1.6, f"then all three parts play without a stop {voice}")
        check(len(chime) == 2 and bool(voice) and 0.8 < voice[0] - chime[0] < 1.4, f"one chime, about a second before the first word {chime}")
        check(bool(chime) and max(pulse) < chime[0] + 0.8, "no pulse over the voice or after it")
        dropped = send("Say it, then do not")
        frame({"kind": "tts_pending", "correlation_id": "corr-dropped"})
        close(dropped, "corr-dropped")
        part("corr-dropped", 0, 8000)
        page.wait_for_timeout(300)
        read_aloud(False)
        part("corr-dropped", 1, 8000), part("corr-dropped", 2, 8000)
        frame({"kind": "tts_finished", "correlation_id": "corr-dropped"})
        page.wait_for_timeout(2500)
        check(len(sounds("voice")) == 3 and status() == "Ready.",
              f"turning TTS off drops a reply that was held, and its later parts ({status()!r})")
        quiet = len(sounds("note", 392, 440))
        silent = send("Just text")
        page.wait_for_timeout(2500)
        check(len(sounds("note", 392, 440)) == quiet, "no pulse when TTS is off")
        close(silent, None)

        # A new page with a Hub from before the plan: no tts_pending, no chunk_chars.
        read_aloud(True)
        before = len(sounds("voice")), len(sounds("note", 523, 784))
        unplanned = send("No plan question")
        close(unplanned, "corr-unplanned")
        frame({"state": "speaking", "correlation_id": "corr-unplanned", "audio_response": base64.b64encode(clip.getvalue()).decode(),
               "tts_meta": {"duration_sec": 0.5, "metadata": {"synthesis_ms": 8000}}})
        page.wait_for_timeout(2500)
        check((len(sounds("voice")), len(sounds("note", 523, 784))) == (before[0] + 1, before[1] + 2),
              "a slow clip from an older Hub is not held, and still gets its chime")
        muted = send("Muted question")
        frame({"kind": "turn_started", "correlation_id": "corr-muted", "client_turn_id": muted["client_turn_id"], "mode": "orion"})
        page.wait_for_timeout(100)
        read_aloud(False)
        read_aloud(True)
        later = send("Later question")
        frame({"kind": "tts_pending", "correlation_id": "corr-later"})
        close(later, "corr-later")
        close(muted, "corr-muted")
        for index in range(3):
            part("corr-later", index, 100)
        frame({"kind": "tts_finished", "correlation_id": "corr-later"})
        page.wait_for_timeout(4000)
        check(len(sounds("voice")) == 7, "a turn she silenced does not silence a later reply")
        read_aloud(False)

        # 7
        send("Cut off question")
        for text, corr in (("Kept question", "corr-kept"), ("Gone question", "corr-gone")):
            frame({"kind": "turn_started", "correlation_id": corr, "client_turn_id": send(text)["client_turn_id"], "mode": "orion"})
        voice = speak()
        # What Hub will say it still has: one message of this page, and one this page never had.
        earlier = datetime.now(timezone.utc) - timedelta(minutes=5)
        state["resume"] = [
            {"correlation_id": "corr-kept", "message": "Kept question", "sent_at": earlier.isoformat(), "mode": "orion", "attachments": []},
            {"correlation_id": "corr-other", "message": "Sent before the page closed", "sent_at": earlier.isoformat(), "mode": "orion", "attachments": []}]
        sockets[-1].close()
        page.wait_for_timeout(200)
        shown = page.inner_text("#conversation")
        check(bool(voice.get("audio")) and shown.count("The connection dropped before your voice message") == 1
              and "If Orion had already started on it" in shown and "not answered: send it again" in shown,
              "a voice message lost before its transcript says both what may have happened and what to do")
        check("connection lost" in clock("Cut off question") and not ticking("Cut off question"), "a dropped socket freezes the clock and says so")
        for text in ("Kept question", "Gone question"):
            check("reconnecting" in clock(text) and not ticking(text), f"{text}: waits for the next socket ({clock(text)!r})")
        page.wait_for_timeout(2500)
        check(len(sockets) == 2, "the page reconnected")
        check(sorted(hellos[-1].get("open_turns") or []) == ["corr-gone", "corr-kept"], f"it names its open messages ({hellos[-1]})")
        check("reconnecting" not in clock("Kept question") and ticking("Kept question"), "the message Hub gives back goes on")
        check(message("Kept question").count() == 1, "and it is not drawn a second time")
        check("connection lost" in clock("Gone question") and not ticking("Gone question"), "the one Hub does not have is lost")
        check(message("Sent before the page closed").count() == 1 and clock("Sent before the page closed").startswith("5m"),
              f"a message this page did not have is drawn, timed from when she sent it ({clock('Sent before the page closed')!r})")
        message("Sent before the page closed").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(200)
        check(cancels[-1].get("connection_id") == "conn-2" and cancels[-1].get("correlation_id") == "corr-other",
              f"its Stop names it by its message id ({cancels[-1]})")
        # Hub's own id for a resumed message is not the page's.
        frame({"kind": "turn_closed", "client_turn_id": "resumed-1", "correlation_id": "corr-other", "stopped": True})
        page.wait_for_timeout(100)
        check("stopped" in clock("Sent before the page closed"), "and it closes by its message id")

        # 7b
        frame({"type": "draft_preview", "correlation_id": "corr-kept", "draft_text": "Half an answer"})
        page.wait_for_timeout(100)
        check("Half an answer" in page.inner_text("#conversation"), "the first attempt's draft shows")
        frame({"type": "turn_retry", "correlation_id": "corr-kept", "attempt_correlation_id": "corr-kept-a1", "attempt": 1,
               "next_attempt": 2, "max_attempts": 3, "reason": "cut_short_will_retry"})
        page.wait_for_timeout(100)
        shown = page.inner_text("#conversation")
        check(shown.count("Attempt 1 gave no reply (it was cut off before the end). Trying again: attempt 2 of 3.") == 1,
              "a retry says so in one line")
        check("Half an answer" not in shown, "and takes the failed attempt's draft away")
        check(ticking("Kept question"), "and the clock goes on through the retry")
        reply = {"type": "final", "llm_response": "The kept answer.", "correlation_id": "corr-kept",
                 "attempt_correlation_id": "corr-kept-a2", "attempt": 2, "mode": "orion"}
        frame(reply), frame(reply)
        frame({"kind": "turn_closed", "client_turn_id": "resumed-2", "correlation_id": "corr-kept", "stopped": False})
        page.wait_for_timeout(150)
        check(page.inner_text("#conversation").count("The kept answer.") == 1, "a reply Hub sends twice is drawn once")
        check(not ticking("Kept question") and "·" not in clock("Kept question"), f"it ends as answered ({clock('Kept question')!r})")
        check(not page.is_visible("#stopButton"), "nothing runs any more")
        state["resume"] = []
        again = send("After reconnect")
        check(ticking("After reconnect"), "a new turn runs after the reconnect")
        close(again, None)

        # 7c
        late = send("Stopped while away")
        frame({"kind": "turn_started", "correlation_id": "corr-late", "client_turn_id": late["client_turn_id"], "mode": "orion"})
        frame({"type": "turn_service", "correlation_id": "corr-late", "service": "orion-durable-runs", "reachable": False})
        page.wait_for_timeout(100)
        check(page.inner_text("#conversation").count("Hub can not reach orion-durable-runs") == 1, "a service that is away is one line")
        state["resume"] = [{"correlation_id": "corr-late", "message": "Stopped while away",
                            "sent_at": datetime.now(timezone.utc).isoformat(), "mode": "orion", "attachments": []}]
        asked, late_ids = len(cancels), {"client_turn_id": late["client_turn_id"], "correlation_id": "corr-late"}
        old, state["refuses"] = f"conn-{len(sockets)}", 2    # Hub restarted: the old connection is unknown, and the first ask on the new one is too early
        sockets[-1].close()
        page.wait_for_timeout(200)
        message("Stopped while away").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(200)
        check(cancels[asked:] == [{"connection_id": old, **late_ids}], f"Stop while the page reconnects asks the old connection at once ({cancels[asked:]})")
        check(status() == "Stopping when the connection is back." and "reconnecting to stop" in clock("Stopped while away"),
              f"Hub did not take it: it says when it stops ({status()!r}, {clock('Stopped while away')!r})")
        page.wait_for_timeout(3500)
        check(cancels[asked + 1:] == [{"connection_id": f"conn-{len(sockets)}", **late_ids}] * 2,
              f"and is sent on the new connection, once more after a no ({cancels[asked + 1:]})")
        close(late, "corr-late", stopped=True)
        check("stopped" in clock("Stopped while away") and "reconnecting" not in clock("Stopped while away"),
              f"the clock says stopped ({clock('Stopped while away')!r})")

        state["resume"], state["refuses"] = [], 0
        live = send("Live while away")
        frame({"kind": "turn_started", "correlation_id": "corr-live", "client_turn_id": live["client_turn_id"], "mode": "orion"})
        page.wait_for_timeout(100)
        asked = len(cancels)
        sockets[-1].close()
        page.wait_for_timeout(200)
        message("Live while away").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(2800)
        check(len(cancels) == asked + 1, f"a live turn is stopped on the old connection, and only there ({cancels[asked:]})")
        check(clock("Live while away").endswith("· stopped"), f"it ends as stopped, not as lost ({clock('Live while away')!r})")

        no = send("Refused stop")
        state["refuses"] = 1
        message("Refused stop").get_by_role("button", name="Stop").click()
        page.wait_for_timeout(200)
        check(status().startswith("Not everything stopped.") and ticking("Refused stop"), f"a Stop Hub refused is said ({status()!r})")
        close(no, None)

        # 1, the deep route missing
        state["routes"] = ["chat", "quick", "agent"]
        load()
        page.click('[data-hub-pair][data-mode="agent"]')
        check(not pressed("agent") and DEEP in status() and "not in the Compute list" in status(),
              f"a missing deep route is said, not hidden ({status()!r})")
        check(page.input_value("#hubModeSelect") == "orion" and page.input_value("#hubComputeSelect") == "chat",
              "and it leaves Mode and Compute alone")
        state["routes"], state["status"] = ["chat", "quick", DEEP], {DEEP: "down"}
        load()
        page.click('[data-hub-pair][data-mode="agent"]')
        check(pressed("agent") and "is down" in status(), f"a deep route that is down is said at the click ({status()!r})")

        # 9, a Hub from before turn_closed
        state["routes"], state["status"], state["old_hub"] = ["chat", "quick", "agent", DEEP], {}, True
        load()
        page.click('[data-hub-pair][data-mode="orion"]')
        send("Old Hub question")
        check(ticking("Old Hub question"), "old Hub: the clock runs")
        frame({"llm_response": "The old answer.", "correlation_id": "corr-old", "mode": "orion", "state": "idle"})
        page.wait_for_timeout(150)
        check(not ticking("Old Hub question") and message("Old Hub question").get_by_role("button", name="Stop").count() == 0,
              "old Hub: its idle frame ends the turn")
        check(status() == "Ready." and not page.is_visible("#stopButton"), f"old Hub: nothing runs any more ({status()!r})")
        state["old_hub"] = False
        load()

        # 8
        page.evaluate("""() => { window.WebSocket = class {
            static CONNECTING = 0; static OPEN = 1; static CLOSED = 3;
            constructor() { this.readyState = 3; setTimeout(() => this.onclose && this.onclose({code: 1006}), 0); }
            close() {} }; }""")
        sockets[-1].close()
        page.click('[data-hub-pair][data-mode="orion"]')
        page.fill("#chatInput", "Over HTTP")
        page.click("#sendButton")
        page.wait_for_selector("text=Answer over HTTP.", timeout=25000)
        page.wait_for_timeout(200)
        check(not ticking("Over HTTP") and message("Over HTTP").get_by_role("button", name="Stop").count() == 0,
              "the HTTP clock stops with its reply and never had a Stop")

        check(not errors, f"no page errors or dialogs {errors}")
        browser.close()

    print(f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[sys.argv.index("--shot") + 1] if "--shot" in sys.argv else None))
