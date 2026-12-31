"""Real-browser check of what comes before Orion's reply, in Chromium, Firefox and WebKit (Safari's engine): the continuer (the
chime that says her voice was heard) and the quick lines (static/js/quick-ack.js).

Loads the real index.html and app.js. Every /api/* call is answered here and the chat websocket is a mock, so no Hub,
bus or database is touched. The press on the mic is a real mouse press, because that is what the browsers' sound
rules look at. The microphone itself is a tone made in the page: only Chromium has a fake one.

  1. She holds the button, speaks, lets go. When Hub's continuer arrives, the chime starts at once: no queue, and not
     the page's own chime in front of it. Her message shows the mark, and the page reports "played".
  2. The reply arrives while the clip still plays: the clip stops before the reply's first sound.
  3. The reply is there first: the continuer stays silent.
  4. She presses the mic again: an unplayed continuer stays silent.
  5. Read aloud off, and a page that may not make sound yet: silent, and the page says why.
  6. The Embodiment panel's own mic and box mark their messages hub_embodiment, and the panel says that Hub got her words.
  7. A spoken message from that panel: the reply cuts the continuer, and a continuer that comes late does not cut the reply.
  8. A second continuer replaces one that still sounds.
  10. A reply's clip stalls and ends only after the next one started: the one after that still waits.
  9. An older Hub, which does not say that it knows the panel, gets hub_desktop.
  11. The quick ack stands under its own message, mutters under it, and the panel mirrors both. Each is heard, without the
      page's chime.
  12. While a reply is spoken, a mutter is dropped and an ack waits for its end. A press on the mic ends a quick line, also
      one that was still being decoded.
  13. A reply with nothing to add is one folded note. A click opens the words and Inspect.
  14. A message that another turn read says "answered below", also when the socket dropped before Hub could say so.
  16. A turn that was stopped or failed says under its quick line that no real answer came, also in the panel. A lost one too.
  15. After a drop, one that the running turn may have read is not called lost. That turn's end says which it was.

    python services/orion-hub/evals/continuer_browser.py [chromium firefox webkit]

Firefox needs a sound output: on a host without one its audio never starts and every mic check fails. Then run it in the
Playwright image (which also has what WebKit needs), with pulseaudio and `pactl load-module module-null-sink`.

Exit 0 on pass, 1 on any failed check, 2 when an engine is not installed.
"""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import sys
import time
import wave
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(HUB)]
ORIGIN = "http://localhost:59999"

PAGE_SETUP = """() => {
  window.__voice = [];
  const start = AudioBufferSourceNode.prototype.start, stop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.start = function (at) {
    if (this.context instanceof OfflineAudioContext) return start.call(this, at);  // the mic clip being resampled
    if (window.__stall) { window.__stall = false; window.__stalled = this; return; }  // a clip that never sounds, and says so late
    const row = {len: Math.round(this.buffer.duration * 10) / 10, at: performance.now(), end: null};
    this.addEventListener('ended', () => { row.end = row.end || performance.now(); });
    this.__row = row; window.__voice.push(row);
    return start.call(this, at);
  };
  AudioBufferSourceNode.prototype.stop = function (at) {
    if (this.__row) this.__row.end = this.__row.end || performance.now();
    return stop.call(this, at);
  };
  const audio = window.BaseAudioContext ? BaseAudioContext.prototype : AudioContext.prototype, decode = audio.decodeAudioData;
  audio.decodeAudioData = function (...args) {  // one clip that takes long to decode
    const wait = window.__slow || 0; window.__slow = 0;
    if (!wait) return decode.apply(this, args);
    return new Promise((done, fail) => setTimeout(() => { window.__decoded = true; decode.apply(this, args).then(done, fail); }, wait));
  };
  window.__notes = 0;
  const note = OscillatorNode.prototype.start;
  OscillatorNode.prototype.start = function (at) { if (!this.__mic) window.__notes += 1; return note.call(this, at); };
  // On the prototype: WebKit can collect navigator.mediaDevices, and what was set on it goes too.
  MediaDevices.prototype.getUserMedia = async () => {
    const ctx = new AudioContext(), osc = ctx.createOscillator(), out = ctx.createMediaStreamDestination();
    osc.__mic = true; osc.connect(out); osc.start();
    return out.stream;
  };
}"""


def _wav(seconds: float) -> str:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000), w.writeframes(b"\0\0" * int(8000 * seconds))
    return base64.b64encode(out.getvalue()).decode()


def run(p, engine: str) -> list:
    from claude_address_browser import render_index
    from scripts.continuer import CHIME

    failures: list = []
    index_html = render_index()
    sockets, sent, reports, maybe_read = [], [], [], []

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + f"[{engine}] {label}")
        if not cond:
            failures.append(label)

    def handle(route, request):
        url = request.url
        if url.startswith("https://cdn.tailwindcss.com"):  # without it a hidden panel covers the chat
            return route.continue_()
        if not url.startswith(ORIGIN):
            return route.abort()
        path = url[len(ORIGIN):].split("?", 1)[0] or "/"
        if path == "/":
            return route.fulfill(status=200, body=index_html, content_type="text/html")
        if path.startswith("/static/"):
            file = HUB / path.lstrip("/")
            if file.is_file():
                return route.fulfill(status=200, body=file.read_bytes(),
                                     content_type=mimetypes.guess_type(str(file))[0] or "application/octet-stream")
            return route.fulfill(status=404, body="")
        if path == "/api/llm-routes":
            body = {"default_route": "chat", "routes": [{"id": "chat", "status": "up", "served_by": "s", "backend": "s"}]}
            return route.fulfill(status=200, body=json.dumps(body), content_type="application/json")
        if path == "/api/session":
            return route.fulfill(status=200, body='{"session_id": "sess-smoke"}', content_type="application/json")
        if path.startswith("/api/embodiment"):
            return route.fulfill(status=200, body='{"moves": [], "decisions": []}', content_type="application/json")
        if path.startswith("/api/"):
            return route.fulfill(status=200, body="[]" if request.method == "GET" else "{}", content_type="application/json")
        return route.fulfill(status=404, body="")

    def on_socket(ws) -> None:
        sockets.append(ws)

        def on_message(raw) -> None:
            data = json.loads(raw)
            if data.get("type") == "continuer_report":
                reports.append((data["continuer_id"], data["status"], data["reason"]))
            elif data.get("type") == "session_hello":
                ws.send(json.dumps({"kind": "turns_resumed", "turns": [
                    {"correlation_id": c, "message": "Third question"} for c in data.get("open_turns") or []],
                    "maybe_read": maybe_read}))
            else:
                sent.append(data)
        ws.on_message(on_message)
        ws.send(json.dumps({"type": "connection_ready", "connection_id": "conn-1", "turn_closed_frames": True,
                            "turns_resumed_frames": True,
                            "surfaces": ["hub_desktop", "hub_embodiment"]}))

    def frame(obj: dict) -> None:
        sockets[-1].send(json.dumps(obj))

    browser = getattr(p, engine).launch()
    page = browser.new_context(viewport={"width": 1440, "height": 1000}).new_page()
    errors: list = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(f"({PAGE_SETUP})()")
    page.route_web_socket("**/ws", on_socket)
    page.route("**/*", handle)
    page.goto(ORIGIN + "/")
    page.wait_for_selector("#conversation", state="visible", timeout=30000)
    page.wait_for_timeout(1000)

    def voice() -> list:
        return page.evaluate("() => window.__voice")

    def until(what, timeout: float = 4.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if what():
                return True
            page.wait_for_timeout(20)
        return bool(what())

    def press(selector: str) -> None:
        page.locator(selector).scroll_into_view_if_needed()
        box = page.locator(selector).bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()

    def speak(selector: str = "#recordButton") -> dict:
        before = len(sent)
        press(selector)
        if not until(lambda: page.inner_text("#status") == "Recording...", 8):  # the first sound of a page can take seconds
            print(f"NOTE [{engine}] the mic did not open: {page.inner_text('#status')!r}")
        page.wait_for_timeout(700)
        page.mouse.up()
        until(lambda: len(sent) > before)
        return sent[-1] if len(sent) > before else {}

    def heard(cid: str, turn: dict, *, clip: bool = True, seconds: float | None = None, surface: str = "hub_desktop") -> None:
        """What Hub sends, with its own chime. ``seconds``: a longer silent clip, to see one being cut."""
        extra = {"audio_response": _wav(seconds) if seconds else CHIME.audio_b64, "play_within_sec": 3,
                 "tts_meta": {"content_type": "audio/wav", "duration_sec": seconds or CHIME.duration_sec}} if clip else {}
        frame({"kind": "continuer", "continuer_id": cid, "correlation_id": cid, "turn_correlation_id": f"corr-{cid}",
               "client_turn_id": turn.get("client_turn_id"), "surface": surface, **extra})

    def written(turn: dict, text: str) -> None:
        frame({"transcript": text, "is_text_input": False, "client_turn_id": turn.get("client_turn_id")})

    def reply(corr: str, seconds: float = 0.5) -> None:
        frame({"state": "speaking", "correlation_id": corr, "audio_response": _wav(seconds),
               "tts_meta": {"duration_sec": seconds, "metadata": {"synthesis_ms": 50}}})

    def close(turn: dict, corr: str) -> None:
        frame({"kind": "turn_closed", "client_turn_id": turn.get("client_turn_id"), "correlation_id": corr, "stopped": False})
        page.wait_for_timeout(100)

    def read_aloud(on: bool) -> None:
        page.evaluate("""on => { const box = document.getElementById('textToSpeechToggle');
            if (box.checked !== on) { box.checked = on; box.dispatchEvent(new Event('change', {bubbles: true})); } }""", on)

    # 5, first half: nothing was clicked yet, so Firefox and Safari allow no sound.
    read_aloud(True)
    heard("continuer-early", {})
    until(lambda: reports)
    if page.evaluate("() => audioContext.state") != "running":
        check(reports == [("continuer-early", "skipped", "autoplay_blocked")] and not voice(),
              f"a page that may not make sound yet says so and stays silent {reports}")
    else:
        print(f"NOTE [{engine}] this engine lets a page make sound before any click, so that half is not checked")
        page.wait_for_timeout(1200)
    reports.clear()

    # 1
    one = speak()
    check(bool(one.get("audio")) and one["surface_context"] == {"surface": "hub_desktop", "input_modality": "spoken"},
          "the spoken message says where she was")
    check(0 <= one.get("speech_ended_ms_ago", -1) < 2000, f"and when she stopped ({one.get('speech_ended_ms_ago')} ms ago)")
    written(one, "Spoken one")
    page.wait_for_timeout(100)
    before, began = len(voice()), page.evaluate("() => performance.now()")
    notes = page.evaluate("() => window.__notes")
    heard("continuer-1", one)
    check(until(lambda: len(voice()) == before + 1), "a sound starts")
    if len(voice()) > before:
        waited = voice()[-1]["at"] - began
        check(waited < 700, f"at once ({waited:.0f} ms after the frame)")
        check(voice()[-1]["len"] == round(CHIME.duration_sec, 1), f"it is Hub's chime, whole ({voice()[-1]['len']} s)")
    check(page.evaluate("() => window.__notes") == notes, "without the page's own chime in front of it")
    check(until(lambda: ("continuer-1", "played", None) in reports), f"the page reports it {reports}")
    mark = page.locator('#conversation [data-role="user"]', has_text="Spoken one").locator(".om-turn-heard")
    check(mark.count() == 1 and mark.inner_text() == "Hub got your words", "her message shows the mark, in Hub's name")
    check(page.locator('#conversation [data-role="assistant"]').count() == 0, "nothing of it stands in the chat as Orion's")
    page.wait_for_timeout(1200)
    close(one, "corr-continuer-1")

    # 2
    two = speak()
    written(two, "Spoken two")
    before = len(voice())
    heard("continuer-2", two, seconds=2.5)
    until(lambda: len(voice()) == before + 1)
    reply("corr-two")
    until(lambda: len(voice()) == before + 2, 6)
    pair = voice()[before:]
    check(len(pair) == 2 and pair[0]["end"] is not None and pair[0]["end"] <= pair[1]["at"] and pair[0]["end"] - pair[0]["at"] < 2000,
          f"the reply cuts it and never sounds over it {pair}")
    page.wait_for_timeout(1000)

    # 3
    before = len(voice())
    reply("corr-two", 1.0)
    heard("continuer-3", two)
    until(lambda: len(voice()) > before, 4)
    page.wait_for_timeout(1500)
    check([v["len"] for v in voice()[before:]] == [1.0] and ("continuer-3", "skipped", "voice_busy") in reports,
          f"a reply that is first keeps the continuer silent {reports[-1:]}")
    close(two, "corr-two")
    page.wait_for_timeout(500)

    # 4
    before = len(voice())
    press("#recordButton")
    until(lambda: page.inner_text("#status") == "Recording...", 8)
    heard("continuer-4", {})
    page.wait_for_timeout(500)
    page.mouse.up()
    page.wait_for_timeout(900)
    check(len(voice()) == before and ("continuer-4", "skipped", "mic_open") in reports, f"silent while the mic is open {reports[-1:]}")
    close(sent[-1], "corr-four")

    # 5, second half
    read_aloud(False)
    heard("continuer-5", {})
    until(lambda: ("continuer-5", "skipped", "voice_off") in reports)
    check(len(voice()) == before and ("continuer-5", "skipped", "voice_off") in reports, "silent with read aloud off")
    read_aloud(True)

    # 6
    page.click("#embodimentOpenBtn")
    page.wait_for_selector('[data-emb="mic"]', state="visible")
    panel = speak('[data-emb="mic"]')
    check(panel.get("surface_context") == {"surface": "hub_embodiment", "input_modality": "spoken"},
          f"the panel's mic marks its messages {panel.get('surface_context')}")
    written(panel, "From the panel")
    before = len(voice())
    heard("continuer-6", panel, surface="hub_embodiment")
    check(until(lambda: len(voice()) == before + 1), "and it is heard with the panel open")
    check(until(lambda: page.inner_text('[data-emb="chat-note"]') == "Hub got your words."), "the panel says so too")
    heard("continuer-7", {}, clip=False, surface="car")
    check(until(lambda: page.inner_text('[data-emb="chat-note"]') == "Hub got your words from the car.") and
          page.inner_text("#status") == "Hub got your words from the car.", "a car message shows on the panel and in the chat's status line")
    close(panel, "corr-continuer-6")
    page.fill('[data-emb="chat-input"]', "Typed in the panel")
    page.press('[data-emb="chat-input"]', "Enter")
    until(lambda: sent[-1].get("text_input") == "Typed in the panel")
    check(sent[-1].get("surface_context") == {"surface": "hub_embodiment", "input_modality": "typed"},
          f"the panel's text box marks its messages {sent[-1].get('surface_context')}")
    close(sent[-1], "corr-typed")

    # 8
    eight = speak('[data-emb="mic"]')
    written(eight, "Two in a row")
    before = len(voice())
    heard("continuer-a", eight, seconds=2.5, surface="hub_embodiment")
    until(lambda: len(voice()) == before + 1)
    heard("continuer-b", eight, surface="hub_embodiment")
    until(lambda: len(voice()) == before + 2)
    pair = voice()[before:]
    check(len(pair) == 2 and pair[0]["end"] is not None and pair[0]["end"] <= pair[1]["at"] and ("continuer-b", "played", None) in reports,
          f"a second one replaces the first and is heard {pair} {reports[-1:]}")
    page.wait_for_timeout(1200)
    close(eight, "corr-eight")

    # 9
    frame({"type": "connection_ready", "connection_id": "conn-1", "turn_closed_frames": True, "turns_resumed_frames": True})
    old = speak('[data-emb="mic"]')
    check(old.get("surface_context") == {"surface": "hub_desktop", "input_modality": "spoken"},
          f"a Hub that does not name the panel gets the place it knows {old.get('surface_context')}")
    close(old, "corr-old")
    frame({"type": "connection_ready", "connection_id": "conn-1", "turn_closed_frames": True, "turns_resumed_frames": True,
           "surfaces": ["hub_desktop", "hub_embodiment"]})

    # 10
    page.evaluate("() => { window.__stall = true; }")
    before = len(voice())
    reply("corr-stall", 0.5)
    reply("corr-stall", 1.5)
    reply("corr-stall", 0.6)
    until(lambda: len(voice()) == before + 1, 8)
    page.evaluate("() => window.__stalled.dispatchEvent(new Event('ended'))")
    until(lambda: len(voice()) == before + 2 and voice()[-1]["end"] is not None, 8)
    pair = voice()[before:]
    check(len(pair) == 2 and pair[0]["end"] is not None and pair[0]["end"] <= pair[1]["at"], f"a stalled clip that ends late lets no two sound at once {pair}")

    # 7
    seven = speak('[data-emb="mic"]')
    written(seven, "Panel one")
    before = len(voice())
    heard("continuer-8", seven, seconds=2.5, surface="hub_embodiment")
    until(lambda: len(voice()) == before + 1)
    frame({"type": "final", "correlation_id": "corr-continuer-8", "llm_response": "Yes.", "mode": "orion"})
    reply("corr-continuer-8", 1.0)
    until(lambda: len(voice()) == before + 2, 6)
    heard("continuer-9", seven, surface="hub_embodiment")
    until(lambda: voice()[-1]["end"] is not None, 4)
    page.wait_for_timeout(300)
    pair = voice()[before:]
    check(len(pair) == 2 and pair[0]["end"] is not None and pair[0]["end"] <= pair[1]["at"], f"the reply cuts it {pair}")
    check([v["len"] for v in pair] == [2.5, 1.0] and pair[1]["end"] - pair[1]["at"] > 850, f"a late continuer does not cut the reply {pair}")
    check(("continuer-9", "skipped", "voice_busy") in reports, f"and says why {reports[-1:]}")
    close(seven, "corr-continuer-8")

    # 11
    page.click("#embodimentModalClose")

    def typed(text: str) -> dict:
        before = len(sent)
        page.fill("#chatInput", text)
        page.click("#sendButton")
        until(lambda: len(sent) > before)
        return sent[-1]

    def line(kind: str, corr: str, text: str, turn: dict | None = None) -> None:
        frame({"kind": f"quick_{kind}", "correlation_id": corr, "text": text,
               **({"client_turn_id": turn["client_turn_id"]} if turn else {})})

    def said(aside: str, seconds: float) -> None:
        frame({"state": "speaking", "aside": aside, "correlation_id": f"quick-{aside}-{seconds}", "audio_response": _wav(seconds),
               "tts_meta": {"duration_sec": seconds}, "chunk_index": 0, "chunk_total": 1})

    def clock(text: str) -> str:
        return page.locator('#conversation [data-role="user"]', has_text=text).locator(".om-turn-clock").inner_text()

    first, second = typed("First question"), typed("Second question")
    line("ack", "corr-q2", "Second, sure.", second)
    line("ack", "corr-q1", "Mm, one sec.", first)
    line("mutter", "corr-q1", "Still in the logs.")
    page.wait_for_timeout(100)
    tail = page.evaluate("() => Array.from(document.querySelectorAll('#conversation > *')).slice(-4).map((el) => el.innerText.replace(/\\s+/g, ' '))")
    check("First question" in tail[0] and "Mm, one sec. Still in the logs." in tail[1] and "Second question" in tail[2]
          and "Second, sure." in tail[3] and "on autopilot" in tail[1], f"each line stands under its own message {tail}")
    page.click("#embodimentOpenBtn")
    page.wait_for_selector('[data-emb="chat"] p')
    rows = [el.text_content() for el in page.locator('[data-emb="chat"] p').all()[-3:]]
    check(rows == ["Orion: Mm, one sec.\nStill in the logs.", "You: Second question", "Orion: Second, sure."], f"the car panel mirrors them {rows}")
    page.click("#embodimentModalClose")
    before, notes = len(voice()), page.evaluate("() => window.__notes")
    said("ack", 0.4)
    check(until(lambda: len(voice()) == before + 1 and voice()[-1]["end"] is not None), "the line is heard")
    check(page.inner_text("#status") != "Speaking...", f"and it does not count as the reply ({page.inner_text('#status')!r})")

    # 12
    before = len(voice())
    reply("corr-long", 1.5)
    until(lambda: len(voice()) == before + 1)
    said("mutter", 0.3)
    said("ack", 0.7)
    until(lambda: len(voice()) == before + 2 and voice()[-1]["end"] is not None, 6)
    pair = voice()[before:]
    check([v["len"] for v in pair] == [1.5, 0.7] and pair[0]["end"] <= pair[1]["at"], f"the ack waits for the reply, the mutter is dropped {pair}")
    before = len(voice())
    said("ack", 3.0)
    until(lambda: len(voice()) == before + 1)
    press("#recordButton")
    check(until(lambda: voice()[-1]["end"] is not None, 1.5) and voice()[-1]["end"] - voice()[-1]["at"] < 2500, "the mic ends a quick line")
    until(lambda: page.inner_text("#status") == "Recording...", 8)
    said("ack", 0.4)
    page.wait_for_timeout(600)
    page.mouse.up()
    page.wait_for_timeout(900)
    check(len(voice()) == before + 1, "and none sounds into it")
    close(sent[-1], "corr-mic")
    before = len(voice())
    page.evaluate("() => { window.__decoded = false; window.__slow = 1500; }")
    said("ack", 0.6)
    until(lambda: page.evaluate("() => window.__slow === 0"))
    press("#recordButton")
    until(lambda: page.inner_text("#status") == "Recording...", 8)
    early = not page.evaluate("() => window.__decoded")
    until(lambda: page.evaluate("() => window.__decoded"))
    page.wait_for_timeout(500)
    held = len(voice())
    page.mouse.up()
    page.wait_for_timeout(900)
    check(early and held == before, f"nor one that was still being decoded when she pressed (in time: {early})")
    close(sent[-1], "corr-mic-2")

    # 13
    thanks = typed("Thanks a lot")
    line("ack", "corr-thanks", "Any time.", thanks)
    frame({"type": "final", "correlation_id": "corr-thanks", "llm_response": "You are welcome, really.", "mode": "orion",
           "adds_to_first_reply": False})
    close(thanks, "corr-thanks")
    note, words = page.locator("#conversation .om-nothing-to-add"), page.get_by_text("You are welcome, really.")
    check(note.count() == 1 and not words.first.is_visible(), "a reply with nothing to add is a folded note")
    page.locator("#conversation .om-nothing-to-add > summary").click()
    check(words.first.is_visible() and note.get_by_role("button", name="Inspect").first.is_visible(), "a click opens the words and Inspect")

    # 14
    frame({"type": "final", "correlation_id": "corr-q1", "llm_response": "Both are fine.", "mode": "orion",
           "interjections": [{"id": "corr-q2", "text": "Second question"}]})
    close(first, "corr-q1")
    frame({"kind": "turn_closed", "client_turn_id": second["client_turn_id"], "correlation_id": None, "stopped": False, "answered_in": "corr-q1"})
    page.wait_for_timeout(100)
    check(clock("Second question").endswith("· answered below") and "answered" not in clock("First question"),
          f"the message that was read says so ({clock('Second question')!r})")
    third, fourth = typed("Third question"), typed("Fourth question")
    line("ack", "corr-q4", "Mhm.", fourth)
    frame({"kind": "turn_started", "correlation_id": "corr-q3", "client_turn_id": third["client_turn_id"], "mode": "orion"})
    page.wait_for_timeout(100)
    sockets[-1].close()
    until(lambda: "connection lost" in clock("Fourth question"), 5)
    dropped = page.locator('#conversation [data-quick-ack="corr-q4"] .om-quick-none')
    check(dropped.count() == 1 and "connection dropped" in dropped.inner_text(), "a lost turn says so under its quick line")
    until(lambda: len(sockets) > 1, 6)
    page.wait_for_timeout(300)
    frame({"type": "final", "correlation_id": "corr-q3", "llm_response": "Both again.", "mode": "orion",
           "interjections": [{"id": "corr-q4", "text": "Fourth question"}]})
    page.wait_for_timeout(200)
    check(clock("Fourth question").endswith("· answered below"), f"also after a dropped socket ({clock('Fourth question')!r})")
    check(dropped.count() == 0, "and then its quick line no longer says that no answer will come")
    close(third, "corr-q3")

    # 16
    halted = typed("Remind me at four")
    line("ack", "corr-halted", "I will remind you at four.", halted)
    frame({"kind": "turn_closed", "client_turn_id": halted["client_turn_id"], "correlation_id": None, "stopped": True,
           "unanswered": "stopped", "message_id": "corr-halted"})
    note = page.locator('#conversation [data-quick-ack="corr-halted"] .om-quick-none')
    until(lambda: note.count() == 1)
    check(note.count() == 1 and note.is_visible() and "no real answer came" in note.inner_text()
          and page.locator("#conversation .om-quick-none").count() == 1, "a stopped turn says under its quick line that no answer came")
    page.click("#embodimentOpenBtn")
    last = page.locator('[data-emb="chat"] p').last.text_content()
    check("no real answer came" in last, f"and so does the car panel {last!r}")
    page.click("#embodimentModalClose")

    # 15
    fifth, sixth, seventh, eighth = (typed(f"{n} question") for n in ("Fifth", "Sixth", "Seventh", "Eighth"))
    frame({"kind": "turn_started", "correlation_id": "corr-q5", "client_turn_id": fifth["client_turn_id"], "mode": "orion"})
    page.wait_for_timeout(100)
    maybe_read += [{"client_turn_id": t["client_turn_id"], "correlation_id": c, "running": "corr-q5", "waiting": w}
                   for t, c, w in ((sixth, "corr-q6", False), (seventh, "corr-q7", False), (eighth, "corr-q8", True))]
    count = len(sockets)
    sockets[-1].close()
    until(lambda: len(sockets) > count, 6)
    until(lambda: "maybe read" in clock("Sixth question"))
    check([clock(f"{n} question").split(" · ")[-1] for n in ("Sixth", "Seventh", "Eighth")] == ["maybe read"] * 3, "it is not called lost")
    frame({"type": "final", "correlation_id": "corr-q5", "llm_response": "Five and six.", "mode": "orion",
           "interjections": [{"id": "corr-q6", "text": "Sixth question"}]})
    close(fifth, "corr-q5")
    ends = [clock(f"{n} question").split(" · ")[-1] for n in ("Sixth", "Seventh", "Eighth")]
    check(ends == ["answered below", "not answered", "not answered yet"], f"the reply says which was read {ends}")
    check(not errors, f"no page errors {errors}")
    browser.close()
    return failures


def main(engines: list) -> int:
    from playwright.sync_api import Error, sync_playwright

    code = 0
    for engine in engines:
        with sync_playwright() as p:
            try:
                getattr(p, engine).launch().close()
            except Error as exc:
                print(f"MISSING [{engine}] {str(exc).splitlines()[0]}")
                code = code or 2
                continue
            if run(p, engine):
                code = 1
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["chromium", "firefox", "webkit"]))
