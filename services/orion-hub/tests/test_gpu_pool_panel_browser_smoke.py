"""Browser smoke for the GPU pool panel: the REAL templates/gpu_pool.html + static/js/gpu_pool.js in
Chromium, with the Hub API intercepted (no Hub process). Covers the changed interactions, not just
page load: cards from discovery, live SSE events into the traffic view, a click on an event row
walking that lease, the lend control POSTing the right verb, and the historical range switch."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]

CONFIG = {
    "cards": {"gpu0": {"vram_gb": 32, "lendable": True}, "gpu3": {"vram_gb": 32, "lendable": False}},
    "roles": {
        "chat": {"kind": "llm", "cards": ["gpu0"], "owner": ["chat"], "port": 8011},
        "metacog": {"kind": "llm", "cards": ["gpu3"], "owner": ["metacog", "fast"], "port": 8012},
        "experiment": {"kind": "llm", "cards": ["gpu0", "gpu3"], "owner": ["experiment"], "port": 8099,
                       "operator_only": True, "swap": {"evicts": "all", "load": "x", "unload": "y"}},
    },
    "classes": {"chat": {"roles": ["chat"]}, "metacog": {"roles": ["metacog", "chat"]},
                "fast": {"roles": ["metacog"]}, "experiment": {"roles": ["experiment"]}},
    "routes": {},
}
STATE = {
    "mode": "observe", "config_digest": "d1g3st", "generated_at": "2026-09-24T12:00:00Z",
    "cards": [{"card": "gpu0", "vram_gb": 32, "lendable": True, "lent": False, "swapped_in": [], "swap_state": "idle"},
              {"card": "gpu3", "vram_gb": 32, "lendable": False, "lent": False, "swapped_in": [], "swap_state": "idle"}],
    "roles": [
        {"role": "chat", "kind": "llm", "cards": ["gpu0"], "url": "u", "status": "confirmed", "slots": 1,
         "ctx_per_slot": 65536, "model_file": "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf", "profile_name": "chat-profile"},
        {"role": "metacog", "kind": "llm", "cards": ["gpu3"], "url": "u", "status": "mismatch", "slots": 4,
         "ctx_per_slot": 4096, "model_file": "Something.gguf", "profile_name": "p", "detail": "profile expects X"},
        {"role": "experiment", "kind": "llm", "cards": ["gpu0", "gpu3"], "url": "u", "status": "unloaded", "slots": 0},
    ],
    "unclaimed_servers": [], "leases": [{"lease_id": "L1", "request_id": "r", "holder": "gw", "work_class": "chat",
                                         "priority": "interactive", "kind": "request", "status": "granted", "role": "chat",
                                         "attempt": 1, "created_at": "2026-09-24T12:00:00Z"}],
    "queue_depth": {}, "backlog_depth": {},
    "config": CONFIG, "config_yaml": "version: 1\ncards:\n  gpu0: {vram_gb: 32}\n",
}
EVENT = {"event": "granted", "lease_id": "L1abcdef", "holder": "gw", "work_class": "chat", "priority": "interactive",
         "role": "chat", "waited_ms": 42.0, "generated_at": "2026-09-24T12:00:01Z"}
HISTORY = [{"event": "admit", "status": "queued", "at": "2026-09-24T12:00:00+00:00"},
           {"event": "grant", "from": "queued", "status": "granted", "role": "chat", "at": "2026-09-24T12:00:01+00:00"}]


def test_gpu_pool_panel_browser_smoke():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    template = (HUB / "templates" / "gpu_pool.html").read_text().replace("{{HUB_UI_ASSET_VERSION}}", "t")
    script = (HUB / "static" / "js" / "gpu_pool.js").read_text()
    posted: list[dict] = []
    history_minutes: list[str] = []
    csrf_headers: list[str | None] = []
    state_calls = {"n": 0}

    def handle(route):
        url = route.request.url
        if url.endswith("/gpu-pool"):
            return route.fulfill(body=template, content_type="text/html")
        if "/static/js/gpu_pool.js" in url:
            return route.fulfill(body=script, content_type="application/javascript")
        if "/api/gpu-pool/stream" in url:
            body = (f"event: snapshot\ndata: {json.dumps({'version': 1, 'state': STATE, 'events': []})}\n\n"
                    f"event: event\ndata: {json.dumps({'version': 2, 'kind': 'event', 'event': EVENT})}\n\n")
            return route.fulfill(body=body, content_type="text/event-stream")
        if "/api/gpu-pool/state" in url:
            state_calls["n"] += 1
            if state_calls["n"] == 1:                     # the pool is down when the page first loads
                return route.fulfill(status=504, body=json.dumps({"detail": "gpu_pool_rpc_timeout"}))
            data = dict(STATE, history=HISTORY, history_lease_id="L1abcdef") if "history_for=" in url else STATE
            return route.fulfill(body=json.dumps(data), content_type="application/json")
        if "/api/gpu-pool/history" in url:
            history_minutes.append(url.split("minutes=")[1].split("&")[0])
            return route.fulfill(body=json.dumps({"by_role": [{"role": "chat", "grants": 7, "failures": 1, "recalls": 0,
                                                              "wait_p50_ms": 12, "wait_p95_ms": 80}],
                                                  "by_class": [], "series": [], "events": [], "minutes": 60}),
                                 content_type="application/json")
        if "/api/gpu-pool/control" in url:
            posted.append(json.loads(route.request.post_data))
            csrf_headers.append(route.request.headers.get("x-requested-with"))
            return route.fulfill(body=json.dumps({"ok": True, "reason": None, "detail": {}}),
                                 content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        # The fake stream ends at once (a real one stays open), so the status text flips between
        # "STALE" and "disconnected, retrying"; record every value it takes instead of sampling one.
        page.add_init_script("""document.addEventListener('DOMContentLoaded', () => {
            window.__liveTexts = [];
            const el = document.getElementById('liveText');
            new MutationObserver(() => window.__liveTexts.push(el.textContent))
              .observe(el, {childList: true, characterData: true, subtree: true});
        });""")
        page.goto("http://hub.test/gpu-pool")

        # recovers by itself: the first SSE state frame triggers a config reload after the 504
        page.wait_for_selector('[data-role="chat"]')
        assert state_calls["n"] >= 2
        page.wait_for_function("(window.__liveTexts || []).some(t => t.includes('STALE'))")  # fixture state is old
        chat = page.inner_text('[data-role="chat"]')
        assert "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf" in chat and "1/1 slots in use" in chat
        assert "profile expects X" in page.inner_text('[data-role="metacog"]')          # mismatch explained
        assert "may borrow: metacog" in chat                                               # borrow rule shown
        assert "experiment" in page.inner_text("#spanning")                                # multi-card seat
        assert "cards:" in page.text_content("#yaml")

        page.wait_for_selector('#events tr[data-lease="L1abcdef"]')                       # live SSE event
        assert "42 ms" in page.inner_text("#events")
        page.click('#events tr[data-lease="L1abcdef"]')                                    # walk that lease
        page.wait_for_selector("#walkSteps td.ev-grant")
        assert "queued → granted" in page.inner_text("#walkSteps")

        page.once("dialog", lambda d: d.accept())
        page.click('button[data-verb="lend"][data-card="gpu0"]')
        page.wait_for_function("document.getElementById('controlStatus').textContent.includes('lend: ok')")
        assert posted == [{"verb": "lend", "card": "gpu0"}]
        assert csrf_headers == ["orion-hub"]

        page.select_option("#range", "60")
        page.wait_for_function("document.getElementById('byRole').textContent.includes('80 ms')")
        assert history_minutes == ["60"]
        assert errors == [], errors
        browser.close()


def test_gpu_pool_panel_shows_swap_fault_guards_and_holds_with_their_calls():
    """Stage 4.3 (acceptance check 7): a faulted card is visible as such, the guard blocking a load is
    named, and each durable-run hold is listed with the calls running in its slot."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    config = dict(CONFIG, cards={**CONFIG["cards"], "gpu2": {"vram_gb": 32}},
                  roles={**CONFIG["roles"],
                         "agent-gpu2": {"kind": "llm", "cards": ["gpu2"], "owner": ["agent"], "port": 8016,
                                        "swap": {"evicts": ["diffusion"]}},   # stage 5.3: no bridge verbs
                         "diffusion": {"kind": "service", "cards": ["gpu2"], "owner": ["diffusion"], "port": 8014,
                                       "slots": 1, "vram_gb": 24}})
    state = dict(STATE, config=config, swap_guards={"thermal": "hot:temp_over_hot"},
                 cards=STATE["cards"] + [{
                     "card": "gpu2", "vram_gb": 32, "swapped_in": [], "swap_state": "fault", "swap_role": "agent-gpu2",
                     "actuated_roles": ["agent-gpu2"],
                     "actuation": {"action": "load", "role": "agent-gpu2", "generation": 4, "reason": "demand",
                                   "profile": "qwen3.8-27b-udq4kxl-v100-32gb-circe-agent-flex",
                                   "phase": "rolling_back", "outcome": "failed",
                                   "sent_at": "2026-09-24T11:59:00Z",
                                   # orion-gpu-pool controller health (2026-10-09 stale-controller incident)
                                   "controller_degraded": {"agent-gpu2": {
                                       "degraded": True, "kind": "config_unreadable",
                                       "reason": "config_unloadable:ValidationError", "refusals": 3,
                                       "first_seen": "2026-09-24T11:40:00Z", "host": "circe",
                                       "advice": "The GPU lane controller on circe can't read its config "
                                                 "(config_unloadable:ValidationError): its code is older than "
                                                 "the checkout it reads. Rebuild the controller on circe."}}}}],
                 leases=STATE["leases"] + [
                     {"lease_id": "H1holdholdhold", "request_id": "run1:1", "holder": "durable-runs:run1",
                      "work_class": "chat", "priority": "background", "kind": "hold", "status": "granted",
                      "role": "chat", "generation": 2, "attempt": 1, "created_at": "2026-09-24T11:00:00Z",
                      "granted_at": "2026-09-24T11:00:01Z"},
                     {"lease_id": "C1callcallcall", "request_id": "c1", "holder": "orion-llm-gateway",
                      "work_class": "chat", "priority": "background", "kind": "request", "status": "queued",
                      "hold_lease_id": "H1holdholdhold", "attempt": 1, "created_at": "2026-09-24T11:59:59Z",
                      "turn_correlation_id": "turn-7"}])
    template = (HUB / "templates" / "gpu_pool.html").read_text().replace("{{HUB_UI_ASSET_VERSION}}", "t")
    script = (HUB / "static" / "js" / "gpu_pool.js").read_text()

    def handle(route):
        url = route.request.url
        if url.endswith("/gpu-pool"):
            return route.fulfill(body=template, content_type="text/html")
        if "/static/js/gpu_pool.js" in url:
            return route.fulfill(body=script, content_type="application/javascript")
        if "/api/gpu-pool/stream" in url:
            return route.fulfill(body=f"event: snapshot\ndata: {json.dumps({'version': 1, 'state': state, 'events': []})}\n\n",
                                 content_type="text/event-stream")
        if "/api/gpu-pool/state" in url:
            return route.fulfill(body=json.dumps(state), content_type="application/json")
        if "/api/gpu-pool/history" in url:
            return route.fulfill(body=json.dumps({"by_role": [], "by_class": [], "series": [], "events": [], "minutes": 60}),
                                 content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/gpu-pool")
        page.wait_for_selector('[data-card="gpu2"] [data-swap-state="fault"]')
        gpu2 = page.inner_text('[data-card="gpu2"]')
        assert "swap: fault agent-gpu2" in gpu2 and "FAULT" in gpu2 and "pool actuates agent-gpu2" in gpu2
        assert "load agent-gpu2 (g4, demand)" in gpu2 and "failed" in gpu2
        # stage 5.3: the model the load named, and the phase the controller last reported on the bus
        assert "model qwen3.8-27b-udq4kxl-v100-32gb-circe-agent-flex" in gpu2 and "phase rolling_back" in gpu2
        assert page.locator('[data-card="gpu2"] button[data-verb="clear_fault"][data-card="gpu2"]').count() == 1
        broken = page.inner_text('[data-card="gpu2"] [data-controller-degraded="agent-gpu2"]')
        assert "CONTROLLER BROKEN" in broken and "Rebuild the controller on circe" in broken
        assert "3 refusals" in broken and "config_unloadable:ValidationError" in broken
        assert page.locator('[data-card="gpu0"] [data-controller-degraded]').count() == 0
        assert "observe only" in page.inner_text('[data-card="gpu0"]') or "swap:" not in page.inner_text('[data-card="gpu0"]')
        guards = page.inner_text("#swapGuards")
        assert "thermal: hot:temp_over_hot" in guards and "visual_baseline" not in guards
        holds = page.inner_text("#holds")
        assert "durable-runs:run1" in holds and "0 running · 1 waiting" in holds and "turn-7" in holds
        assert page.locator('#holds tr.child[data-lease="C1callcallcall"]').count() == 1
        # the hold + its (queued) call hold ONE chat slot, together with the ordinary lease L1
        assert "2/1 slots in use" in page.inner_text('[data-role="chat"]')
        assert errors == []
        browser.close()


def test_gpu_pool_panel_emergency_stop_and_hold_refusal():
    """Stage 5.7: the experiment hold is greyed out with the pool's reason (no launch block: nothing can
    load it), the emergency stop POSTs pause_actuation, and a paused pool shows the banner, the header
    badge and a resume control that POSTs resume_actuation."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    launch = {"actuator": "circe", "service": "atlas-agent-burst"}
    config = dict(CONFIG, cards={**CONFIG["cards"], "gpu2": {"vram_gb": 32}},
                  roles={**CONFIG["roles"],
                         "experiment": {**CONFIG["roles"]["experiment"], "swap": {"evicts": "all"}, "launch": None},
                         "agent-gpu2": {"kind": "llm", "cards": ["gpu2"], "owner": ["agent"], "port": 8016,
                                        "swap": {"evicts": ["diffusion"]}, "launch": launch},
                         "diffusion": {"kind": "service", "cards": ["gpu2"], "owner": ["diffusion"], "port": 8014,
                                       "slots": 1, "vram_gb": 24, "launch": launch}})
    running = dict(STATE, mode="enforce", config=config, actuation_paused=None,
                   cards=STATE["cards"] + [{"card": "gpu2", "vram_gb": 32, "swapped_in": [], "swap_state": "idle",
                                            "actuated_roles": ["agent-gpu2"],
                                            # degraded by boot-reconcile refusals alone: no action record yet
                                            "actuation": {"controller_degraded": {"agent-gpu2": {
                                                "degraded": True, "kind": "config_unreadable",
                                                "reason": "config_unloadable:ValidationError", "refusals": 2,
                                                "first_seen": "2026-09-30T06:00:00Z", "host": "circe",
                                                "advice": "Rebuild the controller on circe."}}}}])
    paused = dict(running, actuation_paused={"paused": True, "since": "2026-09-30T07:00:00Z", "by": "hub-operator"})
    template = (HUB / "templates" / "gpu_pool.html").read_text().replace("{{HUB_UI_ASSET_VERSION}}", "t")
    script = (HUB / "static" / "js" / "gpu_pool.js").read_text()
    current = {"state": running}
    posted: list[dict] = []

    def handle(route):
        url = route.request.url
        if url.endswith("/gpu-pool"):
            return route.fulfill(body=template, content_type="text/html")
        if "/static/js/gpu_pool.js" in url:
            return route.fulfill(body=script, content_type="application/javascript")
        if "/api/gpu-pool/stream" in url:
            frame = json.dumps({"version": 1, "state": current["state"], "events": []})
            return route.fulfill(body=f"event: snapshot\ndata: {frame}\n\n", content_type="text/event-stream")
        if "/api/gpu-pool/state" in url:
            return route.fulfill(body=json.dumps(current["state"]), content_type="application/json")
        if "/api/gpu-pool/history" in url:
            return route.fulfill(body=json.dumps({"by_role": [], "by_class": [], "series": [], "events": [], "minutes": 60}),
                                 content_type="application/json")
        if "/api/gpu-pool/control" in url:
            body = json.loads(route.request.post_data)
            posted.append(body)
            current["state"] = paused if body["verb"] == "pause_actuation" else running
            return route.fulfill(body=json.dumps({"ok": True, "reason": "paused" if body["verb"] == "pause_actuation"
                                                  else "resumed", "detail": {}}), content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/gpu-pool")
        page.wait_for_selector('button[data-verb="pause_actuation"]')
        refused = page.locator('#holdControls button[data-hold-refused="not_actuatable:experiment"]')
        assert refused.count() == 1 and refused.is_disabled()
        assert "nothing can load it" in page.inner_text("#holdControls")
        assert page.locator('button[data-verb="hold"]').count() == 0
        assert "pool actuates agent-gpu2" in page.inner_text('[data-card="gpu2"]')
        gpu2 = page.inner_text('[data-card="gpu2"]')
        assert "CONTROLLER BROKEN" in gpu2 and "in flight" not in gpu2   # no fake action line
        assert page.inner_text("#poolMode") == "mode: enforce"

        page.once("dialog", lambda d: d.accept())
        page.click('button[data-verb="pause_actuation"]')
        page.wait_for_function("document.getElementById('controlStatus').textContent.includes('pause_actuation: ok')")
        assert posted == [{"verb": "pause_actuation"}]

        page.reload()                                   # the next state frame carries the pause
        page.wait_for_selector('[data-actuation="paused"]')
        assert "PAUSED" in page.inner_text("#actuationControls") and "hub-operator" in page.inner_text("#actuationControls")
        assert "model loading PAUSED" in page.inner_text("#poolMode")
        assert "PAUSED: nothing is loaded or unloaded" in page.inner_text('[data-card="gpu2"]')
        page.once("dialog", lambda d: d.accept())
        page.click('button[data-verb="resume_actuation"]')
        page.wait_for_function("document.getElementById('controlStatus').textContent.includes('resume_actuation: ok')")
        assert posted[-1] == {"verb": "resume_actuation"}
        assert errors == [], errors
        browser.close()


def test_gpu_pool_panel_shows_debug_lanes_and_ends_them():
    """A gated debug lane is on the page for as long as Orion's work is kept off it: who, why, until when, and a button.
    Accepting a model that is not the usual one is a separate request, with its own question."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    opened = {"role": "chat", "state": "open", "actor": "juniper", "purpose": "Tinfield <b>tasks</b>", "backend": "lapilli",
              "opened_at": "2026-12-24T19:00:00Z", "expires_at": "2026-12-24T23:00:00Z"}
    ended = {**opened, "state": "waiting_for_normal_model", "closed_at": "2026-12-24T20:00:00Z", "closed_by": "pool",
             "close_reason": "idle", "normal_profile": "chat-profile"}
    template = (HUB / "templates" / "gpu_pool.html").read_text().replace("{{HUB_UI_ASSET_VERSION}}", "t")
    script = (HUB / "static" / "js" / "gpu_pool.js").read_text()
    current: dict = {"session": opened}
    posted: list[dict] = []

    def state():
        s = current["session"]
        return dict(STATE, shed={"debug_sessions": {"chat": s} if s else {}})

    def handle(route):
        url = route.request.url
        if url.endswith("/gpu-pool"):
            return route.fulfill(body=template, content_type="text/html")
        if "/static/js/gpu_pool.js" in url:
            return route.fulfill(body=script, content_type="application/javascript")
        if "/api/gpu-pool/stream" in url:
            frame = json.dumps({"version": 1, "state": state(), "events": []})
            return route.fulfill(body=f"event: snapshot\ndata: {frame}\n\n", content_type="text/event-stream")
        if "/api/gpu-pool/state" in url:
            return route.fulfill(body=json.dumps(state()), content_type="application/json")
        if "/api/gpu-pool/control" in url:
            posted.append(json.loads(route.request.post_data))
            current["session"] = None if posted[-1].get("accept_loaded") else ended
            return route.fulfill(body=json.dumps({"ok": True, "reason": "closed", "detail": {}}),
                                 content_type="application/json")
        return route.fulfill(status=404, body="")

    asked: list[str] = []
    with sync_playwright() as p:
        browser = getattr(p, os.environ.get("GPU_POOL_BROWSER", "chromium")).launch()
        page = browser.new_page(viewport={"width": 390, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("dialog", lambda d: (asked.append(d.message), d.accept()))
        page.route("http://hub.test/**", handle)
        page.goto("http://hub.test/gpu-pool")
        page.wait_for_selector('#debugLanes [data-debug-open="true"] button')
        text = page.inner_text("#debugLanes")
        assert "Tinfield <b>tasks</b>" in text and "juniper" in text and "lapilli" in text and "Ends by itself at" in text
        assert "debug lane: chat" in page.inner_text("#poolMode")
        box = page.locator("#debugPanel").bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 390, "the panel runs off a phone's screen"

        page.click("#debugLanes button")
        page.wait_for_selector('#debugLanes [data-debug-open="false"] button')   # the next state frame
        assert posted == [{"verb": "debug_close", "role": "chat"}]
        text = page.inner_text("#debugLanes")
        assert "Orion's work stays off it until chat-profile is loaded there" in text and "idle" in text

        page.click("#debugLanes button")
        page.wait_for_selector("#debugPanel", state="hidden")
        assert posted[1:] == [{"verb": "debug_close", "role": "chat", "accept_loaded": True}]
        assert "End the debug session" in asked[0] and "even if it is not the usual one" in asked[1]
        assert errors == [], errors
        browser.close()
