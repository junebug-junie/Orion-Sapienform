"""Moments page browser smoke: the REAL templates/emergence.html and static/js/emergence.js, Hub API intercepted.

Runs in every installed engine of Chromium, Firefox and WebKit (Juniper uses Firefox, and Safari on her phone). Stories are
built by the real orion/emergence/moments.py from made-up rows. Covers: groups and their definitions, hostile stored words
that must stay text, the opened trail, asking (note edited, sent, shown as waiting), hiding and its undo, a missing hide
table, an outage, both themes, and no sideways scroll at phone width.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from orion.emergence.moments import GROUPS, KINDS, ORDER_RULE, build_moments

HUB = Path(__file__).resolve().parents[1]
HOSTILE = '<img src=x onerror="window.__pwned=1">name the birds' + "x" * 120


def _feed(**more: Any) -> dict[str, Any]:
    def s(invariant: str, *refs: str, at: str = "2026-12-04T00:00:00Z", verified: Any = None) -> dict[str, Any]:
        return {"invariant": invariant, "seed_ref": refs[0], "path_refs": list(refs), "observed_at": at, "scaffolding_account": "raw <b>setup</b>",
                "surplus_summary": "raw surplus", "epistemic_verified": verified}

    def want(n: int, action: str, at: str, words: str = "a want") -> dict[str, Any]:
        return {"event_id": f"e{n}-{action}", "want_id": f"w{n}", "action": action, "words": words, "because": HOSTILE, "status": "active", "at": at, "turn_corr": f"t{n}"}

    told = build_moments(
        [s("diachronic_reach", "want:w0", "turn:x"), *(s("diachronic_reach", f"want:w{n}", "turn:x") for n in range(1, 8)),
         s("unprompted_drilldown", "turn:look", "table:bird_log", verified=False), s("topology_divergence", "prime_thought:a", "day_letter:b"),
         s("cross_surface_bridge", "prime_thought:a", "day_letter:b")],
        want_events=[want(0, "spoke", "2026-12-01T00:00:00Z", HOSTILE), want(0, "held", "2026-12-20T00:00:00Z", HOSTILE),
                     *(want(n, a, f"2026-12-0{n}T0{h}:00:00Z", f"small want {n}") for n in range(1, 8) for h, a in enumerate(("spoke", "held")))],
        pursuits=[{"pursuit_id": "p1", "want_id": "w1", "words": "small pursuit", "why": "", "state": "open", "opened_at": "2026-12-02T00:00:00Z", "opened_turn_id": "t9"}],
        turns={"t0": {"source": "chat", "surface_context": {"surface": "hub_desktop"}}})
    return {"ok": True, "door_enabled": True, **told, "groups": GROUPS, "kinds": KINDS, "order_rule": ORDER_RULE, "answer_hours": 72, "hide_ready": True,
            "wiki_readable": True, "cut_by": [], "newest_failed": None, "invitations": [], "unlocks": [],
            "run": {"run_id": "r", "window_days": 30, "turn_window_days": 2, "status": "ok", "stored_at": "2026-12-29T00:00:00Z"}, **more}


@pytest.mark.parametrize("engine", ["chromium", "firefox", "webkit"])
@pytest.mark.parametrize("scenario", ["ok", "no_table", "down"])
def test_moments_page_browser_smoke(engine: str, scenario: str) -> None:
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error, sync_playwright

    template = (HUB / "templates" / "emergence.html").read_text().replace("{{HUB_UI_ASSET_VERSION}}", "t")
    script = (HUB / "static" / "js" / "emergence.js").read_text()
    feed = _feed(hide_ready=scenario != "no_table")
    posts: list[tuple[str, dict[str, Any], str]] = []

    def handle(route: Any) -> None:
        req, url = route.request, route.request.url
        if url.endswith("/emergence"):
            return route.fulfill(body=template, content_type="text/html")
        if "/static/js/emergence.js" in url:
            return route.fulfill(body=script, content_type="application/javascript")
        if url.endswith("/api/emergence/moments"):
            if scenario == "down":
                return route.fulfill(status=503, body='{"detail": "x"}', content_type="application/json")
            return route.fulfill(body=json.dumps(feed), content_type="application/json")
        if req.method == "POST":
            body = json.loads(req.post_data or "{}")
            posts.append((url.rsplit("/api/", 1)[1], body, req.headers.get("x-requested-with", "")))
            if url.endswith("/invitations"):
                feed["invitations"] = [{"invitation_id": "eiv_1", "seed_ref": body["seed_ref"], "note": body["note"], "status": "open",
                                        "created_at": "2026-12-29T00:00:00Z", "expires_at": "2027-01-01T00:00:00Z"}]
            return route.fulfill(body='{"ok": true}', content_type="application/json")
        return route.fulfill(status=404, body="")

    with sync_playwright() as p:
        try:
            browser = getattr(p, engine).launch()
        except Error as exc:
            if engine != "chromium" and ("Executable doesn't exist" in str(exc) or "missing dependencies" in str(exc)):
                pytest.xfail(f"{engine} is not installed here")
            raise
        for theme in ("light", "dark"):
            page = browser.new_context(viewport={"width": 390, "height": 844}, color_scheme=theme).new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("http://hub.test/**", handle)
            page.goto("http://hub.test/emergence")
            if scenario == "down":
                page.wait_for_function("document.getElementById('mStatus').textContent.startsWith('Could not load')")
                assert page.locator(".story").count() == 0
                continue
            page.wait_for_selector(".story")
            assert page.evaluate("getComputedStyle(document.body).backgroundColor") == ("rgb(249, 249, 247)" if theme == "light" else "rgb(13, 13, 13)")
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            assert errors == []
        if scenario == "down":
            browser.close()
            return

        body = page.inner_text("main")
        for group in GROUPS:
            assert group["title"] in body and group["means"] in body and group["not_proof"] in body
        assert ORDER_RULE in body and "does not claim that Orion is sentient" in body
        first = page.locator(".story").first
        assert first.locator("h3").inner_text() == HOSTILE and first.get_attribute("data-key") == "want:w0"
        assert "Juniper wrote first" in first.inner_text() and "Who started it: not known" in page.locator(".story").nth(1).inner_text()
        # Code names and ids stay behind Details.
        assert not any(k in body for k in KINDS) and "want:w0" not in body
        # Five of eight are shown, and the rest are one press away.
        carried = page.locator("[data-group=carried]")
        assert carried.locator(".story").count() == 5
        carried.get_by_role("button", name="Show 3 more stories").click()
        assert carried.locator(".story").count() == 8

        first.locator("details.open > summary").click()
        first.locator("ol.trail li").nth(1).wait_for()
        opened = first.inner_text()
        for words in ("Orion said a want", "Orion chose to hold on to the want", "THE HOUSE SET UP", "ORION ADDED", "WAS IT CHECKED?", "WHY IT WAS NOTICED"):
            assert words in opened.upper() or words in opened, words
        first.locator("details.raw > summary").click()
        assert "diachronic_reach" in first.inner_text() and "raw <b>setup</b>" in first.inner_text()
        look = page.locator('.story[data-key="turn:look"]')
        look.locator("details.open > summary").click()
        look.locator("ol.trail li").first.wait_for()
        assert "Not checked:" in look.inner_text()

        if scenario == "no_table":
            assert first.get_by_role("button", name="Not interesting").is_disabled()
            page.locator("summary", has_text="Not interesting").click()
            assert "a database update has not been applied yet" in page.inner_text("#mHidden")
        else:
            first.get_by_role("button", name="Ask Orion about this").click()
            note = first.locator("textarea")
            assert "You do not have to answer" in note.input_value() and "want:" not in note.input_value() and "diachronic" not in note.input_value()
            note.fill("Tell me about the birds?")
            first.get_by_role("button", name="Send").click()
            page.wait_for_function("document.querySelector('.story').innerText.includes('Waiting for Orion')")
            assert posts == [("emergence/invitations", {"seed_ref": "want:w0", "note": "Tell me about the birds?"}, "orion-hub")]
            assert page.locator(".story").first.get_by_role("button", name="Ask Orion about this").is_disabled()
            assert "Tell me about the birds?" in page.inner_text("#mAsked")

            page.locator(".story").first.get_by_role("button", name="Not interesting").click()
            page.wait_for_function("document.getElementById('mHiddenCount').textContent === '(1)'")
            assert posts[-1] == ("emergence/moments/hide", {"keys": ["want:w0"], "hidden": True}, "orion-hub")
            assert page.locator('.story[data-key="want:w0"]').count() == 0
            page.locator("summary", has_text="Not interesting").click()
            page.get_by_role("button", name="Show it again").click()
            page.wait_for_selector('.story[data-key="want:w0"]')
            assert posts[-1][1] == {"keys": ["want:w0"], "hidden": False}
            # A want and its pursuit are one story: the page sends both names, and takes both back.
            small = page.locator('.story[data-key="pursuit:p1"]')
            if not small.count():
                carried.get_by_role("button", name="more stories").click()
            small.get_by_role("button", name="Not interesting").click()
            page.wait_for_function("document.getElementById('mHiddenCount').textContent === '(1)'")
            assert posts[-1][1] == {"keys": ["pursuit:p1", "want:w1"], "hidden": True}
            page.get_by_role("button", name="Show it again").click()
            page.wait_for_function("document.getElementById('mHiddenCount').textContent !== '(1)'")
            assert posts[-1][1] == {"keys": ["pursuit:p1", "want:w1"], "hidden": False}

        page.locator("summary", has_text="Routine links").click()
        page.locator("#mRoutine summary").first.click()
        row = page.locator("#mRoutine .link")
        row.first.wait_for()
        assert row.count() == 1 and "topology_divergence, cross_surface_bridge" in row.inner_text()
        assert page.evaluate("window.__pwned") is None and errors == []
        browser.close()
