"""Browser smoke for the laptop camera's off button: the real page and scripts in Chromium, every Hub API intercepted."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
STATUS = "#cameraSwitchStatus"
BUTTON = "#cameraSwitchButton"


@pytest.mark.parametrize("width", [1280, 360])
def test_the_button_turns_the_camera_off_and_says_what_happened(width):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    html = (HUB / "templates" / "index.html").read_text(encoding="utf-8").replace("{{HUB_CFG}}", "{}")
    html = re.sub(r"\{\{[A-Z0-9_]+\}\}", "", html)
    camera = {"state": "on", "note": None, "error": None, "eye_state": "seeing"}
    pressed: list[dict] = []
    answers = [
        {**camera, "state": "unknown", "error": "The laptop did not answer. The camera may still be on."},
        {**camera, "state": "off", "note": "stored", "eye_state": "paused"},
        {**camera, "note": "stored"},
    ]

    def handle(route):
        path = route.request.url.split("http://hub.test", 1)[1].split("?", 1)[0]
        if path == "/":
            return route.fulfill(body=html, content_type="text/html")
        if path.startswith("/static/"):
            f = HUB / path.lstrip("/")
            types = {".js": "application/javascript", ".css": "text/css"}
            return (route.fulfill(body=f.read_bytes(), content_type=types.get(f.suffix, "application/octet-stream"))
                    if f.is_file() else route.fulfill(status=404, body=""))
        if path == "/api/vision/camera-switch":
            if route.request.method == "POST":
                assert route.request.headers["x-requested-with"] == "orion-hub"
                pressed.append(route.request.post_data_json)
                return route.fulfill(body=json.dumps(answers[len(pressed) - 1]), content_type="application/json")
            return route.fulfill(body=json.dumps(camera), content_type="application/json")
        return route.fulfill(body="{}", content_type="application/json")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 800})
        page.route("http://hub.test/**", handle)
        page.route(re.compile(r"^(?!http://hub\.test).*"), lambda r: r.fulfill(status=204, body=""))
        page.goto("http://hub.test/")
        page.add_style_tag(content=".hidden { display: none !important; }")  # Tailwind's, which comes from a CDN
        expect(page.locator(STATUS)).to_have_text("Laptop camera: on.")
        expect(page.locator(BUTTON)).to_be_visible()

        page.click(BUTTON)
        expect(page.locator(STATUS)).to_have_text("The laptop did not answer. The camera may still be on.")
        expect(page.locator(BUTTON)).to_have_text("Turn laptop camera off")
        page.click(BUTTON)
        expect(page.locator(STATUS)).to_have_text("Laptop camera: off. Orion has a note about it.")
        expect(page.locator(BUTTON)).to_have_text("Turn laptop camera on")
        page.click(BUTTON)
        expect(page.locator(BUTTON)).to_have_text("Turn laptop camera off")
        assert pressed == [{"action": "off"}, {"action": "off"}, {"action": "on"}]
        browser.close()
