"""review-keepup-switch.js: the More chat tools button reads the switch and toggles it."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
JS = HUB / "static" / "js" / "review-keepup-switch.js"
HTML = (HUB / "templates" / "index.html").read_text(encoding="utf-8")


def test_the_menu_holds_the_button_and_the_page_loads_the_script():
    menu = HTML.split('id="hubChatMenu"', 1)[1].split('id="conversation"', 1)[0]
    assert 'id="reviewKeepupButton"' in menu
    assert "/static/js/review-keepup-switch.js?v={{HUB_UI_ASSET_VERSION}}" in HTML


def test_the_page_shows_no_on_or_off_before_hub_answers():
    button = HTML.split('id="reviewKeepupButton"', 1)[1].split("</button>", 1)[0]
    assert "aria-pressed" not in button
    assert button.endswith("Claude filling in reviews: reading")


def _node(script: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    wrapped = (
        "const btn = {dataset: {}, attrs: {}, disabled: false, textContent: 'Claude filling in reviews: reading',"
        " setAttribute(k, v) { this.attrs[k] = v; },"
        " removeAttribute(k) { delete this.attrs[k]; },"
        " addEventListener(k, f) { this._click = f; }};\n"
        "const more = {addEventListener(k, f) { this._click = f; }};\n"
        "const doc = {getElementById(id) {"
        "  if (id === 'reviewKeepupButton') return btn;"
        "  if (id === 'hubChatMoreButton') return more;"
        "  return null; }, addEventListener() {}};\n"
        + JS.read_text(encoding="utf-8")
        + "\n(async () => {\n"
        + script
        + "\n})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    proc = subprocess.run([node, "-e", wrapped], capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_click_turns_keepup_off_then_on():
    got = _node("""
      const calls = [];
      let enabled = true;
      const fetchFn = async (url, opt) => {
        calls.push([url, opt && opt.method || 'GET', opt && opt.body || '', opt && opt.headers || {}]);
        if (opt && opt.method === 'POST') enabled = JSON.parse(opt.body).enabled;
        return {ok: true, json: async () => ({enabled})};
      };
      global.OrionReviewKeepupSwitch.wire(doc, fetchFn);
      await new Promise((r) => setTimeout(r, 20));
      await btn._click({stopPropagation() {}});
      const afterOff = [btn.textContent, btn.dataset.enabled];
      await btn._click({stopPropagation() {}});
      console.log(JSON.stringify({afterOff, afterOn: [btn.textContent, btn.dataset.enabled], calls}));
    """)
    assert got["afterOff"] == ["Claude filling in reviews: off", "0"]
    assert got["afterOn"] == ["Claude filling in reviews: on", "1"]
    assert got["calls"][0][0] == "/api/review-keepup"
    assert json.loads(got["calls"][1][2]) == {"enabled": False}
    assert json.loads(got["calls"][2][2]) == {"enabled": True}
    assert got["calls"][1][3]["X-Requested-With"] == "orion-hub"
    assert got["calls"][1][3]["Content-Type"] == "application/json"


def test_a_failed_read_after_a_known_on_shows_neither_on_nor_off():
    got = _node("""
      let up = true;
      const fetchFn = async () => ({ok: up, status: 503, json: async () => ({enabled: true})});
      const seen = [[btn.textContent, btn.attrs['aria-pressed'] || null]];
      global.OrionReviewKeepupSwitch.wire(doc, fetchFn);
      seen.push([btn.textContent, btn.attrs['aria-pressed'] || null]);
      await new Promise((r) => setTimeout(r, 20));
      seen.push([btn.textContent, btn.attrs['aria-pressed'] || null]);
      up = false;
      await global.OrionReviewKeepupSwitch.refresh(doc, fetchFn);
      seen.push([btn.textContent, btn.attrs['aria-pressed'] || null]);
      console.log(JSON.stringify(seen));
    """)
    name = "Claude filling in reviews: "
    assert got == [[name + "reading", None], [name + "reading", None], [name + "on", "true"], [name + "could not read", None]]


def test_an_answer_without_on_or_off_reads_as_could_not_read():
    got = _node("""
      const fetchFn = async () => ({ok: true, json: async () => ({})});
      global.OrionReviewKeepupSwitch.wire(doc, fetchFn);
      await new Promise((r) => setTimeout(r, 20));
      console.log(JSON.stringify([btn.textContent, btn.dataset.known]));
    """)
    assert got == ["Claude filling in reviews: could not read", "0"]
