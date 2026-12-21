"""Chores board routes and the page that sorts them. No turn is started."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import chore_routes as cr  # noqa: E402

JS = HUB_ROOT / "static" / "js" / "chores.js"
HTML = HUB_ROOT / "templates" / "index.html"
MAIN = HUB_ROOT / "scripts" / "main.py"


class FakeRedis:
    def __init__(self, values=None):
        self.values = dict(values or {})
        self.sets = []

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value):
        self.values[key] = value
        self.sets.append((key, value))
        return True


def _issues():
    return ([
        {"number": 10, "title": "Newer", "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/10",
         "labels": [{"name": "bug"}], "updatedAt": "2026-12-18T00:00:00Z"},
        {"number": 4, "title": "Older", "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/4",
         "labels": [], "updatedAt": "2026-12-01T00:00:00Z"},
    ], None)


def _client(redis, lister=_issues):
    app = FastAPI()
    app.state.chore_redis = redis
    app.state.chore_lister = lister
    app.include_router(cr.router)
    return TestClient(app), redis


def test_routes_are_mounted_and_the_card_sits_above_people():
    main = MAIN.read_text()
    assert "from scripts.chore_routes import router as chore_router" in main
    assert "app.include_router(chore_router)" in main
    html = HTML.read_text()
    assert html.index('id="visionAsksCard"') < html.index('id="choresCard"') < html.index('id="peopleCard"')
    assert 'id="choresModal"' in html
    assert '<script src="/static/js/chores.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html
    assert "Prime chooses whether to take one" not in html
    assert "are not running yet" not in html
    assert "A yes gets up to two hours" in html
    # The page never claims to be Orion. The only actor it sends is Juniper.
    js = JS.read_text()
    assert "/api/chores/lived" not in js
    assert 'actor: "juniper"' in js
    assert "actor: \"orion\"" not in js and "actor:'orion'" not in js


def test_get_uses_orion_order_first_and_says_prime_has_not_chosen():
    redis = FakeRedis({
        cr.JUNIPER_KEY: json.dumps([4, 10]),
        cr.ORION_KEY: json.dumps([4]),
    })
    client, _redis = _client(redis)
    res = client.get("/api/chores")
    assert res.status_code == 200
    body = res.json()
    assert body["prime_order"] == [4, 10]
    assert body["my_order"] == [4, 10]
    assert body["orion_overrode"] == [4]
    assert body["outside_window"] is None
    redis.values[cr.ORION_KEY] = json.dumps([4, 999])
    aged = client.get("/api/chores").json()
    assert aged["prime_order"] == [4, 10]
    assert aged["outside_ranks"]["orion"] == [999]
    assert "#999" in aged["outside_window"]
    assert body["prime_chose"] is None
    assert body["taken_today"] is False
    assert body["dev_budget_sec"] == 7200
    assert "not running yet" not in body["not_running"]
    assert "one open issue a day" in body["not_running"]


def test_juniper_put_does_not_wipe_orion_and_a_bad_actor_is_refused():
    client, redis = _client(FakeRedis({cr.ORION_KEY: json.dumps([10])}))
    res = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [10, 4]})
    assert res.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [10, 4]
    assert json.loads(redis.values[cr.ORION_KEY]) == [10]
    kept = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4, 10]})
    assert kept.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [4, 10]
    redis.values[cr.JUNIPER_KEY] = json.dumps([4, 888])
    aged = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [10, 4]})
    assert aged.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [10, 4, 888]
    assert set(key for key, _value in redis.sets) == {cr.JUNIPER_KEY}
    body = res.json()
    assert body == {"saved": True, "juniper_order": [10, 4], "orion_order": [10]}
    board = client.get("/api/chores").json()
    assert board["prime_order"] == [10, 4]
    assert board["cards"][0]["orion_overrode"] is True
    refused = client.put("/api/chores/order", json={"actor": "prime", "issue_numbers": [10]})
    assert refused.status_code == 422
    extra = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4], "force": True})
    assert extra.status_code == 422


def test_the_page_route_refuses_to_write_orions_order():
    client, redis = _client(FakeRedis({
        cr.JUNIPER_KEY: json.dumps([10]),
        cr.ORION_KEY: json.dumps([]),
    }))
    res = client.put("/api/chores/order", json={"actor": "orion", "issue_numbers": [4]})
    assert res.status_code == 422
    assert json.loads(redis.values[cr.ORION_KEY]) == []
    assert redis.sets == []


def test_a_down_bus_still_shows_issues_and_refuses_a_save():
    client, _redis = _client(None)
    got = client.get("/api/chores")
    assert got.status_code == 200
    body = got.json()
    assert [card["number"] for card in body["cards"]] == [10, 4]
    assert "bus is down" in body["order_error"]
    saved = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4]})
    assert saved.status_code == 503


@pytest.mark.asyncio
async def test_github_failure_is_a_sentence_and_pull_requests_are_not_chores(monkeypatch):
    monkeypatch.delenv("ORION_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    async def unused(*_a, **_k):
        raise AssertionError("fetch should not run without a token")

    monkeypatch.setattr(cr, "fetch_issue_page", unused)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert issues == []
    assert err == "GitHub is not signed in, so the issues could not be read."

    async def page(_repo, _token, _page=1):
        return 200, [
            {"number": 3, "title": "A", "html_url": "https://github.com/a/b/issues/3",
             "labels": [], "updated_at": "2026-12-18T00:00:00Z"},
            {"number": 9, "title": "A pull request", "html_url": "https://github.com/a/b/pull/9",
             "pull_request": {"url": "https://api.github.com/repos/a/b/pulls/9"},
             "labels": [], "updated_at": "2026-12-18T01:00:00Z"},
        ]

    monkeypatch.setenv("ORION_GITHUB_TOKEN", "t")
    monkeypatch.setattr(cr, "fetch_issue_page", page)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert err is None
    assert [item["number"] for item in issues] == [3]
    assert issues[0]["url"] == "https://github.com/a/b/issues/3"

    async def down(_repo, _token, _page=1):
        raise TimeoutError("slow")

    monkeypatch.setattr(cr, "fetch_issue_page", down)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert issues == []
    assert err == "GitHub could not be reached, so the issues could not be read."
    assert "slow" not in err

    async def later_page(_repo, _token, page=1):
        if page == 1:
            rows = [{
                "number": 3, "title": "A", "html_url": "https://github.com/a/b/issues/3",
                "labels": [], "updated_at": "2026-12-18T00:00:00Z",
            }]
            rows.extend(
                {"number": 1000 + n, "title": "A pull request", "html_url": "https://github.com/a/b/pull/9",
                 "pull_request": {"url": "https://api.github.com/repos/a/b/pulls/9"},
                 "labels": [], "updated_at": "2026-12-18T01:00:00Z"}
                for n in range(cr.ISSUE_WINDOW - 1)
            )
            return 200, rows
        raise TimeoutError("slow")

    monkeypatch.setattr(cr, "fetch_issue_page", later_page)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert [item["number"] for item in issues] == [3]
    assert err == cr.PARTIAL_LIST
    assert "slow" not in err


def _node_bin() -> str:
    """Local runs without node skip. CI must not: a skip there would merge the page untested."""
    node = shutil.which("node")
    if node:
        return node
    if os.environ.get("CI"):
        pytest.fail("node is missing in CI, so the chores page tests cannot run")
    pytest.skip("node not available")


def _node(expr: str):
    node = _node_bin()
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_page_helpers_reorder_and_do_not_invent_a_choice():
    got = _node("""[
      api.reorder([10, 4, 2], 0, 2),
      api.reorder([10, 4], 1, 0),
      api.reorderOpen([10, 8, 4], [{number: 10, column: "open"}, {number: 8, column: "working"},
        {number: 4, column: "open"}], 1, 0),
      api.dragAllowed(1, "prime"),
      api.dragAllowed(1, "mine"),
      api.dragAllowed(0, "prime"),
      api.issueHref("https://github.com/a/b/issues/1"),
      api.issueHref("javascript:alert(1)"),
      api.statusLine({cards: [{number: 4}], orion_overrode: [4], first_in_line: 4,
        not_running: "The two-hour turn is not running yet.", issues_error: null}),
      api.statusLine({issues_error: "GitHub did not return the issues.", cards: []}),
      api.statusLine({cards: [{number: 4, column: "open"}, {number: 9, column: "done"}]}),
      api.savePlan({inflight: true, pending: null}, [4, 10]),
      api.saveSettled({inflight: true, pending: [4, 10]}),
      api.applyMineOrder({my_order: [10, 4], prime_order: [4, 10], orion_overrode: [4]}, [10, 4])
    ]""")
    assert got[0] == [4, 2, 10]
    assert got[1] == [4, 10]
    assert got[2] == [4, 8, 10]
    assert got[3] is False
    assert got[4] is True
    assert got[5] is True
    assert got[6] == "https://github.com/a/b/issues/1"
    assert got[7] == ""
    assert "not running yet" in got[8]
    assert "First in line" not in got[8]
    assert "has not chosen" not in got[8]
    assert got[9] == "GitHub did not return the issues."
    assert got[10] == "1 open issue on the board."
    assert got[11]["send"] is None
    assert got[11]["pending"] == [4, 10]
    assert got[12]["send"] == [4, 10]
    assert got[13]["prime_order"] == [4, 10]
    assert got[13]["my_order"] == [10, 4]


def test_an_arrow_is_not_a_drag_and_a_failed_save_stays_on_screen():
    node = _node_bin()
    script = r"""
const api = require(process.argv[1]);
class El {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.className = "";
    this.hidden = false;
    this.draggable = false;
    this.dataset = {};
    this.id = "";
    this.type = "";
    this.disabled = false;
    this.href = "";
    this._text = "";
  }
  set textContent(value) {
    this._text = value == null ? "" : String(value);
    this.children = [];
  }
  get textContent() { return this._text; }
  appendChild(child) { child.parent = this; this.children.push(child); return child; }
  addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); }
  setAttribute(key, value) { this[key] = value; }
  focus() {}
  click() {
    (this.listeners.click || []).forEach((fn) => fn({ target: this, preventDefault() {}, stopPropagation() {} }));
  }
}
function walk(node, out) {
  out.push(node);
  node.children.forEach((child) => walk(child, out));
}
function insideDraggable(node) {
  let current = node;
  while (current) {
    if (current.draggable) return true;
    current = current.parent;
  }
  return false;
}
const ids = {};
["choresStatus", "choresOpen", "choresModal", "choresPanel", "choresClose", "choresModalLead",
 "choresModalNote", "choresMyOrder", "choresViewLabel", "choresColumns"].forEach((id) => {
  const node = new El("div");
  node.id = id;
  ids[id] = node;
});
const doc = {
  hidden: false,
  getElementById(id) { return ids[id] || null; },
  createElement(tag) { return new El(tag); },
  addEventListener() {},
};
const board = {
  cards: [
    {number: 10, title: "Newer", url: "https://github.com/a/b/issues/10", labels: []},
    {number: 4, title: "Older", url: "https://github.com/a/b/issues/4", labels: []},
  ],
  columns: [{id: "open", title: "Open", detail: "Drag a card."}, {id: "chosen", title: "Chosen", detail: "Empty."}],
  prime_order: [10, 4], my_order: [10, 4], orion_overrode: [],
  not_running: "The two-hour turn is not running yet.", encouragement: "It is not required.",
};
async function fetchImpl(_url, opts) {
  if (opts && opts.method === "PUT") return {ok: false, status: 503, json: async () => ({})};
  return {ok: true, status: 200, json: async () => board};
}
(async () => {
  const mounted = api.mount(doc, fetchImpl);
  await new Promise((resolve) => setImmediate(resolve));
  const nodes = [];
  walk(ids.choresColumns, nodes);
  const down = nodes.find((node) => node.tag === "button" && node.textContent === "Down" && !node.disabled);
  if (!down) throw new Error("no Down button");
  const arrowInsideDrag = insideDraggable(down);
  down.click();
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  mounted.stop();
  process.stdout.write(JSON.stringify({
    arrowInsideDrag: arrowInsideDrag,
    status: ids.choresStatus.textContent,
  }));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run([node, "-e", script, str(JS)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["arrowInsideDrag"] is False
    assert got["status"] == "That did not save. Please try again."


def test_a_merged_issue_that_left_the_list_is_painted_in_done():
    """The Done column is not prime_order. A closed issue has to be drawn from the card itself."""
    node = _node_bin()
    script = r"""
const api = require(process.argv[1]);
class El {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.className = "";
    this.hidden = false;
    this.draggable = false;
    this.dataset = {};
    this.id = "";
    this.type = "";
    this.disabled = false;
    this.href = "";
    this.target = "";
    this.rel = "";
    this._text = "";
  }
  set textContent(value) {
    this._text = value == null ? "" : String(value);
    this.children = [];
  }
  get textContent() { return this._text; }
  appendChild(child) { child.parent = this; this.children.push(child); return child; }
  addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); }
  setAttribute(key, value) { this[key] = value; }
  focus() {}
  click() {
    (this.listeners.click || []).forEach((fn) => fn({ target: this, preventDefault() {}, stopPropagation() {} }));
  }
}
function texts(node, out) {
  if (node._text) out.push(node._text);
  (node.children || []).forEach((child) => texts(child, out));
  return out;
}
function columnTexts(root, title) {
  const section = (root.children || []).find((node) =>
    (node.children || []).some((child) => child.tag === "h3" && child._text === title));
  if (!section) return [];
  return texts(section, []);
}
const ids = {};
["choresStatus", "choresOpen", "choresModal", "choresPanel", "choresClose", "choresModalLead",
 "choresModalNote", "choresMyOrder", "choresViewLabel", "choresColumns"].forEach((id) => {
  const node = new El("div");
  node.id = id;
  ids[id] = node;
});
const doc = {
  hidden: false,
  getElementById(id) { return ids[id] || null; },
  createElement(tag) { return new El(tag); },
  addEventListener() {},
};
const board = {
  cards: [
    {number: 10, title: "Still open", column: "open", url: "https://github.com/a/b/issues/10", labels: []},
    {number: 4, title: "Juniper's card", column: "open", url: "https://github.com/a/b/issues/4", labels: []},
    {number: 8, title: "Merged and still open", column: "done",
     url: "https://github.com/a/b/issues/8", pr: "https://github.com/a/b/pull/8", labels: []},
    {number: 4991, title: "Merged chore", column: "done",
     url: "https://github.com/junebug-junie/Orion-Sapienform/issues/4991",
     pr: "https://github.com/junebug-junie/Orion-Sapienform/pull/5425", labels: []},
  ],
  columns: [
    {id: "open", title: "Open", detail: "Drag a card."},
    {id: "done", title: "Done", detail: "A merged pull request shows up here."},
  ],
  prime_order: [10, 8],
  my_order: [4],
  orion_overrode: [10],
  not_running: "Prime is offered one open issue a day.",
  encouragement: "It is not required.",
};
(async () => {
  const mounted = api.mount(doc, async () => ({ok: true, status: 200, json: async () => board}));
  await new Promise((resolve) => setImmediate(resolve));
  const primeDone = columnTexts(ids.choresColumns, "Done");
  const primeOpen = columnTexts(ids.choresColumns, "Open");
  ids.choresMyOrder.click();
  const mineDone = columnTexts(ids.choresColumns, "Done");
  const mineOpen = columnTexts(ids.choresColumns, "Open");
  mounted.stop();
  const joined = (lines) => lines.join("\n");
  process.stdout.write(JSON.stringify({
    primeDone: joined(primeDone),
    primeOpen: joined(primeOpen),
    mineDone: joined(mineDone),
    mineOpen: joined(mineOpen),
    doneCount: primeDone.filter((line) => line.indexOf("#4991") >= 0).length,
    stillOpenCount: primeDone.filter((line) => line.indexOf("#8") >= 0).length,
  }));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run([node, "-e", script, str(JS)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert "#4991 Merged chore" in got["primeDone"]
    assert "Pull request" in got["primeDone"]
    assert "Nothing here." not in got["primeDone"]
    assert got["doneCount"] == 1
    assert got["stillOpenCount"] == 1
    assert "#10 Still open" in got["primeOpen"]
    assert "4991" not in got["primeOpen"]
    assert "#4991 Merged chore" in got["mineDone"]
    assert "#4 Juniper's card" in got["mineOpen"]
    assert "4991" not in got["mineOpen"]


def test_an_open_card_drag_sets_the_drop_data_and_moves_only_open_cards():
    """Firefox cancels a drag that never calls setData. Open indexes are not the full order."""
    node = _node_bin()
    script = r"""
const api = require(process.argv[1]);
class El {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.className = "";
    this.hidden = false;
    // Browser anchors start draggable. The page has to turn that off.
    this.draggable = tag === "a";
    this.dataset = {};
    this.id = "";
    this.type = "";
    this.disabled = false;
    this.href = "";
    this._text = "";
  }
  set textContent(value) {
    this._text = value == null ? "" : String(value);
    this.children = [];
  }
  get textContent() { return this._text; }
  appendChild(child) { child.parent = this; this.children.push(child); return child; }
  addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); }
  setAttribute(key, value) { this[key] = value; }
  focus() {}
  fire(name, event) {
    (this.listeners[name] || []).forEach((fn) => fn(event));
  }
}
function walk(node, out) {
  out.push(node);
  (node.children || []).forEach((child) => walk(child, out));
  return out;
}
const ids = {};
["choresStatus", "choresOpen", "choresModal", "choresPanel", "choresClose", "choresModalLead",
 "choresModalNote", "choresMyOrder", "choresViewLabel", "choresColumns"].forEach((id) => {
  const node = new El("div");
  node.id = id;
  ids[id] = node;
});
const doc = {
  hidden: false,
  getElementById(id) { return ids[id] || null; },
  createElement(tag) { return new El(tag); },
  addEventListener() {},
};
const board = {
  cards: [
    {number: 10, title: "First open", column: "open", url: "https://github.com/a/b/issues/10", labels: []},
    {number: 8, title: "Already working", column: "working", url: "https://github.com/a/b/issues/8",
     pr: "https://github.com/a/b/pull/8", labels: []},
    {number: 4, title: "Second open", column: "open", url: "https://github.com/a/b/issues/4",
     pr: "https://github.com/a/b/pull/4", labels: []},
  ],
  columns: [
    {id: "open", title: "Open", detail: "Drag a card."},
    {id: "working", title: "Working", detail: "The turn is running."},
  ],
  prime_order: [10, 8, 4], my_order: [10, 8, 4], orion_overrode: [],
  not_running: "Prime is offered one open issue a day.", encouragement: "It is not required.",
};
let saved = null;
async function fetchImpl(_url, opts) {
  if (opts && opts.method === "PUT") {
    saved = JSON.parse(opts.body);
    return {ok: true, status: 200, json: async () => ({saved: true})};
  }
  return {ok: true, status: 200, json: async () => board};
}
(async () => {
  const mounted = api.mount(doc, fetchImpl);
  await new Promise((resolve) => setImmediate(resolve));
  const nodes = walk(ids.choresColumns, []);
  const handles = nodes.filter((node) => node.draggable && node.dataset.issue);
  const links = nodes.filter((node) => node.tag === "a");
  const cards = nodes.filter((node) => node.tag === "li" && (node.listeners.drop || []).length);
  if (handles.length !== 2) throw new Error("expected two Open handles, got " + handles.length);
  if (cards.length !== 2) throw new Error("expected two Open drop targets, got " + cards.length);
  if (links.length < 3) throw new Error("expected title and pull-request links, got " + links.length);
  const transfer = {data: {}, effectAllowed: "", setData(type, value) { this.data[type] = value; },
                    getData(type) { return this.data[type] || ""; }};
  handles[1].fire("dragstart", {dataTransfer: transfer, preventDefault() {}});
  cards[0].fire("dragover", {preventDefault() {}});
  cards[0].fire("drop", {dataTransfer: transfer, preventDefault() {}});
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  mounted.stop();
  process.stdout.write(JSON.stringify({
    setData: transfer.data["text/plain"] || "",
    linkCount: links.length,
    linkDraggable: links.some((node) => node.draggable),
    saved: saved,
  }));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run([node, "-e", script, str(JS)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["setData"] == "4"
    assert got["linkCount"] > 0
    assert got["linkDraggable"] is False
    assert got["saved"]["actor"] == "juniper"
    assert got["saved"]["issue_numbers"] == [4, 8, 10]


def test_open_up_and_down_arrows_preserve_interleaved_non_open_cards():
    """Orion review on PR #5603 Q1: clicking Up/Down arrows on Open cards must route through
    saveOpenMove/reorderOpen so interleaved non-Open cards keep their places in the saved order."""
    node = _node_bin()
    script = r"""
const api = require(process.argv[1]);
class El {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.parent = null;
    this.listeners = {};
    this.className = "";
    this.hidden = false;
    this.draggable = tag === "a";
    this.dataset = {};
    this.id = "";
    this.type = "";
    this.disabled = false;
    this.href = "";
    this._text = "";
  }
  set textContent(value) {
    this._text = value == null ? "" : String(value);
    this.children = [];
  }
  get textContent() { return this._text; }
  appendChild(child) { child.parent = this; this.children.push(child); return child; }
  addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); }
  setAttribute(key, value) { this[key] = value; }
  focus() {}
  click() {
    (this.listeners.click || []).forEach((fn) => fn({ target: this, preventDefault() {}, stopPropagation() {} }));
  }
}
function walk(node, out) {
  out.push(node);
  (node.children || []).forEach((child) => walk(child, out));
  return out;
}
const ids = {};
["choresStatus", "choresOpen", "choresModal", "choresPanel", "choresClose", "choresModalLead",
 "choresModalNote", "choresMyOrder", "choresViewLabel", "choresColumns"].forEach((id) => {
  const node = new El("div");
  node.id = id;
  ids[id] = node;
});
const doc = {
  hidden: false,
  getElementById(id) { return ids[id] || null; },
  createElement(tag) { return new El(tag); },
  addEventListener() {},
};
const board = {
  cards: [
    {number: 10, title: "First open", column: "open", url: "https://github.com/a/b/issues/10", labels: []},
    {number: 8, title: "Already working", column: "working", url: "https://github.com/a/b/issues/8", labels: []},
    {number: 4, title: "Second open", column: "open", url: "https://github.com/a/b/issues/4", labels: []},
  ],
  columns: [
    {id: "open", title: "Open", detail: "Drag a card."},
    {id: "working", title: "Working", detail: "The turn is running."},
  ],
  prime_order: [10, 8, 4], my_order: [10, 8, 4], orion_overrode: [],
  not_running: "Prime is offered one open issue a day.", encouragement: "It is not required.",
};
const saves = [];
async function fetchImpl(_url, opts) {
  if (opts && opts.method === "PUT") {
    saves.push(JSON.parse(opts.body));
    return {ok: true, status: 200, json: async () => ({saved: true})};
  }
  return {ok: true, status: 200, json: async () => board};
}
(async () => {
  const mounted = api.mount(doc, fetchImpl);
  await new Promise((resolve) => setImmediate(resolve));
  const upFour = walk(ids.choresColumns, []).find(
    (n) => n.tag === "button" && n["aria-label"] === "Move issue 4 up" && !n.disabled
  );
  if (!upFour) throw new Error("missing enabled Up button for issue 4");
  upFour.click();
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  const downFour = walk(ids.choresColumns, []).find(
    (n) => n.tag === "button" && n["aria-label"] === "Move issue 4 down" && !n.disabled
  );
  if (!downFour) throw new Error("missing enabled Down button for issue 4 after moving up");
  downFour.click();
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  mounted.stop();
  process.stdout.write(JSON.stringify({saves: saves}));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run([node, "-e", script, str(JS)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert [s["actor"] for s in got["saves"]] == ["juniper", "juniper"]
    assert [s["issue_numbers"] for s in got["saves"]] == [[4, 8, 10], [10, 8, 4]]
