"""Orion's wants card (issue #4693): route against a fake asyncpg pool, template wiring, and the card in node.

The route's rows go through the real orion.dig.wants.fold_wants, and the node driver renders the route's own
output, so the server shape and the page agree. Made-up wants only.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import wants_routes as wr  # noqa: E402

JS = HUB_ROOT / "static" / "js" / "wants.js"
T = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
CHAT = {"session_id": "sess-1", "chat_at": datetime(2026, 12, 9, 14, 59), "prompt": "you do you!",
        "response": "Then I'm building the senses one.", "workflow": "chat", "trace_at": datetime(2026, 12, 9, 14, 59)}
RUN = {"session_id": None, "chat_at": None, "prompt": None, "response": None,
       "workflow": "curiosity_self_inquiry", "trace_at": datetime(2026, 12, 9, 14, 0)}


def _ev(eid, wid, action, words, at, turn, sup=None, ctx=CHAT):
    status = "dropped" if action == "dropped" else "active"
    return {"event_id": eid, "want_id": wid, "action": action, "words": words, "because": f"why {eid}",
            "status": status, "at": at, "turn_corr": turn, "supersedes_event_id": sup, **ctx}


ROWS = [
    _ev("wantev_000000000001", "want_aaaaaaaaaaaa", "spoke", "build the senses tool", T, "turn-chat"),
    _ev("wantev_000000000002", "want_aaaaaaaaaaaa", "changed", "build the senses tool, with sound",
        T + timedelta(hours=1), "turn-run", "wantev_000000000001", RUN),
    _ev("wantev_000000000003", "want_bbbbbbbbbbbb", "spoke", "a quiet hour", T + timedelta(hours=2), "turn-run", ctx=RUN),
    _ev("wantev_000000000004", "want_bbbbbbbbbbbb", "dropped", "a quiet hour", T + timedelta(hours=3), "turn-run",
        "wantev_000000000003", RUN),
]


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def fetch(self, sql, *args):
        self.db.calls.append((sql, args))
        if self.db.missing:
            from asyncpg.exceptions import UndefinedTableError

            raise UndefinedTableError('relation "orion_want_event" does not exist')
        if self.db.broken:
            raise ConnectionError("connection dropped")
        assert "FROM orion_want_event e" in sql and args == (wr.MAX_WANTS,)
        return self.db.rows

    async def fetchrow(self, sql, *args):
        self.db.calls.append((sql, args))
        assert "AS active" in sql and "AS raced" in sql and args == ()
        return {"active": self.db.active, "raced": self.db.raced}


def _request(rows=ROWS, missing=False, broken=False, active=1, raced=0):
    db = SimpleNamespace(rows=rows, missing=missing, broken=broken, calls=[], active=active, raced=raced)

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield FakeConn(db)

    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=Pool()))), db


def test_routes_are_mounted_on_the_hub_app():
    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "from scripts.wants_routes import router as wants_router" in main
    assert "app.include_router(wants_router)" in main
    assert {r.path for r in wr.router.routes} == {"/api/wants"}
    assert {m for r in wr.router.routes for m in r.methods} == {"GET"}  # read-only: the words are Orion's


def test_template_mounts_the_card_after_memory_pages_and_loads_the_script():
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert html.index('id="peopleCard"') < html.index('id="memoryPagesCard"') < html.index('id="wantsCard"') \
        < html.index('id="ekgDrawer"')
    assert html.index('id="wantsStatus"') < html.index('id="wantsList"')
    assert html.count('id="wantsCard"') == 1
    assert '<script src="/static/js/wants.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html
    assert ".innerHTML" not in JS.read_text()


def test_cards_hold_current_words_history_and_the_chat_it_was_said_in():
    body = asyncio.run(wr.list_wants(_request()[0]))
    assert body["ok"] and body["notes"] == [] and body["active"] == 1
    newest, first = body["wants"]
    assert newest["want_id"] == "want_bbbbbbbbbbbb" and newest["status"] == "dropped"
    assert first["words"] == "build the senses tool, with sound" and first["status"] == "active"
    assert [h["action"] for h in first["history"]] == ["spoke", "changed"]
    o = first["origin"]
    assert o["turn_corr"] == "turn-chat" and o["prompt"] == "you do you!" and o["session_id"] == "sess-1"
    assert o["chat_at"] == "2026-12-09T14:59:00+00:00"  # naive UTC column read as UTC
    assert newest["origin"]["workflow"] == "curiosity_self_inquiry" and newest["origin"]["prompt"] is None
    assert first["origin_kind"] == "chat" and newest["origin_kind"] == "run"
    assert first["other_heads"] == [] and newest["other_heads"] == []


def test_missing_table_is_said_not_an_empty_all_clear():
    body = asyncio.run(wr.list_wants(_request(missing=True)[0]))
    assert body == {"ok": True, "wants": [], "active": 0, "raced": 0, "shown_cap": wr.MAX_WANTS,
                    "notes": ["orion_want_event_unavailable"]}


def test_active_count_covers_every_want_not_just_the_card_list():
    # The card list holds the newest MAX_WANTS wants; the count must not shrink with it (review finding 8).
    body = asyncio.run(wr.list_wants(_request(active=137)[0]))
    assert body["active"] == 137 and body["shown_cap"] == wr.MAX_WANTS and len(body["wants"]) == 2


def test_a_dropped_connection_is_a_503():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(wr.list_wants(_request(broken=True)[0]))
    assert exc.value.status_code == 503


DRIVER = r"""
function el(tag) {
  const node = {tag, children: [], attrs: {}, handlers: {}, _text: "", className: "",
    appendChild(c) { node.children.push(c); return c; },
    removeChild(c) { node.children = node.children.filter(x => x !== c); return c; },
    get firstChild() { return node.children[0] || null; },
    setAttribute(k, v) { node.attrs[k] = String(v); },
    addEventListener(k, f) { node.handlers[k] = f; },
    set textContent(v) { node._text = String(v); node.children = []; },
    get textContent() { return node._text + node.children.map(c => c.textContent).join(""); },
  };
  return node;
}
const ids = {wantsStatus: el("span"), wantsList: el("div")};
const doc = {createElement: el, getElementById: (id) => ids[id] || null, hidden: false};
const BODY = __BODY__;
const fetchFn = async (url) => url === "/api/wants"
  ? {ok: true, status: 200, json: async () => BODY} : {ok: false, status: 404, json: async () => ({})};
const api = require(__JS__);
globalThis.setInterval = () => 0;
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  api.mount(doc, fetchFn);
  await tick(); await tick();
  const cards = ids.wantsList.children;
  const find = (n, k) => { if (n.attrs && n.attrs[k]) return n; for (const c of n.children) { const f = find(c, k); if (f) return f; } return null; };
  process.stdout.write(JSON.stringify({
    status: ids.wantsStatus.textContent,
    ids: cards.map(c => c.attrs["data-want-id"]),
    text: cards.map(c => c.textContent),
    origin: cards.map(c => (find(c, "data-want-origin") || {textContent: ""}).textContent),
    history: cards.map(c => !!find(c, "data-want-history")),
    faded: cards.map(c => c.className.indexOf("opacity-60") >= 0),
    heads: cards.map(c => { const h = find(c, "data-want-heads"); return h ? h.textContent : ""; }),
    clipped: api.clip("I want to hear the street at night. And then some more words here", 50),
    worded: api.clip("one two three four five six seven eight nine ten eleven", 30),
  }));
})().catch(e => { console.error(e); process.exit(1); });
"""


def test_card_renders_orions_words_and_the_chat_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    body = json.loads(json.dumps(asyncio.run(wr.list_wants(_request()[0]))))
    script = DRIVER.replace("__BODY__", json.dumps(body)).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["status"] == "1 want held, 1 let go."
    assert got["ids"] == ["want_bbbbbbbbbbbb", "want_aaaaaaaaaaaa"]
    assert got["faded"] == [True, False]
    assert "build the senses tool, with sound" in got["text"][1] and "Wanted" in got["text"][1]
    assert "Said to a person, in a chat on 2026-12-09 14:59 UTC" in got["origin"][1]
    assert "Message: “you do you!”" in got["origin"][1]
    assert "Orion replied: “Then I'm building the senses one.”" in got["origin"][1]
    assert "Said in a background run, not to a person: a curiosity_self_inquiry run" in got["origin"][0]
    assert got["history"] == [True, True]
    assert "dig want want_aaaaaaaaaaaa" in got["text"][1]


def test_status_line_says_when_the_table_is_missing():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (f"const a = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify(["
              "a.statusLine({wants: [], notes: ['orion_want_event_unavailable']}), a.statusLine({wants: []}),"
              "a.originLines({turn_corr: 't1'})[0], a.originLines({})[0]]));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == ["The wants table is not set up yet.", "Orion has not kept a want yet.",
                                       "Said on turn t1 (its chat is not found yet)", "No turn recorded"]


def test_status_line_uses_the_servers_active_count_not_the_capped_list():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    two = "[{status: 'active'}, {status: 'dropped'}]"
    script = (f"const a = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify(["
              f"a.statusLine({{wants: {two}, active: 1, shown_cap: 100}}),"
              f"a.statusLine({{wants: {two}, active: 9, shown_cap: 2}})]));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == ["1 want held, 1 let go.",
                                       "9 wants held, 1 let go among those shown. (newest 2 shown)"]


RACED = ROWS[:2] + [
    _ev("wantev_000000000005", "want_aaaaaaaaaaaa", "changed", "build the senses tool, quietly",
        T + timedelta(minutes=50), "turn-run", "wantev_000000000001", RUN),
]


def test_two_heads_are_said_on_the_card_not_hidden():
    # Orion review round 1, question 4: two turns changed the same version. The card names both heads.
    rows = [{**r, "stored_at": T + timedelta(seconds=i)} for i, r in enumerate(RACED)]
    body = json.loads(json.dumps(asyncio.run(wr.list_wants(_request(rows=rows, raced=1)[0])), default=str))
    assert body["raced"] == 1
    (card,) = body["wants"]
    assert card["words"] == "build the senses tool, quietly"  # stored last, though its turn clock is earlier
    assert [h["words"] for h in card["other_heads"]] == ["build the senses tool, with sound"]
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = DRIVER.replace("__BODY__", json.dumps(body)).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["heads"][0].startswith("This want has 2 heads")
    assert "Other: Changed to “build the senses tool, with sound”" in got["heads"][0]
    assert "Orion settles it with: dig want change want_aaaaaaaaaaaa" in got["heads"][0]
    assert got["status"].endswith("1 want has more than one head (raced); its card says which.")
    # clip(): cut at a sentence end, else a word end, then "…"; never mid-word.
    assert got["clipped"] == "I want to hear the street at night.…"
    assert got["worded"] == "one two three four five six…"


def test_a_settled_race_is_one_head_on_the_card():
    # One change that also supersedes the other head (also_supersedes) leaves one head: no two-heads line.
    settle = {**_ev("wantev_000000000006", "want_aaaaaaaaaaaa", "changed", "build it at dusk", T + timedelta(hours=2),
                    "turn-chat", "wantev_000000000005"), "also_supersedes": ["wantev_000000000002"]}
    rows = [{**r, "stored_at": T + timedelta(seconds=i)} for i, r in enumerate(RACED + [settle])]
    (card,) = asyncio.run(wr.list_wants(_request(rows=rows)[0]))["wants"]
    assert card["words"] == "build it at dusk" and card["other_heads"] == [] and len(card["history"]) == 4
