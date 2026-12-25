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
    status = {"dropped": "dropped", "met": "met"}.get(action, "active")
    return {"event_id": eid, "want_id": wid, "action": action, "words": words, "because": f"why {eid}",
            "status": status, "at": at, "turn_corr": turn, "supersedes_event_id": sup, "about": [], "wait_for": None, **ctx}


ROWS = [
    _ev("wantev_000000000001", "want_aaaaaaaaaaaa", "spoke", "build the senses tool", T, "turn-chat"),
    _ev("wantev_000000000002", "want_aaaaaaaaaaaa", "changed", "build the senses tool, with sound",
        T + timedelta(hours=1), "turn-run", "wantev_000000000001", RUN),
    _ev("wantev_000000000003", "want_bbbbbbbbbbbb", "spoke", "a quiet hour", T + timedelta(hours=2), "turn-run", ctx=RUN),
    _ev("wantev_000000000004", "want_bbbbbbbbbbbb", "dropped", "a quiet hour", T + timedelta(hours=3), "turn-run",
        "wantev_000000000003", RUN),
]


from asyncpg.exceptions import UndefinedTableError  # noqa: E402


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def fetch(self, sql, *args):
        self.db.calls.append((sql, args))
        if self.db.missing:
            raise UndefinedTableError('relation "orion_want_event" does not exist')
        if self.db.broken:
            raise ConnectionError("connection dropped")
        for name, life_sql in wr._LIFE_SQL.items():
            if sql == life_sql:
                assert args == (sorted({r["want_id"] for r in self.db.rows}),)
                if name in self.db.life_missing:
                    raise UndefinedTableError(f'relation for {name} does not exist')
                return self.db.life.get(name, [])
        assert "FROM orion_want_event e" in sql and args == (wr.MAX_WANTS,)
        return self.db.rows

    async def fetchrow(self, sql, *args):
        self.db.calls.append((sql, args))
        assert "AS active" in sql and "AS raced" in sql and args == ()
        return {"active": self.db.active, "raced": self.db.raced}


def _request(rows=ROWS, missing=False, broken=False, active=1, raced=0, life=None, life_missing=()):
    db = SimpleNamespace(rows=rows, missing=missing, broken=broken, calls=[], active=active, raced=raced, life=life or {},
                         life_missing=life_missing)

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
    assert html.index('id="ekgDrawer"') < html.index('id="peopleCard"') < html.index('id="memoryPagesCard"') \
        < html.index('id="wantsCard"')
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
    assert body == {"ok": True, "wants": [], "active": 0, "held": 0, "raced": 0, "shown_cap": wr.MAX_WANTS,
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
    need: cards.map(c => (find(c, "data-want-need") || {textContent: ""}).textContent),
    held: cards.map(c => (find(c, "data-want-held") || {textContent: ""}).textContent),
    story: cards.map(c => (find(c, "data-want-story") || {children: []}).children.map(x => x.textContent)),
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
    assert got["status"] == "1 active want, 0 held now, 1 let go."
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
    assert json.loads(proc.stdout) == ["1 active want, 0 held now, 1 let go.",
                                       "9 active wants, 0 held now, 1 let go among those shown. (newest 2 shown)"]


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


HELD_WANT, BARE_WANT, MET_WANT = "want_cccccccccccc", "want_dddddddddddd", "want_eeeeeeeeeeee"
LIFE_ROWS = [
    {**_ev("wantev_000000000011", HELD_WANT, "spoke", "a town I help shape", T - timedelta(days=9), "turn-chat")},
    {**_ev("wantev_000000000012", HELD_WANT, "held", "a town I help shape", T, "turn-run", "wantev_000000000011", RUN),
     "about": ["project:town"]},
    {**_ev("wantev_000000000013", HELD_WANT, "waiting", "a town I help shape", T + timedelta(minutes=1), "turn-run",
           "wantev_000000000012", RUN), "wait_for": "juniper_chat"},
    _ev("wantev_000000000014", BARE_WANT, "spoke", "more ease", T, "turn-run", ctx=RUN),
    _ev("wantev_000000000015", BARE_WANT, "held", "more ease", T + timedelta(hours=1), "turn-run", "wantev_000000000014", RUN),
    _ev("wantev_000000000016", MET_WANT, "spoke", "a small lamp", T, "turn-run", ctx=RUN),
    _ev("wantev_000000000017", MET_WANT, "met", "a small lamp", T + timedelta(hours=1), "turn-run", "wantev_000000000016", RUN),
]
TOUCHED = T + timedelta(hours=2)
LIFE = {
    "touches": [{"touch_id": "wanttouch_00000000000a", "want_id": HELD_WANT, "record_ref": "episode:e1", "anchor_ref": "project:town",
                 "kind": "conversation", "label": "a talk about the harbor", "touched_at": TOUCHED}],
    "acts": [{"want_id": HELD_WANT, "act_id": "a1", "actor": "prime", "verb": "carry", "object_ref": None,
              "opened_at": T + timedelta(hours=3), "closed_at": None}],
}


def _life_body(**kw):
    return asyncio.run(wr.list_wants(_request(rows=ROWS + LIFE_ROWS, life=LIFE, active=4, **kw)[0]))


def test_a_held_want_comes_first_with_what_it_is_about_its_plan_and_its_story():
    body = _life_body()
    assert body["held"] == 2 and body["notes"] == []
    first, second, *rest = body["wants"]
    assert {first["want_id"], second["want_id"]} == {HELD_WANT, BARE_WANT}  # held: before newer wants that are not
    assert all(c["held"] is None for c in rest)
    town = next(c for c in body["wants"] if c["want_id"] == HELD_WANT)
    assert town["held"] == {"since": T.isoformat(), "about": ["project:town"], "waits_for": "Juniper's next chat turn", "note": None}
    assert [x["what"] for x in town["story"]] == ["said", "held", "waiting", "touched", "tried"]
    assert town["last_moved_at"] == (T + timedelta(hours=3)).isoformat()
    bare = next(c for c in body["wants"] if c["want_id"] == BARE_WANT)
    assert "nothing that happens can touch it" in bare["held"]["note"]
    met = next(c for c in body["wants"] if c["want_id"] == MET_WANT)
    assert met["status"] == "met" and met["held"] is None and met["story"] == []
    # Every want that was ever held is read, whatever its age: the newest-100 cut never hides one.
    assert "OR e.want_id IN (SELECT want_id FROM orion_want_event WHERE action = 'held')" in wr._SQL


def test_a_later_offer_ends_the_plan_on_the_card():
    offer = {"offer_id": "wantoffer_00000000000a", "want_id": HELD_WANT, "reason": "plan", "touch_ids": [], "label": "x",
             "offered_at": T + timedelta(hours=1)}
    body = asyncio.run(wr.list_wants(_request(rows=LIFE_ROWS, life={"offers": [offer]})[0]))
    town = next(c for c in body["wants"] if c["want_id"] == HELD_WANT)
    assert town["held"]["waits_for"] is None and "offered" in [x["what"] for x in town["story"]]


def test_the_card_shows_held_story_and_met_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    body = json.loads(json.dumps(_life_body(life_missing=("marks",))))
    assert body["notes"] == ["want_marks_unavailable"]
    script = DRIVER.replace("__BODY__", json.dumps(body)).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["status"] == "4 active wants, 2 held now, 1 met, 1 let go. Not read: marks, so a story may be missing them."
    at = got["ids"].index(HELD_WANT)
    assert "About: project:town" in got["held"][at] and "Waiting for: Juniper's next chat turn" in got["held"][at]
    assert "Quiet since 2026-12-09 18:00 UTC" in got["held"][at]
    assert any("touched: a talk about the harbor" in x for x in got["story"][at]) and got["history"][at] is False
    bare = got["held"][got["ids"].index(BARE_WANT)]
    assert "nothing that happens can touch it" in bare and "Nothing has touched it yet" not in bare and "Quiet since" not in bare
    assert "Met" in got["text"][got["ids"].index(MET_WANT)] and got["history"][got["ids"].index(MET_WANT)] is True


def test_an_open_try_shows_what_orion_expected_and_the_card_has_no_button_for_met():
    rows = LIFE_ROWS[:2] + [{**_ev("wantev_000000000018", HELD_WANT, "trying", "a town I help shape", T + timedelta(minutes=2), "turn-run",
                                   "wantev_000000000012", RUN), "expect": "a plan with two streets"}]
    body = json.loads(json.dumps(asyncio.run(wr.list_wants(_request(rows=rows)[0]))))
    (town,) = body["wants"]
    assert town["held"] and town["trying"]["expected"] == "a plan with two streets"
    assert town["story"][-1]["what"] == "expected"
    answered = rows + [_ev("wantev_000000000019", HELD_WANT, "still_open", "a town I help shape", T + timedelta(minutes=5), "turn-run",
                           "wantev_000000000018", RUN)]
    (done,) = asyncio.run(wr.list_wants(_request(rows=answered)[0]))["wants"]
    assert done["trying"] is None and done["held"] and done["story"][-1]["what"] == "still open"
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = DRIVER.replace("__BODY__", json.dumps(body)).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "Orion expected: “a plan with two streets”" in json.loads(proc.stdout)["held"][0]
    assert "button" not in JS.read_text(encoding="utf-8").lower()


def test_a_link_orion_made_reaches_its_want_before_its_touch_row_exists():
    link = {"want_id": HELD_WANT, "mark_id": "wantmark_1", "touch_id": "wanttouch_00000000000c", "about_this": True,
            "record_ref": "act:a1", "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)}
    (town, *_rest) = asyncio.run(wr.list_wants(_request(rows=LIFE_ROWS[:3], life={"marks": [link]})[0]))["wants"]
    assert town["story"][-1]["what"] == "linked" and "act:a1" in town["story"][-1]["text"]


def test_a_want_a_need_reached_for_says_what_it_began_as_and_what_it_is_for():
    rows = [LIFE_ROWS[0], {**LIFE_ROWS[1], "serves": ["connection"]}, *ROWS[:1]]
    reaches = [{"want_id": HELD_WANT, "reach_id": "needreach_00000000000a", "need": "connection", "need_ref": "s:1", "line": "a longer quiet",
                "reached_at": T + timedelta(hours=1), "quiet_at": T + timedelta(hours=5)}]
    goal = {"want_id": HELD_WANT, "project_id": "proj_1", "title": "My town", "status": "active", "opened_at": T + timedelta(hours=2)}
    body = json.loads(json.dumps(asyncio.run(wr.list_wants(_request(rows=rows, life={"reaches": reaches, "projects": [goal]})[0]))))
    town, plain = body["wants"]
    assert town["serves"] == ["connection"] and town["began_as"].startswith("a want said") and "a longer quiet" in town["began_as"]
    assert [x["what"] for x in town["story"]] == ["said", "held", "need", "goal", "need quiet"]
    assert plain["serves"] == [] and plain["began_as"] is None and plain["story"] == []
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = DRIVER.replace("__BODY__", json.dumps(body)).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert "It began as: a want said" in got["need"][0] and "For: connection (Orion's word)" in got["need"][0] and got["need"][1] == ""
    assert any("the need was seen to be quiet 2026-12-09 20:00Z" in x for x in got["story"][0])


def test_a_missing_need_table_is_named_on_the_status_line():
    body = json.loads(json.dumps(_life_body(life_missing=("reaches",))))
    assert body["notes"] == ["want_reaches_unavailable"]
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"const a = require({json.dumps(str(JS))}); process.stdout.write(a.statusLine({json.dumps(body)}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert "Not read: reaches, so a story may be missing them." in proc.stdout, proc.stderr
