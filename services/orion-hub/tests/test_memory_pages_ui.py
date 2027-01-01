"""Memory pages card (issue #3588): routes mounted, template wired, and the interaction in node.

The JS runs in node with a minimal fake DOM and a payload built by the real
orion.memory.pages.page_view, so the server shape and the page agree. Covers the page tabs,
the version list, the diff toggle (previous vs anchor) and the review button. Made-up pages only.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.memory.pages.page_view import page_view  # noqa: E402

JS = HUB_ROOT / "static" / "js" / "memory-pages.js"
T0 = datetime(2026, 11, 15, 8, tzinfo=timezone.utc)
V1 = ("Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m1]. "
      'She says "the garden is where I think best" [episode_memory:m4].')
V2 = ("Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m7]. "
      'She says "the garden is where I think best" [episode_memory:m4]. She rides to the lake [episode_memory:m5].')
V3 = "Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m7]. She rides to the lake [episode_memory:m5]."


def test_routes_are_mounted_on_the_hub_app() -> None:
    from scripts import memory_page_routes as mp

    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "from scripts.memory_page_routes import router as memory_page_router" in main
    assert "app.include_router(memory_page_router)" in main
    assert {r.path for r in mp.router.routes} == {
        "/api/memory-pages", "/api/memory-pages/{slug}", "/api/memory-pages/{slug}/versions/{version}/review",
        "/api/memory-pages/{slug}/versions/{version}/veto", "/api/memory-pages/{slug}/vetoes/{veto_id}/revoke",
        "/api/memory-pages/dig/open", "/api/memory-pages/dig/list"}


def test_template_mounts_the_card_after_people_and_loads_the_script() -> None:
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert html.index('id="ekgDrawer"') < html.index('id="peopleCard"') < html.index('id="memoryPagesCard"')
    for node_id in ("memoryPagesStatus", "memoryPagesTabs", "memoryPagesVersions", "memoryPagesDetail"):
        assert f'id="{node_id}"' in html
    assert '<script src="/static/js/memory-pages.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html
    assert ".innerHTML" not in JS.read_text()


def _payload(**detail) -> dict:
    rows = [{"version": n, "content": c, "created_at": T0 + timedelta(days=n), "produced_by": "core_page_fold"}
            for n, c in ((1, V1), (2, V2), (3, V3))]
    guard = {"version": 3, "flags": ["anchor_claims_missing"], "fixed_anchor_version": 1,
             "fixed_anchor_kind": "first_version",
             "detail": {"fixed_anchor": {"version": 1, "change_pct": -3.2, "claims_missing": [{"index": 2, "refs": ["episode_memory:m4"]}],
                                         "cites_dropped_uncorrected": [], "cites_recited": ["episode_memory:m1"]}, **detail}}
    view = page_view("juniper", rows, guard_rows=[guard])
    view.update(ok=True, notes=[], truncated=False)
    return json.loads(json.dumps(view))


DRIVER = r"""
function el(tag) {
  const node = {tag, children: [], dataset: {}, style: {}, handlers: {}, _text: "", className: "", disabled: false,
    appendChild(c) { c.parent = node; node.children.push(c); return c; },
    removeChild(c) { node.children = node.children.filter(x => x !== c); return c; },
    get firstChild() { return node.children[0] || null; },
    addEventListener(k, f) { node.handlers[k] = f; },
    set textContent(v) { node._text = String(v); node.children = []; },
    get textContent() { return node._text + node.children.map(c => c.textContent).join(""); },
  };
  return node;
}
const ids = {};
["memoryPagesStatus", "memoryPagesTabs", "memoryPagesVersions", "memoryPagesDetail"].forEach(i => ids[i] = el("div"));
const doc = {createElement: el, getElementById: (id) => ids[id] || null};
function all(n, out) { out = out || []; out.push(n); n.children.forEach(c => all(c, out)); return out; }
const PAGE = __PAGE__;
const posts = [];
let reviewed = false;
const fetchFn = async (url, init) => {
  if (init && init.method === "POST") { posts.push(url); reviewed = true; return {ok: true, status: 200, json: async () => ({ok: true})}; }
  if (url === "/api/memory-pages") return {ok: true, status: 200, json: async () => ({ok: true, notes: [], pages: [
    {slug: "juniper", concept_id: "page:juniper", versions: 3, latest_version: 3, latest_flags: ["anchor_claims_missing"], reviewable: true},
    {slug: "anchor", concept_id: "page:anchor", versions: 1, latest_version: 1, latest_flags: [], reviewable: false}]})};
  if (url === "/api/memory-pages/juniper") {
    const page = JSON.parse(JSON.stringify(PAGE));
    if (reviewed) {
      page.versions[1].reviewed = true; page.fixed_anchor_version = 2; page.fixed_anchor_kind = "reviewed";
      page.versions.forEach(v => { v.is_anchor = v.version === 2; });
    }
    return {ok: true, status: 200, json: async () => page};
  }
  return {ok: false, status: 404, json: async () => ({})};
};
const api = require(__JS__);
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  const ui = api.mount(doc, fetchFn);
  await tick(); await tick();
  const out = {};
  out.tabs = ids.memoryPagesTabs.children.map(b => b.textContent);
  await ids.memoryPagesTabs.children[0].handlers.click();
  await tick();
  out.versions = ids.memoryPagesVersions.children.map(b => b.dataset.version);
  const detail = () => all(ids.memoryPagesDetail);
  const ops = () => detail().filter(n => n.dataset.op).map(n => n.dataset.op);
  out.open = ui.state.version;
  out.prevOps = ops();
  out.detailText = ids.memoryPagesDetail.textContent;
  out.flags = detail().filter(n => n.dataset.flag).map(n => n.dataset.flag);
  out.status = ids.memoryPagesStatus.textContent;
  const toggle = (m) => detail().find(n => n.dataset.diffToggle === m);
  toggle("anchor").handlers.click();
  out.anchorMode = detail().find(n => n.dataset.diffMode).dataset.diffMode;
  out.anchorOps = ops();
  out.anchorCites = detail().filter(n => n.dataset.op === "removed").map(n => n.textContent);
  toggle("prev").handlers.click();
  out.backMode = detail().find(n => n.dataset.diffMode).dataset.diffMode;
  await ids.memoryPagesVersions.children[1].handlers.click();
  out.open2 = ui.state.version;
  const review = detail().find(n => n.dataset.action === "review");
  out.reviewText = review.textContent;
  await review.handlers.click();
  await tick();
  out.posts = posts;
  out.afterReviewOpen = ui.state.version;
  out.afterReview = detail().find(n => n.dataset.action === "review").textContent;
  out.afterStatus = ids.memoryPagesStatus.textContent;
  process.stdout.write(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""


def _run(**detail) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = DRIVER.replace("__PAGE__", json.dumps(_payload(**detail))).replace("__JS__", json.dumps(str(JS)))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_a_version_the_fallback_wrote_says_every_kind_of_sentence_it_dropped() -> None:
    both = _run(veto_fallback=1, veto_fallback_removed_facts=2)["detailText"]
    assert ("dropped 1 vetoed sentence(s) and 2 sentence(s) citing a removed fact from the page "
            "and kept the rest word for word.") in both
    veto_only = _run(veto_fallback=1)["detailText"]
    assert "dropped 1 vetoed sentence(s) from the page and kept the rest" in veto_only
    assert "Written without the model" not in _run()["detailText"]


def test_tabs_versions_diff_toggle_and_review_interaction() -> None:
    out = _run()
    assert out["tabs"] == ["Juniper (v3) ⚠", "Anchor (v1)"]
    assert out["versions"] == ["3", "2", "1"]                          # newest first
    assert out["open"] == 3                                            # the newest opens
    assert out["prevOps"] == ["same", "same", "removed", "same"]       # v3 vs v2: the quote sentence left
    assert out["flags"] == ["anchor_claims_missing"]
    assert "Anchor: v1 (first version)" in out["status"]
    assert out["anchorMode"] == "anchor"
    assert out["anchorOps"] == ["same", "recited", "removed", "added"]  # v3 vs v1
    assert "memory m4" in out["anchorCites"][0]                        # the removed sentence keeps its cite
    assert out["backMode"] == "prev"
    assert out["open2"] == 2 and out["reviewText"].startswith("I read this version")
    assert out["posts"] == ["/api/memory-pages/juniper/versions/2/review"]
    assert out["afterReviewOpen"] == 2 and out["afterReview"] == "Reviewed (the current anchor)"
    assert "Anchor: v2 (you reviewed it)" in out["afterStatus"]


def test_helpers() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    expr = ("[api.shortRef('episode_memory:5f1c2a99-x'), api.shortRef('person_fact:f1'), api.flagText('steady_shrink'),"
            " api.reviewRequest('juniper', 4).url, api.countsLine({added: 1, removed: 2, recited: 3, same: 4}),"
            " api.reviewLabel({reviewed: true, is_anchor: false}), api.reviewLabel({reviewed: false}),"
            " api.noDiffLine({version: 1}, {fixed_anchor_version: 3, versions: []}, 'anchor'),"
            " api.shortRef('self_concept_history:self-definition:5e00ee5c62fe'),"
            " api.tabLabel({slug: 'origin', latest_version: 14, latest_flags: [], reviewable: true, latest_guarded: false}),"
            " api.tabTitle({slug: 'origin', latest_version: 14, latest_flags: [], reviewable: true, latest_guarded: false,"
            "   latest_attempt: {decision: 'rejected', error_kinds: ['dropped_pinned_quote']}}),"
            " api.tabLabel({slug: 'origin', latest_version: 14, latest_flags: [], reviewable: true, latest_guarded: true}),"
            " api.tabLabel({slug: 'anchor', latest_version: 1, latest_flags: [], reviewable: false}),"
            " api.tabLabel({slug: 'juniper', latest_version: 14, latest_at: '2026-12-01T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'rejected',"
            "   error_kinds: ['vetoed_claim_returned'], attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.tabTitle({slug: 'juniper', latest_version: 14, latest_at: '2026-12-01T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'rejected',"
            "   error_kinds: ['vetoed_claim_returned'], attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.tabLabel({slug: 'juniper', latest_version: 14, latest_at: '2026-12-01T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'folded', attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.tabLabel({slug: 'juniper', latest_version: 14, latest_at: '2026-12-03T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'rejected', attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.tabLabel({slug: 'juniper', latest_version: 14, latest_at: '2026-12-01T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'rejected', attempted_at: null}}),"
            " api.tabTitle({slug: 'juniper', latest_version: 14, latest_at: '2026-12-01T08:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'llm_failed', attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.tabTitle({slug: 'lately', latest_version: null, latest_flags: [], reviewable: true,"
            "   latest_attempt: {decision: 'rejected', error_kinds: [], attempted_at: '2026-12-02T08:00:00+00:00'}}),"
            " api.reviewLabel({reviewed: false, anchor_candidate: false}), api.flagText('quote_not_hers')]")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got[0] == "memory 5f1c2a" and got[1] == "fact f1"
    assert got[2].startswith("The page has been getting shorter")
    assert got[3] == "/api/memory-pages/juniper/versions/4/review"
    assert got[4] == "1 added, 2 removed, 3 re-cited, 4 unchanged"
    assert got[5] == "Reviewed before: make it the anchor again" and got[6] == "I read this version: mark it reviewed"
    assert got[7] == "This version is older than the anchor (v3)."
    assert got[8] == "self-definition 5e00ee"                    # not "self-d" (Orion's #4108 review, Q3)
    assert got[9] == "Origin (v14) ?"                            # no guard reading is not an all-clear (Q2)
    assert got[10].startswith("No guard reading") and "rejected (dropped_pinned_quote)" in got[10]
    assert got[11] == "Origin (v14)" and got[12] == "Anchor (v1)"
    # Orion's review of #4112 (Q4): a refused fold after the newest version is not a quiet night.
    assert got[13] == "Juniper (v14) ✕"
    assert "refused: rejected (vetoed_claim_returned)" in got[14] and "not moved since v14" in got[14]
    assert got[15] == got[16] == got[17] == "Juniper (v14)"      # folded / older than the version / no time: no ✕
    assert "did not fold: llm_failed" in got[18] and "refused" not in got[18]
    assert "has no version yet" in got[19] and "vnull" not in got[19]
    assert got[20].startswith("Not written by the nightly fold")       # Orion's #4108 round 2, Q3
    assert "Orion's, not yours" in got[21]



# --------------------------------------------------------------------------- vetoes


def _veto_payloads() -> list:
    rows = [{"version": n, "content": c, "created_at": T0 + timedelta(days=n), "produced_by": "core_page_fold"}
            for n, c in ((1, V1), (2, V2), (3, V3))]
    claim = {"veto_id": "vt-claim", "version": 3, "sentence_index": 0, "claim": "Juniper uses she/her.", "quote": None,
             "created_at": T0}
    quote = {"veto_id": "vt-quote", "version": 2, "sentence_index": 2, "claim": "x",
             "quote": "the garden is where I think best", "created_at": T0}
    out = []
    for vetoes in ([], [claim], [claim, quote]):
        view = page_view("juniper", rows, vetoes=vetoes)
        view.update(ok=True, notes=[])
        out.append(json.loads(json.dumps(view)))
    return out


VETO_DRIVER = r"""
__DOM__
const PAGES = __PAGES__;
const posts = [];
let active = 0;
const fetchFn = async (url, init) => {
  if (init && init.method === "POST") {
    posts.push({url, body: init.body ? JSON.parse(init.body) : null});
    if (url.endsWith("/veto")) active += 1;
    if (url.endsWith("/revoke")) active -= 1;
    return {ok: true, status: 200, json: async () => ({ok: true})};
  }
  if (url === "/api/memory-pages") return {ok: true, status: 200, json: async () => ({ok: true, notes: [], pages: [
    {slug: "juniper", concept_id: "page:juniper", versions: 3, latest_version: 3, latest_flags: [], reviewable: true}]})};
  if (url === "/api/memory-pages/juniper") return {ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(PAGES[active]))};
  return {ok: false, status: 404, json: async () => ({})};
};
const api = require(__JS__);
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  const ui = api.mount(doc, fetchFn);
  await tick(); await tick();
  await ids.memoryPagesTabs.children[0].handlers.click();
  await tick();
  const detail = () => all(ids.memoryPagesDetail);
  const act = (a) => detail().filter(n => n.dataset.action === a);
  const out = {};
  out.vetoButtons = act("veto").map(b => b.dataset.index);
  out.reviewBefore = act("review")[0].textContent;
  await act("veto")[0].handlers.click();
  await tick();
  out.post1 = posts[0];
  out.open = ui.state.version;
  out.vetoed = detail().filter(n => n.textContent === "vetoed").length;
  out.undo = act("revoke").map(b => b.dataset.vetoId);
  const review = act("review")[0];
  out.reviewAfter = [review.textContent, review.disabled];
  await ids.memoryPagesVersions.children[1].handlers.click();
  const vq = act("veto-quote");
  out.quoteButtons = vq.map(b => b.textContent);
  await vq[0].handlers.click();
  await tick();
  out.post2 = posts[1];
  out.quoteVetoed = detail().filter(n => n.textContent === "quote vetoed").length;
  const undoQuote = act("revoke").find(b => b.dataset.vetoId === "vt-quote");
  await undoQuote.handlers.click();
  await tick();
  out.post3 = posts[2];
  out.quoteVetoedAfterUndo = detail().filter(n => n.textContent === "quote vetoed").length;
  await ids.memoryPagesVersions.children[0].handlers.click();
  const undoClaim = act("revoke").find(b => b.dataset.vetoId === "vt-claim");
  await undoClaim.handlers.click();
  await tick();
  out.post4 = posts[3];
  out.reviewAfterUndo = [act("review")[0].textContent, act("review")[0].disabled];
  process.stdout.write(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""


def test_veto_claim_veto_quote_and_undo_interaction() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    dom = DRIVER.split("const PAGE = __PAGE__;")[0]
    script = (VETO_DRIVER.replace("__DOM__", dom).replace("__PAGES__", json.dumps(_veto_payloads()))
              .replace("__JS__", json.dumps(str(JS))))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["vetoButtons"] == ["0", "1", "2"]                       # one per shown sentence of v3
    assert out["reviewBefore"].startswith("I read this version")
    assert out["post1"] == {"url": "/api/memory-pages/juniper/versions/3/veto", "body": {"sentence_index": 0}}
    assert out["open"] == 3 and out["vetoed"] == 1 and out["undo"] == ["vt-claim"]
    assert out["reviewAfter"] == ["Has a veto: it cannot be the anchor", True]
    assert out["quoteButtons"] == ["Veto quote “the garden is where I think best”"]
    assert out["post2"] == {"url": "/api/memory-pages/juniper/versions/2/veto",
                            "body": {"sentence_index": 2, "quote": "the garden is where I think best"}}
    assert out["quoteVetoed"] == 1
    assert out["post3"] == {"url": "/api/memory-pages/juniper/vetoes/vt-quote/revoke", "body": None}
    assert out["quoteVetoedAfterUndo"] == 0
    assert out["post4"] == {"url": "/api/memory-pages/juniper/vetoes/vt-claim/revoke", "body": None}
    assert out["reviewAfterUndo"] == ["I read this version: mark it reviewed", False]


def test_the_card_says_self_definition_has_no_veto_and_a_live_vetoed_page_says_so() -> None:
    # Orion's #4112 review, round 2 (Q2, Q5): "vetoed" must not read as "gone from my prompt".
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert 'id="memoryPagesScope"' in html and "self-definition" in html and "#4145" in html
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    expr = ("[api.liveVetoLine({versions: [{version: 13, has_veto: true}, {version: 14, has_veto: true}]}),"
            " api.liveVetoLine({versions: [{version: 13, has_veto: true}, {version: 14, has_veto: false}]}),"
            " api.liveVetoLine({versions: []})]")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert "live page (v14) still says something you vetoed" in got[0]
    assert got[1] == "" and got[2] == ""


LIST_DRIVER = r"""
__DOM__
ids.memoryPagesVetoes = el("div");
const PAGES = __PAGES__;
const posts = [];
let active = 1;
const fetchFn = async (url, init) => {
  if (init && init.method === "POST") { posts.push(url); active = 0; return {ok: true, status: 200, json: async () => ({ok: true})}; }
  if (url === "/api/memory-pages") return {ok: true, status: 200, json: async () => ({ok: true, notes: [], pages: [
    {slug: "juniper", concept_id: "page:juniper", versions: 3, latest_version: 3, latest_flags: [], reviewable: true}]})};
  if (url === "/api/memory-pages/juniper") return {ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(PAGES[active]))};
  return {ok: false, status: 404, json: async () => ({})};
};
const api = require(__JS__);
const tick = () => new Promise(r => setTimeout(r, 0));
(async () => {
  api.mount(doc, fetchFn);
  await tick(); await tick();
  await ids.memoryPagesTabs.children[0].handlers.click();
  await tick();
  const out = {};
  out.status = ids.memoryPagesStatus.textContent;
  out.list = ids.memoryPagesVetoes.textContent;
  const undo = all(ids.memoryPagesVetoes).filter(n => n.dataset.action === "undo-veto-list");
  out.undo = undo.map(b => b.dataset.vetoId);
  await undo[0].handlers.click();
  await tick();
  out.posts = posts;
  out.listAfter = ids.memoryPagesVetoes.textContent;
  out.statusAfter = ids.memoryPagesStatus.textContent;
  process.stdout.write(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""


def test_the_page_veto_list_names_each_veto_with_undo_and_the_banner_names_its_version() -> None:
    # Orion's #4112 review, round 3 (Q4): Undo is reachable from the live version, and the banner says
    # which version the veto was set on.
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert 'id="memoryPagesVetoes"' in html
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    dom = DRIVER.split("const PAGE = __PAGE__;")[0]
    script = (LIST_DRIVER.replace("__DOM__", dom).replace("__PAGES__", json.dumps(_veto_payloads()))
              .replace("__JS__", json.dumps(str(JS))))
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert "live page (v3) still says something you vetoed on v3" in out["status"]
    assert "Your vetoes on this page (1)" in out["list"] and "v3 · claim: Juniper uses she/her." in out["list"]
    assert out["undo"] == ["vt-claim"]
    assert out["posts"] == ["/api/memory-pages/juniper/vetoes/vt-claim/revoke"]
    assert out["listAfter"] == "" and "still says" not in out["statusAfter"]


def test_a_fallback_attempt_is_not_shown_as_refused_and_the_guard_names_it() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    expr = ("[api.tabLabel({slug: 'juniper', latest_version: 15, latest_at: '2026-12-02T09:00:00+00:00', latest_flags: [],"
            "   reviewable: true, latest_guarded: true, latest_attempt: {decision: 'veto_fallback',"
            "   error_kinds: ['veto_fallback'], attempted_at: '2026-12-02T09:00:01+00:00'}}),"
            " api.vetoListRows({vetoes: [{veto_id: 'q', version: 2, quote: 'the garden is where I think best'}]})[0].text]")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got[0] == "Juniper (v15)"
    assert got[1] == "v2 · quote “the garden is where I think best”"


def test_version_detail_renders_resolved_wiki_links_with_text_content_only() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    linked = "Juniper uses she/her [person_fact:f1]. See [[lately]], [[walkway-at-dusk]], [[old-note]], [[bad-note]], and [[unwritten-note]] [episode_memory:m1]."
    view = page_view(
        "juniper",
        [{"version": 1, "content": linked, "created_at": T0, "produced_by": "core_page_fold"}],
        scratch_states={"walkway-at-dusk": "scratch", "old-note": "archived", "bad-note": "stale"},
    )
    view.update(ok=True, notes=[], truncated=False)
    dom = DRIVER.split("const PAGE = __PAGE__;")[0]
    script = (
        dom
        + f"const PAGE = {json.dumps(json.loads(json.dumps(view)))};\n"
        + "const fetchFn = async (url) => ({ok: true, status: 200, json: async () => url === '/api/memory-pages' ? "
          "{ok: true, notes: [], pages: [{slug: 'juniper', concept_id: 'page:juniper', versions: 1, latest_version: 1, "
          "latest_flags: [], reviewable: true}]} : PAGE});\n"
        + f"const api = require({json.dumps(str(JS))});\n"
        + "(async () => { const m = api.mount(doc, fetchFn); await new Promise(r => setImmediate(r)); "
          "await m.loadPage('juniper'); "
          "const box = all(ids.memoryPagesDetail).find(n => n.dataset.wikiLinks); "
          "const chips = box ? all(box).filter(n => n.dataset.wikiLinkTarget).map(n => [n.dataset.wikiLinkTarget, n.textContent]) : []; "
          "process.stdout.write(JSON.stringify({count: box && box.dataset.wikiLinks, chips})); })();"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["count"] == "5"
    assert out["chips"] == [
        ["core", "[[lately]] (core)"],
        ["scratch", "[[walkway-at-dusk]] (scratch)"],
        ["archived", "[[old-note]] (archived)"],
        ["stale", "[[bad-note]] (stale)"],
        ["missing", "[[unwritten-note]] (missing)"],
    ]
