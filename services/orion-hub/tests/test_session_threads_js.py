"""session-threads.js: one collapsed line per thread; a click opens its turns under the labels
Session / Hub receipt / Orion; live frames update the line. Run in node with a minimal fake DOM
(the interaction, not only the page load). Also: the template links the asset and app.js hands it
the frames."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
JS = HUB / "static" / "js" / "session-threads.js"
CONSULT_JS = HUB / "static" / "js" / "consult.js"  # holds the shared fold rule
SCROLL_JS = HUB / "static" / "js" / "chat-scroll.js"

FAKE_DOM = r"""
function el(tag) {
  const node = {tag, children: [], dataset: {}, style: {}, handlers: {}, _text: "", className: "", value: "",
    appendChild(c) { if (c.parent) c.parent.children = c.parent.children.filter(x => x !== c); c.parent = node; node.children.push(c); return c; },
    contains(other) { return other === node || node.children.some(c => c.contains(other)); },
    get childNodes() { return node.children; },
    addEventListener(k, f) { node.handlers[k] = f; },
    remove() { if (node.parent) { node.parent.children = node.parent.children.filter(x => x !== node); node.parent = null; } },
    set textContent(v) { node._text = String(v); if (v === "") node.children = []; },
    get textContent() { return node._text; },
  };
  return node;
}
const conv = el("div");
const card = el("div"); card.children.push(conv); conv.parentNode = card;
card.insertBefore = (c, ref) => { card.children.splice(card.children.indexOf(ref), 0, c); return c; };
const doc = {createElement: el, getElementById: (id) => id === "conversation" ? conv : null};
function all(n, out) { out = out || []; out.push(n); n.children.forEach(c => all(c, out)); return out; }
function lines() { return conv.children.filter(n => n.dataset.role === "session-thread").map(n => n.children[0].textContent); }
function thread(id) { return conv.children.find(n => n.dataset.threadId === id); }
function turnsOf(id) { return thread(id).children[1].children.filter(n => n.dataset.role === "session-thread-turn")
  .map(n => [n.children[0].textContent, n.children[1].textContent]); }
const fetched = [];
const fetchFn = async (url) => {
  fetched.push(url);
  if (url === "/api/session-threads?hours=48&limit=100") return {ok: true, json: async () => ({threads: [
    {thread_id: "t2", title: "feat: newer", session_name: "wt-b", status: "asked", pr_number: 12, updated_at: "2026-11-15T10:00:00Z"},
    {thread_id: "t1", title: "feat: older", session_name: "wt-a", status: "held", pr_number: 11, updated_at: "2026-11-15T09:00:00Z"},
    {thread_id: "t3", title: "a note", session_id: "sess-C", status: "failed", status_reason: "orion_run_failed:timeout", updated_at: "2026-11-15T09:30:00Z"},
  ]})};
  if (url === "/api/session-threads/t2") return {ok: true, json: async () => ({thread: {}, turns: [
    {turn_id: "u1", speaker: "session", body: "Please read.", meta: {spec: [{path: "docs/superpowers/specs/x.md", chars: 9}]}},
    {turn_id: "u2", speaker: "hub", body: "Hub received this message. Orion has NOT read it yet.", meta: {receipt: true}},
    {turn_id: "u3", speaker: "orion", body: "1. Why hourly?", meta: {}, pr_comment_url: "https://github.com/o/r/pull/12#issuecomment-1"},
  ]})};
  if (url === "/api/session-threads/held") return {ok: true, json: async () => ({thread: {}, turns: [
    {turn_id: "h1", speaker: "orion", body: "q", meta: {public_receipt: {not_posted: "mesh_edge_unavailable"}}},
    {turn_id: "h5", speaker: "orion", body: "q", meta: {public_receipt: {not_posted: "threads_unread"}}},
    {turn_id: "h2", speaker: "orion", body: "q", meta: {public_receipt: {lines_left_out: 2}}},
    {turn_id: "h3", speaker: "orion", body: "q", meta: {public_receipt: {not_posted: "pull_request_closed"}}},
    {turn_id: "h4", speaker: "orion", body: "q", meta: {public_receipt: {maybe_posted: "github_error:ReadTimeout"}}},
  ]})};
  if (url === "/api/session-threads/bad") return {ok: false, json: async () => ({})};
  return {ok: true, json: async () => ({thread: {}, turns: []})};
};
"""


def _node(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (FAKE_DOM + f"require({json.dumps(str(SCROLL_JS))}); require({json.dumps(str(CONSULT_JS))}); require({json.dumps(str(JS))}); const api = globalThis.OrionSessionThreads;\n"
              + "(async () => { const out = await (async () => {" + body + "})();"
              + " process.stdout.write(JSON.stringify(out)); })();")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_page_load_shows_one_collapsed_line_per_thread_oldest_first():
    n, got = _node("const n = await api.loadRecent(fetchFn, doc); return [n, lines()];")
    assert n == 3
    assert got == [
        "Session thread · feat: older · PR #11 · from wt-a · Held. Orion has not read it yet.",
        "Session thread · a note · from sess-C · Failed (orion_run_failed:timeout). Orion did not read it.",
        "Session thread · feat: newer · PR #12 · from wt-b · Orion asked questions.",
    ]


def test_a_click_opens_the_turns_with_their_speaker_labels_and_a_second_click_closes():
    got = _node("""
      await api.loadRecent(fetchFn, doc);
      const line = thread("t2").children[0], detail = thread("t2").children[1];
      const before = detail.style.display;
      await line.handlers.click();
      const open = detail.style.display, turns = turnsOf("t2");
      const extra = all(detail).map(n => n.textContent).filter(t => t.startsWith("Spec sent") || t.startsWith("Also posted"));
      await line.handlers.click();
      const closed = detail.style.display;
      await line.handlers.click();
      return [before, open, turns, extra, closed, turnsOf("t2").length, fetched.filter(u => u === "/api/session-threads/t2").length];
    """)
    assert got[0] == "none" and got[1] == "" and got[4] == "none"
    # Hub's receipt is labelled as Hub's, never as Orion.
    assert got[2] == [["Session", "Please read."],
                      ["Hub receipt", "Hub received this message. Orion has NOT read it yet."],
                      ["Orion", "1. Why hourly?"]]
    assert got[3] == ["Spec sent: docs/superpowers/specs/x.md",
                      "Also posted on the pull request: https://github.com/o/r/pull/12#issuecomment-1"]
    assert got[5] == 3 and got[6] == 1   # reopened: no duplicate turns, no second fetch


def test_a_turn_says_when_its_github_copy_was_held_or_had_names_left_out():
    got = _node("""
      api.onFrame({kind: "session_thread_turn", thread_id: "held", turn_id: "h0", speaker: "session", text: "x", title: "t", status: "asked"}, doc, fetchFn);
      await thread("held").children[0].handlers.click();
      return all(thread("held").children[1]).map(n => n.textContent).filter(t => t.startsWith("Not posted") || t.startsWith("May not") || t.startsWith("Private words"));
    """)
    assert got == ["Not posted on GitHub: the privacy check held it (mesh_edge_unavailable).",
                   "Not posted on GitHub: the privacy check held it (threads_unread).",
                   "Private words left out of the GitHub copy, lines: 2",
                   "Not posted on GitHub: pull_request_closed.",
                   "May not be on GitHub, no clear answer from it: github_error:ReadTimeout."]


def test_a_click_in_the_open_text_folds_the_thread_and_a_drag_does_not():
    got = _node("""
      await api.loadRecent(fetchFn, doc);
      const div = thread("t2"), line = div.children[0], detail = div.children[1];
      await line.handlers.click({detail: 1, target: line});
      const text = all(detail).find(n => n.textContent === "Please read.");
      div.handlers.mousedown({clientX: 0, clientY: 0, target: text});
      div.handlers.click({detail: 1, clientX: 40, clientY: 0, target: text});
      const afterDrag = detail.style.display;
      div.handlers.mousedown({clientX: 40, clientY: 0, target: text});
      div.handlers.click({detail: 1, clientX: 40, clientY: 0, target: text});
      const afterClick = detail.style.display;
      await line.handlers.click({detail: 1, target: line});
      return [afterDrag, afterClick, detail.style.display, line.className.split(" ").includes("consult-chain-pin")];
    """)
    assert got == ["", "none", "", True]


def test_a_missing_fold_rule_or_a_failed_load_is_said_above_the_chat_once():
    got = _node("""
      const said = () => card.children.filter(n => n !== conv).map(n => n.textContent);
      await api.loadRecent(async () => ({ok: false, status: 503}), doc);
      const failed = said();
      card.children = [conv];
      delete globalThis.OrionConsult;
      const n = await api.loadRecent(fetchFn, doc);
      api.onFrame({kind: "session_thread_turn", thread_id: "t9", turn_id: "u9", speaker: "session", text: "x"}, doc, fetchFn);
      return [failed, n, said()];
    """)
    assert got == [["Session threads from the last 48 hours could not load: Hub answered 503. "
                    "New ones still show here as they arrive. Reload the page to get the rest."], 0,
                   ["Session threads could not load: consult.js is missing or old. Reload the page to try again."]]


def test_a_live_turn_after_a_failed_list_still_shows_and_the_notice_stays_true():
    got = _node("""
      await api.loadRecent(async () => ({ok: false, status: 503}), doc);
      api.onFrame({kind: "session_thread_turn", thread_id: "t9", turn_id: "u9", speaker: "session", text: "x",
                   title: "feat: live", status: "held"}, doc, fetchFn);
      return [lines().length, card.children.filter(n => n !== conv).map(n => n.textContent)];
    """)
    assert got[0] == 1 and len(got[1]) == 1
    assert "last 48 hours could not load" in got[1][0] and "New ones still show here" in got[1][0]


def test_a_live_frame_makes_or_updates_the_line_and_orions_turn_moves_it_to_the_bottom():
    got = _node("""
      await api.loadRecent(fetchFn, doc);
      api.onFrame({kind: "session_thread_turn", thread_id: "t9", turn_id: "u9", speaker: "session", text: "new spec",
                   title: "feat: live", status: "held", session_name: "wt-z", pr_number: 99}, doc, fetchFn);
      api.onFrame({kind: "session_thread_turn", thread_id: "t9", turn_id: "u10", speaker: "hub", text: "receipt",
                   title: "feat: live", status: "held", session_name: "wt-z", pr_number: 99}, doc, fetchFn);
      const afterNew = lines();
      // t1 is opened, then Orion's turn arrives live on it.
      await thread("t1").children[0].handlers.click();
      api.onFrame({kind: "session_thread_turn", thread_id: "t1", turn_id: "u20", speaker: "orion", text: "1. Why?",
                   title: "feat: older", status: "asked", session_name: "wt-a", pr_number: 11, meta: {}}, doc, fetchFn);
      api.onFrame({kind: "session_thread_turn", thread_id: "t1", turn_id: "u20", speaker: "orion", text: "1. Why?",
                   title: "feat: older", status: "asked", session_name: "wt-a", pr_number: 11, meta: {}}, doc, fetchFn);
      api.onFrame({kind: "consult_turn", thread_id: "zz"}, doc, fetchFn);
      return [afterNew.length, afterNew[afterNew.length - 1], lines()[lines().length - 1], turnsOf("t1"),
              conv.children.filter(n => n.dataset.threadId === "t9").length];
    """)
    assert got[0] == 4 and got[1] == "Session thread · feat: live · PR #99 · from wt-z · Held. Orion has not read it yet."
    assert got[2] == "Session thread · feat: older · PR #11 · from wt-a · Orion asked questions."
    assert got[3] == [["Orion", "1. Why?"]]   # once, though the frame came twice
    assert got[4] == 1


def test_failed_round_and_unparsed_reply_are_labelled_and_a_load_error_is_said():
    got = _node("""
      const fetch2 = async (url) => url === "/api/session-threads/t7" ? {ok: true, json: async () => ({turns: [
        {turn_id: "a", speaker: "hub", body: "The round-up failed.", meta: {roundup_failed: true}},
        {turn_id: "b", speaker: "orion", body: "whole reply", meta: {unparsed: true}},
        {turn_id: "c", speaker: "orion", body: "whole reply", meta: {unparsed: true, requeued: true}},
        {turn_id: "d", speaker: "hub", body: "Hub could not cut it.", meta: {reply_unparsed: true}}]})} : fetchFn(url);
      api.renderThread({thread_id: "t7", title: "x", status: "asked"}, doc, fetch2);
      await thread("t7").children[0].handlers.click();
      api.renderThread({thread_id: "bad", title: "y", status: "held"}, doc, fetchFn);
      await thread("bad").children[0].handlers.click();
      return [turnsOf("t7").map(t => t[0]), all(thread("bad")).map(n => n.textContent).includes("Could not load the turns.")];
    """)
    assert got == [["Hub (round-up failed)", "Orion (whole reply: Hub could not find this thread's section)",
                    "Orion (whole reply, not cut: sent nowhere, not the question round)",
                    "Hub (reply not cut: read again next round-up)"], True]


def test_the_page_links_the_asset_and_app_js_hands_it_the_frames():
    template = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<script src="/static/js/session-threads.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in template
    assert 'id="conversation"' in template and JS.is_file()
    # The fold rule lives in consult.js, so it must load first.
    assert template.index("/static/js/consult.js?") < template.index("/static/js/session-threads.js?")
    # The scroll rule loads before all four files that use it.
    for user in ("agent-claude-trace", "consult", "session-threads", "app"):
        assert template.index("/static/js/chat-scroll.js?") < template.index(f"/static/js/{user}.js?")
    # Only chat-scroll.js sets the chat thread's scroll to its end (issue #4953). Every page script is
    # read, so a new writer cannot bring the jump back. The others scroll their own boxes (two logs, and the embodiment panel's copy of the thread).
    own_box = {"chat-scroll.js", "service-logs-ui.js", "retro-panel.js", "embodiment-panel.js"}
    pages = [p for p in (HUB / "static" / "js").rglob("*.js") if not p.name.endswith(".test.js") and "vendor" not in p.parts]
    pages += (HUB / "templates").rglob("*.html")
    jumps = {p.name for p in pages
             if re.search(r"scrollTop\s*=[^=;\n]*scrollHeight|scroll(To|By)?\([^;\n]*scrollHeight", p.read_text(encoding="utf-8"))}
    assert jumps == own_box
    # That pattern misses scrollIntoView, "+=" and a height kept in a variable. So in every page file that
    # names the chat thread, only these four scroll writes are allowed, each one after her own click: Reply on a message of Orion's (its bubble, then the composer) and a fold (its line, up or down).
    # A new file that names the thread must be added here, which is the moment to use chat-scroll.js.
    # Not seen: a file that is handed the thread and never names it, and c["scrollTop"] or Object.assign.
    hers = {
        "app.js": ["bubble.scrollIntoView({ behavior: 'smooth', block: 'nearest' });",
                   "chatInput.scrollIntoView({ behavior: 'smooth', block: 'center' });"],
        "consult.js": ["if (r.top < c.top) container.scrollTop -= c.top - r.top;",
                       "else if (r.bottom > c.bottom) container.scrollTop += r.bottom - c.bottom;"],
        "session-threads.js": [], "agent-claude-trace.js": [], "index.html": [],
        # Its own copy of the thread (a side column in the embodiment panel), never #conversation itself.
        "embodiment-panel.js": ["if (atBottom || !chatBox.dataset.seen) chatBox.scrollTop = chatBox.scrollHeight;"],
    }
    names_chat = re.compile(r"""conversationDiv|["'#]conversation["']""")
    write = re.compile(r"scrollTop\s*([-+*/]?=(?!=)|\+\+|--)|\.scroll(To|By|IntoView|IntoViewIfNeeded)?\s*(\?\.)?\s*\(")
    writes = {p.name: [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if write.search(line)]
              for p in pages if names_chat.search(p.read_text(encoding="utf-8"))}
    assert writes == hers
    # focus() can move chat too. The files that build chat rows may focus only the two boxes that her own click
    # on a brief's button opens. app.js is not covered: it focuses dialogs and the composer, outside the thread.
    builders = ("consult.js", "session-threads.js", "agent-claude-trace.js", "chat-markdown.js", "chat-attachments.js", "draft-revision.js")
    focuses = [line.strip() for name in builders for line in (HUB / "static" / "js" / name).read_text(encoding="utf-8").splitlines()
               if re.search(r"\.\s*focus\s*(\?\.)?\s*\(", line)]
    assert focuses == ["reasonBox.focus();", "noteBox.focus();"]
    # Two ways to move chat that write no scroll at all: a hash that names a row, and reportValidity(). The
    # browser check cannot see every form of them, so no page file may use them. 'chat' names no element, so it
    # moves nothing; Hub opens its first tab for it. Not seen: a location kept in another name first.
    leap = re.compile(r"""reportValidity\b|\b(window|win|global|document|self|top|parent)\.location\s*=(?!=)|^\s*location\s*=(?!=)"""
                      r"""|\blocation\s*(\.\s*(href|hash)|\[\s*["'](href|hash)["']\s*\])\s*\+?=(?!=)|\blocation\s*(\?\.|\.)\s*(assign|replace)\s*\(""")
    leaps = [(p.name, line.strip()) for p in pages for line in p.read_text(encoding="utf-8").splitlines() if leap.search(line)]
    assert leaps == [("app.js", "window.location.hash = 'chat';")]
    assert 'id="chat"' not in template
    app_js = (HUB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    handler = app_js.index("d.kind === 'session_thread_turn'")
    assert "window.OrionSessionThreads.onFrame(d)" in app_js[handler:handler + 500]
    # Handled before the generic assistant branch, like a consult frame.
    assert handler < app_js.index("d.kind === 'room_claude_utterance'")
    # Text from sessions and from a model: never innerHTML (comments aside).
    code = "\n".join(line for line in JS.read_text(encoding="utf-8").splitlines() if not line.strip().startswith("//"))
    assert "innerHTML" not in code


def test_a_closed_thread_and_its_closing_note_are_labelled():
    got = _node("""
      const fetch2 = async (url) => url === "/api/session-threads/t8" ? {ok: true, json: async () => ({turns: [
        {turn_id: "q", speaker: "orion", body: "1. Why?", meta: {}},
        {turn_id: "c", speaker: "orion", body: "NO QUESTIONS", meta: {closing_note: true}}]})} : fetchFn(url);
      api.renderThread({thread_id: "t8", title: "z", status: "closed"}, doc, fetch2);
      await thread("t8").children[0].handlers.click();
      return [thread("t8").children[0].textContent, turnsOf("t8").map(t => t[0])];
    """)
    assert got[0].endswith("Orion read the answers. One round of questions per thread: done.")
    assert got[1] == ["Orion", "Orion (closing note: not posted, not sent as questions)"]


def test_orions_answer_to_a_review_juniper_asked_for_opens_in_chat():
    got = _node("""
      api.onFrame({kind: "session_thread_turn", thread_id: "t9", turn_id: "a1", speaker: "orion", title: "feat: x",
        status: "asked", pr_number: 9, text: "1. Why?", meta: {open_in_chat: true}}, doc, fetchFn);
      await new Promise(r => setTimeout(r, 0));
      api.onFrame({kind: "session_thread_turn", thread_id: "t8", turn_id: "b1", speaker: "orion", title: "feat: y",
        status: "asked", pr_number: 8, text: "1. Why not?", meta: {}}, doc, fetchFn);
      return [thread("t9").children[1].style.display, fetched.includes("/api/session-threads/t9"),
              thread("t8").children[1].style.display, fetched.includes("/api/session-threads/t8")];
    """)
    # The asked-for review is opened where Juniper asked; an ordinary round's answer stays one collapsed line.
    assert got == ["", True, "none", False]


def test_hubs_failure_line_for_an_asked_for_review_opens_in_chat():
    got = _node("""
      api.onFrame({kind: "session_thread_turn", thread_id: "t7", turn_id: "h1", speaker: "hub", title: "feat: z",
        status: "held", pr_number: 7, text: "The round-up did not finish", meta: {roundup_failed: true, open_in_chat: true}},
        doc, fetchFn);
      api.onFrame({kind: "session_thread_turn", thread_id: "t6", turn_id: "h2", speaker: "hub", title: "feat: w",
        status: "held", pr_number: 6, text: "The round-up did not finish", meta: {roundup_failed: true}}, doc, fetchFn);
      await new Promise(r => setTimeout(r, 0));
      return [thread("t7").children[1].style.display, thread("t6").children[1].style.display];
    """)
    assert got == ["", "none"]
