"""consult.js: a brief renders once with its buttons, and each button posts the right answer. Run in node
with a minimal fake DOM (the interaction, not only the page load)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "static" / "js" / "consult.js"
SCROLL_JS = JS.with_name("chat-scroll.js")

FAKE_DOM = r"""
function el(tag) {
  const node = {tag, children: [], dataset: {}, style: {}, handlers: {}, _text: "", className: "", value: "",
    appendChild(c) {
      if (c.parent) c.parent.children = c.parent.children.filter(x => x !== c);
      c.parent = node; node.children.push(c); return c;
    },
    insertBefore(c, ref) {
      if (c.parent) c.parent.children = c.parent.children.filter(x => x !== c);
      c.parent = node; node.children.splice(node.children.indexOf(ref), 0, c); return c;
    },
    contains(other) {
      if (other === node) return true;
      return node.children.some(c => (c.contains ? c.contains(other) : c === other));
    },
    get childNodes() { return node.children; },
    addEventListener(k, f) { node.handlers[k] = f; },
    remove() {
      if (node.parent) node.parent.children = node.parent.children.filter(x => x !== node);
      node.parent = null;
      node.isConnected = false;
    },
    focus() {},
    set textContent(v) { node._text = String(v); if (v === "") node.children = []; },
    get textContent() { return node._text; },
  };
  return node;
}
const conv = el("div");
const doc = {createElement: el, getElementById: (id) => id === "conversation" ? conv : null,
  _listeners: {},
  addEventListener(k, f) { (this._listeners[k] = this._listeners[k] || []).push(f); },
};
function all(n, out) { out = out || []; out.push(n); n.children.forEach(c => all(c, out)); return out; }
// A brief's fold line is a button too, but not one of its answer buttons.
function buttons() { return all(conv).filter(n => n.tag === "button" && !n.dataset.briefLine); }
function byText(t) { return buttons().find(b => b.textContent.startsWith(t)); }
const posts = [];
const fetchFn = async (url, init) => {
  if (init && init.method === "POST") { posts.push({url, body: JSON.parse(init.body)}); return {ok: true, status: 200, json: async () => ({})}; }
  if (url === "/api/consults?recent_hours=48&limit=100") return {ok: true, status: 200, json: async () => ({consults: [
    {consult_id: "c9", status: "brief_sent", decision: null, brief_text: "B9", question: "fix the lease?", created_at: "2026-11-12T03:00:00Z"},
    {consult_id: "c8", status: "failed", status_reason: "orion_run_failed:timeout", question: "why does x stall?", created_at: "2026-11-11T02:00:00Z"},
    {consult_id: "c7", status: "answered", answer: "by design", question: "q7", created_at: "2026-11-11T01:00:00Z"},
  ]})};
  return {ok: true, status: 200, json: async () => ({turns: [{speaker: "Orion", text: "hi"}, {speaker: "Claude", text: "why?"}]})};
};
"""


def _node(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (FAKE_DOM + f"require({json.dumps(str(SCROLL_JS))}); require({json.dumps(str(JS))}); const api = globalThis.OrionConsult;\n"
              + "(async () => { const out = await (async () => {" + body + "})();"
              + " process.stdout.write(JSON.stringify(out)); })();")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_brief_renders_once_with_its_buttons():
    got = _node("""
      const first = api.renderBrief("c1", "@Juniper -- brief", doc, fetchFn);
      const again = api.renderBrief("c1", "@Juniper -- brief", doc, fetchFn);
      return [first !== null, again === null, buttons().map(b => b.textContent)];
    """)
    assert got == [True, True, ["Yes", "No", "No, because…", "Needs discussion", "Show the conversation"]]


def test_yes_posts_yes_and_removes_the_buttons():
    got = _node("""
      api.renderBrief("c1", "b", doc, fetchFn);
      await byText("Yes").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [posts, buttons().length];
    """)
    assert got[0] == [{"url": "/api/consults/c1/decision", "body": {"decision": "yes", "reason": None}}]
    assert got[1] == 0


def test_no_because_needs_a_reason_before_it_sends():
    got = _node("""
      api.renderBrief("c2", "b", doc, fetchFn);
      const because = byText("No, because");
      await because.handlers.click();           // opens the box
      await because.handlers.click();           // empty: refused
      const refused = posts.length;
      const box = all(conv).find(n => n.tag === "textarea");
      box.value = "too costly";
      await because.handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [refused, posts];
    """)
    assert got[0] == 0
    assert got[1] == [{"url": "/api/consults/c2/decision", "body": {"decision": "no_because", "reason": "too costly"}}]


def test_show_the_conversation_lists_the_turns():
    got = _node("""
      api.renderBrief("c3", "b", doc, fetchFn);
      await byText("Show the conversation").handlers.click();
      return all(conv).map(n => n.textContent).filter(t => t === "hi" || t === "why?");
    """)
    assert got == ["hi", "why?"]


def test_a_click_in_a_briefs_words_folds_them_and_keeps_the_buttons():
    got = _node("""
      const div = api.renderBrief("c3", "Fix the lease. Long words.", doc, fetchFn);
      const words = div.children[0], line = words.children[0], detail = words.children[1];
      const text = all(detail).find(n => n.textContent === "Fix the lease. Long words.");
      const before = detail.style.display || "";
      words.handlers.click({detail: 1, target: text});
      const folded = detail.style.display;
      line.handlers.click({detail: 1, target: line});
      return [before, line.textContent, folded, buttons().length, detail.style.display];
    """)
    assert got == ["", "Orion & Claude → Juniper · Fix the lease.", "none", 5, ""]


def test_a_shift_click_extends_a_selection_and_does_not_fold():
    got = _node("""
      const words = api.renderBrief("c3", "Fix the lease.", doc, fetchFn).children[0], detail = words.children[1];
      const text = all(detail).find(n => n.textContent === "Fix the lease.");
      words.handlers.click({detail: 1, target: text, shiftKey: true});
      return detail.style.display || "";
    """)
    assert got == ""


def test_an_empty_brief_has_no_dangling_separator():
    assert _node('return api.renderBrief("c3", "", doc, fetchFn).children[0].children[0].textContent;') == "Orion & Claude → Juniper"


def test_a_click_in_a_briefs_conversation_folds_it_to_a_line_that_outlives_the_buttons():
    got = _node("""
      const div = api.renderBrief("c3", "b", doc, fetchFn);
      await byText("Show the conversation").handlers.click();
      const line = byText("Conversation"), talk = line.parent.children[1];
      const text = all(talk).find(n => n.textContent === "why?");
      line.parent.handlers.click({detail: 1, target: text});
      const folded = talk.style.display;
      await byText("Yes").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      line.handlers.click({detail: 1, target: line});
      return [line.textContent, folded, talk.style.display, buttons().map(b => b.textContent)];
    """)
    assert got == ["Conversation · 2 turns", "none", "", ["Conversation · 2 turns"]]


def test_a_conversation_that_does_not_load_keeps_its_button():
    got = _node("""
      api.renderBrief("c3", "b", doc, async () => ({ok: false}));
      const show = byText("Show the conversation");
      await show.handlers.click();
      return [show.textContent, show.disabled];
    """)
    assert got == ["Show the conversation (could not load it, try again)", False]


def test_a_conversation_with_no_stored_turns_is_not_called_a_failure():
    got = _node("""
      api.renderBrief("c3", "b", doc, async () => ({ok: true, json: async () => ({turns: []})}));
      const show = byText("Show the conversation");
      await show.handlers.click();
      return show.textContent;
    """)
    assert got == "Show the conversation (no turns stored for this consult)"


def test_live_turns_of_one_consult_fold_into_one_line_and_a_click_opens_the_chain():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion",
        llm_response: "Consult open. I re-ran everything today.\\n\\n## What I want"});
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Claude",
        llm_response: "The lease is fine. More text."});
      api.onFrame({kind: "consult_turn", consult_id: "c2", speaker: "Orion", llm_response: "Other consult."});
      const chains = conv.children.filter(c => c.dataset.role === "consult-chain");
      const chain = chains.find(c => c.dataset.consultId === "c1");
      const preview = chain.children[0];
      const detail = chain.children[1];
      const closed = detail.style.display;
      const bodies = all(detail).map(n => n.textContent);
      chain.handlers.click();
      await new Promise(r => setTimeout(r, 600));
      const opened = detail.style.display;
      chain.handlers.click();
      await new Promise(r => setTimeout(r, 600));
      return [chains.map(c => c.dataset.consultId), preview.textContent, closed, opened, detail.style.display,
        bodies.indexOf("Consult open. I re-ran everything today.\\n\\n## What I want") >= 0,
        bodies.indexOf("The lease is fine. More text.") >= 0,
        all(chain).some(n => "turnId" in n.dataset || "messageBody" in n.dataset)];
    """)
    assert got[0] == ["c1", "c2"]
    assert got[1] == "Consult · Claude · 2 · The lease is fine."
    assert got[2] == "none" and got[3] == "" and got[4] == "none"
    assert got[5] is True and got[6] is True and got[7] is False


def test_a_click_in_the_open_text_folds_the_chain_without_scrolling_to_the_ribbon():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.click({detail: 1, target: body});
      const stillOpenForADoubleClick = detail.style.display;
      await new Promise(r => setTimeout(r, 600));
      return [stillOpenForADoubleClick, detail.style.display, preview.className.split(" ").includes("consult-chain-pin")];
    """)
    assert got == ["none", "none", True]


def test_a_stationary_click_folds_even_if_a_selection_appears_on_the_next_click():
    # A tap on the words used to be thrown away once the browser selected them.
    # The tap folds at once. A later click that is part of a double-click does not reopen it.
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.click({detail: 1, target: body});
      chain.handlers.click({detail: 2, target: body});
      globalThis.getSelection = () => ({isCollapsed: false, anchorNode: body});
      await new Promise(r => setTimeout(r, 600));
      return detail.style.display;
    """)
    assert got == "none"


def test_the_second_press_of_a_double_click_does_not_reopen_a_folded_consult():
    # The first tap folds at once. The second press must not open the text again.
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.mousedown({detail: 1, target: body});
      chain.handlers.click({detail: 1, target: body});
      chain.handlers.mousedown({detail: 2, target: body});
      chain.handlers.click({detail: 2, target: body});
      await new Promise(r => setTimeout(r, 600));
      return detail.style.display;
    """)
    assert got == "none"


def test_a_drag_does_not_fold_the_open_text():
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.mousedown({clientX: 0, clientY: 0, target: body});
      chain.handlers.click({detail: 1, clientX: 40, clientY: 0, target: body});
      return detail.style.display;
    """)
    assert got == ""


def test_a_new_turn_does_not_reopen_a_consult_she_just_folded():
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", turn_no: 1, llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.click({detail: 1, target: body});
      await new Promise(r => setTimeout(r, 150));
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Claude", turn_no: 2, llm_response: "New turn."});
      await new Promise(r => setTimeout(r, 600));
      return [detail.style.display, preview.className.split(" ").includes("consult-chain-pin")];
    """)
    assert got == ["none", True]


def test_a_drag_keeps_the_consult_open_so_the_words_can_be_copied():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const opened = detail.style.display;
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.mousedown({clientX: 0, clientY: 0, target: body});
      chain.handlers.click({detail: 1, clientX: 28, clientY: 6, target: body});
      const afterDrag = detail.style.display;
      chain.handlers.mousedown({clientX: 28, clientY: 6, target: body});
      chain.handlers.click({detail: 1, clientX: 28, clientY: 6, target: body});
      return [opened, afterDrag, detail.style.display];
    """)
    assert got == ["", "", "none"]


def test_selecting_text_in_an_open_consult_does_not_fold_it():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      globalThis.getSelection = () => ({isCollapsed: false, anchorNode: body});
      chain.handlers.mousedown({clientX: 2, clientY: 2, target: body});
      chain.handlers.click({detail: 1, clientX: 30, clientY: 2, target: body});
      const stayedOpen = detail.style.display;
      chain.handlers.mousedown({clientX: 30, clientY: 2, target: body});
      chain.handlers.click({detail: 1, clientX: 31, clientY: 2, target: body});
      return [stayedOpen, detail.style.display];
    """)
    assert got == ["", "none"]


def test_waiting_briefs_load_on_page_open_and_turn_frames_render():
    got = _node("""
      const n = await api.loadRecentConsults(fetchFn, doc);
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c9", speaker: "Claude", llm_response: "checked x.py:3"});
      return [n, all(conv).some(x => x.textContent === "B9"), all(conv).some(x => x.textContent === "checked x.py:3")];
    """)
    assert got == [3, True, True]


def test_other_recent_consults_are_one_collapsed_line_each_and_open_on_click():
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const rows = conv.children.map(c => [c.dataset.role, c.dataset.consultId]);
      const failed = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = failed.children;
      const closed = detail.style.display;
      await line.handlers.click();
      await new Promise(r => setTimeout(r, 0));
      const texts = all(detail).map(n => n.textContent);
      await line.handlers.click();
      return [rows, line.textContent, closed, texts, detail.style.display];
    """)
    rows, line, closed, texts, reclosed = got
    # Oldest first (the API is newest first); the undecided brief keeps its full card and buttons.
    assert rows == [["consult-summary", "c7"], ["consult-summary", "c8"], ["consult-brief", "c9"]]
    assert line == "Consult c8 · failed · why does x stall?" and closed == "none"
    assert "Failed: orion_run_failed:timeout." in texts and "hi" in texts and "why?" in texts
    assert reclosed == "none"


def test_status_text_says_where_each_consult_stands():
    got = _node("""
      return [
        api.statusText({status: "open", status_reason: "awaiting_orion_run"}),
        api.statusText({status: "open", status_reason: "budget:weekly_limited"}),
        api.statusText({status: "answered", answer: "by design"}),
        api.statusText({status: "brief_sent", decision: "no_because", decision_reason: "too costly"}),
        api.statusText({status: "brief_refused", status_reason: "missing:cost"}),
      ];
    """)
    assert got == ["Orion is working on their turn.", "Waiting for Claude budget (weekly_limited).",
                   "Answered. Nothing for you. Answer: by design", "Brief sent. You said: no, because too costly.",
                   "Stopped: the brief failed its check (missing:cost). Nothing was sent."]


def test_status_text_says_whether_orion_recorded_the_outcome_on_a_belief():
    got = _node("""
      return [
        api.statusText({status: "brief_sent", decision: "yes", belief_state: "recorded", belief_prior_ids: ["p1"]}),
        api.statusText({status: "answered", answer: "x.", belief_state: "recorded", belief_prior_ids: ["p1", "p2"]}),
        api.statusText({status: "brief_sent", decision: "no", belief_state: "not_recorded", belief_offers: 3}),
        api.statusText({status: "answered", answer: "x.", belief_state: "waiting"}),
        api.statusText({status: "brief_sent", belief_state: null}),
      ];
    """)
    assert got == ["Brief sent. You said: yes. Orion recorded it on belief p1.",
                   "Answered. Nothing for you. Answer: x. Orion recorded it on beliefs p1, p2.",
                   "Brief sent. You said: no. Orion did not record it on a belief (offered 3 times).",
                   "Answered. Nothing for you. Answer: x. Not yet recorded on Orion's beliefs.",
                   "Brief sent. Waiting for your answer."]


def test_consult_rows_stay_out_of_orions_context():
    """The memory bridge and Ask Claude read chat rows by turnId / data-message-body; consult rows have neither."""
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      return all(conv).some(n => "turnId" in n.dataset || "messageBody" in n.dataset);
    """)
    assert got is False


def test_a_live_brief_replaces_the_consults_summary_line():
    got = _node("""
      api.renderSummary({consult_id: "c5", status: "open", status_reason: "awaiting_claude", question: "q"}, doc, fetchFn);
      api.renderBrief("c5", "B5", doc, fetchFn);
      return conv.children.map(c => c.dataset.role);
    """)
    assert got == ["consult-brief"]


def test_brief_shows_its_ref_id_so_juniper_can_name_it_in_chat():
    got = _node("""
      api.renderBrief("f1842fa5ab10", "@Juniper -- brief", doc, fetchFn);
      const ref = all(conv).find(n => n.dataset && n.dataset.consultRef);
      return [ref.dataset.consultRef, ref.textContent];
    """)
    assert got[0] == "f1842fa5ab10"
    assert got[1] == 'ref consult f1842fa5ab10 · in chat: "open consult f1842fa5ab10"'


def test_a_live_turn_replaces_the_consults_summary_line_and_a_reload_pass_does_not_repaint_it():
    got = _node("""
      globalThis.document = doc;
      api.renderSummary({consult_id: "c7", status: "open", question: "q7"}, doc, fetchFn);
      api.onFrame({kind: "consult_turn", consult_id: "c7", speaker: "Claude", llm_response: "Live now."});
      const again = api.renderSummary({consult_id: "c7", status: "open", question: "q7"}, doc, fetchFn);
      return [conv.children.map(c => c.dataset.role), again === null];
    """)
    assert got == [["consult-chain"], True]


def test_a_new_turn_moves_its_chain_to_the_bottom_of_the_thread():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "One."});
      api.onFrame({kind: "consult_turn", consult_id: "c2", speaker: "Orion", llm_response: "Two."});
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Claude", llm_response: "Three."});
      return conv.children.map(c => c.dataset.consultId);
    """)
    assert got == ["c2", "c1"]


def test_a_turn_without_a_consult_id_is_dropped():
    got = _node("""
      globalThis.document = doc;
      const r = api.onFrame({kind: "consult_turn", speaker: "Orion", llm_response: "No id."});
      return conv.children.length;
    """)
    assert got == 0


def test_a_slow_double_click_never_folds_the_open_chain():
    """The second click of a double-click carries event.detail 2 (the OS counts it), even after the fold wait."""
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1});
      await new Promise(r => setTimeout(r, 600));
      const opened = detail.style.display;
      chain.handlers.click({detail: 2});
      await new Promise(r => setTimeout(r, 600));
      chain.handlers.click({detail: 3});
      await new Promise(r => setTimeout(r, 600));
      return [opened, detail.style.display];
    """)
    assert got == ["", ""]


def test_a_drag_that_ends_inside_the_chain_does_not_fold_it():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: chain.children[0]});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      globalThis.getSelection = () => ({isCollapsed: false, anchorNode: el("p"), focusNode: body});
      chain.handlers.mousedown({clientX: 0, clientY: 0, target: body});
      chain.handlers.click({detail: 1, clientX: 24, clientY: 8, target: body});
      return detail.style.display;
    """)
    assert got == ""


def test_a_chain_that_starts_mid_consult_backfills_the_earlier_turns_in_order():
    """The page loaded at turn 2 and the summary line was replaced: turns 1-2 must still be on the page."""
    got = _node("""
      globalThis.document = doc;
      const f = async () => ({ok: true, status: 200, json: async () => ({turns: [
        {turn_no: 1, speaker: "Orion", text: "Turn one."}, {turn_no: 2, speaker: "Claude", text: "Turn two."},
        {turn_no: 3, speaker: "Orion", text: "Turn three."}]})});
      api.renderSummary({consult_id: "c7", status: "open", question: "q7"}, doc, f);
      const chain = api.renderTurn({kind: "consult_turn", consult_id: "c7", turn_no: 3, speaker: "Orion",
        llm_response: "Turn three."}, doc, f);
      await chain.backfill;
      const detail = chain.children[1];
      return [conv.children.map(c => c.dataset.role),
        detail.children.map(r => r.dataset.turnNo + ":" + r.children[1].textContent),
        chain.children[0].textContent];
    """)
    assert got[0] == ["consult-chain"]
    assert got[1] == ["1:Turn one.", "2:Turn two.", "3:Turn three."]
    assert got[2] == "Consult · Orion · 3 · Turn three."


def test_a_chain_from_turn_one_does_not_fetch():
    got = _node("""
      globalThis.document = doc;
      let calls = 0;
      const f = async () => { calls++; return {ok: false}; };
      const chain = api.renderTurn({kind: "consult_turn", consult_id: "c1", turn_no: 1, speaker: "Orion", llm_response: "Hi."}, doc, f);
      api.renderTurn({kind: "consult_turn", consult_id: "c1", turn_no: 2, speaker: "Claude", llm_response: "Yo."}, doc, f);
      return [calls, chain.backfill === undefined, chain.children[1].children.length];
    """)
    assert got == [0, True, 2]


def test_a_page_load_summary_line_is_pinned_and_a_click_in_its_open_text_folds_it():
    # Orion review 2, Q1: after a reload the summary line is what she meets, so it gets the same pin and fold.
    got = _node("""
      globalThis.getSelection = () => null;
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c7");
      const [line, detail] = row.children;
      await line.handlers.click();
      await new Promise(r => setTimeout(r, 0));
      const opened = detail.style.display;
      const text = all(detail).find(n => n.textContent === "hi");
      row.handlers.click({detail: 1, target: text});
      const waiting = detail.style.display;
      await new Promise(r => setTimeout(r, 600));
      const folded = detail.style.display;
      await line.handlers.click();
      row.handlers.click({detail: 1, target: line});
      await new Promise(r => setTimeout(r, 600));
      return [line.className.split(" ").includes("consult-chain-pin"), opened, waiting, folded, detail.style.display];
    """)
    assert got == [True, "", "none", "none", ""]


def test_a_click_in_summary_text_folds_and_the_second_press_does_not_reopen():
    got = _node("""
      globalThis.getSelection = () => null;
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = row.children;
      await line.handlers.click();
      await new Promise(r => setTimeout(r, 0));
      const text = all(detail).find(n => n.textContent === "why?");
      row.handlers.mousedown({detail: 1, target: text});
      row.handlers.click({detail: 1, target: text});
      row.handlers.mousedown({detail: 2, target: text});
      row.handlers.click({detail: 2, target: text});
      await new Promise(r => setTimeout(r, 600));
      return detail.style.display;
    """)
    assert got == "none"


def test_a_drag_on_a_summary_line_does_not_open_it():
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = row.children;
      row.handlers.mousedown({clientX: 0, clientY: 0, target: line});
      await line.handlers.click({detail: 1, target: line, clientX: 30, clientY: 0});
      const afterDrag = detail.style.display;
      row.handlers.mousedown({clientX: 30, clientY: 0, target: line});
      await line.handlers.click({detail: 1, target: line, clientX: 30, clientY: 0});
      return [afterDrag, detail.style.display];
    """)
    assert got == ["none", ""]


def test_a_four_pixel_shift_still_folds_and_five_does_not():
    got = _node("""
      globalThis.document = doc;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.click({detail: 1, target: preview, clientX: 10, clientY: 10});
      chain.handlers.mousedown({clientX: 10, clientY: 10, target: body});
      chain.handlers.click({detail: 1, target: body, clientX: 14, clientY: 10});
      const four = detail.style.display;
      chain.handlers.mousedown({clientX: 10, clientY: 10, target: preview});
      chain.handlers.click({detail: 1, target: preview, clientX: 10, clientY: 10});
      chain.handlers.mousedown({clientX: 10, clientY: 10, target: body});
      chain.handlers.click({detail: 1, target: body, clientX: 15, clientY: 10});
      return [four, detail.style.display];
    """)
    assert got == ["none", ""]


def test_a_second_press_does_not_reopen_and_a_later_click_on_the_line_does():
    # A tap folds at once. The second press of that double-click does not reopen it.
    # A later single click on the folded line does. The old script clicked the hidden
    # text, which a browser cannot do, and that click fell through and reopened it.
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview, clientX: 2, clientY: 2});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.mousedown({target: body, clientX: 2, clientY: 2});
      chain.handlers.click({detail: 1, target: body, clientX: 2, clientY: 2});
      const folded = detail.style.display;
      chain.handlers.click({detail: 2, target: body, clientX: 2, clientY: 2});
      const afterSecond = detail.style.display;
      chain.handlers.click({detail: 1, target: preview, clientX: 2, clientY: 2});
      return [folded, afterSecond, detail.style.display];
    """)
    assert got == ["none", "none", ""]


def test_a_fold_from_mid_text_brings_the_folded_line_back_into_the_thread_view():
    # Orion review 2, Q4: after a fold the line may sit far above the view. The thread scrolls
    # so the folded line is at the top edge, where she was reading.
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      chain.handlers.click({detail: 1, target: preview});
      conv.scrollTop = 4000;
      conv.getBoundingClientRect = () => ({top: 100, bottom: 700});
      preview.getBoundingClientRect = () => ({top: 100 - 2500, bottom: 120 - 2500});
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
      chain.handlers.click({detail: 1, target: body});
      await new Promise(r => setTimeout(r, 600));
      const afterBody = conv.scrollTop;
      chain.handlers.click({detail: 1, target: preview});
      preview.getBoundingClientRect = () => ({top: 300, bottom: 320});
      chain.handlers.click({detail: 1, target: preview});
      return [detail.style.display, afterBody, conv.scrollTop];
    """)
    assert got == ["none", 1500, 1500]


def test_a_fold_scrolls_down_to_a_line_below_the_view_and_ignores_a_removed_line():
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      chain.handlers.click({detail: 1, target: preview});
      conv.scrollTop = 1000;
      conv.getBoundingClientRect = () => ({top: 100, bottom: 700});
      preview.getBoundingClientRect = () => ({top: 900, bottom: 920});
      chain.handlers.click({detail: 1, target: preview});
      const down = conv.scrollTop;
      chain.handlers.click({detail: 1, target: preview});
      preview.isConnected = false;
      preview.getBoundingClientRect = () => ({top: 0, bottom: 0});
      chain.handlers.click({detail: 1, target: preview});
      return [down, conv.scrollTop];
    """)
    assert got == [1220, 1220]


def test_a_live_turn_that_replaces_a_summary_cancels_the_summarys_waiting_fold():
    # Review finding: a summary removed inside its fold wait must not fire later and scroll the thread.
    got = _node("""
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c7");
      const [line, detail] = row.children;
      await line.handlers.click({detail: 1});
      await new Promise(r => setTimeout(r, 0));
      const text = all(detail).find(n => n.textContent === "hi");
      row.handlers.click({detail: 1, target: text});
      api.onFrame({kind: "consult_turn", consult_id: "c7", speaker: "Orion", turn_no: 1, llm_response: "Live now."});
      await new Promise(r => setTimeout(r, 600));
      return [conv.children.includes(row), detail.style.display];
    """)
    assert got == [False, "none"]


def test_a_double_click_on_a_summary_line_opens_it_once():
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = row.children;
      await line.handlers.click({detail: 1});
      await line.handlers.click({detail: 2});
      return detail.style.display;
    """)
    assert got == ""


def test_the_pin_offset_matches_the_thread_padding():
    # Orion review 2, Q3: top: -12px in style.css undoes #conversation's p-3 (12 px) in index.html.
    # If either changes alone, the pinned line drifts and text shows above it. This ties them.
    import re

    hub = JS.parents[2]
    css = (hub / "static" / "css" / "style.css").read_text()
    html = (hub / "templates" / "index.html").read_text()
    rule = re.search(r"\.consult-chain-pin\s*\{([^}]*)\}", css)
    assert rule, "consult-chain-pin rule missing"
    top = re.search(r"top:\s*(-?\d+)px", rule.group(1))
    conv = re.search(r'id="conversation"[^>]*class="([^"]*)"', html)
    assert top and conv
    padding = {"p-2": 8, "p-3": 12, "p-4": 16}
    found = [padding[c] for c in conv.group(1).split() if c in padding]
    assert found == [-int(top.group(1))]


GUARD = """
      globalThis.document = doc;
      globalThis.getSelection = () => null;
      // A browser runs the thread's capture listener first; a stopped click never reaches the chain.
      function fire(chain, e) {
        let stopped = false;
        const ev = Object.assign({stopPropagation() { stopped = true; }, preventDefault() {}}, e);
        conv.handlers.click(ev);
        if (!stopped) chain.handlers.click(ev);
        return stopped;
      }
      api.onFrame({kind: "consult_turn", consult_id: "c1", speaker: "Orion", llm_response: "Consult open. Hello."});
      const chain = conv.children[0];
      const preview = chain.children[0];
      const detail = chain.children[1];
      const body = all(detail).find(n => n.textContent === "Consult open. Hello.");
"""


def test_a_second_click_after_a_fold_is_dropped():
    # Click 1 folds at once. Click 2 (detail 2) lands on whatever moved under the cursor.
    # The thread drops it, so it cannot press a button or reopen a consult. Nothing is learned:
    # the fold does not wait, so there is no wait to lengthen.
    got = _node(GUARD + """
      fire(chain, {detail: 1, target: preview, clientX: 1, clientY: 1});
      chain.handlers.mousedown({target: body, clientX: 1, clientY: 1});
      fire(chain, {detail: 1, target: body, clientX: 1, clientY: 1});
      const folded = detail.style.display;
      const dropped = fire(chain, {detail: 2, target: preview, clientX: 1, clientY: 1});
      const afterDropped = detail.style.display;
      fire(chain, {detail: 1, target: preview, clientX: 1, clientY: 1});
      chain.handlers.mousedown({target: body, clientX: 1, clientY: 1});
      fire(chain, {detail: 1, target: body, clientX: 1, clientY: 1});
      const secondDropped = fire(chain, {detail: 2, target: body, clientX: 1, clientY: 1});
      return [folded, dropped, afterDropped, secondDropped, detail.style.display];
    """)
    folded, dropped, after_dropped, second_dropped, final = got
    assert folded == "none"
    assert dropped is True
    assert after_dropped == "none"
    assert second_dropped is True
    assert final == "none"


def test_a_second_click_is_dropped_when_the_fold_shares_the_first_clicks_clock_tick():
    # The fold used to read the clock a moment after the click. On a coarse clock those
    # two times tie, the guard required a strictly later fold, and the second press landed
    # on whatever had moved under the cursor.
    got = _node(GUARD + """
      globalThis.performance = { now() { return 4990; } };
      fire(chain, {detail: 1, target: preview, timeStamp: 4000, clientX: 1, clientY: 1});
      chain.handlers.mousedown({clientX: 1, clientY: 1, target: body});
      fire(chain, {detail: 1, target: body, timeStamp: 5000, clientX: 1, clientY: 1});
      const folded = detail.style.display;
      const dropped = fire(chain, {detail: 2, target: preview, timeStamp: 5600, clientX: 1, clientY: 1});
      return [folded, dropped, detail.style.display];
    """)
    assert got == ["none", True, "none"]


def test_a_late_fold_handler_does_not_drop_the_next_double_click():
    # The fold is stamped with the click's own time. A handler that runs 200 ms late
    # must not stamp the fold in the future, or the next double-click's second press
    # would be dropped even though that gesture started after the fold.
    got = _node(GUARD + """
      let now = 1000;
      globalThis.performance = { now() { return now; } };
      fire(chain, {detail: 1, target: preview, timeStamp: 900, clientX: 1, clientY: 1});
      now = 1200;
      chain.handlers.mousedown({target: body, clientX: 1, clientY: 1});
      fire(chain, {detail: 1, target: body, timeStamp: 1000, clientX: 1, clientY: 1});
      const folded = detail.style.display;
      fire(chain, {detail: 1, target: preview, timeStamp: 1100, clientX: 1, clientY: 1});
      const dropped = fire(chain, {detail: 2, target: preview, timeStamp: 1250, clientX: 1, clientY: 1});
      return [folded, dropped, detail.style.display];
    """)
    assert got == ["none", False, ""]


def test_a_keyboard_press_after_a_mouse_click_still_toggles_the_summary_line():
    # Enter or Space fires a click at clientX 0 with no new mouse press. That must not
    # be compared with the last mouse press and dropped as a drag.
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = row.children;
      row.handlers.mousedown({clientX: 80, clientY: 40, target: line});
      await line.handlers.click({detail: 1, target: line, clientX: 80, clientY: 40});
      const opened = detail.style.display;
      await line.handlers.click({detail: 1, target: line, clientX: 0, clientY: 0});
      return [opened, detail.style.display];
    """)
    assert got == ["", "none"]


def test_an_abandoned_drag_does_not_swallow_the_next_keyboard_press():
    # A press that starts in the row and is released outside never clicks the row, so the
    # stored point used to stay. Enter (detail 0, clientX 0) was then read as a drag.
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      const [line, detail] = row.children;
      row.handlers.mousedown({clientX: 80, clientY: 40, target: line});
      await line.handlers.click({detail: 0, target: line, clientX: 0, clientY: 0});
      const afterKey = detail.style.display;
      row.handlers.mousedown({clientX: 10, clientY: 10, target: line});
      await line.handlers.click({detail: 1, target: line, clientX: 10, clientY: 10});
      row.handlers.mousedown({clientX: 80, clientY: 40, target: line});
      (doc._listeners.mouseup || []).forEach(f => f({target: conv}));
      await line.handlers.click({detail: 1, target: line, clientX: 0, clientY: 0});
      return [afterKey, detail.style.display];
    """)
    assert got == ["", ""]


def test_every_consult_on_the_page_shares_one_mouseup_listener():
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const rows = conv.children.filter(c => c.dataset && c.dataset.consultId);
      return [(doc._listeners.mouseup || []).length, rows.length > 1];
    """)
    assert got == [1, True]


def test_a_removed_consult_is_dropped_from_the_shared_mouseup_guard():
    # The next mouseup must not call contains on a chain the page already removed.
    got = _node("""
      await api.loadRecentConsults(fetchFn, doc);
      const row = conv.children.find(c => c.dataset.consultId === "c8");
      row.remove();
      row.contains = () => { throw new Error("detached"); };
      (doc._listeners.mouseup || []).forEach(f => f({target: conv}));
      return (doc._listeners.mouseup || []).length;
    """)
    assert got == 1


def test_the_guard_drops_only_the_rest_of_a_double_click_that_a_fold_beat():
    # A double-click with no fold since its first click passes (a double-click on a word elsewhere).
    # A fresh single click after a fold passes (she can click a button right after a fold).
    got = _node(GUARD + """
      const quick1 = fire(chain, {detail: 1, target: preview});
      const quick2 = fire(chain, {detail: 2, target: preview});
      fire(chain, {detail: 1, target: body});
      await new Promise(r => setTimeout(r, 600));
      const folded = detail.style.display;
      const fresh = fire(chain, {detail: 1, target: preview});
      return [quick1, quick2, folded, fresh, detail.style.display];
    """)
    assert got == [False, False, "none", False, ""]


def test_a_double_click_whose_first_click_the_thread_never_saw_is_not_dropped():
    # A second press within a second of the fold is dropped: it belongs to that fold.
    # A second press seconds later, whose first press landed outside the thread, is a new
    # gesture. It must reach its target. The guard used to swallow that press forever.
    got = _node(GUARD + """
      const dropped = fire(chain, {detail: 2, target: preview, timeStamp: 1000});
      fire(chain, {detail: 1, target: preview, timeStamp: 2000, clientX: 1, clientY: 1});
      chain.handlers.mousedown({target: body, clientX: 1, clientY: 1});
      fire(chain, {detail: 1, target: body, timeStamp: 3000, clientX: 1, clientY: 1});
      const near = fire(chain, {detail: 2, target: preview, timeStamp: 3400});
      const late = fire(chain, {detail: 2, target: preview, timeStamp: 6600});
      return [dropped, near, late, detail.style.display];
    """)
    assert got == [False, True, False, "none"]


_TICKET_FETCH = """
      const sent = [];
      let reply = null;
      const tf = async (url, init) => {
        sent.push([url, init && init.body ? JSON.parse(init.body) : null]);
        return {ok: true, status: 200, json: async () => ({consult: reply})};
      };
      const tick = () => new Promise(r => setTimeout(r, 0));
      const texts = () => all(conv).map(n => n.textContent).join("|");
"""


def test_yes_links_the_ticket_it_filed():
    got = _node(_TICKET_FETCH + """
      api.renderBrief("c1", "b", doc, tf);
      reply = {decision: "yes", ticket_state: "filed", ticket_url: "https://github.com/o/r/issues/7"};
      byText("Yes").handlers.click(); await tick();
      const a = all(conv).find(n => n.tag === "a");
      return [a.href, a.textContent, texts().includes("Ticket filed."), buttons().length];
    """)
    assert got == ["https://github.com/o/r/issues/7", "Open ticket 7", True, 0]


def test_needs_discussion_takes_an_optional_note_and_keeps_yes_and_no():
    got = _node(_TICKET_FETCH + """
      api.renderBrief("c1", "b", doc, tf);
      const d = byText("Needs discussion");
      d.handlers.click();                       // opens the note box
      const before = sent.length;
      all(conv).filter(n => n.tag === "textarea").find(n => n.placeholder.includes("discuss")).value = " how? ";
      reply = {ticket_state: "filed", ticket_url: "https://github.com/o/r/issues/8"};
      d.handlers.click(); d.handlers.click(); await tick();   // a double send posts once
      return [before, sent, buttons().map(b => b.textContent)];
    """)
    assert got == [0, [["/api/consults/c1/discussion", {"note": "how?"}]],
                   ["Yes", "No", "No, because…", "Show the conversation"]]


def test_a_ticket_that_failed_says_why_and_can_be_tried_again():
    got = _node(_TICKET_FETCH + """
      api.renderBrief("c1", "b", doc, tf);
      reply = {decision: "yes", ticket_state: "failed", ticket_error: "GitHub refused it (HTTP 403)"};
      byText("Yes").handlers.click(); await tick();
      const said = texts().includes("GitHub refused it (HTTP 403). Your answer is saved.");
      reply = {decision: "yes", ticket_state: "filed", ticket_url: "https://github.com/o/r/issues/9"};
      byText("File the ticket again").handlers.click(); await tick();
      return [said, sent[1][0], buttons().length, all(conv).some(n => n.href)];
    """)
    assert got == [True, "/api/consults/c1/ticket", 0, True]


def test_the_button_says_when_hub_tried_too_recently():
    got = _node(_TICKET_FETCH + """
      let soon = false;
      const tf3 = async (url, init) => soon
        ? {ok: false, status: 409, json: async () => ({detail: "tried_less_than_10_minutes_ago"})} : tf(url, init);
      api.renderBrief("c1", "b", doc, tf3);
      reply = {decision: "yes", ticket_state: "failed", ticket_error: "GitHub took too long"};
      byText("Yes").handlers.click(); await tick();
      soon = true;
      byText("File the ticket again").handlers.click(); await tick();
      return [texts().includes("Hub tried less than 10 minutes ago. Try again after that."), buttons().length];
    """)
    assert got == [True, 1]


def test_the_folded_line_says_when_the_ticket_was_not_filed():
    got = _node("""
      api.renderSummary({consult_id: "c5", status: "brief_sent", decision: "yes", ticket_state: "failed", question: "q"}, doc, fetchFn);
      api.renderSummary({consult_id: "c6", status: "brief_sent", decision: "yes", ticket_state: "filed", question: "q"}, doc, fetchFn);
      return buttons().map(b => b.textContent);
    """)
    assert got == ["Consult c5 · brief_sent · ticket not filed · q", "Consult c6 · brief_sent · q"]


def test_a_discussed_brief_comes_back_after_a_reload_with_its_ticket():
    got = _node(_TICKET_FETCH + """
      api.renderBrief("c1", "b", doc, tf, {discussion_at: "2026-12-17T20:00:00Z", ticket_state: "filed",
        ticket_url: "https://github.com/o/r/issues/8"});
      return [buttons().map(b => b.textContent), texts().includes("You asked to discuss this first."),
              all(conv).some(n => n.href)];
    """)
    assert got == [["Yes", "No", "No, because…", "Show the conversation"], True, True]


def test_the_card_asks_until_the_ticket_is_settled_and_a_newer_answer_wins():
    got = _node(_TICKET_FETCH + """
      const timers = [];
      globalThis.setTimeout = f => { timers.push(f); return 0; };
      const turn = async () => { for (let i = 0; i < 10; i++) await null; };
      api.renderBrief("c1", "b", doc, tf, {discussion_at: "x", ticket_state: "filing"});
      reply = {decision: "yes", ticket_state: "waiting"};
      byText("Yes").handlers.click(); await turn();
      const stale = timers.shift();
      await stale(); await turn();              // the discussion's poll: her yes replaced it
      const afterStale = sent.length;
      const busy = [texts().includes("Filing the ticket…"), buttons().length];
      reply = {decision: "yes", ticket_state: "filed", ticket_url: "https://github.com/o/r/issues/7"};
      await timers.shift()(); await turn();
      return [afterStale, busy, sent[1][0], texts().includes("Ticket filed."), timers.length];
    """)
    assert got == [1, [True, 0], "/api/consults/c1", True, 0]


def test_the_card_stops_asking_and_offers_the_button():
    got = _node(_TICKET_FETCH + """
      const timers = [];
      globalThis.setTimeout = f => { timers.push(f); return 0; };
      api.renderBrief("c1", "b", doc, tf, {decision: "yes", ticket_state: "filing"});
      reply = {decision: "yes", ticket_state: "filing"};
      while (timers.length) { await timers.shift()(); for (let i = 0; i < 10; i++) await null; }
      return [sent.length, texts().includes("Hub is still trying."), !!byText("File the ticket again")];
    """)
    assert got == [20, True, True]


def test_only_a_github_address_becomes_a_link():
    got = _node(_TICKET_FETCH + """
      api.renderBrief("c1", "b", doc, tf, {ticket_state: "filed", ticket_url: "javascript:alert(1)"});
      return all(conv).some(n => n.href);
    """)
    assert got is False
