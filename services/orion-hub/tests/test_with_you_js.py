"""with-you.js: one red pin, Reply/Yes/No, textContent only. Run in node with a fake DOM."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "static" / "js" / "with-you.js"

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
    get childNodes() { return node.children; },
    addEventListener(k, f) { node.handlers[k] = f; },
    remove() {
      if (node.parent) node.parent.children = node.parent.children.filter(x => x !== node);
      node.parent = null;
    },
    focus() {},
    set textContent(v) { node._text = String(v); if (v === "") node.children = []; },
    get textContent() { return node._text; },
  };
  return node;
}
const pin = el("div");
pin.id = "withYouPin";
const conv = el("div");
const composer = el("div");
const doc = {
  createElement: el,
  getElementById: (id) => id === "withYouPin" ? pin : id === "conversation" ? conv : null,
  querySelector: (sel) => sel === ".hub-composer" ? composer : null,
};
function all(n, out) { out = out || []; out.push(n); n.children.forEach(c => all(c, out)); return out; }
function buttons() { return all(pin).filter(n => n.tag === "button"); }
function byText(t) { return buttons().find(b => b.textContent.startsWith(t)); }
const posts = [];
const says = [];
const fetchFn = async (url, init) => {
  if (init && init.method === "POST") { posts.push({url, body: JSON.parse(init.body)}); return {ok: true, status: 200, json: async () => ({})}; }
  if (url === "/api/with-you?waiting=1") return {ok: true, status: 200, json: async () => ({asks: [
    {ask_id: "with_aaaaaaaaaaaa", words: "play the guessing game", why_juniper: "it needs you",
     source_kind: "want", source_ref: "want:want_9b6f1ddff16a", want_id: "want_9b6f1ddff16a",
     try_event_id: "wantev_bbbbbbbbbbbb", try_open: true, status: "waiting", pin_held: true,
     pin_stale_at: null, reply_text: null},
    {ask_id: "with_cccccccccccc", words: "a walk", why_juniper: "together",
     source_kind: "chat", source_ref: "chat:c2", want_id: null, try_event_id: null, try_open: false,
     status: "waiting", pin_held: false, pin_stale_at: null, reply_text: null},
  ]})};
  return {ok: true, status: 200, json: async () => ({asks: []})};
};
const chat = { say: async (text) => { says.push(text); } };
"""


def _node(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (FAKE_DOM + f"require({json.dumps(str(JS))}); const api = globalThis.OrionWithYou;\n"
              + "(async () => { const out = await (async () => {" + body + "})();"
              + " process.stdout.write(JSON.stringify(out)); })();")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_page_load_pins_the_held_ask_with_its_ref_and_want():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      const texts = all(pin).map(n => n.textContent).join(" | ");
      return [texts.includes("ref with-you with_aaaaaaaaaaaa"), texts.includes("want_9b6f1ddff16a"),
              texts.includes("1 more waiting"), buttons().map(b => b.textContent),
              pin.className.includes("with-you-pin")];
    """)
    assert got[0] and got[1] and got[2]
    assert got[3] == ["Reply", "Yes", "No", "No, because…", "1 more waiting"]
    assert got[4] is True


def test_more_waiting_opens_the_other_asks():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      byText("1 more waiting").handlers.click();
      const texts = all(pin).map(n => n.textContent).join(" | ");
      return [texts.includes("a walk"), texts.includes("with_cccccccccccc")];
    """)
    assert got[0] and got[1]


def test_waiting_asks_with_no_pin_held_still_paint_a_card_with_buttons():
    got = _node("""
      const noneHeld = async (url, init) => {
        if (init && init.method === "POST") return fetchFn(url, init);
        return {ok: true, status: 200, json: async () => ({asks: [
          {ask_id: "with_aaaaaaaaaaaa", words: "play the guessing game", why_juniper: "it needs you",
           source_kind: "want", source_ref: "want:want_9b6f1ddff16a", want_id: "want_9b6f1ddff16a",
           try_event_id: null, try_open: false, status: "waiting", pin_held: false,
           pin_stale_at: null, reply_text: null},
        ], enabled: true})};
      };
      await api.load(doc, noneHeld, chat);
      const texts = all(pin).map(n => n.textContent).join(" | ");
      return [texts.includes("ref with-you with_aaaaaaaaaaaa"), buttons().map(b => b.textContent)];
    """)
    assert got[0] is True
    assert got[1] == ["Reply", "Yes", "No", "No, because…"]


def test_an_unpinned_waiting_ask_can_still_be_answered():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      byText("1 more waiting").handlers.click();
      const otherYes = buttons().filter(b => b.textContent === "Yes")[1];
      await otherYes.handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return posts;
    """)
    assert got == [{"url": "/api/with-you/with_cccccccccccc/decision", "body": {"decision": "yes", "reason": None}}]


def test_yes_that_hub_refuses_leaves_the_pin():
    got = _node("""
      const refuse = async (url, init) => {
        if (init && init.method === "POST") return {ok: false, status: 409, json: async () => ({detail: "no"})};
        return fetchFn(url, init);
      };
      await api.load(doc, refuse, chat);
      await byText("Yes").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [buttons().some(b => b.textContent === "Yes"),
              all(pin).map(n => n.textContent).join(" ").includes("could not")];
    """)
    assert got[0] is True
    assert got[1] is True


def test_reply_stays_stored_when_chat_cannot_send():
    got = _node("""
      chat.say = async () => { throw new Error("chat_not_ready"); };
      await api.load(doc, fetchFn, chat);
      byText("Reply").handlers.click();
      const box = all(pin).find(n => n.className === "with-you-reply-box");
      box.value = "after dinner";
      await byText("Send").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [posts.length, all(pin).map(n => n.textContent).join(" ")];
    """)
    assert got[0] == 1
    assert "chat" in got[1].lower()


def test_reply_posts_then_sends_chat_tagged_with_the_ask():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      byText("Reply").handlers.click();
      const box = all(pin).find(n => n.className === "with-you-reply-box");
      box.value = "after dinner";
      await byText("Send").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [posts, says, buttons().some(b => b.textContent === "Yes")];
    """)
    assert got[0] == [{"url": "/api/with-you/with_aaaaaaaaaaaa/reply", "body": {"text": "after dinner"}}]
    assert "with_aaaaaaaaaaaa" in got[1][0] and "after dinner" in got[1][0]
    assert got[2] is True


def test_no_because_needs_a_reason_before_it_sends():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      await byText("No, because").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return posts;
    """)
    assert got == []


def test_yes_posts_yes_and_does_not_send_chat():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      await byText("Yes").handlers.click();
      await new Promise(r => setTimeout(r, 0));
      return [posts, says];
    """)
    assert got[0] == [{"url": "/api/with-you/with_aaaaaaaaaaaa/decision", "body": {"decision": "yes", "reason": None}}]
    assert got[1] == []


def test_a_failed_list_does_not_wipe_the_pin():
    got = _node("""
      await api.load(doc, fetchFn, chat);
      const fail = async () => ({ok: false, status: 503, json: async () => ({detail: "unread"})});
      await api.load(doc, fail, chat);
      const texts = all(pin).map(n => n.textContent).join(" | ");
      return [texts.includes("ref with-you with_aaaaaaaaaaaa"), texts.toLowerCase().includes("could not"),
              buttons().some(b => b.textContent === "Yes")];
    """)
    assert got[0] is True
    assert got[1] is True
    assert got[2] is True


def test_the_card_says_when_a_newer_try_took_its_place():
    got = _node("""
      const replaced = async (url, init) => {
        if (init && init.method === "POST") return fetchFn(url, init);
        return {ok: true, status: 200, json: async () => ({asks: [{
          ask_id: "with_aaaaaaaaaaaa", words: "play the guessing game", why_juniper: "it needs you",
          source_kind: "want", source_ref: "want:want_9b6f1ddff16a", want_id: "want_9b6f1ddff16a",
          try_event_id: "wantev_bbbbbbbbbbbb", try_open: false, try_state: "replaced",
          status: "waiting", pin_held: true, pin_stale_at: null, reply_text: null
        }], enabled: true})};
      };
      await api.load(doc, replaced, chat);
      return all(pin).map(n => n.textContent).join(" | ");
    """)
    assert "a newer try took its place" in got
    assert "was answered" not in got


def test_switch_off_hides_the_pin():
    got = _node("""
      const off = async (url, init) => {
        if (init && init.method === "POST") return fetchFn(url, init);
        return {ok: true, status: 200, json: async () => ({asks: [{
          ask_id: "with_aaaaaaaaaaaa", words: "play the guessing game", why_juniper: "it needs you",
          source_kind: "want", source_ref: "want:want_9b6f1ddff16a", want_id: "want_9b6f1ddff16a",
          try_event_id: null, try_open: false, status: "waiting", pin_held: true,
          pin_stale_at: null, reply_text: null
        }], enabled: false})};
      };
      await api.load(doc, off, chat);
      return [pin.style.display, pin.hidden === true, all(pin).map(n => n.textContent).join(" | ")];
    """)
    assert got[0] == "none"
    assert got[1] is True
    assert "ref with-you" not in got[2]


def test_the_card_says_when_the_want_was_met():
    got = _node("""
      const met = async (url, init) => {
        if (init && init.method === "POST") return fetchFn(url, init);
        return {ok: true, status: 200, json: async () => ({asks: [{
          ask_id: "with_aaaaaaaaaaaa", words: "play the guessing game", why_juniper: "it needs you",
          source_kind: "want", source_ref: "want:want_9b6f1ddff16a", want_id: "want_9b6f1ddff16a",
          try_event_id: null, try_open: false, want_state: "met",
          status: "waiting", pin_held: true, pin_stale_at: null, reply_text: null
        }], enabled: true})};
      };
      await api.load(doc, met, chat);
      return all(pin).map(n => n.textContent).join(" | ");
    """)
    assert "the want was met" in got
