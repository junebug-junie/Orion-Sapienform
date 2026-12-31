const test = require("node:test");
const assert = require("node:assert/strict");
const tray = require("./orion-message-tray.js");

const { isOrionMessage, mergeOpenMessages, collapseSelfClearing } = tray;

function alert(kind, minute) {
  return { event_kind: kind, created_at: `2026-10-28T10:${String(minute).padStart(2, "0")}:00Z` };
}

test("isOrionMessage: live type or outreach tag, nothing else", () => {
  assert.equal(isOrionMessage({ notification_type: "endogenous_outreach" }), true);
  assert.equal(isOrionMessage({ tags: ["reading_finding", "endogenous_outreach"] }), true);
  assert.equal(isOrionMessage({ notification_type: "chat_message", tags: ["chat"] }), false);
  assert.equal(isOrionMessage({ notification_type: "collapse_mirror_reply" }), false);
  assert.equal(isOrionMessage(null), false);
});

test("mergeOpenMessages: one per message, newest first, durable full text wins", () => {
  const durable = [
    { message_id: "a", session_id: "s1", tags: ["endogenous_outreach"], preview_text: "short", full_text: "short but full text", created_at: "2026-10-28T08:00:00Z" },
    { message_id: "b", session_id: "s1", tags: ["endogenous_outreach"], preview_text: "older", created_at: "2026-10-27T08:00:00Z" },
  ];
  const live = [
    { message_id: "a", notification_type: "endogenous_outreach", body_text: "short", created_at: "2026-10-28T08:00:00Z" },
    { message_id: "c", notification_type: "endogenous_outreach", body_text: "newest", created_at: "2026-10-28T09:00:00Z" },
    { message_id: "d", notification_type: "chat_message", body_text: "not outreach" },
  ];
  const out = mergeOpenMessages(durable, live, new Set());
  assert.deepEqual(out.map((m) => m.message_id), ["c", "a", "b"]);
  assert.equal(out[1].text, "short but full text");
});

test("mergeOpenMessages: dismissed ids stay gone even if the server still lists them", () => {
  const durable = [{ message_id: "a", tags: ["endogenous_outreach"], preview_text: "x", created_at: "2026-10-28T08:00:00Z" }];
  assert.deepEqual(mergeOpenMessages(durable, [], new Set(["a"])), []);
});

test("collapseSelfClearing: a flapping raise/clear pair disappears entirely", () => {
  const items = [
    alert("execution_dispatch_all_refused", 1),
    alert("execution_dispatch_all_refused_cleared", 2),
    alert("execution_dispatch_all_refused", 3),
    alert("execution_dispatch_all_refused_cleared", 4),
    alert("gpu_pool_seat_failed", 5),
  ];
  const { visible, hidden } = collapseSelfClearing(items);
  assert.deepEqual(visible.map((n) => n.event_kind), ["gpu_pool_seat_failed"]);
  assert.equal(hidden, 4);
});

test("collapseSelfClearing: a still-active condition shows once, its newest item", () => {
  const items = [
    alert("execution_dispatch_theater_tripwire", 1),
    alert("execution_dispatch_theater_tripwire_cleared", 2),
    alert("execution_dispatch_theater_tripwire", 3),
    alert("execution_dispatch_theater_tripwire_still_blocked", 9),
  ];
  const { visible } = collapseSelfClearing(items);
  assert.deepEqual(visible.map((n) => n.event_kind), ["execution_dispatch_theater_tripwire_still_blocked"]);
});

test("collapseSelfClearing: kinds without a clear sibling are untouched", () => {
  const items = [alert("execution_dispatch_all_refused", 1), alert("execution_dispatch_all_refused", 2), alert("x", 3)];
  const { visible, hidden } = collapseSelfClearing(items);
  assert.equal(visible.length, 3);
  assert.equal(hidden, 0);
});

test("collapseSelfClearing: the longest base wins when families nest", () => {
  const items = [
    alert("foo_cleared", 5),
    alert("foo_bar", 6),
    alert("foo_bar_cleared", 4),
  ];
  // foo_bar belongs to family foo_bar (cleared at 4, before it): still active.
  const { visible } = collapseSelfClearing(items);
  assert.deepEqual(visible.map((n) => n.event_kind), ["foo_bar"]);
});

test("collapseSelfClearing: groups map the shown card to its whole family", () => {
  const a = alert("execution_dispatch_theater_tripwire", 1);
  const b = alert("execution_dispatch_theater_tripwire_cleared", 2);
  const c = alert("execution_dispatch_theater_tripwire", 3);
  const other = alert("x", 4);
  const { visible, groups } = collapseSelfClearing([a, b, c, other]);
  assert.deepEqual(visible, [c, other]);
  assert.deepEqual(groups.get(c), [a, b, c]);
  assert.equal(groups.has(other), false);
});

test("closedByDurable: a notify-published message missing from the open list stays closed after reload", () => {
  // Reload: Hub's cache still holds the in-app event, the durable open list does not.
  const live = [
    { message_id: "gone", event_kind: "orion.chat.message", notification_type: "endogenous_outreach" },
    { message_id: "open", event_kind: "orion.chat.message", notification_type: "endogenous_outreach" },
    // Fallback direct publish: never durable, so the durable list cannot close it.
    { message_id: "fallback", event_kind: "hub.endogenous_outreach.v1", notification_type: "endogenous_outreach" },
  ];
  const durable = [{ message_id: "open", tags: ["endogenous_outreach"], preview_text: "x" }];
  const closed = tray.closedByDurable(durable, live);
  assert.deepEqual([...closed], ["gone"]);
  const out = mergeOpenMessages(durable, live, closed);
  assert.deepEqual(out.map((m) => m.message_id).sort(), ["fallback", "open"]);
});

test("mergeOpenMessages: durable rows without the outreach tag are ignored", () => {
  // An older orion-notify drops the tag filter and returns every chat message.
  const durable = [
    { message_id: "a", tags: ["chat", "message"], preview_text: "workflow schedule recovered" },
    { message_id: "b", tags: ["endogenous_outreach"], preview_text: "hi" },
  ];
  assert.deepEqual(mergeOpenMessages(durable, [], new Set()).map((m) => m.message_id), ["b"]);
});

test("parseTime: naive server timestamps are UTC, not browser-local", () => {
  assert.equal(tray.parseTime("2026-10-28T10:00:00"), Date.parse("2026-10-28T10:00:00Z"));
  assert.equal(tray.parseTime("2026-10-28T10:00:00+00:00"), Date.parse("2026-10-28T10:00:00Z"));
  assert.equal(tray.parseTime(null), 0);
});

test("collapseSelfClearing: naive and aware stamps compare on one clock", () => {
  // Raise has a naive created_at; the clear has an aware received_at 1 min later.
  const raise = { event_kind: "k", created_at: "2026-10-28T10:00:00" };
  const clear = { event_kind: "k_cleared", received_at: "2026-10-28T10:01:00+00:00" };
  assert.deepEqual(collapseSelfClearing([raise, clear]).visible, []);
});

test("collapseSelfClearing: critical items are never folded", () => {
  const crit = { event_kind: "k", severity: "critical", created_at: "2026-10-28T10:00:00Z" };
  const clear = { event_kind: "k_cleared", created_at: "2026-10-28T10:01:00Z" };
  assert.deepEqual(collapseSelfClearing([crit, clear]).visible, [crit]);
});

// --- Pages (issue #5737) ---

// Row i of `total`, newest first. Every pair shares one created_at, as two sends in one tick would.
function openRow(i) {
  const at = new Date(Date.UTC(2026, 11, 20) - Math.floor(i / 2) * 60000).toISOString().replace("Z", "123");
  return { message_id: "m" + String(9999 - i), tags: ["endogenous_outreach"], preview_text: "row " + i, created_at: at };
}

// The server side of the cursor, as orion-sql-writer does it: (created_at, message_id) before the cursor.
function serve(all, query) {
  const q = new URLSearchParams(query);
  const before = q.get("before");
  const id = q.get("before_id");
  return all
    .filter((r) => !before || r.created_at < before || (r.created_at === before && r.message_id < id))
    .slice(0, Number(q.get("limit")));
}

function liveCopy(row) {
  return { ...row, event_kind: "orion.chat.message", notification_type: "endogenous_outreach" };
}

test("pages: every open message is reached once, and the badge says + until then", () => {
  const all = Array.from({ length: 251 }, (_, i) => openRow(i));
  let pages = null;
  const badges = [];
  do {
    pages = tray.addPage(pages, serve(all, tray.pageQuery(pages)), []);
    badges.push(tray.badgeText(pages.rows.length, pages.more));
  } while (pages.more && badges.length < 10);
  assert.deepEqual(badges, ["Orion 100+", "Orion 200+", "Orion 251"]);
  assert.deepEqual(pages.rows.map((r) => r.message_id), all.map((r) => r.message_id));
});

test("pages: exactly one full page is the whole count, with no older button", () => {
  const all = Array.from({ length: 100 }, (_, i) => openRow(i));
  const pages = tray.addPage(null, serve(all, tray.pageQuery(null)), []);
  assert.equal(pages.more, false);
  assert.equal(tray.badgeText(100, pages.more), "Orion 100");
});

test("pages: an open message older than the page is not taken for a dismissed one", () => {
  const all = Array.from({ length: 150 }, (_, i) => openRow(i));
  const old = liveCopy(all[120]);
  const dismissedNew = liveCopy({ ...openRow(4), message_id: "dismissed-new" });
  const dismissedOld = liveCopy({ ...openRow(130), message_id: "dismissed-old" });
  const live = [dismissedNew, old, dismissedOld];
  let pages = tray.addPage(null, serve(all, tray.pageQuery(null)), live);
  assert.deepEqual([...pages.closed], ["dismissed-new"]);
  assert.ok(mergeOpenMessages(pages.rows, live, pages.closed).some((m) => m.message_id === old.message_id));
  // A message that arrives after page one is in no page. Loading page two must not close it.
  const arrived = liveCopy({ ...openRow(0), message_id: "arrived", created_at: "2026-12-21T00:00:00" });
  pages = tray.addPage(pages, serve(all, tray.pageQuery(pages)), live.concat(arrived));
  assert.deepEqual([...pages.closed].sort(), ["dismissed-new", "dismissed-old"]);
});

test("pages: a server that ignores the cursor stops the paging and keeps the +", () => {
  const all = Array.from({ length: 150 }, (_, i) => openRow(i));
  const first = tray.addPage(null, all.slice(0, 101), []);
  const again = tray.addPage(first, all.slice(0, 101), []);
  assert.equal(again.stuck, true);
  assert.equal(again.rows.length, 100);
  assert.equal(tray.badgeText(again.rows.length, again.more), "Orion 100+");
  // Same server, one new message since: still no older page, and the new one is not filed as old.
  const shifted = tray.addPage(first, [{ ...openRow(0), message_id: "new", created_at: "2026-12-21T00:00:00" }, ...all.slice(0, 99)], []);
  assert.equal(shifted.stuck, true);
});

test("badgeText: nothing loaded but older ones remain is not an empty badge", () => {
  assert.equal(tray.badgeText(0, false), "");
  assert.equal(tray.badgeText(0, true), "Orion: older");
});
