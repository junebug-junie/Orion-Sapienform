// Orion's own messages in the Hub notification tray, plus the self-clearing
// alert rule. Pure, DOM-free logic only -- app.js does the rendering.
//
// Exposed as window.OrionMessageTray in the browser and as a CommonJS module
// under node:test. Must load before app.js.
(function () {
  "use strict";

  var OUTREACH_TAG = "endogenous_outreach";
  var CLEARED_SUFFIX = "_cleared";
  var PAGE_SIZE = 100;
  // orion-notify and sql-writer write naive UTC (datetime.utcnow()). Without a
  // designator the browser would read it as local time -- same rule as
  // app.js's formatHubLocalTime.
  var TZ_DESIGNATOR_RE = /Z$|[+-]\d{2}:?\d{2}$/;

  function parseTime(raw) {
    if (!raw) return 0;
    var value = typeof raw === "string" && !TZ_DESIGNATOR_RE.test(raw) ? raw + "Z" : raw;
    var t = Date.parse(value);
    return isNaN(t) ? 0 : t;
  }

  function timeOf(item) {
    return parseTime(item && (item.received_at || item.created_at));
  }

  // True when a tray item is one of Orion's own outreach messages: the live
  // in-app event (notification_type) or any item tagged as outreach.
  function isOrionMessage(item) {
    if (!item) return false;
    if (item.notification_type === OUTREACH_TAG) return true;
    var tags = Array.isArray(item.tags) ? item.tags : [];
    return tags.indexOf(OUTREACH_TAG) !== -1;
  }

  // One shape for both sources: a durable row from /api/chat/messages
  // (ChatMessageState) and a live in-app event (HubNotificationEvent).
  function normalizeMessage(item) {
    if (!item || !item.message_id) return null;
    return {
      message_id: String(item.message_id),
      session_id: item.session_id || "",
      correlation_id: item.correlation_id || "",
      // Orion's pictures for this message (Hub adds them in chat_pictures.py).
      attachments: Array.isArray(item.attachments) ? item.attachments : [],
      title: item.title || "Orion reached out",
      text: String(item.full_text || item.body_text || item.preview_text || ""),
      created_at: item.created_at || item.received_at || null,
    };
  }

  // Ids orion-notify itself published (event_kind orion.chat.message) that
  // were already in the live list when the durable list was fetched, yet are
  // not in it. orion-notify says those are closed (dismissed on some page or
  // device), so the live copy in Hub's cache must not bring them back after a
  // reload. Messages from the fallback direct publish (Hub's own event kind)
  // were never durable, so they are not judged by the durable list.
  //
  // The durable list comes in pages. `range` says which stretch of time the
  // page covers: newer than `after`, up to and including `upTo` (ms; either may
  // be null for "no limit"). A live message outside it is not judged: missing
  // from this page does not mean closed.
  function closedByDurable(durable, live, range) {
    var after = range && range.after != null ? range.after : null;
    var upTo = range && range.upTo != null ? range.upTo : null;
    var open = new Set();
    (durable || []).forEach(function (row) {
      if (row && row.message_id) open.add(String(row.message_id));
    });
    var closed = new Set();
    (live || []).forEach(function (n) {
      if (!isOrionMessage(n) || !n.message_id) return;
      if (n.event_kind !== "orion.chat.message") return;
      var at = parseTime(n.created_at || n.received_at);
      if (after !== null && at <= after) return;
      if (upTo !== null && at > upTo) return;
      var id = String(n.message_id);
      if (!open.has(id)) closed.add(id);
    });
    return closed;
  }

  // The durable list, loaded page by page, newest first.
  //   rows    every durable row loaded so far
  //   closed  live ids the durable list says are dismissed (closedByDurable)
  //   more    older open messages remain on the server
  //   stuck   the server did not give an older page (an orion-notify or
  //           sql-writer that does not know the cursor sends page one again)
  function emptyPages() {
    return { rows: [], closed: new Set(), more: false, stuck: false, cursor: null };
  }

  // Query string for the next page. One row more than a page is asked for, so
  // "are there older ones?" has a sure answer. The cursor is the last row's own
  // created_at text: a JS Date would cut its microseconds and skip messages.
  function pageQuery(pages) {
    var q = "status=open&tag=" + OUTREACH_TAG + "&limit=" + (PAGE_SIZE + 1);
    var c = pages && pages.cursor;
    if (!c) return q;
    return q + "&before=" + encodeURIComponent(c.created_at) + "&before_id=" + encodeURIComponent(c.message_id);
  }

  // Add one fetched page. Returns a new state; `pages` is not changed.
  function addPage(pages, fetched, live) {
    var prev = pages || emptyPages();
    var got = (Array.isArray(fetched) ? fetched : []).filter(function (r) { return r && r.message_id; });
    var page = got.slice(0, PAGE_SIZE);
    var upTo = prev.cursor ? parseTime(prev.cursor.created_at) : null;
    var known = new Set(prev.rows.map(function (r) { return String(r.message_id); }));
    var fresh = page.filter(function (r) {
      return !known.has(String(r.message_id)) && (upTo === null || parseTime(r.created_at) <= upTo);
    });
    if (prev.cursor && page.length && !fresh.length) {
      return { rows: prev.rows, closed: prev.closed, more: true, stuck: true, cursor: prev.cursor };
    }
    var last = page.length ? page[page.length - 1] : null;
    var more = got.length > PAGE_SIZE;
    var rows = prev.rows.concat(fresh);
    var closed = new Set(prev.closed);
    closedByDurable(rows, live, { after: more ? parseTime(last.created_at) : null, upTo: upTo })
      .forEach(function (id) { closed.add(id); });
    return {
      rows: rows,
      closed: closed,
      more: more,
      stuck: false,
      cursor: last ? { created_at: String(last.created_at || ""), message_id: String(last.message_id) } : prev.cursor,
    };
  }

  // The header badge. "+" while older ones are not loaded: a full page is not
  // the whole count.
  function badgeText(shown, more) {
    if (!shown) return more ? "Orion: older" : "";
    return "Orion " + shown + (more ? "+" : "");
  }

  // Open Orion messages, newest first, one per message_id. `durable` comes
  // from orion-notify (survives restarts); `live` are tray items that arrived
  // on this page (covers orion-notify being down). `dismissed` holds ids that
  // must stay hidden: dismissed on this page (a slow receipt write cannot
  // bring them back) plus closedByDurable().
  function mergeOpenMessages(durable, live, dismissed) {
    var gone = dismissed || new Set();
    var byId = new Map();
    function add(item) {
      var m = normalizeMessage(item);
      if (!m || gone.has(m.message_id)) return;
      var prev = byId.get(m.message_id);
      // Durable rows carry the full text; prefer whichever has more.
      if (!prev || (m.text || "").length > (prev.text || "").length) byId.set(m.message_id, m);
    }
    // Durable rows are filtered too: an older orion-notify drops the tag
    // filter and would hand back every open chat message.
    (durable || []).filter(isOrionMessage).forEach(add);
    (live || []).filter(isOrionMessage).forEach(add);
    return Array.from(byId.values()).sort(function (a, b) {
      return timeOf(b) - timeOf(a);
    });
  }

  // Self-clearing alert rule.
  //
  // A producer that sends `<kind>_cleared` has told us `<kind>` is a condition,
  // not an event: it starts, it stops. An alert for a condition that has
  // already stopped asks nothing of Juniper. So, in the tray:
  //   1. `*_cleared` items are hidden (an all-clear needs no action);
  //   2. an item of the same family (kind == base, or kind starts with
  //      base + "_", e.g. `..._tripwire_still_blocked`) is hidden when a
  //      clear of that family arrived at or after it;
  //   3. of a family that is still active, only the newest item is shown.
  // Contract: `<kind>_cleared` declares one global condition per kind (true of
  // every producer today). Critical items are never folded -- a wrong guess
  // there costs too much. Kinds with no `_cleared` sibling in the list are
  // untouched. If the clear
  // was evicted from the window, the alert stays visible -- we cannot prove it
  // cleared. Returns { visible, hidden, groups } so the tray can say what it
  // hid and dismiss a whole family from its one visible card.
  function collapseSelfClearing(items) {
    var list = Array.isArray(items) ? items : [];
    var bases = new Set();
    list.forEach(function (n) {
      var kind = String((n && n.event_kind) || "");
      if (kind.length > CLEARED_SUFFIX.length && kind.slice(-CLEARED_SUFFIX.length) === CLEARED_SUFFIX) {
        bases.add(kind.slice(0, -CLEARED_SUFFIX.length));
      }
    });
    if (bases.size === 0) return { visible: list.slice(), hidden: 0, groups: new Map() };

    function familyOf(kind, n) {
      if (n && String(n.severity || "").toLowerCase() === "critical") return null;
      var best = null;
      bases.forEach(function (base) {
        if (kind === base || kind.indexOf(base + "_") === 0) {
          if (best === null || base.length > best.length) best = base;
        }
      });
      return best;
    }

    var lastClear = new Map();
    var newestActive = new Map();
    list.forEach(function (n) {
      var kind = String((n && n.event_kind) || "");
      var fam = familyOf(kind, n);
      if (fam === null) return;
      if (kind === fam + CLEARED_SUFFIX) {
        lastClear.set(fam, Math.max(lastClear.get(fam) || 0, timeOf(n)));
      }
    });
    list.forEach(function (n) {
      var kind = String((n && n.event_kind) || "");
      var fam = familyOf(kind, n);
      if (fam === null || kind === fam + CLEARED_SUFFIX) return;
      var cleared = lastClear.has(fam) && lastClear.get(fam) >= timeOf(n);
      if (cleared) return;
      var cur = newestActive.get(fam);
      if (!cur || timeOf(n) > timeOf(cur)) newestActive.set(fam, n);
    });

    var visible = [];
    // groups: visible item -> every item of its family (itself included), so
    // dismissing the one shown card also drops the hidden ones it stands for.
    var groups = new Map();
    list.forEach(function (n) {
      var fam = familyOf(String((n && n.event_kind) || ""), n);
      if (fam === null || newestActive.get(fam) === n) visible.push(n);
    });
    newestActive.forEach(function (n, fam) {
      groups.set(
        n,
        list.filter(function (m) {
          return familyOf(String((m && m.event_kind) || ""), m) === fam;
        })
      );
    });
    return { visible: visible, hidden: list.length - visible.length, groups: groups };
  }

  var api = {
    OUTREACH_TAG: OUTREACH_TAG,
    isOrionMessage: isOrionMessage,
    normalizeMessage: normalizeMessage,
    mergeOpenMessages: mergeOpenMessages,
    closedByDurable: closedByDurable,
    PAGE_SIZE: PAGE_SIZE,
    emptyPages: emptyPages,
    pageQuery: pageQuery,
    addPage: addPage,
    badgeText: badgeText,
    parseTime: parseTime,
    collapseSelfClearing: collapseSelfClearing,
  };
  if (typeof window !== "undefined") window.OrionMessageTray = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
