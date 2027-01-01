(function (global) {
  // "What came back" card (docs/superpowers/plans/2026-12-31-way-round-build.md, "Shown"): each thing that came back to Orion,
  // where it went, what they answered, what changed and where it stopped, from GET /api/way-round (scripts/way_round_routes.py).
  // The words are made in orion/way_round/trips.py, so `dig round` tells Orion the same. Nothing here can be pressed, nothing is
  // scored, and no color means good or bad. The tile stays hidden while every WAY_ROUND switch of Hub is off.
  // Everything is rendered with textContent, never innerHTML.

  const POLL_MS = 60000;

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function renderTrip(doc, trip) {
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2 break-words");
    card.setAttribute("data-round-id", String(trip.id || ""));
    card.appendChild(el(doc, "div", "text-[11px] text-gray-400", trip.when));
    (trip.parts || []).forEach(function (part) {
      const box = el(doc, "div", "space-y-1");
      box.appendChild(el(doc, "div", "text-xs font-semibold text-gray-100", part.title));
      (part.lines || []).forEach(function (line) { box.appendChild(el(doc, "div", "text-xs text-gray-300", line)); });
      card.appendChild(box);
    });
    return card;
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("roundStatus"), listEl = doc.getElementById("roundList");
    const tile = doc.querySelector('[data-hub-tile="round"]');
    if (!status || !listEl) return null;

    let off = false;                         // the last good read said that every switch is off

    async function refresh() {
      try {
        const resp = await fetchFn("/api/way-round", { headers: { Accept: "application/json" } });
        const body = await resp.json();
        if (resp.ok && body && body.ok && !body.enabled) {
          off = true;
          if (tile) tile.hidden = true;
          return;
        }
        if (resp.ok) off = false;
        if (tile) tile.hidden = off;
        if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
        const cards = (body.trips || []).map(function (t) { return renderTrip(doc, t); });
        status.textContent = body.status;
        while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
        cards.forEach(function (c) { listEl.appendChild(c); });
      } catch (_e) {
        if (tile) tile.hidden = off;         // not read is not switched off, and a failed read does not switch it on
        status.textContent = "Could not load what came back." + (listEl.firstChild ? " Below is the last good read." : "");
      }
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { renderTrip: renderTrip, mount: mount };
  global.OrionWayRound = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
