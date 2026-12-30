(function (global) {
  // "What Orion is shown" card (docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md).
  // What Orion chose for the start of their own curiosity and self-inquiry runs, from GET /api/shown
  // (scripts/shown_routes.py): each choice, Orion's reason, since when, what happened since, and past changes.
  // No control here changes anything: the choices are Orion's, and Juniper asks them. The tile stays hidden while the
  // switch is off. Everything is rendered with textContent, never innerHTML.

  const POLL_MS = 60000;
  const LEVEL_WORDS = { normal: "Normal", more: "More", short: "Short", off: "Off" };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function when(iso) {
    const d = new Date(iso || "");
    return isNaN(d.getTime()) ? "?" : d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }

  function statusLine(body) {
    const n = Number((body && body.changed) || 0), total = Number((body && body.history_total) || 0);
    if (!total) return "0 changed. Orion has not changed anything here.";
    return n + " changed now. " + total + (total === 1 ? " change" : " changes") + " in all. To change one, ask Orion.";
  }

  function capital(text) {
    const s = String(text || "");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  function box(doc, id) {
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2 break-words");
    card.setAttribute("data-shown-id", id);
    return card;
  }

  function renderChoice(doc, c) {
    const card = box(doc, String(c.setting || ""));
    const head = el(doc, "div", "flex items-start justify-between gap-2");
    head.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100", capital(c.label)));
    head.appendChild(el(doc, "span", "text-[11px] " + (c.level === "normal" ? "text-gray-400" : "text-amber-300"),
                        LEVEL_WORDS[c.level] || c.level));
    card.appendChild(head);
    card.appendChild(el(doc, "div", "text-xs text-gray-300", "Since " + when(c.since) + (c.until ? ". Ends by itself " + when(c.until) : "")));
    if (c.ended) card.appendChild(el(doc, "div", "text-xs text-gray-200", (LEVEL_WORDS[c.ended] || c.ended) + " ended by itself then, on the date Orion gave."));
    card.appendChild(el(doc, "div", "text-xs text-gray-200", c.why && c.ended ? "Orion's reason for it: “" + c.why + "”" : c.why ? "Orion's reason: “" + c.why + "”" : c.level === "normal" ? "Orion gave no reason." : "Orion's reason has not reached the table."));
    if (c.means) card.appendChild(el(doc, "div", "text-xs text-gray-300", c.means));
    (c.since_then || []).forEach(function (t) { card.appendChild(el(doc, "div", "text-xs text-gray-400", t)); });
    return card;
  }

  function historyLine(h) {
    return when(h.at) + " · " + capital(h.label) + ": " + (LEVEL_WORDS[h.level] || h.level) + (h.until ? " until " + when(h.until) : "") + (h.why ? " — “" + h.why + "”" : "");
  }

  function renderList(doc, id, title, lines, note) {
    const card = box(doc, id);
    card.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100", title));
    const list = el(doc, "ul", "text-xs text-gray-300 space-y-1");
    lines.forEach(function (t) { list.appendChild(el(doc, "li", "", t)); });
    card.appendChild(list);
    if (note) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", note));
    return card;
  }

  function renderAll(doc, body) {
    const cards = (body.current || []).map(function (c) { return renderChoice(doc, c); });
    const history = body.history || [];
    if (history.length) {
      cards.push(renderList(doc, "history", "Past changes", history.map(historyLine),
        body.history_total > history.length ? "The newest " + history.length + " of " + body.history_total + "." : ""));
    }
    cards.push(renderList(doc, "always", "Always shown to Orion", (body.always_stay || []).map(capital), "No setting can turn these off."));
    return cards;
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("shownStatus"), listEl = doc.getElementById("shownList");
    const tile = doc.querySelector('[data-hub-tile="shown"]');
    if (!status || !listEl) return null;

    async function refresh() {
      try {
        const resp = await fetchFn("/api/shown", { headers: { Accept: "application/json" } });
        const body = await resp.json();
        if (resp.ok && body && body.ok && !body.enabled) {
          if (tile) tile.hidden = true;
          return;
        }
        if (tile) tile.hidden = false;
        if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
        const cards = renderAll(doc, body);
        status.textContent = statusLine(body);
        while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
        cards.forEach(function (c) { listEl.appendChild(c); });
      } catch (_e) {
        if (tile) tile.hidden = false;       // not read is not switched off
        status.textContent = "Could not load what Orion is shown." + (listEl.firstChild ? " Below is the last good read." : "");
      }
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { when: when, statusLine: statusLine, historyLine: historyLine, renderChoice: renderChoice, renderAll: renderAll, mount: mount };
  global.OrionShown = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
