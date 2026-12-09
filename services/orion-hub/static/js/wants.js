(function (global) {
  // "Orion's wants" card (issue #4693, docs/superpowers/specs/2026-12-09-orions-wants-design.md).
  // One card per want from GET /api/wants (scripts/wants_routes.py): Orion's words now, active or
  // dropped, every change with Orion's reason, and where it was said (the chat message and Orion's
  // reply, or the run that said it). Read-only: Orion writes and changes wants with `dig want`.
  //
  // Everything is rendered with textContent, never innerHTML: the words come from the database.

  const POLL_MS = 60000;
  const QUOTE = 280;
  const ACTION_WORDS = { spoke: "Said", changed: "Changed to", dropped: "Let go" };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  // At most n characters; a cut ends at a sentence end in the last 40%, else at a word end, then "…"
  // (same rule as orion.dig.wants.clip_words). Only one word longer than half of n is cut inside.
  function clip(text, n) {
    const s = String(text || "").replace(/\s+/g, " ").trim();
    if (s.length <= n) return s;
    const cut = s.slice(0, Math.max(1, n - 1));
    const end = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("! "), cut.lastIndexOf("? "));
    if (end >= Math.floor(n * 0.6)) return cut.slice(0, end + 1) + "…";
    const space = cut.lastIndexOf(" ");
    if (space >= Math.floor(n / 2)) return cut.slice(0, space).replace(/[\s,;:\-—]+$/, "") + "…";
    return cut + "…";
  }

  function when(iso) {
    if (!iso) return "?";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return "?";
    return d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }

  function statusLine(body) {
    const wants = (body && body.wants) || [];
    if (((body && body.notes) || []).indexOf("orion_want_event_unavailable") >= 0) {
      return "The wants table is not set up yet.";
    }
    if (!wants.length) return "Orion has not kept a want yet.";
    // The server counts active wants over all of them; the list holds only the newest shown_cap.
    const shownActive = wants.filter(function (w) { return w.status === "active"; }).length;
    const active = typeof body.active === "number" ? body.active : shownActive;
    const letGo = wants.length - shownActive;
    const capped = body.shown_cap && wants.length >= body.shown_cap ? " (newest " + body.shown_cap + " shown)" : "";
    // raced: wants with more than one head. Each is counted once, by the head its card shows, and its card says so.
    const raced = typeof body.raced === "number" ? body.raced : 0;
    return active + (active === 1 ? " want" : " wants") + " held" +
      (letGo > 0 ? ", " + letGo + " let go" + (capped ? " among those shown" : "") : "") + "." + capped +
      (raced > 0 ? " " + raced + (raced === 1 ? " want has" : " wants have") + " more than one head (raced); its card says which." : "");
  }

  // Where it was said, in plain words: [heading, the message, Orion's reply] (empty strings when absent).
  function originLines(origin) {
    const o = origin || {};
    if (o.prompt || o.response || o.session_id) {
      return ["Said to a person, in a chat on " + when(o.chat_at),
              String(o.prompt || "").trim() ? "Message: “" + clip(o.prompt, QUOTE) + "”" : "Orion spoke first (no message before it)",
              o.response ? "Orion replied: “" + clip(o.response, QUOTE) + "”" : ""];
    }
    if (o.workflow) return ["Said in a background run, not to a person: a " + o.workflow + " run on " + when(o.trace_at), "", ""];
    if (o.turn_corr) return ["Said on turn " + o.turn_corr + " (its chat is not found yet)", "", ""];
    return ["No turn recorded", "", ""];
  }

  function historyLine(e) {
    const verb = ACTION_WORDS[e.action] || String(e.action || "");
    return when(e.at) + " · " + verb + ": “" + clip(e.words, 160) + "” — because " + clip(e.because, 160);
  }

  function renderWant(doc, w) {
    const active = w.status === "active";
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2" + (active ? "" : " opacity-60"));
    card.setAttribute("data-want-id", String(w.want_id || ""));
    const head = el(doc, "div", "flex items-start justify-between gap-2");
    head.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100", "“" + String(w.words || "") + "”"));
    head.appendChild(el(doc, "span", "text-[11px] " + (active ? "text-emerald-300" : "text-gray-400"),
                        active ? "Wanted" : "Let go"));
    card.appendChild(head);
    const others = w.other_heads || [];
    if (others.length) {
      const split = el(doc, "div", "text-[11px] text-amber-300",
        "This want has " + (others.length + 1) + " heads: two turns changed it at once. Shown: " +
        (w.status === "dropped" ? "the drop" : "the one stored last") + ". Other: " +
        others.map(function (e) { return (ACTION_WORDS[e.action] || e.action) + " “" + clip(e.words, 160) + "”"; }).join("; ") +
        ". Orion settles it with: dig want change " + String(w.want_id || "") + " (or drop), one version that ends all heads.");
      split.setAttribute("data-want-heads", String(others.length + 1));
      card.appendChild(split);
    }
    card.appendChild(el(doc, "div", "text-[11px] text-gray-400", "Because: " + clip(w.because, QUOTE)));
    const where = el(doc, "div", "text-[11px] text-gray-300 space-y-0.5");
    where.setAttribute("data-want-origin", "1");
    originLines(w.origin).forEach(function (line) { if (line) where.appendChild(el(doc, "div", "", line)); });
    card.appendChild(where);
    const hist = w.history || [];
    if (hist.length > 1) {
      const list = el(doc, "ul", "text-[11px] text-gray-400 space-y-0.5");
      list.setAttribute("data-want-history", "1");
      hist.forEach(function (e) { list.appendChild(el(doc, "li", "", historyLine(e))); });
      card.appendChild(list);
    }
    card.appendChild(el(doc, "div", "text-[10px] text-gray-500",
      String(w.want_id || "") + " · Orion opens it with: dig want " + String(w.want_id || "")));
    return card;
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("wantsStatus");
    const listEl = doc.getElementById("wantsList");
    if (!status || !listEl) return null;

    async function refresh() {
      try {
        const resp = await fetchFn("/api/wants", { headers: { Accept: "application/json" } });
        const body = await resp.json();
        if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
        status.textContent = statusLine(body);
        while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
        (body.wants || []).forEach(function (w) { listEl.appendChild(renderWant(doc, w)); });
      } catch (_e) {
        status.textContent = "Could not load Orion's wants.";
      }
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { clip: clip, when: when, statusLine: statusLine, originLines: originLines,
                historyLine: historyLine, renderWant: renderWant, mount: mount };
  global.OrionWants = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
