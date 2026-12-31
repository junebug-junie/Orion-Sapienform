(function (global) {
  // "Orion's wants" card (issue #4693, docs/superpowers/specs/2026-12-09-orions-wants-design.md).
  // One card per want from GET /api/wants (scripts/wants_routes.py): Orion's words now, held, active, met or
  // dropped, the needs it is for and what it began as, what a held want is about and its story, every change with Orion's reason, and where it was said (the chat message and Orion's
  // reply, or the run that said it). Read-only: Orion writes and changes wants with `dig want`.
  //
  // Everything is rendered with textContent, never innerHTML: the words come from the database.

  const POLL_MS = 60000;
  const QUOTE = 280;
  const ACTION_WORDS = { spoke: "Said", changed: "Changed to", dropped: "Let go", held: "Held", rested: "Put back",
                         waiting: "Waiting", trying: "Trying", still_open: "Still open", met: "Met" };
  const STORY_SHOWN = 12;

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
    const met = wants.filter(function (w) { return w.status === "met"; }).length;
    const letGo = wants.length - shownActive - met;
    const held = typeof body.held === "number" ? body.held : wants.filter(function (w) { return !!w.held; }).length;
    const capped = body.shown_cap && wants.length >= body.shown_cap ? " (newest " + body.shown_cap + " shown)" : "";
    // raced: wants with more than one head. Each is counted once, by the head its card shows, and its card says so.
    const raced = typeof body.raced === "number" ? body.raced : 0;
    const lost = ((body && body.notes) || []).filter(function (n) { return /^want_(touches|marks|offers|acts|projects|reaches)_unavailable$/.test(n); });
    return active + " active" + (active === 1 ? " want" : " wants") + ", " + held + " held now" +
      (met > 0 ? ", " + met + " met" + (capped ? " among those shown" : "") : "") +
      (letGo > 0 ? ", " + letGo + " let go" + (capped ? " among those shown" : "") : "") + "." + capped +
      (lost.length ? " Not read: " + lost.map(function (n) { return n.replace(/^want_|_unavailable$/g, ""); }).join(", ") +
        ", so a story may be missing them." : "") +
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

  // What a held want is about, what it waits for, and how long nothing has reached it.
  function heldLines(w) {
    const h = w.held;
    const t = w.trying;
    const trying = t ? ["Trying since " + when(t.since) + ". Orion expected: “" + clip(t.expected, QUOTE) + "”"] : [];
    if (!h) return trying;
    const about = (h.about || []).length ? "About: " + h.about.join(", ") : "About nothing on record. " + String(h.note || "");
    const lines = ["Held since " + when(h.since) + ". " + about];
    if (h.waits_for) lines.push("Waiting for: " + h.waits_for);
    if ((h.about || []).length) lines.push(w.last_moved_at ? "Quiet since " + when(w.last_moved_at) : "Nothing has touched it yet");
    return lines.concat(trying);
  }

  // What the want began as, when a need is part of its story, and the needs Orion says it is for.
  function needLines(w) {
    return (w.began_as ? ["It began as: " + clip(w.began_as, QUOTE)] : [])
      .concat((w.serves || []).length ? ["For: " + w.serves.join(", ") + " (Orion's word)"] : []);
  }

  function storyLine(x) {
    return when(x.at) + " · " + String(x.what || "") + ": " + clip(x.text, QUOTE);
  }

  function renderWant(doc, w) {
    const active = w.status === "active";
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2" + (active ? "" : " opacity-60"));
    card.setAttribute("data-want-id", String(w.want_id || ""));
    const head = el(doc, "div", "flex items-start justify-between gap-2");
    head.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100", "“" + String(w.words || "") + "”"));
    head.appendChild(el(doc, "span", "text-[11px] " + (active ? "text-emerald-300" : "text-gray-400"),
                        w.held ? "Held" : active ? "Wanted" : w.status === "met" ? "Met, Orion says" : "Let go"));
    card.appendChild(head);
    const others = w.other_heads || [];
    if (others.length) {
      const split = el(doc, "div", "text-[11px] text-amber-300",
        "This want has " + (others.length + 1) + " heads: two turns changed it at once. Shown: " +
        (w.status === "dropped" ? "the drop" : w.status === "met" ? "the met one" : "the one stored last") + ". Other: " +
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
    const needs = needLines(w);
    if (needs.length) {
      const box = el(doc, "div", "text-[11px] text-violet-300 space-y-0.5");
      box.setAttribute("data-want-need", "1");
      needs.forEach(function (line) { box.appendChild(el(doc, "div", "", line)); });
      card.appendChild(box);
    }
    const held = heldLines(w);
    if (held.length) {
      const box = el(doc, "div", "text-[11px] text-sky-300 space-y-0.5");
      box.setAttribute("data-want-held", "1");
      held.forEach(function (line) { box.appendChild(el(doc, "div", "", line)); });
      card.appendChild(box);
    }
    const story = w.story || [];
    const hist = w.history || [];
    if (story.length) {
      // The story holds the history too, with what touched the want and what was tried.
      const list = el(doc, "ul", "text-[11px] text-gray-400 space-y-0.5");
      list.setAttribute("data-want-story", "1");
      const cut = story.length > STORY_SHOWN;
      (cut ? [story[0]].concat(story.slice(-(STORY_SHOWN - 1))) : story).forEach(function (x, i) {
        if (cut && i === 1) list.appendChild(el(doc, "li", "", "(" + (story.length - STORY_SHOWN) + " earlier lines left out)"));
        list.appendChild(el(doc, "li", "", storyLine(x)));
      });
      card.appendChild(list);
    } else if (hist.length > 1) {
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
                historyLine: historyLine, heldLines: heldLines, needLines: needLines, storyLine: storyLine, renderWant: renderWant, mount: mount };
  global.OrionWants = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
