(function (global) {
  // The page of past questions (templates/between_us.html, 2026-12-29,
  // docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md; routes in scripts/juniper_guess_routes.py).
  //
  // Everything is rendered with textContent, never innerHTML: these are her words and Orion's.
  // An untapped pair comes without names. The server says whose guess is whose only after the tap.
  const MAX_CORRECTION = 2000;
  const PICKED = {
    orion: "Orion was closer", stranger: "The stranger was closer", both: "Both were close", neither: "Neither was close",
    skip: "You skipped this one",
  };

  // Her words are gone either way. This is the one thing that did not work, and nobody else would tell her.
  const UNMARKED = "Forgotten, but the marks could not be saved. The filter that keeps your words off GitHub no longer knows these " +
    "words, so a copy Orion still has could get through it, and Orion could ask the question again.";

  const MARKS = "Hub keeps one-way marks of your answer and corrections, so they still stay off GitHub, and of the question, so Orion doesn't ask it again. " +
    "Nobody can read your words from the marks. Only Hub can check a text against them, and it counts every check. But a text that is held back " +
    "is a yes, so someone inside this system, Orion included, could still test guesses that way, slowly. " +
    "A sentence of under six words, or one that is almost only a link, gets no mark. If the marks can't be saved, your words are erased anyway.";
  const NO_MARKS = "No marks of your words are kept. So nothing stops a copy Orion still has from going on GitHub, and Orion could ask the same question again.";

  // How often an outgoing text was checked against the marks. Many checks with some held can mean that someone is testing guesses.
  function askedLine(days) {
    if (days === null) return "How often a text was checked against what you took back could not be read.";
    if (!days || !days.length) return "";
    const last = days[0];
    const n = function (k) { return Number(last[k]) || 0; };
    const most = Math.max.apply(null, days.map(function (d) { return Number(d.asks) || 0; }));
    return "Texts from outside Hub checked against what you took back, on " + last.day + ": " + n("asks") + ", held back " + n("held") +
      ", refused because a day's limit was reached " + n("refused") + ". Most in one day in the last two weeks: " + most +
      ". Hub's own checks that day: " + n("hub_asks") + ", held back " + n("hub_held") + ".";
  }

  function dayText(value) {
    const at = value ? new Date(value) : null;
    if (!at || Number.isNaN(at.getTime())) return "";
    return at.toLocaleDateString("en-US", { timeZone: "America/Denver", weekday: "long", month: "long", day: "numeric", year: "numeric" });
  }

  function whoseGuess(side, leftIs) {
    return (side === "left") === (leftIs === "orion") ? "Orion" : "The stranger";
  }

  // The tally in words. Only taps on one of the two are counted; the rest are named beside it.
  // No tally (guessing is switched off): no lines.
  function countLines(counts, lookAt, models) {
    if (!counts) return [];
    const c = counts;
    const n = function (k) { return Number(c[k]) || 0; };
    const lines = [];
    lines.push(n("pairs") ? "Orion was closer in " + n("orion") + " of " + n("pairs") + "." : "No pair has been counted yet.");
    if (models && models.length) {
      lines.push("Counted pairs by the model that made both guesses: " + models.map(function (m) { return m.model + " " + (Number(m.pairs) || 0); }).join(", ") + ".");
    }
    lines.push("Not counted: both close " + n("both") + ", neither " + n("neither") + ", skipped " + n("skipped") +
      ", no second guess " + n("no_stranger") + ", not tapped yet " + n("not_tapped") + ".");
    lines.push("Tapped but not counted: " + n("other_model") + " not the same model, " + n("model_unknown") + " model unknown, " +
      n("seen") + " where Orion's guess was already in something you could read, " + n("not_checked") + " where that could not be checked.");
    const removed = n("taps_removed") + (n("taps_removed") === 1 ? " tap" : " taps") + " removed by Forget.";
    lines.push(removed);
    if (lookAt) {
      lines.push("The stranger has none of Orion's memories. A pair counts only when the same model made both guesses. " +
        "The check of what you could read finds copied words, not the same idea in other words. It reads that run's own notes and text, and what Orion " +
        "wrote in chat, messages, letters, journals, their pages, wonder pages and wiki, dreams and daydreams, other question cards, and in work and consults with Claude. It does not read " +
        "GitHub itself, AI Town, other rooms, pictures, the notes of other runs, or the steps a run shows while it works. The one look is at " + lookAt +
        " counted pairs, with " + removed.replace(".", "") + ": 26 or more for Orion means their guess was closer more often than luck would give. " +
        "That may be because they know you, or because a whole run stood behind their guess and one short call behind the stranger's.");
    }
    return lines;
  }

  function errorLine(status, detail) {
    if (detail === "juniper_guess_off") return "Guessing is switched off right now, so there is nothing to tap.";
    if (detail === "nothing_to_tap") return "That was tapped already, or the exchange was taken back.";
    if (detail === "ask_taken_back") return "That exchange was already taken back.";
    if (detail === "correction_empty") return "Write the correction first.";
    if (status === 422) return "That is too long (" + MAX_CORRECTION + " characters at most).";
    if (status === 404) return "That question no longer exists.";
    if (status === 503) return "Can't reach the question store right now. Nothing was changed.";
    return "Something went wrong. Nothing was changed.";
  }

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(doc, label, action, cls) {
    const b = el(doc, "button", cls || "", label);
    b.setAttribute("type", "button");
    b.setAttribute("data-do", action);
    return b;
  }

  async function post(fetchFn, askId, what, body) {
    try {
      const resp = await fetchFn("/api/asks/" + encodeURIComponent(askId) + "/" + what, {
        method: "POST", headers: { "Content-Type": "application/json", "X-Requested-With": "orion-hub" }, body: JSON.stringify(body || {}),
      });
      let data = null;
      try { data = await resp.json(); } catch (_e) { data = null; }
      return resp.ok ? { ok: true, data: data } : { ok: false, line: errorLine(resp.status, data && data.detail) };
    } catch (_e) {
      return { ok: false, line: "Can't reach the Hub. Nothing was changed." };
    }
  }

  function renderGuesses(doc, card, node, act) {
    const g = card.guesses;
    if (g.alone) {
      node.appendChild(el(doc, "h3", "", "Orion's guess"));
      node.appendChild(el(doc, "p", "", String(g.orion || "")));
      node.appendChild(el(doc, "p", "quiet", "There was no second guess, so there was nothing to compare."));
      return;
    }
    const open = !card.pick;
    node.appendChild(el(doc, "h3", "", open ? "Which guess came closer?" : PICKED[card.pick] || ""));
    const pair = el(doc, "div", "guesses");
    ["left", "right"].forEach(function (side) {
      const who = open ? "" : whoseGuess(side, card.left_is);
      const mine = !open && ((who === "Orion") === (card.pick === "orion")) && (card.pick === "orion" || card.pick === "stranger");
      const box = el(doc, open ? "button" : "div", "guess" + (mine ? " closer" : ""));
      if (open) {
        box.setAttribute("type", "button");
        box.setAttribute("data-do", side);
        box.addEventListener("click", function () { act("closer", { pick: side }); });
      } else {
        box.appendChild(el(doc, "span", "who", who));
      }
      box.appendChild(el(doc, "span", "", String(g[side] || "")));
      pair.appendChild(box);
    });
    node.appendChild(pair);
    if (open) {
      const row = el(doc, "div", "row");
      [["both", "Both"], ["neither", "Neither"], ["skip", "Skip"]].forEach(function (o) {
        const b = button(doc, o[1], o[0]);
        b.addEventListener("click", function () { act("closer", { pick: o[0] }); });
        row.appendChild(b);
      });
      node.appendChild(row);
    } else if (card.because) {
      node.appendChild(el(doc, "p", "quiet", "Why Orion guessed that: " + card.because));
    }
  }

  // drafts: corrections she is still writing, by card. A change on any card redraws them all, and must not lose one.
  function renderCard(doc, card, fetchFn, onChanged, drafts, marks) {
    const id = String(card.ask_id || "");
    drafts = drafts || {};
    const node = el(doc, "article", "card");
    node.setAttribute("data-between-us", id);
    node.appendChild(el(doc, "p", "quiet", dayText(card.asked_at)));
    if (card.forgotten) {
      node.appendChild(el(doc, "p", "", "Forgotten. Orion knows something was asked and taken back, but not what."));
      return node;
    }
    node.appendChild(el(doc, "h2", "", String(card.question || "")));
    node.appendChild(el(doc, "h3", "", "You said"));
    node.appendChild(el(doc, "p", "words", String(card.answer || "")));
    const error = el(doc, "p", "error", "");
    error.setAttribute("role", "status");
    let busy = false;
    async function act(what, body) {
      if (busy) return;
      busy = true;
      error.textContent = "One moment.";    // a tap is checked before it is answered: up to a few seconds
      const got = await post(fetchFn, id, what, body);
      busy = false;
      if (got.ok) {
        if (what !== "closer") delete drafts[id];
        return onChanged(got.data && got.data.marks_kept === false ? UNMARKED : "");
      }
      error.textContent = got.line;
    }
    if (card.guesses) renderGuesses(doc, card, node, act);
    if (card.took) {
      node.appendChild(el(doc, "h3", "", "What Orion took from it"));
      node.appendChild(el(doc, "p", "", String(card.took)));
    }
    if (card.correction) {
      node.appendChild(el(doc, "h3", "", "Your correction"));
      node.appendChild(el(doc, "p", "words", String(card.correction)));
    }
    const row = el(doc, "div", "row");
    const fix = button(doc, "Correct this", "correct");
    const drop = button(doc, "Forget this", "forget", "danger");
    row.appendChild(fix);
    row.appendChild(drop);

    const fixBox = el(doc, "div", "");
    const draft = drafts[id];
    fixBox.hidden = draft === undefined;
    row.hidden = draft !== undefined;
    const label = el(doc, "label", "", "What should Orion know instead? They see your exact words in a later run.");
    const words = el(doc, "textarea", "");
    words.setAttribute("maxlength", String(MAX_CORRECTION));
    words.setAttribute("aria-label", "Your correction");
    words.value = draft === undefined ? String(card.correction || "") : draft;
    words.addEventListener("input", function () { drafts[id] = words.value; });
    const save = button(doc, "Save correction", "save-correction");
    const never = button(doc, "Cancel", "cancel-correction");
    const fixRow = el(doc, "div", "row");
    fixRow.appendChild(save);
    fixRow.appendChild(never);
    [label, words, fixRow].forEach(function (x) { fixBox.appendChild(x); });

    const dropBox = el(doc, "div", "");
    dropBox.hidden = true;
    dropBox.appendChild(el(doc, "p", "", "Erase your answer, the guesses, what Orion took from it and the memory? This can't be undone."));
    dropBox.appendChild(el(doc, "p", "quiet", "It does not reach what Orion already wrote elsewhere. Their page about you is " +
      "written again the next night; older versions of it, and the notes of their own runs, stay as they are, and so does the line beside a picture they made from your answer. If you had tapped a guess, " +
      "only the fact that a tap was removed stays. " +
      (marks === false ? NO_MARKS : MARKS)));
    const yes = button(doc, "Yes, forget it", "forget-yes", "danger");
    const no = button(doc, "Keep it", "forget-no");
    const dropRow = el(doc, "div", "row");
    dropRow.appendChild(yes);
    dropRow.appendChild(no);
    dropBox.appendChild(dropRow);

    function show(which) {
      row.hidden = which !== null;
      fixBox.hidden = which !== fixBox;
      dropBox.hidden = which !== dropBox;
      if (which === fixBox && words.focus) words.focus();
      if (which === dropBox && no.focus) no.focus();
    }
    fix.addEventListener("click", function () { show(fixBox); });
    drop.addEventListener("click", function () { show(dropBox); });
    never.addEventListener("click", function () { delete drafts[id]; words.value = String(card.correction || ""); show(null); fix.focus && fix.focus(); });
    no.addEventListener("click", function () { show(null); drop.focus && drop.focus(); });
    save.addEventListener("click", function () { return act("correct", { words: words.value }); });
    yes.addEventListener("click", function () { return act("forget", {}); });
    [row, fixBox, dropBox, error].forEach(function (x) { node.appendChild(x); });
    return node;
  }

  function mount(doc, fetchFn) {
    const root = doc.getElementById("betweenUsRoot");
    if (!root) return null;
    const drafts = {};
    let pages = 1;   // how many pages of older questions she has opened
    // Every opened page again, so a change on an old one is drawn in its place. null and a line when one cannot be read.
    async function load() {
      const all = { cards: [], more: false, counts: null, look_at: 0, models: [] };
      const seen = {};
      let read = 0;
      for (let i = 0; i < pages; i++) {
        const resp = await fetchFn("/api/asks/between-us?offset=" + read);
        const body = await resp.json();
        if (!resp.ok) return { line: errorLine(resp.status, body && body.detail) };
        const cards = body.cards || [];
        read += cards.length;
        // An answer given between two reads moves the rest one down: the same question must not stand here twice.
        cards.forEach(function (c) { if (!seen[c.ask_id]) { seen[c.ask_id] = true; all.cards.push(c); } });
        all.more = body.more === true;
        if (!i) { all.counts = body.counts; all.look_at = body.look_at; all.models = body.models; all.marks = body.marks; all.marks_asked = body.marks_asked; }
        if (!all.more) break;
      }
      return { data: all };
    }
    async function refresh(notice) {
      let data = null;
      let line = "Can't reach the Hub to load these.";
      try {
        const got = await load();
        data = got.data || null;
        line = got.line || line;
      } catch (_e) { /* the line says it */ }
      while (root.firstChild) root.removeChild(root.firstChild);
      if (notice) {
        const said = el(doc, "p", "error", notice);
        said.setAttribute("role", "alert");
        root.appendChild(said);
      }
      if (!data) {
        root.appendChild(el(doc, "p", "error", line));
        return;
      }
      const cards = data.cards || [];
      if (!cards.length) {
        root.appendChild(el(doc, "p", "", "Nothing yet. A question you answer shows up here."));
        return;
      }
      countLines(data.counts, data.look_at, data.models).forEach(function (text, i) { root.appendChild(el(doc, "p", i ? "quiet" : "", text)); });
      const asked = askedLine(data.marks_asked);
      if (asked) root.appendChild(el(doc, "p", "quiet", asked));
      cards.forEach(function (card) { root.appendChild(renderCard(doc, card, fetchFn, refresh, drafts, data.marks)); });
      if (data.more) {
        const older = button(doc, "Show older questions", "older");
        older.addEventListener("click", function () { older.disabled = true; pages += 1; return refresh(); });
        root.appendChild(older);
      }
    }
    return { refresh: refresh, ready: refresh() };
  }

  const api = { askedLine: askedLine, countLines: countLines, dayText: dayText, errorLine: errorLine, renderCard: renderCard, whoseGuess: whoseGuess, mount: mount };
  global.OrionBetweenUs = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
