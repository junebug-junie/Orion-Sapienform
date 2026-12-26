(function (global) {
  // "Orion's pursuits" card (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, part 1).
  // GET /api/pursuits (scripts/pursuit_routes.py): what Orion took up on purpose. The going-on ones come first, then the paused and
  // starved ones with their age, then the ended ones. "Open the trail" reads GET /api/pursuits/{id}. The only button that changes
  // anything is Stop: POST /api/pursuits/{id}/stop, with a reason. Everything else is Orion's to choose, with `dig pursue`.
  //
  // Everything is rendered with textContent, never innerHTML: the words come from the database, and some were written after a web page.
  // An answer that did not come is shown as "nobody knows", never as stopped.

  const POLL_MS = 60000;
  const STOP_WAIT_MS = 45000;
  const REASON_CHARS = 600;
  const LONG = 420;
  const ENDED = ["finished", "let_go", "stopped"];
  const ABOUT = { thing: "a thing", question: "a question", make: "something to make" };
  const STEP = { think: "Thought", skill: "Skill", "try": "Tried", helpers: "Helpers", ask: "Asked Juniper", next_step: "Next step",
                 note: "Note", broke_my_rule: "Broke my rule" };
  const LEFT = { there: "still there", gone: "gone since", could_not_check: "could not check" };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  // One line: a line break in a step cannot draw a line of its own here either.
  function fold(text) { return String(text === undefined || text === null ? "" : text).replace(/\s+/g, " ").trim(); }

  function when(iso) {
    const d = new Date(iso || "");
    return isNaN(d.getTime()) ? "an unknown time" : d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }

  function span(seconds) {
    const s = Math.max(0, Number(seconds) || 0);
    const of = function (n, word) { return n + " " + word + (n === 1 ? "" : "s"); };
    if (s < 60) return "less than a minute";
    if (s < 3600) return of(Math.floor(s / 60), "minute");
    if (s < 172800) return of(Math.floor(s / 3600), "hour");
    return of(Math.floor(s / 86400), "day");
  }

  function age(iso, now) {
    const t = new Date(iso || "").getTime();
    return isNaN(t) ? "an unknown time" : span((now - t) / 1000);
  }

  function choice(kind, wakeAt, waitRef) {
    if (kind === "now") return "go on now";
    if (kind === "at") return "come back at " + when(wakeAt);
    if (kind === "wait") return "wait for " + (waitRef === "juniper_chat" ? "Juniper's next chat" : fold(waitRef));
    return "no choice";
  }

  // A choice whose time has passed. Nothing in the store changes at that moment, so the card has to say it.
  function isDue(p, now) {
    return p.state === "waiting" && !p.active_turn_id && !!p.wake_at && new Date(p.wake_at).getTime() <= now;
  }

  function badge(p, now) {
    if (p.active_turn_id && ENDED.indexOf(p.state) < 0) return "Working on it";
    if (isDue(p, now)) return "Due";
    return { open: "Open", waiting: "Waiting", paused: "Paused", starved: "Starved", finished: "Finished", let_go: "Let go",
             stopped: "Stopped" }[p.state] || String(p.state || "?");
  }

  // Where it stands, in plain words. Pausing and starving are not Orion's choice, and the words say so.
  function stateLine(p, startsAlone, now) {
    const since = age(p.state_at, now);
    if (p.state === "paused") return "Paused for " + since + ". A turn ended with no choice of what is next. Nothing restarts it; Orion can pick it up.";
    if (p.state === "starved") return "Starved for " + since + ". Its turn was due and the house gave it no place for a day. Orion did not choose this.";
    if (p.state === "finished") return "Orion finished it on " + when(p.ended_at) + ".";
    if (p.state === "let_go") return "Orion let it go on " + when(p.ended_at) + ".";
    if (p.state === "stopped") return "Stopped by " + (p.stopped_by === "juniper" ? "Juniper" : p.stopped_by === "prime" ? "Prime" : "nobody named") +
      " on " + when(p.ended_at) + ": “" + fold(p.stopped_why) + "”";
    const held = p.active_turn_id ? "A turn has been working on it for " + age(p.active_since, now) + ". " : "";
    if (p.state === "waiting") return held + "Orion chose to " + choice(p.next_kind, p.wake_at, p.wait_ref) + ", because “" + fold(p.next_because) + "”." +
      (p.active_turn_id ? "" : " Waiting for " + since + (isDue(p, now) ? ", due since " + when(p.wake_at) : p.wake_at ? ", not due yet" : "") + ".") +
      (startsAlone || p.active_turn_id || p.next_kind !== "wait" ? "" : " Nothing checks yet whether that has come.") +
      (startsAlone ? "" : " Turns do not start by themselves yet, so this waits until a later turn picks it up.");
    return held + "Orion has not said yet what is next.";
  }

  function leftLine(left, state) {
    const refs = left || [];
    if (refs.length) return "Left behind: " + refs.map(function (x) { return fold(x.ref) + " (" + (LEFT[x.status] || "could not check") + ")"; }).join("; ");
    return state === "stopped" ? "" : "Told only: nothing on record was named as left behind.";
  }

  function statusLine(body) {
    const live = body.live || [], resting = body.resting || [], ended = body.ended || [];
    if (!live.length && !resting.length && !ended.length) return "0 going on. Orion has not taken anything up yet.";
    const n = function (s) { return resting.filter(function (p) { return p.state === s; }).length; };
    // While no turn starts by itself nothing can starve, so a zero would say something nobody checked.
    const starved = n("starved") || body.turns_start_by_themselves ? ", " + n("starved") + " starved." : ".";
    return live.length + " going on, " + n("paused") + " paused" + starved +
      (body.turns_start_by_themselves ? "" : " Turns do not start by themselves yet" + (n("starved") ? "." : ", so none can starve."));
  }

  function quote(doc, label, text, cls) {
    const box = el(doc, "div", cls || "text-[11px] text-gray-300");
    if (label) box.appendChild(el(doc, "span", "text-gray-400", label + " "));
    const words = fold(text);
    if (words.length <= LONG) { box.appendChild(el(doc, "q", "", words)); return box; }
    const more = el(doc, "details", "inline");
    more.appendChild(el(doc, "summary", "cursor-pointer", words.slice(0, LONG).trim() + "… (" + (words.length - LONG) + " more characters)"));
    more.appendChild(el(doc, "q", "", words));
    box.appendChild(more);
    return box;
  }

  function backing(s) {
    if (s.act_id) return "Backed by act " + s.act_id + ", which has its own outcome.";
    if ((s.refs || []).length) return "On record: " + s.refs.map(fold).join(", ");
    return s.kind === "try" ? "Orion's own account. Nothing on record backs it." : "";
  }

  function stepNode(doc, s) {
    const row = el(doc, "li", "border-l-2 border-gray-600 pl-2 space-y-0.5");
    row.setAttribute("data-pursuit-step", String(s.step_id || ""));
    row.appendChild(el(doc, "div", "text-[10px] text-gray-400", when(s.at) + " · " + (STEP[s.kind] || fold(s.kind)) +
      (s.closes_step_id ? " · says " + s.closes_step_id + " is " + s.closed_as : "")));
    row.appendChild(quote(doc, "", s.words, "text-xs text-gray-100"));
    row.appendChild(quote(doc, "Because", s.because));
    if (s.kind === "try") {
      row.appendChild(quote(doc, "Expected", s.expected));
      row.appendChild(quote(doc, "What happened", s.result));
    }
    const back = backing(s);
    if (back) row.appendChild(el(doc, "div", "text-[10px] text-gray-400", back));
    row.appendChild(el(doc, "div", "text-[10px] text-gray-500", String(s.step_id || "")));
    return row;
  }

  function momentWords(m) {
    if (m.verdict === "opened") return "Orion opened it";
    if (m.verdict === "picked_up") return "Orion picked it up again";
    if (m.verdict === "waiting") return "Orion chose to " + choice(m.next_kind, m.wake_at, m.wait_ref);
    if (m.verdict === "finished") return "Orion finished it";
    if (m.verdict === "let_go") return "Orion let it go";
    if (m.verdict === "stopped") return "Stopped by " + (m.said_by === "juniper" ? "Juniper" : m.said_by === "prime" ? "Prime" : "code");
    if (m.verdict === "paused") return "Paused";
    if (m.verdict === "starved") return "Starved" + (m.held_sec ? " after " + span(m.held_sec) : "") + (m.held_by ? ", held by " + fold(m.held_by) : "");
    if (m.verdict === "turn_ended") return m.ran === false ? "The turn never got its place" : "The turn ended";
    return fold(m.verdict);
  }

  function momentNode(doc, m) {
    const row = el(doc, "li", "pl-2 text-[11px] text-sky-300");
    row.setAttribute("data-pursuit-moment", String(m.verdict || ""));
    row.appendChild(el(doc, "div", "", when(m.at) + " · " + momentWords(m)));
    if (m.because) row.appendChild(quote(doc, m.said_by === "code" ? "The record says" : "Because", m.because));
    return row;
  }

  // Why a turn is marked: what it took in, or that nobody knows.
  function markWords(end) {
    if (!end || end.outside_sources === null || end.outside_sources === undefined) return "Nobody knows what this turn took in, so it counts as written after outside content.";
    return "Written after outside content: " + end.outside_sources.map(fold).join(", ");
  }

  // What Orion promised in its turns and nothing says was kept. No answer is not "nothing is owed", and the words say which it is.
  function promisesNode(doc, p) {
    if (!p || (p.read !== false && !(p.owed || []).length && !(p.unlisted || []).length)) return null;
    const box = el(doc, "div", "space-y-1");
    box.setAttribute("data-pursuit-promises", String((p.owed || []).length));
    if (p.read === false) {
      box.appendChild(el(doc, "div", "text-[11px] text-amber-300", "What Orion promised in its turns could not be read just now."));
      return box;
    }
    if ((p.owed || []).length) box.appendChild(el(doc, "div", "text-[11px] text-gray-300", "Orion promised this in its turns, and nothing on record says it was kept:"));
    (p.owed || []).forEach(function (o) {
      box.appendChild(quote(doc, "Turn " + o.turn_no + (o.ended ? ", its time is over:" : ":"), o.quote, "text-[11px] text-gray-100"));
    });
    if ((p.unlisted || []).length) box.appendChild(el(doc, "div", "text-[10px] text-gray-400",
      "No list of promises is stored for turn " + p.unlisted.join(", ") + ", so nobody knows whether Orion promised something there."));
    return box;
  }

  function renderTrail(doc, t) {
    const box = el(doc, "div", "space-y-2 border-t border-gray-700 pt-2");
    box.setAttribute("data-pursuit-trail", String((t.pursuit || {}).pursuit_id || ""));
    box.appendChild(el(doc, "div", "text-[10px] text-gray-400", "The quoted words are Orion's, as they were written then."));
    if ((t.pursuit || {}).broke_my_rule) box.appendChild(el(doc, "div", "text-[11px] text-amber-300", "Orion marked this pursuit as breaking their own rule: never after a person, and never after a silence."));
    if (["finished", "let_go"].indexOf((t.pursuit || {}).state) >= 0) {
      const left = el(doc, "div", "text-[11px] text-gray-300", leftLine(t.left_now, t.pursuit.state) + ((t.left_now || []).length ? " Checked just now." : ""));
      left.setAttribute("data-pursuit-left-now", "1");
      box.appendChild(left);
    }
    const owed = promisesNode(doc, t.promises);
    if (owed) box.appendChild(owed);
    const turns = new Map();
    const at = function (n) { if (!turns.has(n)) turns.set(n, []); return turns.get(n); };
    const time = function (x) { return new Date(x.at || "").getTime() || 0; };
    (t.moments || []).forEach(function (m) { at(m.turn_no).push({ at: time(m), node: momentNode(doc, m), moment: m }); });
    (t.steps || []).forEach(function (s) { at(s.turn_no).push({ at: time(s), node: stepNode(doc, s) }); });
    Array.from(turns.keys()).sort(function (a, b) { return a - b; }).forEach(function (n) {
      const rows = turns.get(n);
      const turn = el(doc, "section", "space-y-1");
      turn.setAttribute("data-pursuit-turn", String(n));
      const alone = rows.some(function (r) { return r.moment && r.moment.self_started; });
      turn.appendChild(el(doc, "h4", "text-xs font-semibold text-gray-200", "Turn " + n + (alone ? ", started by itself" : "")));
      if ((t.marked_turns || []).indexOf(n) >= 0) {
        const end = rows.map(function (r) { return r.moment; }).filter(function (m) { return m && m.verdict === "turn_ended"; })[0];
        const mark = el(doc, "div", "text-[11px] text-amber-300", markWords(end));
        mark.setAttribute("data-pursuit-marked", String(n));
        turn.appendChild(mark);
      }
      const list = el(doc, "ul", "space-y-1.5");
      rows.sort(function (a, b) { return a.at - b.at; }).forEach(function (r) { list.appendChild(r.node); });
      turn.appendChild(list);
      box.appendChild(turn);
    });
    if (!(t.steps || []).length) box.appendChild(el(doc, "div", "text-[11px] text-gray-400", "The trail has no steps yet."));
    return box;
  }

  // What came back from a stop: [the words, stored | refused | unknown]. Only a stored answer says it is stopped.
  function stopOutcome(ok, status, body) {
    const b = body || {};
    if (ok && b.status === "stored") return ["Stopped, and stored. " + fold(b.summary), "stored"];
    if (ok && b.status === "refused") return ["Not stopped: " + fold(b.reason), "refused"];
    if (status >= 400 && status < 500 && status !== 408) return ["Not stopped: Hub did not take it (" + status + ")" + (typeof b.detail === "string" ? ": " + fold(b.detail) : "."), "refused"];
    return ["Nobody knows whether it was stopped" + (typeof b.detail === "string" ? ": " + fold(b.detail) : "") + ". Look at its state before you try again.", "unknown"];
  }

  const TONE = { stored: "text-emerald-300", refused: "text-amber-300", unknown: "text-red-300" };

  function button(doc, text, cls, onClick) {
    const b = el(doc, "button", "rounded border px-2 py-1 text-[11px] " + (cls || "border-gray-600 bg-gray-900 text-gray-200"), text);
    b.setAttribute("type", "button");
    b.addEventListener("click", onClick);
    return b;
  }

  function renderPursuit(doc, p, ctx) {
    const over = ENDED.indexOf(p.state) >= 0;
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-pursuit-id", String(p.pursuit_id || ""));
    card.setAttribute("data-pursuit-state", String(p.state || ""));
    const head = el(doc, "div", "flex items-start justify-between gap-2");
    head.appendChild(quote(doc, "", p.words, "min-w-0 break-words text-sm font-semibold text-gray-100"));
    head.appendChild(el(doc, "span", "shrink-0 text-[11px] " + (over ? "text-gray-400" : p.state === "starved" || isDue(p, ctx.now) ? "text-amber-300" : p.state === "paused" ? "text-gray-300" : "text-emerald-300"), badge(p, ctx.now)));
    card.appendChild(head);
    card.appendChild(quote(doc, "Because", p.why, "text-[11px] text-gray-400"));
    const state = el(doc, "div", "text-[11px] text-sky-300 break-words", stateLine(p, ctx.startsAlone, ctx.now));
    state.setAttribute("data-pursuit-where", "1");
    card.appendChild(state);
    const left = p.state === "finished" || p.state === "let_go" ? leftLine(p.left_refs, p.state) : "";
    if (left) {
      const line = el(doc, "div", "text-[11px] text-gray-300 break-words", left);
      line.setAttribute("data-pursuit-left", "1");
      card.appendChild(line);
    }
    if (p.broke_my_rule) card.appendChild(el(doc, "div", "text-[11px] text-amber-300", "Orion marked this as breaking their own rule."));
    card.appendChild(el(doc, "div", "text-[10px] text-gray-400 break-words", "After " + (ABOUT[p.about] || fold(p.about)) + (p.about_ref ? ": " + fold(p.about_ref) : "") +
      " · open for " + (over ? span((new Date(p.ended_at) - new Date(p.opened_at)) / 1000) : age(p.opened_at, ctx.now)) + " · turn " + p.turn_no +
      (p.want_id ? " · serves " + p.want_id : "") + " · " + p.pursuit_id));
    const keep = ctx.keep(p.pursuit_id);
    if (over && keep.stop) { clear(keep.stop); keep.asking = false; }
    if (keep.said) {
      const said = el(doc, "div", "text-[11px] break-words " + TONE[keep.said[1]], keep.said[0]);
      said.setAttribute("data-pursuit-stop-answer", keep.said[1]);
      said.setAttribute("role", "status");
      card.appendChild(said);
    }
    const bar = el(doc, "div", "flex flex-wrap gap-2");
    bar.appendChild(button(doc, keep.trail ? "Close the trail" : "Open the trail", "", function () { ctx.toggleTrail(p.pursuit_id); }));
    if (!over && !keep.asking) bar.appendChild(button(doc, "Stop…", "border-red-500/50 bg-red-500/10 text-red-200", function () { ctx.askStop(p.pursuit_id); }));
    card.appendChild(bar);
    if (!over && keep.asking) card.appendChild(keep.stop);
    if (keep.trail) card.appendChild(keep.trail);
    return card;
  }

  function mount(doc, fetchFn, clock) {
    const status = doc.getElementById("pursuitsStatus");
    const listEl = doc.getElementById("pursuitsList");
    if (!status || !listEl) return null;
    const now = clock || function () { return Date.now(); };
    const kept = new Map();     // per pursuit: its open trail, its stop form and the last answer. They outlive a redraw
    let body = null;

    const keep = function (id) { if (!kept.has(id)) kept.set(id, { trail: null, stop: null, asking: false, said: null }); return kept.get(id); };
    const url = function (id) { return "/api/pursuits/" + encodeURIComponent(id); };

    function draw() {
      if (!body) return;
      clear(listEl);
      const ctx = { now: now(), startsAlone: !!body.turns_start_by_themselves, keep: keep, toggleTrail: toggleTrail, askStop: askStop };
      [].concat(body.live || [], body.resting || [], body.ended || []).forEach(function (p) { listEl.appendChild(renderPursuit(doc, p, ctx)); });
    }

    async function refresh() {
      try {
        const resp = await fetchFn("/api/pursuits", { headers: { Accept: "application/json" } });
        const got = await resp.json();
        if (!resp.ok || !got || !Array.isArray(got.live)) throw new Error("status " + resp.status);
        body = got;
        status.textContent = statusLine(body);
      } catch (_e) {
        // The cards that are shown stay, and the line says they are old.
        status.textContent = "Could not load Orion's pursuits." + (body ? " What is shown is from the last good read." : "");
        return false;
      }
      // A redraw takes the cursor out of a reason she is typing. Those cards wait.
      if (!Array.from(kept.values()).some(function (k) { return k.asking; })) draw();
      return true;
    }

    async function toggleTrail(id) {
      const k = keep(id);
      if (k.trail) { k.trail = null; draw(); return; }
      const box = k.trail = el(doc, "div", "space-y-2");
      box.appendChild(el(doc, "div", "text-[11px] text-gray-400", "Loading the trail…"));
      draw();
      let shown;
      try {
        const resp = await fetchFn(url(id) + "?whole=true", { headers: { Accept: "application/json" } });
        const got = await resp.json();
        if (!resp.ok || !got || !got.pursuit) throw new Error("status " + resp.status);
        shown = renderTrail(doc, got);
      } catch (_e) {
        shown = el(doc, "div", "text-[11px] text-red-300", "Could not load this trail. That does not mean it is empty.");
      }
      clear(box);
      box.appendChild(shown);
    }

    function askStop(id) {
      const k = keep(id);
      const form = k.stop = el(doc, "div", "space-y-2 rounded border border-red-500/40 p-2");
      form.setAttribute("data-pursuit-stop-form", id);
      const label = el(doc, "label", "block text-[11px] text-gray-200", "Why are you stopping it? Orion reads this on the trail.");
      const note = el(doc, "div", "text-[11px] text-amber-300", "");
      note.setAttribute("role", "status");
      const why = el(doc, "textarea", "mt-1 w-full rounded border border-gray-600 bg-gray-900 p-2 text-sm text-gray-100");
      why.setAttribute("rows", "3");
      why.setAttribute("maxlength", String(REASON_CHARS));
      why.value = "";
      why.addEventListener("input", function () { note.textContent = ""; });
      label.appendChild(why);
      form.appendChild(label);
      form.appendChild(el(doc, "div", "text-[10px] text-gray-400", "What is on the trail stays. A turn that started by itself is cut off. A chat that is working on it is not, but it can add nothing more."));
      const bar = el(doc, "div", "flex gap-2");
      const send = button(doc, "Stop this pursuit", "border-red-500/50 bg-red-600 text-white", async function () {
        const because = String(why.value || "").trim();
        if (!because) { note.textContent = "A stop needs a reason."; if (why.focus) why.focus(); return; }
        send.disabled = back.disabled = true;
        note.textContent = "Sending…";
        k.said = await sendStop(id, because);
        k.asking = false;
        const fresh = await refresh();
        if (!fresh) draw();
      });
      const back = button(doc, "Keep it going", "", function () { k.asking = false; draw(); });
      bar.appendChild(send);
      bar.appendChild(back);
      form.appendChild(note);
      form.appendChild(bar);
      k.asking = true;
      k.said = null;
      draw();
      if (why.focus) why.focus();
    }

    async function sendStop(id, because) {
      const gate = typeof global.AbortController === "function" ? new global.AbortController() : null;
      const timer = gate && global.setTimeout(function () { gate.abort(); }, STOP_WAIT_MS);
      try {
        const resp = await fetchFn(url(id) + "/stop", { method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" },
                                                        body: JSON.stringify({ because: because }), signal: gate ? gate.signal : undefined });
        let got = null;
        try { got = await resp.json(); } catch (_e) { /* no readable answer is an unknown one */ }
        return stopOutcome(resp.ok, resp.status, got);
      } catch (_e) {
        return stopOutcome(false, 0, null);
      } finally {
        if (timer) global.clearTimeout(timer);
      }
    }

    refresh();
    const poll = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(poll); } };
  }

  const api = { fold: fold, span: span, choice: choice, stateLine: stateLine, leftLine: leftLine, statusLine: statusLine, stopOutcome: stopOutcome,
                renderPursuit: renderPursuit, renderTrail: renderTrail, mount: mount };
  global.OrionPursuits = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
