(function (global) {
  // "Orion's projects" card. One card per project from GET /api/projects (scripts/projects_routes.py):
  // what is happening now, the plan's next step, the newest review, and the closed steps. Opening a step
  // loads what Orion did in it from GET /api/projects/runs/<run_id>. Read-only: no controls.
  //
  // Everything is rendered with textContent, never innerHTML: titles, notes, plans, commit subjects and
  // tool output are text Orion (or a tool) wrote.

  const POLL_MS = 60000;
  const VERDICTS = { on_purpose: "still on purpose", drifted: "drifted from its purpose", stop: "stop" };
  const STATE_CLASS = { running: "text-emerald-300", finishing: "text-emerald-300", stuck: "text-amber-300",
                        retrying: "text-amber-300", held_up: "text-amber-300", unknown: "text-amber-300" };
  const WHAT = { said: "Orion wrote", answer: "Tool answered", told: "Orion was told", end: "Turn ended", tool: "Tool" };
  const NOTE_TEXT = {
    orion_project_step_unavailable: "The project steps table is not set up, so steps are not shown.",
    durable_runs_unavailable: "The run tables could not be read, so this card cannot say whether a step is running.",
    open_run_without_project: "A project step is open, but it matches no project listed here.",
    orion_turn_step_unavailable: "The table of recorded turn steps is not set up.",
    harness_turn_trace_unavailable: "The table of closing replies is not set up.",
  };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function when(iso) {
    if (!iso) return "?";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return "?";
    return d.toISOString().slice(0, 16).replace("T", " ") + " UTC";
  }

  function count(n, one, many) { return n + " " + (n === 1 ? one : many); }

  function statusLine(body) {
    const projects = (body && body.projects) || [];
    const notes = (body && body.notes) || [];
    if (notes.indexOf("orion_project_unavailable") >= 0) return "The projects table is not set up yet.";
    if (!projects.length) return "Orion has not opened a project yet.";
    const active = projects.filter(function (p) { return p.status === "active"; });
    const ended = projects.length - active.length;
    const states = active.map(function (p) { return (p.state || {}).code; });
    const has = function (code) { return states.indexOf(code) >= 0; };
    return count(active.length, "active project", "active projects") + (ended ? ", " + ended + " ended" : "") + "." +
      (has("running") ? " A step is running now." : "") + (has("stuck") ? " Something is stuck." : "") +
      (has("unknown") || notes.length ? " Some of it could not be read." : "") +
      (body.shown_cap && projects.length >= body.shown_cap ? " (newest " + body.shown_cap + " shown)" : "");
  }

  function countsLine(p) {
    if (typeof p.step_count !== "number") return "Steps could not be read.";
    if (!p.step_count) return "No step closed yet.";
    return count(p.step_count, "step", "steps") + " closed, " + p.produced_count + " made something.";
  }

  function madeLine(s) {
    if (!s.produced) return "Made nothing that lasted" + (s.note ? ": " + s.note : ".");
    const what = s.commit_subject ? "“" + s.commit_subject + "”" : (s.note || "a commit");
    return "Made: " + what + (s.commit ? " (" + String(s.commit).slice(0, 10) + ")" : "");
  }

  function planLine(plan) {
    if (!plan) return "";
    if (plan.status === "missing" || plan.status === "empty") return "Next step: no plan yet.";
    if (plan.status !== "ok" && plan.status !== "too_long") return "Next step: PLAN.md is there, but it could not be read.";
    if (plan.next_step) return "Next step, from Orion's plan" + (plan.changed_at ? " (last changed " + when(plan.changed_at) + ")" : "") + ": " + plan.next_step;
    return "Next step: the plan has no “next step” part" +
      (plan.status === "too_long" ? " in the part read here (it is too long to show whole)." : ".");
  }

  function reviewLine(r) {
    return "Newest review (" + when(r.at) + "): " + (VERDICTS[r.verdict] || r.verdict) +
      ". Orion's own judgement, not checked." + (r.quote ? " They compared with: “" + r.quote + "”" : "");
  }

  function endedLine(p) {
    const r = p.review;
    return "Closed on " + when(p.closed_at) + " after " +
      (typeof p.step_count === "number" ? count(p.step_count, "step", "steps") + ", " + p.produced_count + " made something"
                                        : "an unknown number of steps") +
      ". " + (r && r.verdict === "stop" ? "Orion's last review said stop." : "No reason for closing is recorded.");
  }

  function filesLine(s) {
    if (!s.produced) return "";
    if (!s.files) return "Files changed: could not be read.";
    const more = (s.files_total || 0) - s.files.length;
    return "Files and folders changed (top level): " + (s.files.length ? s.files.join(", ") : "none") +
      (more > 0 ? ", and " + more + " more" : "");
  }

  function planUpdatedLine(s) {
    if (s.plan_updated === true) return "The plan was updated.";
    if (s.plan_updated === false) return "The plan was not updated.";
    return "Whether the plan was updated is not recorded.";
  }

  function stepReviewLine(s) {
    if (s.review_verdict) return "Review: " + (VERDICTS[s.review_verdict] || s.review_verdict) + ". Orion's own judgement, not checked.";
    if (s.review_refused) return "Review not recorded: " + s.review_refused;
    return "";
  }

  // The turn behind one run: each try, its recorded steps in order, and Orion's closing reply.
  // scroll (optional) keeps how far she had scrolled each list of steps, by turn id, across redraws.
  function renderTurn(doc, box, body, scroll) {
    while (box.firstChild) box.removeChild(box.firstChild);
    const add = function (parent, cls, text) { const n = el(doc, "div", cls, text); parent.appendChild(n); return n; };
    (body.notes || []).forEach(function (n) { add(box, "text-amber-300", NOTE_TEXT[n] || n); });
    const turns = body.turns || [];
    if (!turns.length) {
      if (!(body.notes || []).length) add(box, "text-gray-400", body.running ? "The step has not started yet." : "What Orion did in this step was not recorded under its id.");
      return;
    }
    if (body.more_turns) add(box, "text-gray-500", "Only the newest " + body.turns_cap + " tries are shown.");
    turns.forEach(function (t, i) {
      const part = add(box, "space-y-1");
      part.setAttribute("data-turn-id", String(t.turn_id || ""));
      add(part, "text-gray-400", (turns.length > 1 ? "Try " + (turns.length - i) + " of those shown, started " : "Started ") + when(t.started_at) + ".");
      if (t.reply) {
        add(part, "text-gray-300 font-semibold", "Orion's closing reply, " + when(t.reply.at));
        add(part, "text-gray-200 whitespace-pre-wrap break-words border-l-2 border-gray-600 pl-2", t.reply.text);
        if (t.reply.chars > t.reply.text.length) add(part, "text-gray-500", "The first " + t.reply.text.length + " of " + t.reply.chars + " characters.");
      } else {
        add(part, "text-gray-400", body.running && i === 0 ? "No closing reply yet: the step has not ended." : "No closing reply is stored for this try.");
      }
      if (t.recorded === null || t.recorded === undefined) return;
      if (!t.recorded) { add(part, "text-gray-400", body.running && i === 0 ? "No step is recorded yet." : "No step of this turn was recorded."); return; }
      const steps = t.steps || [];
      const cut = (t.readable || 0) - steps.length;
      add(part, "text-gray-400", "What they did: " + steps.length + " of " + t.recorded + " recorded steps" + (body.running && i === 0 ? " so far" : "") + ". " +
        (t.recorded - t.readable) + " are not shown: start-up and progress marks, and messages stored without their words." + (cut > 0 ? " The earliest " + cut + " are left out." : ""));
      const list = el(doc, "ol", "space-y-1 max-h-96 overflow-y-auto pr-1");
      list.setAttribute("data-turn-list", "1");
      steps.forEach(function (s) {
        const li = el(doc, "li", "break-words " + (s.what === "answer" ? "pl-4 text-gray-400" : "text-gray-200"));
        li.setAttribute("data-turn-step", String(s.index));
        li.appendChild(el(doc, "span", "text-gray-500", String(s.at || "").slice(11, 19) + " UTC " + (WHAT[s.what] || "") +
          (s.error ? " with an error" : "") + (s.chars ? " (" + s.chars + " characters)" : "") + ": "));
        li.appendChild(el(doc, "span", "whitespace-pre-wrap", s.text));
        list.appendChild(li);
      });
      part.appendChild(list);
      if (scroll) {
        scroll.lists[t.turn_id] = list;
        list.addEventListener("scroll", function () { scroll.tops[t.turn_id] = list.scrollTop; });
      }
      add(part, "text-gray-500", "The record keeps only the start of each command and answer.");
    });
  }

  // ui: {isOpen(key), setOpen(key, bool), loadTurn(runId, box, live)}; survives a refresh of the list.
  function fold(doc, ui, key, cls, summary, onOpen) {
    const d = el(doc, "details", cls);
    d.setAttribute("data-key", key);
    d.appendChild(summary);
    const body = el(doc, "div", "mt-1 space-y-1 pl-3");
    d.appendChild(body);
    let loaded = false;
    const open = function () { if (!loaded) { loaded = true; if (onOpen) onOpen(body); } };
    if (ui.isOpen(key)) { d.open = true; open(); }
    d.addEventListener("toggle", function () { ui.setOpen(key, d.open); if (d.open) open(); });
    return { node: d, body: body };
  }

  function renderStep(doc, ui, s) {
    const sum = el(doc, "summary", "cursor-pointer text-gray-200 break-words", when(s.closed_at) + " · " + madeLine(s));
    const f = fold(doc, ui, "step:" + s.step_id, "rounded border border-gray-700 p-2", sum, function (body) {
      [s.note && s.produced ? "Note: " + s.note : "", filesLine(s), planUpdatedLine(s), stepReviewLine(s)].forEach(function (line) {
        if (line) body.appendChild(el(doc, "div", "text-gray-400 break-words", line));
      });
      const turn = el(doc, "div", "space-y-2");
      turn.setAttribute("data-turn", "1");
      body.appendChild(turn);
      if (s.turn_link === "linked") ui.loadTurn(s.run_id, turn, false);
      else turn.textContent = s.turn_link === "none" ? "What Orion did in this step was not recorded under its id."
                                                     : "What Orion did in this step could not be looked up now.";
    });
    return f.node;
  }

  function renderRun(doc, ui, r) {
    const text = r.ended ? "Ended without a recorded step: " + r.ended + " at " + when(r.ended_at) + (r.error ? " (" + r.error + ")" : "")
                         : (r.state === "running" ? "Running since " + when(r.started_at) + ": what Orion has done so far"
                            : "Not finished. Taken on at " + when(r.taken_at) + (r.started_at ? ", last started at " + when(r.started_at) : ", not started yet"));
    const sum = el(doc, "summary", "cursor-pointer break-words " + (r.ended ? "text-amber-300" : "text-emerald-300"), text);
    return fold(doc, ui, "run:" + r.run_id, "rounded border border-gray-700 p-2", sum, function (body) { ui.loadTurn(r.run_id, body, !r.ended); }).node;
  }

  function renderProject(doc, ui, p) {
    const active = p.status === "active";
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-1 text-[11px] text-gray-300" + (active ? "" : " opacity-70"));
    card.setAttribute("data-project-id", String(p.project_id || ""));
    card.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100 break-words", p.title || p.project_id));
    const line = function (text, cls, mark) {
      if (!text) return;
      const n = el(doc, "div", "break-words " + (cls || ""), text);
      if (mark) n.setAttribute(mark, "1");
      card.appendChild(n);
    };
    const state = p.state || {};
    if (active) line("Now: " + (state.text || "unknown"), STATE_CLASS[state.code] || "text-sky-300", "data-state");
    else line(endedLine(p), "text-gray-300", "data-state");
    line("Why: " + (p.why || "no reason was recorded"));
    line("Opened " + when(p.opened_at) + ". " + (active ? countsLine(p) : ""), "text-gray-400");
    if (p.opened_in_turn === false) line("No turn of Orion's is recorded as opening this project, so it may be a test.", "text-amber-300");
    const steps = p.steps || [];
    if (active) {
      if (steps.length) line("Last step, " + when(steps[0].closed_at) + ". " + madeLine(steps[0]));
      line(planLine(p.plan), "whitespace-pre-wrap", "data-next-step");
    }
    if (p.review) line(reviewLine(p.review));
    if (p.plan && p.plan.text) {
      card.appendChild(fold(doc, ui, "plan:" + p.project_id, "", el(doc, "summary", "cursor-pointer text-gray-400", "Read the plan"), function (body) {
        body.appendChild(el(doc, "div", "whitespace-pre-wrap break-words text-gray-300", p.plan.text));
        if (p.plan.status === "too_long") body.appendChild(el(doc, "div", "text-gray-500", "Only its start is shown."));
      }).node);
    }
    const tries = p.unclosed_runs || [];
    if (p.open_run || tries.length || steps.length) {
      const total = typeof p.step_count === "number" ? p.step_count : steps.length;
      const label = "Every step, newest first (" + total + ")" + (total > steps.length ? ", newest " + steps.length + " shown" : "");
      card.appendChild(fold(doc, ui, "project:" + p.project_id, "", el(doc, "summary", "cursor-pointer text-gray-400", label), function (body) {
        if (p.open_run) body.appendChild(renderRun(doc, ui, p.open_run));
        // One timeline: closed steps and the tries that never became one.
        steps.map(function (s) { return [s.closed_at, renderStep, s]; })
          .concat(tries.map(function (r) { return [r.ended_at, renderRun, r]; }))
          .sort(function (a, b) { return Date.parse(b[0] || 0) - Date.parse(a[0] || 0); })
          .forEach(function (x) { body.appendChild(x[1](doc, ui, x[2])); });
        if (p.unclosed_known === false) body.appendChild(el(doc, "div", "text-gray-500", "Tries that ended without a step are not listed here: not all steps or runs could be read."));
      }).node);
    }
    card.appendChild(el(doc, "div", "text-[10px] text-gray-500", String(p.project_id || "")));
    return card;
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("projectsStatus");
    const listEl = doc.getElementById("projectsList");
    if (!status || !listEl) return null;
    const openKeys = {};
    const turns = {}; // run_id -> the last body read; a refresh redraws from it at once
    const scroll = { tops: {}, lists: {} };
    let lastOk = "";

    function drawTurn(box, body) {
      renderTurn(doc, box, body, scroll);
      keepScroll();
    }

    // Only a node that is on the page can be scrolled, so this also runs after a whole refresh.
    function keepScroll() {
      Object.keys(scroll.lists).forEach(function (id) { if (scroll.tops[id]) scroll.lists[id].scrollTop = scroll.tops[id]; });
    }

    async function getJson(url) {
      const resp = await fetchFn(url, { headers: { Accept: "application/json" } });
      const body = await resp.json();
      if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
      return body;
    }

    const ui = {
      isOpen: function (key) { return !!openKeys[key]; },
      setOpen: function (key, open) { openKeys[key] = open; },
      loadTurn: async function (runId, box, live) {
        const had = turns[runId];
        if (had) drawTurn(box, had); else box.textContent = "Loading…";
        // An ended turn does not change once its reply is stored and nothing failed to read.
        const whole = had && !had.running && !(had.notes || []).length && (had.turns || []).length && had.turns[0].reply;
        if (whole && !live) return;
        try {
          turns[runId] = await getJson("/api/projects/runs/" + encodeURIComponent(runId));
          drawTurn(box, turns[runId]);
        } catch (_e) {
          if (!had) box.textContent = "Could not load what Orion did in this step.";
          else box.appendChild(el(doc, "div", "text-amber-300", "Could not load newer steps."));
        }
      },
    };

    let asked = 0;
    async function refresh() {
      const mine = ++asked;
      let body;
      try {
        body = await getJson("/api/projects");
        if (mine !== asked) return; // a newer refresh is out; its answer wins
      } catch (_e) {
        if (mine !== asked) return;
        status.textContent = "Could not load Orion's projects." + (lastOk ? " Shown: as read at " + when(lastOk) + "." : "");
        return;
      }
      lastOk = body.generated_at || "";
      const top = listEl.scrollTop;
      status.textContent = statusLine(body);
      while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
      (body.notes || []).forEach(function (n) { if (NOTE_TEXT[n]) listEl.appendChild(el(doc, "div", "text-[11px] text-amber-300", NOTE_TEXT[n])); });
      const projects = body.projects || [];
      projects.filter(function (p) { return p.status === "active"; }).forEach(function (p) { listEl.appendChild(renderProject(doc, ui, p)); });
      const ended = projects.filter(function (p) { return p.status !== "active"; });
      if (ended.length) {
        const f = fold(doc, ui, "ended", "", el(doc, "summary", "cursor-pointer text-[11px] text-gray-400", "Ended projects (" + ended.length + ")"), function (box) {
          ended.forEach(function (p) { box.appendChild(renderProject(doc, ui, p)); });
        });
        listEl.appendChild(f.node);
      }
      listEl.scrollTop = top;
      keepScroll();
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { when: when, statusLine: statusLine, planLine: planLine, madeLine: madeLine, endedLine: endedLine,
                filesLine: filesLine, renderTurn: renderTurn, renderProject: renderProject, mount: mount };
  global.OrionProjects = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
