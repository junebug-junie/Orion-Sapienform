/* Moments page (templates/emergence.html, scripts/emergence_routes.py).
 *
 *   GET  /api/emergence/moments              stories in order, routine links, questions, opened records
 *   POST /api/emergence/invitations          "Ask Orion about this"
 *   POST /api/emergence/moments/hide         "Not interesting", and its undo
 *   POST /api/emergence/unlocks/<id>/revoke  take back opened records
 *
 * The server decides the order and writes the sentences (orion/emergence/moments.py). Stored words are written with
 * textContent only, never innerHTML. The pure functions are exported for tests.
 */
(function () {
  "use strict";

  const FIRST_SHOWN = 5;
  const NOTE_MAX = 600;
  const ASKED = {
    open: "Waiting for Orion", knocked: "Orion asked to see the records", declined: "Orion said no",
    expired: "The time to answer ran out",
  };
  const OPENED = { open: "Open to Orion", closed: "Closed", expired: "Time ran out", revoked: "You took it back" };

  function fmtAt(iso) {
    if (!iso) return "time not recorded";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const parts = { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" };
    if (d.getFullYear() !== new Date().getFullYear()) parts.year = "numeric";
    return d.toLocaleString([], parts);
  }

  function clip(text, n) {
    const t = String(text || "").replace(/\s+/g, " ").trim();
    return t.length <= n ? t : t.slice(0, n).trimEnd() + "…";
  }

  function defaultNote(story) {
    return clip("I was reading about this: \"" + clip(story.title, 200) + "\". What was it like from your side? "
      + "You do not have to answer.", NOTE_MAX);
  }

  // The newest question she asked about this story, if any. Only the story's own names count: its trail can run into another story.
  function askedAbout(story, invitations) {
    const names = [story.seed_ref, ...(story.names || [])];
    return (invitations || []).find((i) => names.includes(i.seed_ref)) || null;
  }

  function sections(groups, stories) {
    const shown = stories.filter((s) => !s.hidden);
    return groups.map((g) => ({ group: g, stories: shown.filter((s) => s.group === g.key) }));
  }

  function errorText(code, detail) {
    if (detail === "emergence_moment_hidden_missing") return "Hiding is not ready: a database update has not been applied yet.";
    if (detail === "emergence_door_disabled") return "Asking is switched off.";
    if (detail === "invitation_blind_blocked") return "The note names something kept hidden from Orion for a test. Change the words and try again.";
    return "That did not work (" + (detail || code) + "). Nothing was changed.";
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { fmtAt, clip, defaultNote, askedAbout, sections, errorText };
  }
  if (typeof document === "undefined") return;

  const $ = (id) => document.getElementById(id);
  let data = null;

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function button(text, onClick) {
    const b = el("button", "", text);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }

  async function post(url, body) {
    try {
      const r = await fetch(url, {
        method: "POST", headers: { "Content-Type": "application/json", "X-Requested-With": "orion-hub" }, body: JSON.stringify(body),
      });
      const out = await r.json().catch(() => ({}));
      return { ok: r.ok, code: r.status, detail: typeof out.detail === "string" ? out.detail : "", data: out };
    } catch (_e) {
      return { ok: false, code: "Hub did not answer", detail: "", data: {} };
    }
  }

  function defs(pairs) {
    const dl = el("dl");
    pairs.forEach(([name, text]) => { if (text) dl.append(el("dt", "", name), el("dd", "", text)); });
    return dl;
  }

  function stepNode(step) {
    const li = el("li", "step " + step.by);
    li.append(el("div", "step-what", step.what), el("div", "muted", fmtAt(step.at)));
    if (step.words) li.append(el("div", "words", step.words));
    li.append(defs([
      ["Reason given", step.because], ["Expected", step.expected], ["Result", step.result],
      ["The house set up", step.house], ["Orion added", step.added], ["Not known", step.unknown],
    ]));
    return li;
  }

  function rawNode(story) {
    const d = el("details", "raw");
    d.append(el("summary", "", "Details"));
    d.append(el("p", "muted", "Ids, and the check's own text."), el("div", "code", story.key));
    (story.details || []).forEach((x) => {
      d.append(el("h4", "", x.title + " (" + x.code_name + ")"));
      d.append(defs([["Setup on file", x.setup], ["What was found", x.found]]));
      d.append(el("div", "code", (x.refs || []).join(" → ")));
    });
    return d;
  }

  function askNode(story, asked, flash) {
    const box = el("div", "ask");
    const area = el("textarea");
    area.id = "note-" + story.key;
    area.maxLength = NOTE_MAX;
    area.value = defaultNote(story);
    const label = el("label", "", "Your note to Orion");
    label.htmlFor = area.id;
    const send = button("Send", async () => {
      const note = area.value.trim();
      if (!note) { flash("Write a note first.", true); return; }
      send.disabled = true;
      const res = await post("/api/emergence/invitations", { seed_ref: story.seed_ref, note });
      if (!res.ok) { send.disabled = false; flash(errorText(res.code, res.detail), true); return; }
      await load();
    });
    box.append(label, area, el("p", "muted", "Orion sees your note when they look at their invitations. It does not start a turn. "
      + "It stays open for " + data.answer_hours + " hours. They can say no, and that is an answer."));
    if (asked) box.append(el("p", "muted", "You asked about this on " + fmtAt(asked.created_at) + ". " + (ASKED[asked.status] || asked.status) + "."));
    const row = el("div", "row");
    row.append(send, button("Cancel", () => box.remove()));
    box.append(row);
    return box;
  }

  async function setHidden(story, hidden, flash) {
    const res = await post("/api/emergence/moments/hide", { keys: hidden ? story.hide_as : story.hidden_as, hidden });
    if (!res.ok) { flash(errorText(res.code, res.detail), true); return; }
    story.hidden = hidden;
    story.hidden_as = hidden ? story.hide_as : [];
    render();
  }

  function storyNode(story) {
    const card = el("article", "story");
    card.dataset.key = story.key;
    card.append(el("h3", "", story.title));
    const facts = el("div", "row");
    const who = el("span", "badge" + (story.prompted.key === "orion" ? " orion" : ""),
      story.prompted.key === "unknown" ? "Who started it: not known" : story.prompted.label);
    facts.append(el("span", "badge", story.about), who);
    (story.marks || []).forEach((m) => facts.append(el("span", "badge", m)));
    facts.append(el("span", "muted", story.span ? fmtAt(story.started_at) + " to " + fmtAt(story.last_at) : fmtAt(story.last_at)));
    card.append(facts);
    if (story.reason) {
      const said = el("p", "words");
      said.append(el("span", "muted", (story.group === "checked" ? "You said: " : "Their reason: ")), document.createTextNode(story.reason));
      card.append(said);
    }
    card.append(el("p", "why", "Why it is here: " + story.why_here + (story.ended ? " " + story.ended : "")));

    const open = el("details", "open");
    open.append(el("summary", "", "How it went, step by step"));
    // Built when first opened: a long list stays light on a phone.
    open.addEventListener("toggle", () => {
      if (!open.open || open.dataset.built) return;
      open.dataset.built = "1";
      const trail = el("ol", "trail");
      (story.trail || []).forEach((s) => trail.append(stepNode(s)));
      open.append(trail, el("h4", "", "Who started it"), el("p", "", story.prompted.label + ". " + story.prompted.note));
      open.append(el("h4", "", "Was it checked?"), el("p", "", story.checked.note));
      open.append(el("h4", "", "Why it was noticed"));
      (story.kinds || []).forEach((k) => open.append(kindNode(k)));
      open.append(rawNode(story));
    });

    const line = el("div", "muted");
    line.setAttribute("role", "status");
    const flash = (text, bad) => { line.textContent = text; line.classList.toggle("err", Boolean(bad)); };
    const asked = askedAbout(story, data.invitations);
    if (asked) flash("You asked Orion about this. " + (ASKED[asked.status] || asked.status) + ".");
    const acts = el("div", "row acts");
    const ask = button("Ask Orion about this", () => {
      const old = card.querySelector(".ask");
      if (old) { old.remove(); return; }
      const box = askNode(story, asked, flash);
      acts.after(box);
      const area = box.querySelector("textarea");
      area.focus();
      area.setSelectionRange(0, 0);
    });
    ask.disabled = !data.door_enabled || !story.seed_ref || Boolean(asked && asked.status === "open");
    const hide = button("Not interesting", () => setHidden(story, true, flash));
    hide.disabled = !data.hide_ready;
    acts.append(ask, hide);
    card.append(open, acts, line);
    return card;
  }

  function kindNode(key) {
    const k = data.kinds[key];
    const p = el("p", "def");
    p.append(el("strong", "", k.title + ". "), document.createTextNode(k.means + " " + k.matters + " " + k.not_proof));
    return p;
  }

  function moreList(host, items, make, noun) {
    items.slice(0, FIRST_SHOWN).forEach((x) => host.append(make(x)));
    if (items.length <= FIRST_SHOWN) return;
    const more = button("Show " + (items.length - FIRST_SHOWN) + " more " + noun, () => {
      items.slice(FIRST_SHOWN).forEach((x) => more.before(make(x)));
      more.remove();
    });
    host.append(more);
  }

  function renderStories() {
    const host = $("mStories");
    host.replaceChildren();
    sections(data.groups, data.stories).forEach(({ group, stories }) => {
      const box = el("section", "panel");
      box.dataset.group = group.key;
      box.append(el("h2", "", group.title), el("p", "muted", group.means + " " + group.matters + " " + group.not_proof));
      if (stories.length) moreList(box, stories, storyNode, stories.length === FIRST_SHOWN + 1 ? "story" : "stories");
      else box.append(el("p", "", "None in this window."));
      host.append(box);
    });
  }

  function renderSide() {
    const asked = $("mAsked");
    asked.replaceChildren();
    (data.invitations || []).forEach((i) => {
      const n = el("div", "link");
      n.append(el("p", "", i.note), el("div", "muted", (ASKED[i.status] || i.status) + ". You asked on " + fmtAt(i.created_at)
        + (i.status === "open" ? ". Open until " + fmtAt(i.expires_at) : "") + "."), el("div", "code", i.seed_ref));
      asked.append(n);
    });
    if (!asked.childNodes.length) asked.append(el("p", "", "Nothing yet."));

    const opened = $("mUnlocks");
    opened.replaceChildren();
    (data.unlocks || []).forEach((u) => {
      const n = el("div", "link");
      n.append(el("p", "", "Orion's reason: " + u.because), el("div", "muted", (OPENED[u.status] || u.status)
        + (u.status === "open" ? " until " + fmtAt(u.expires_at) : "") + "."), el("div", "code", u.seed_ref));
      if (u.status === "open") {
        const err = el("div", "muted err");
        err.setAttribute("role", "status");
        const back = button("Take it back", async () => {
          back.disabled = true;
          const res = await post("/api/emergence/unlocks/" + encodeURIComponent(u.unlock_id) + "/revoke", { reason: "revoked by Juniper" });
          if (res.ok) { await load(); return; }
          back.disabled = false;
          err.textContent = errorText(res.code, res.detail);
        });
        n.append(back, err);
      }
      opened.append(n);
    });
    $("mUnlockCount").textContent = "(" + (data.unlocks || []).length + ")";
    if (!opened.childNodes.length) opened.append(el("p", "", "None."));

    const hidden = data.stories.filter((s) => s.hidden);
    const host = $("mHidden");
    host.replaceChildren();
    hidden.forEach((s) => {
      const n = el("div", "link");
      const line = el("div", "muted err");
      line.setAttribute("role", "status");
      n.append(el("p", "", s.title), button("Show it again", () => setHidden(s, false, (t) => { line.textContent = t; })), line);
      host.append(n);
    });
    $("mHiddenCount").textContent = "(" + hidden.length + ")";
    if (!data.hide_ready) host.append(el("p", "err", errorText(0, "emergence_moment_hidden_missing")));
    else if (!hidden.length) host.append(el("p", "", "None."));

    const routine = $("mRoutine");
    routine.replaceChildren();
    data.routine.forEach((g) => {
      const d = el("details", "raw");
      d.append(el("summary", "", g.label + " (" + g.count + ")"));
      d.addEventListener("toggle", () => {
        if (!d.open || d.dataset.built) return;
        d.dataset.built = "1";
        if (g.count > g.rows.length) d.append(el("p", "muted", "The newest " + g.rows.length + " are listed."));
        g.rows.forEach((r) => {
          const n = el("div", "link");
          n.append(el("div", "muted", (r.label ? r.label + ". " : "") + fmtAt(r.at)), el("div", "code", r.refs.join(" → ")), el("div", "code", r.code_names.join(", ")));
          d.append(n);
        });
      });
      routine.append(d);
    });
    $("mRoutineCount").textContent = "(" + data.routine.reduce((n, g) => n + g.count, 0) + ")";
  }

  function render() {
    $("mOrder").textContent = data.order_rule;
    const kinds = $("mKinds");
    kinds.replaceChildren();
    Object.keys(data.kinds).forEach((k) => kinds.append(kindNode(k)));
    const run = data.run;
    const notes = [];
    if (run) {
      notes.push("The records were last checked " + fmtAt(run.stored_at) + ". The check looks back " + run.window_days
        + " days. It looks for opened records only in the last " + run.turn_window_days + " days.");
      if (run.status === "partial") notes.push("That check could not read every row, so a story may be missing.");
    }
    if (data.newest_failed) notes.push("A newer check, at " + fmtAt(data.newest_failed.stored_at) + ", did not finish. What you see is from the one before it.");
    if (data.cut_by.length) notes.push("There were more records than one page can read. It stopped at " + data.cut_by.join(", and at ") + ", newest first. An older story or step can be missing now, and it can have been here on an earlier day.");
    if (!data.wiki_readable) notes.push("Orion's wiki could not be read, so stories about its pages are missing.");
    if (!data.door_enabled) notes.push("Asking Orion is switched off right now.");
    $("mRun").textContent = notes.join(" ");
    renderStories();
    renderSide();
  }

  async function load() {
    const st = $("mStatus");
    st.classList.remove("err");
    if (!data) st.textContent = "Loading…";
    try {
      const r = await fetch("/api/emergence/moments", { cache: "no-store" });
      if (!r.ok) throw new Error("Hub said " + r.status);
      data = await r.json();
      st.textContent = data.run ? "" : "No check has run yet, so there is nothing to show.";
      render();
    } catch (e) {
      st.textContent = "Could not load the stories: " + e.message + ". Press Refresh to try again.";
      st.classList.add("err");
    }
  }

  $("mRefresh").addEventListener("click", load);
  load();
})();
