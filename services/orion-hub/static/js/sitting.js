(function (global) {
  // The sitting: past camera visits, one card at a time, "Is this X?" (templates/sitting.html, scripts/sitting_routes.py).
  // Every answer is saved as it is given, so she can close the page and go on later, on another device too.
  // Names come from the database: textContent only, never innerHTML.

  const THUMB_RE = /^thumb:([0-9a-f]{64})$/;
  const SETTLE_MS = 300; // the second tap of a double tap must not answer the next card, or pick a name
  const KEYS = { y: "right", n: "wrong", t: "unsure", u: "undo" };
  const PROBLEMS = {
    ask_schema_missing: "This page has no place to keep your answers yet: its database tables have not been added. Nothing was lost.",
    sitting_no_access: "The Hub is not allowed to read or write these answers yet. Its database permission is missing. Nothing was lost.",
    ask_store_unavailable: "The database did not answer. Please try again in a moment.",
    postgres_pool_unavailable: "The Hub has no database connection right now. Please try again in a moment.",
    sitting_not_finished: "One of your answers was taken back on another device. Go on to answer that card again.",
    nothing_to_check: "There is nothing to check right now.",
    that_is_who_orion_said: "That is the name on the card. If it is them, go back and press Yes.",
    name_empty: "Please type a name first.",
    name_too_long: "That name is too long.",
    person_not_known: "That person is no longer in the list. Please reload the page.",
    sitting_not_found: "These cards are gone. Please reload the page.",
  };

  function thumbUrl(ref) {
    const m = THUMB_RE.exec(String(ref || ""));
    return m ? "/api/vision/crop-thumbs/" + m[1] : "";
  }

  function visits(n) { return n + (n === 1 ? " visit" : " visits"); }

  function problem(detail) {
    return PROBLEMS[detail] || "That did not work. Please try again.";
  }

  function introText(state) {
    if (state.open) {
      return "You have checked " + state.open.answered + " of " + visits(state.open.total) + ". You can go on where you stopped.";
    }
    if (!state.ready) return "There is nothing to check right now. Orion has not put a name to a visit you have not checked yet.";
    const few = state.named_visits < state.goal
      ? " That is fewer than planned: the new way of telling people apart has named only " + visits(state.named_visits) +
        " so far, and " + state.goal + " are needed. You can check these now and the rest another day."
      : "";
    return "There " + (state.ready === 1 ? "is " : "are ") + visits(state.ready) + " to check." + few;
  }

  function answeredKeys(cards) {
    return cards.map(function (c) { return c.answered ? 1 : 0; }).join("");
  }

  function nextCard(cards) {
    return cards.findIndex(function (c) { return !c.answered; });
  }

  // The names to choose from after "No": everyone but the one Orion said.
  function otherPeople(people, said) {
    const name = String(said || "").trim().toLowerCase();
    return (people || []).filter(function (p) { return String(p.name || "").trim().toLowerCase() !== name; });
  }

  function countLine(r) {
    return r.right + " right, " + r.wrong + " wrong, " + r.unsure + " can't tell";
  }

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function mount(doc, fetchFn) {
    const root = doc.getElementById("sittingRoot");
    let cards = [], people = [], sitting = null, at = -1, picking = false, busy = false, done = false, shownAt = 0, error = null;

    function button(cls, text, onClick, action) {
      const b = el(doc, "button", cls, text);
      b.type = "button";
      if (action) b.setAttribute("data-action", action);
      b.addEventListener("click", onClick);
      return b;
    }

    function show() {
      while (root.firstChild) root.removeChild(root.firstChild);
      for (let i = 0; i < arguments.length; i++) if (arguments[i]) root.appendChild(arguments[i]);
      global.scrollTo(0, 0);
    }

    function say(text) {
      if (error) error.textContent = text;
    }

    async function call(url, body) {
      let resp, data = null;
      try {
        resp = await fetchFn(url, body === undefined ? {} : {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
        });
        data = await resp.json();
      } catch (_e) {
        throw new Error("The Hub did not answer. Check the connection and try again.");
      }
      if (!resp.ok || !data || !data.ok) {
        const e = new Error(problem(data && data.detail));
        e.detail = data && data.detail;
        throw e;
      }
      return data;
    }

    // One request at a time: buttons and keys do nothing while an answer is being saved.
    async function run(work) {
      if (busy) return;
      busy = true;
      say("");
      const buttons = Array.from(root.querySelectorAll("button")).filter(function (b) { return !b.disabled; });
      buttons.forEach(function (b) { b.disabled = true; });
      try {
        await work();
      } catch (e) {
        say(e.message);
      } finally {
        buttons.forEach(function (b) { b.disabled = false; });
        busy = false;
      }
    }

    function errorLine() {
      error = el(doc, "p", "error");
      error.setAttribute("role", "alert");
      return error;
    }

    // ---- start ----
    async function intro() {
      at = -1;
      let state;
      try {
        state = await call("/api/sitting");
      } catch (e) {
        show(el(doc, "h1", "", "Who was it?"), errorLine(), button("wide", "Try again", intro, "retry"));
        say(e.message);
        return;
      }
      const canStart = state.open || state.ready;
      show(
        el(doc, "h1", "", "Who was it?"),
        el(doc, "p", "", "This checks if Orion recognizes people correctly. You see some pictures from one visit and the name Orion would have said. Say if it is right."),
        el(doc, "p", "", "Nothing Orion hears changes until a camera has passed. If Orion already used a wrong name, they are told that it was wrong."),
        el(doc, "p", "", "Some cards check the way Orion does it today, by the body, and do not help a camera pass. Which ones is not shown, so that it cannot sway you. At the end you see how both ways did."),
        el(doc, "p", "", introText(state)),
        el(doc, "p", "quiet", "“Can't tell” is a good answer too. Every answer is saved at once, so you can stop at any time and go on later, on your phone as well."),
        errorLine(),
        canStart ? button("wide yes", state.open ? "Go on" : "Start", function () {
          run(function () { return start(state.open && state.open.sitting_id); });
        }, "start") : null,
        !state.open && state.last_sitting ? button("wide", "How it went last time", function () {
          run(function () { return result(state.last_sitting); });
        }, "last") : null,
        el(doc, "p", "quiet", "On a keyboard: Y yes, N no, T can't tell, U undo.")
      );
    }

    // With an id: the cards of that sitting as the server has them, even if it was finished elsewhere. Only without one can this
    // make a new sitting.
    function load(id) {
      return call("/api/sitting/start", id ? { sitting_id: id } : {});
    }

    function take(s) {
      sitting = s;
      cards = s.cards;
      people = s.people;
      done = false;
    }

    async function start(id) {
      take(await load(id));
      await next();
    }

    // Back on this page: she may have answered or undone cards on another device meanwhile.
    function catchUp() {
      if (busy || picking || !sitting || done) return;
      return run(async function () {
        const s = await load(sitting.sitting_id);
        if (at >= 0 && answeredKeys(s.cards) === answeredKeys(cards)) return;
        take(s);
        await next();
      });
    }

    async function next() {
      picking = false;
      at = nextCard(cards);
      if (at < 0) return result(sitting.sitting_id);
      card();
    }

    // ---- one card ----
    function pictures(c) {
      const box = el(doc, "div", "pictures");
      function gone() {
        if (box.querySelector("img")) return;
        box.appendChild(el(doc, "p", "quiet", "The pictures of this visit are gone. “Can't tell” is right here."));
      }
      c.pictures.forEach(function (ref, i) {
        const url = thumbUrl(ref);
        if (!url) return;
        const img = el(doc, "img");
        img.alt = "Picture " + (i + 1) + " of this visit";
        img.addEventListener("error", function () { img.remove(); gone(); });
        img.src = url;
        box.appendChild(img);
      });
      gone();
      return box;
    }

    function head() {
      const top = el(doc, "div", "top");
      const text = el(doc, "span", "", (sitting.answered + 1) + " of " + sitting.total);
      text.id = "sittingCount";
      top.appendChild(text);
      const undo = button("", "Undo", function () { act("undo"); }, "undo");
      undo.disabled = !sitting.last_answered;
      top.appendChild(undo);
      const bar = el(doc, "div", "bar"); // a <progress> at 0 reads as full in Firefox's dark theme
      const done = el(doc, "div");
      done.style.width = (100 * sitting.answered / sitting.total) + "%";
      bar.appendChild(done);
      const wrap = el(doc, "div");
      wrap.appendChild(top);
      wrap.appendChild(bar);
      return wrap;
    }

    function card() {
      shownAt = Date.now();
      const c = cards[at];
      const box = el(doc, "section", "card");
      box.setAttribute("data-check-id", c.check_id);
      box.appendChild(pictures(c));
      const q = el(doc, "p", "question", picking ? "Who was it?" : "Is this " + c.name + "?");
      q.tabIndex = -1;
      box.appendChild(q);
      box.appendChild(el(doc, "p", "quiet", c.camera + ", " + c.when));
      show(head(), box, errorLine(), picking ? picker(c) : answers());
      q.focus({ preventScroll: true });
      const later = cards.slice(at + 1).find(function (x) { return !x.answered; });
      if (later) later.pictures.forEach(function (ref) { if (thumbUrl(ref)) new global.Image().src = thumbUrl(ref); });
    }

    function answers() {
      const row = el(doc, "div", "answers");
      row.appendChild(button("yes", "Yes", function () { act("right"); }, "right"));
      row.appendChild(button("no", "No", function () { act("wrong"); }, "wrong"));
      row.appendChild(button("", "Can't tell", function () { act("unsure"); }, "unsure"));
      return row;
    }

    function picker(c) {
      const box = el(doc, "div");
      const names = el(doc, "div", "names");
      otherPeople(people, c.name).forEach(function (p) {
        names.appendChild(button("", p.name, function () { answer("wrong", { kind: "known", person_id: p.person_id }); }, "person"));
      });
      box.appendChild(names);
      const form = el(doc, "form", "typed");
      const input = el(doc, "input");
      input.type = "text";
      input.maxLength = 120;
      input.autocomplete = "off";
      input.placeholder = "Someone I know who isn't listed";
      input.setAttribute("aria-label", "Someone I know who isn't listed");
      form.appendChild(input);
      const save = el(doc, "button", "", "Save");
      save.type = "submit";
      form.appendChild(save);
      form.addEventListener("submit", function (e) {
        e.preventDefault();
        if (!input.value.trim()) return say(PROBLEMS.name_empty);
        answer("wrong", { kind: "other", name: input.value });
      });
      box.appendChild(form);
      box.appendChild(el(doc, "p", "quiet", "A name you type here is added to your people list, and Orion may be told it was them. Type only the name, every word with a capital. Anything else, like “mail carrier”, stays with your answer: Orion is told only that it was not " + c.name + "."));
      box.appendChild(button("wide", "I don't know them", function () { answer("wrong", { kind: "stranger" }); }, "stranger"));
      box.appendChild(button("wide", "Back", function () { picking = false; card(); }, "back"));
      return box;
    }

    function act(action) {
      if (busy) return;
      if (action === "undo") return undo();
      if (at < 0 || picking || tooSoon()) return;
      if (action === "wrong") {
        picking = true;
        return card();
      }
      return answer(action, null);
    }

    function tooSoon() { return Date.now() - shownAt < SETTLE_MS; }

    function answer(verdict, who) {
      if (tooSoon()) return;
      const c = cards[at];
      return run(async function () {
        const got = await call("/api/sitting/checks/" + encodeURIComponent(c.check_id) + "/answer", { verdict: verdict, who: who });
        c.answered = true;
        people = got.people || people;      // a name she just typed is a button from now on
        Object.assign(sitting, { answered: got.answered, total: got.total, last_answered: c.check_id });
        const stale = cards.some(function (x) { return x.answered !== got.answered_ids.includes(x.check_id); });
        if (stale) take(await load(sitting.sitting_id));   // cards were answered or undone on another device
        await next();
      });
    }

    // One step: the last answer is taken back and its card comes up again. The one before it stays.
    function undo() {
      const id = sitting && sitting.last_answered;
      if (!id) return;
      return run(async function () {
        await call("/api/sitting/checks/" + encodeURIComponent(id) + "/undo", {});
        done = false;       // a card is open again, also when the next line fails
        take(await load(sitting.sitting_id));   // ours can be old: this page may have ended on answers from another device
        sitting.last_answered = null;
        picking = false;
        at = cards.findIndex(function (c) { return c.check_id === id && !c.answered; });
        if (at < 0) return next();
        card();
      });
    }

    // ---- the end ----
    async function result(sittingId) {
      at = -1;      // no card is shown from here on, so a key must not answer one
      let r;
      try {
        r = await call("/api/sitting/" + encodeURIComponent(sittingId) + "/result");
      } catch (e) {
        if (e.detail === "sitting_not_finished") {
          show(el(doc, "h1", "", "One card is open again."), errorLine(),
            button("wide yes", "Go on", function () { run(function () { return start(sittingId); }); }, "start"));
          say(e.message);
          return;
        }
        show(el(doc, "h1", "", "All your answers are saved."), errorLine(),
          button("wide", "Show how it went", function () { run(function () { return result(sittingId); }); }, "retry"));
        say(e.message);
        return;
      }
      done = true;
      if (sitting) sitting.last_answered = r.last_answered;
      const parts = [el(doc, "h1", "", "Done. Thank you."), el(doc, "p", "", "You checked " + visits(r.total) + ".")];
      if (r.cameras.length) {
        parts.push(el(doc, "h2", "", "The new way of recognizing people"));
        r.cameras.forEach(function (c) {
          const box = el(doc, "section", "card");
          box.setAttribute("data-camera", c.camera);
          box.appendChild(el(doc, "p", "passed", c.camera + " (" + c.clue.toLowerCase() + "): " + (c.passed ? "passed" : "not yet")));
          box.appendChild(el(doc, "p", "", "This time: " + countLine(c) + "."));
          box.appendChild(el(doc, "p", "quiet", c.passed
            ? "From now on Orion may say names of new visits at this camera."
            : "Orion hears no names from it at this camera. Counting every sitting: " + c.why + "."));
          parts.push(box);
        });
      }
      if (r.today.length) {
        parts.push(el(doc, "h2", "", "How Orion does it today, by the body alone"));
        r.today.forEach(function (c) {
          parts.push(el(doc, "p", "", c.camera + ": " + countLine(c) + "."));
        });
        parts.push(el(doc, "p", "quiet", "This one already gives Orion names. Your answers here change nothing by themselves."));
      }
      parts.push(errorLine());
      if (sitting && sitting.last_answered) parts.push(button("wide", "Undo my last answer", undo, "undo"));
      const home = el(doc, "a", "", "Back to the Hub");
      home.href = "/";
      parts.push(home);
      show.apply(null, parts);
    }

    doc.addEventListener("visibilitychange", function () {
      if (doc.visibilityState === "visible") catchUp();
    });

    doc.addEventListener("keydown", function (e) {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName || "")) return;
      if (e.key === "Escape" && picking && !busy) {
        picking = false;
        return card();
      }
      const action = KEYS[String(e.key).toLowerCase()];
      if (action) act(action);
    });

    return intro();
  }

  const api = { thumbUrl: thumbUrl, problem: problem, introText: introText, nextCard: nextCard, otherPeople: otherPeople,
                countLine: countLine, mount: mount };
  global.OrionSitting = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined") mount(document, global.fetch.bind(global));
})(typeof window !== "undefined" ? window : globalThis);
