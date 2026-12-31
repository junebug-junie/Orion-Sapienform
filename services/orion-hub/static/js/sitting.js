(function (global) {
  // The sitting: past camera visits, one card at a time, "Is this X?" (scripts/sitting_routes.py). It lives in the Hub home's
  // "Who was it?" pop-up (templates/index.html, #hubPopSitting); templates/sitting.html is the same thing on a page of its own.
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
    picture_not_on_this_card: "The pictures of this card have changed. Please reload the page.",
    every_picture_needs_an_answer: "The pictures of this card have changed. Please reload the page.",
    already_answered: "That card already has an answer, from another device or an earlier tap. It stays, and nothing was changed.",
    card_is_open_again: "That card was opened again on another device, so it counts as not answered yet. Please answer it here.",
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
    const who = state.who ? "up to " + visits(state.who) + " no camera could put a name to. Those cards ask who it is." : "";
    if (!state.ready && who) return "There is no name to check right now, but there " + (state.who === 1 ? "is " : "are ") + who;
    if (!state.ready) return "There is nothing to check right now. Orion has not put a name to a visit you have not checked yet.";
    const few = gateLine(state.gate) ? " " + gateLine(state.gate) : state.named_visits < state.goal
      ? " That is fewer than planned: the new way of telling people apart has named only " + visits(state.named_visits) +
        " so far, and " + state.goal + " are needed. You can check these now and the rest another day."
      : "";
    return "There " + (state.ready === 1 ? "is " : "are ") + visits(state.ready) + " to check." + few + (who ? " After them come " + who : "");
  }

  // Whether a camera may say a name yet, so that "0 to check" does not read as done.
  function gateLine(g) {
    if (!g || g.passed) return "";
    const so = "No camera may tell Orion a name from a face yet. " + g.clue + ": " + g.checked + " of " + g.needed + " checks count, " + g.wrong + " of them wrong";
    return g.wrong > g.allowed
      ? so + ". At most " + g.allowed + " may be, so more checks alone cannot change that."
      : so + " (at most " + g.allowed + " may be)." + tooFew(g);
  }

  // When the visits there are cannot reach the count, she should know before she starts.
  function tooFew(g) {
    if (g.could === undefined || (g.could >= g.needed && g.could_people >= g.people_needed)) return "";
    return " The visits there are now can bring that to " + g.could + " at most, with " + g.could_people + " of the " + g.people_needed + " people needed.";
  }

  // The line on the Hub's card. Its first number is the tile's number (hub-home.js), so it is what is left to check.
  function statusLine(state) {
    const gate = gateLine(state.gate) ? " " + gateLine(state.gate) : "";
    if (state.open) {
      return (state.open.total - state.open.answered) + " left to check. You have done " + state.open.answered + " of " + state.open.total + "." + gate;
    }
    const who = state.who || 0;
    if (state.ready) return state.ready + " to check" + (who ? ", and up to " + who + " with no name yet." : ".") + gate;
    if (who) return who + " at most, all with no name yet." + gate;
    return "0 to check. " + (state.last_looked ? "Orion last worked out who was on camera on " + state.last_looked + "." : "Orion has not worked out who was on camera yet.") + gate;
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

  function whoLine(w) {
    return "you named " + w.named + ", " + w.stranger + " you don't know, " + w.mixed + " with more than one person, " + w.unsure + " can't tell";
  }

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  // ``pop``: the Hub pop-up it is in, or nothing on its own page. Closed, it answers to no key and asks the server nothing.
  // ``savedClosed``: called when something she pressed before closing is through.
  function mount(doc, fetchFn, pop, savedClosed) {
    const root = doc.getElementById("sittingRoot");
    const panel = pop && pop.querySelector(".hub-pop__panel");
    function shown() { return !pop || !pop.hidden; }
    let cards = [], people = [], sitting = null, at = -1, busy = false, done = false, shownAt = 0, error = null;
    let picking = "";       // "": the card itself, "who": who it was instead, "each": one picture after the other
    let each = null;        // while picking "each": {pictures, answers, at}
    let again = null;       // {ids, at}: looking again at cards of a finished sitting. The server keeps what they counted as.
    let ran = false;        // she went through the sitting on this page, so its last answer may be undone here
    let openedAt = 0;       // when the pop-up was last opened: a second tap must not hit Undo either
    let drawn = 0;          // counts what was shown, so a start page that comes late does not cover a card
    let missed = "";        // what went wrong after she closed the pop-up: said when she opens it again
    let lastAgain = null;   // the last card she answered that way: undo on the end page shows it again, and reopens nothing

    function button(cls, text, onClick, action) {
      const b = el(doc, "button", cls, text);
      b.type = "button";
      if (action) b.setAttribute("data-action", action);
      b.addEventListener("click", onClick);
      return b;
    }

    function show() {
      drawn += 1;
      while (root.firstChild) root.removeChild(root.firstChild);
      for (let i = 0; i < arguments.length; i++) if (arguments[i]) root.appendChild(arguments[i]);
      if (panel) panel.scrollTop = 0;
      else global.scrollTo(0, 0);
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
        if (!shown()) missed = e.message;
      } finally {
        buttons.forEach(function (b) { b.disabled = false; });
        busy = false;
        if (!shown()) savedClosed();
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
      const before = drawn;
      let state;
      try {
        state = await call("/api/sitting");
        if (drawn !== before) return;
      } catch (e) {
        if (drawn !== before) return;
        show(el(doc, "h1", "title", "Who was it?"), errorLine(), button("wide", "Try again", intro, "retry"));
        say(e.message);
        return;
      }
      const canStart = state.open || state.ready || state.who;
      show(
        el(doc, "h1", "title", "Who was it?"),
        el(doc, "p", "", "This checks if Orion recognizes people correctly. You see some pictures from one visit and the name Orion would have said. Say if it is right."),
        el(doc, "p", "", "Nothing Orion hears changes until a camera has passed. If Orion already used a wrong name, they are told that it was wrong."),
        el(doc, "p", "", "Some cards check the way Orion does it today, by the body, and do not help a camera pass. Which ones is not shown, so that it cannot sway you. At the end you see how both ways did."),
        el(doc, "p", "", introText(state)),
        el(doc, "p", "quiet", "“Can't tell” is a good answer too. Every answer is saved at once, so you can stop at any time and go on later, on your phone as well."),
        errorLine(),
        canStart ? button("wide go", state.open ? "Go on" : "Start", function () {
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
      ran = true;
      take(await load(id));
      await next();
    }

    // Back on this page: she may have answered or undone cards on another device meanwhile.
    function catchUp() {
      if (busy || picking || again || !sitting || done) return;
      return run(async function () {
        const s = await load(sitting.sitting_id);
        shownAt = Date.now();       // the buttons were off until now
        if (at >= 0 && answeredKeys(s.cards) === answeredKeys(cards)) return;
        take(s);
        await next();
      });
    }

    async function next() {
      picking = "";
      if (again) {
        again.at += 1;
        if (again.at < again.ids.length) return showAgain();
        again = null;
        return result(sitting.sitting_id);
      }
      at = nextCard(cards);
      if (at < 0) return result(sitting.sitting_id);
      card();
    }

    // ---- one card ----
    // One picture: the close-up of the face and the whole figure side by side.
    function shot(p, name, onGone) {
      const box = el(doc, "div", "shot");
      p.gone = false;
      function lost(img) {
        if (img) img.remove();
        if (box.firstChild) return;
        p.gone = true;
        box.remove();
        onGone();
      }
      p.refs.forEach(function (ref, i) {
        const url = thumbUrl(ref);
        if (!url) return;
        const img = el(doc, "img");
        img.alt = name + (p.refs.length > 1 ? (i ? ", the whole figure" : ", the face") : "");
        img.addEventListener("error", function () { lost(img); });
        img.src = url;
        box.appendChild(img);
      });
      return box;
    }

    function pictures(c) {
      const box = el(doc, "div", "pictures");
      function gone() {
        if (box.querySelector("img")) return;
        box.appendChild(el(doc, "p", "quiet", "The pictures of this visit are gone. “Can't tell” is right here."));
      }
      c.pictures.forEach(function (p, i) { box.appendChild(shot(p, "Picture " + (i + 1) + " of this visit", gone)); });
      gone();
      return box;
    }

    function head() {
      const top = el(doc, "div", "top");
      const n = again ? again.at : sitting.answered, of = again ? again.ids.length : sitting.total;
      const text = el(doc, "span", "", (again ? "Looking again: " : "") + (n + 1) + " of " + of);
      text.id = "sittingCount";
      top.appendChild(text);
      const undo = button("", "Undo", function () { act("undo"); }, "undo");
      undo.disabled = again ? !again.at : !sitting.last_answered;
      top.appendChild(undo);
      const bar = el(doc, "div", "bar"); // a <progress> at 0 reads as full in Firefox's dark theme
      const done = el(doc, "div");
      done.style.width = (100 * n / of) + "%";
      bar.appendChild(done);
      const wrap = el(doc, "div");
      wrap.appendChild(top);
      wrap.appendChild(bar);
      return wrap;
    }

    function card() {
      if (picking === "each") return onePicture();
      shownAt = Date.now();
      const c = cards[at];
      const box = el(doc, "section", c.who ? "card who" : "card");
      box.setAttribute("data-check-id", c.check_id);
      if (c.who) box.appendChild(el(doc, "p", "tag", "No name yet"));
      box.appendChild(pictures(c));
      const q = el(doc, "p", "question", c.who ? "Who is this?" : picking ? "Who was it?" : "Is this " + c.name + "?");
      q.tabIndex = -1;
      box.appendChild(q);
      box.appendChild(el(doc, "p", "quiet", c.camera + ", " + c.when));
      show(head(), box, errorLine(), c.who ? whoAnswers(c) : picking ? picker(c) : answers(c), again ? el(doc, "p", "quiet", NO_SCORE) : null, again ? button("wide", "Stop looking again", function () {
        run(function () {
          again = null;
          return result(sitting.sitting_id);
        });
      }, "stop") : null);
      q.focus({ preventScroll: true });
      const later = cards.slice(at + 1).find(function (x) { return !x.answered; });
      if (later) later.pictures.forEach(function (p) { p.refs.forEach(function (ref) { if (thumbUrl(ref)) new global.Image().src = thumbUrl(ref); }); });
    }

    function answers(c) {
      const box = el(doc, "div");
      const row = el(doc, "div", "answers");
      row.appendChild(button("yes", "Yes", function () { act("right"); }, "right"));
      row.appendChild(button("no", "No", function () { act("wrong"); }, "wrong"));
      row.appendChild(button("", "Can't tell", function () { act("unsure"); }, "unsure"));
      box.appendChild(row);
      const more = moreThanOne(c);
      if (more) box.appendChild(more);
      return box;
    }

    function moreThanOne(c) {
      if (!sitting.by_picture || c.pictures.length < 2) return null;
      return button("wide", "More than one person", function () {
        if (busy || tooSoon()) return;
        const there = c.pictures.filter(function (p) { return !p.gone; });
        if (!there.length) return say("The pictures of this visit are gone.");
        picking = "each";
        each = { pictures: there, answers: [], at: 0 };
        card();
      }, "mixed");
    }

    // The names, a box for a new one, and "I don't know them". ``give`` gets who it is. With ``unsure``: "can't tell" too, and both are
    // in reach of her thumb, before the box.
    function whoButtons(said, note, give, unsure) {
      const box = el(doc, "div");
      const names = el(doc, "div", "names");
      otherPeople(people, said).forEach(function (p) {
        names.appendChild(button("", p.name, function () { give({ kind: "known", person_id: p.person_id }); }, "person"));
      });
      box.appendChild(names);
      const stranger = button("wide", "I don't know them", function () { give({ kind: "stranger" }); }, "stranger");
      if (unsure) {
        const row = el(doc, "div", "two");
        row.appendChild(stranger);
        row.appendChild(button("wide", "Can't tell", unsure, "unsure"));
        box.appendChild(row);
      }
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
        give({ kind: "other", name: input.value });
      });
      box.appendChild(form);
      box.appendChild(el(doc, "p", "quiet", note));
      if (!unsure) box.appendChild(stranger);
      return box;
    }

    const NEW_NAME = "A name you type here is added to your people list, and Orion learns the face. Type only the name, every word with a capital. Anything else, like “mail carrier”, stays with your answer: Orion does not learn it as a name.";

    function picker(c) {
      const box = whoButtons(c.name, "A name you type here is added to your people list, and Orion may be told it was them. Type only the name, every word with a capital. Anything else, like “mail carrier”, stays with your answer: Orion is told only that it was not " + c.name + ".", function (who) { answer("wrong", who); });
      box.appendChild(button("wide", "Back", function () { picking = ""; card(); }, "back"));
      return box;
    }

    function whoAnswers(c) {
      const box = whoButtons("", NEW_NAME, function (who) { answer("who", who); }, function () { act("unsure"); });
      const more = moreThanOne(c);
      if (more) box.appendChild(more);
      return box;
    }

    // ---- more than one person: who is in each picture ----
    function onePicture() {
      shownAt = Date.now();
      const c = cards[at];
      const box = el(doc, "section", c.who ? "card who" : "card");
      box.setAttribute("data-check-id", c.check_id);
      const one = el(doc, "div", "pictures one");
      one.appendChild(shot(each.pictures[each.at], "This picture", function () {
        one.appendChild(el(doc, "p", "quiet", "This picture is gone. “Can't tell” is right here."));
      }));
      box.appendChild(one);
      const q = el(doc, "p", "question", "Who is in this picture?");
      q.tabIndex = -1;
      box.appendChild(q);
      box.appendChild(el(doc, "p", "quiet", "Picture " + (each.at + 1) + " of " + each.pictures.length + ". " + c.camera + ", " + c.when));
      const said = c.who ? null : button("wide", c.name, function () { inPicture({ kind: "said" }); }, "said");
      const rest = whoButtons(c.name, NEW_NAME, inPicture, function () { inPicture({ kind: "unsure" }); });
      rest.appendChild(button("wide", "Back", back, "back"));
      show(head(), box, errorLine(), said, rest);
      q.focus({ preventScroll: true });
    }

    function inPicture(who) {
      if (busy || tooSoon()) return;
      each.answers[each.at] = Object.assign({ crop_id: each.pictures[each.at].crop_id }, who);
      if (each.at + 1 < each.pictures.length) {
        each.at += 1;
        return card();
      }
      // A picture she could not see is one she cannot tell.
      const unseen = cards[at].pictures.filter(function (p) { return !each.pictures.includes(p); });
      return answer("mixed", null, each.answers.concat(unseen.map(function (p) { return { crop_id: p.crop_id, kind: "unsure" }; })));
    }

    function back() {
      if (busy) return;
      if (picking === "each" && each.at > 0) each.at -= 1;
      else picking = "";
      card();
    }

    function act(action) {
      if (busy) return;
      if (action === "undo") return undo();
      if (at < 0 || picking || tooSoon()) return;
      if (cards[at].who && action !== "unsure") return;
      if (action === "wrong") {
        picking = "who";
        return card();
      }
      return answer(action, null);
    }

    function tooSoon() { return Date.now() - shownAt < SETTLE_MS; }

    function answer(verdict, who, pictures) {
      if (tooSoon()) return;
      const c = cards[at];
      return run(async function () {
        const body = pictures ? { verdict: verdict, pictures: pictures } : { verdict: verdict, who: who };
        if (again) body.again = true;       // the server refuses another answer to a card that has one, unless she is looking again
        let got;
        try {
          got = await call("/api/sitting/checks/" + encodeURIComponent(c.check_id) + "/answer", body);
        } catch (e) {
          if (e.detail !== "already_answered" && e.detail !== "card_is_open_again") throw e;
          again = null;
          take(await load(sitting.sitting_id));
          await next();
          throw e;                          // said on the page that is shown now
        }
        c.answered = true;
        people = got.people || people;      // a name she just typed is a button from now on
        Object.assign(sitting, { answered: got.answered, total: got.total, last_answered: c.check_id });
        lastAgain = again ? c.check_id : null;
        const stale = !again && cards.some(function (x) { return x.answered !== got.answered_ids.includes(x.check_id); });
        if (stale) take(await load(sitting.sitting_id));   // cards were answered or undone on another device
        await next();
      });
    }

    // One step: the last answer is taken back and its card comes up again. The one before it stays.
    function undo() {
      if (Date.now() - openedAt < SETTLE_MS) return;
      if (again) {
        if (!again.at) return;
        again.at -= 1;
        picking = "";
        return showAgain();
      }
      if (lastAgain) return lookAgain(sitting.sitting_id, [lastAgain]);
      const id = ran && sitting && sitting.last_answered;
      if (!id) return;
      return run(async function () {
        await call("/api/sitting/checks/" + encodeURIComponent(id) + "/undo", {});
        done = false;       // a card is open again, also when the next line fails
        take(await load(sitting.sitting_id));   // ours can be old: this page may have ended on answers from another device
        sitting.last_answered = null;
        picking = "";
        at = cards.findIndex(function (c) { return c.check_id === id && !c.answered; });
        if (at < 0) return next();
        card();
      });
    }

    function lookAgain(sittingId, ids) {
      return run(async function () {
        take(await load(sittingId));
        lastAgain = null;
        if (nextCard(cards) >= 0) return next();        // a card was opened again elsewhere: that one first
        again = { ids: ids, at: 0 };
        showAgain();
      });
    }

    const NO_SCORE = "What you answer here teaches Orion faces and does not change the score.";

    function showAgain() {
      at = cards.findIndex(function (c) { return c.check_id === again.ids[again.at]; });
      card();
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
            button("wide go", "Go on", function () { run(function () { return start(sittingId); }); }, "start"));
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
      const parts = [el(doc, "h1", "", "Done. Thank you."), null];
      const named = r.who ? r.who.named + r.who.stranger + r.who.mixed + r.who.unsure : 0;
      if (r.total > named) parts[1] = el(doc, "p", "", "You checked " + visits(r.total - named) + ".");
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
      if (named) {
        parts.push(el(doc, "h2", "", "Visits without a name"));
        const box = el(doc, "section", "card who");
        box.setAttribute("data-who", "");
        box.appendChild(el(doc, "p", "", "Of " + visits(named) + ": " + whoLine(r.who) + "."));
        box.appendChild(el(doc, "p", "quiet", "These count for no camera. The faces you named help Orion know them next time."));
        parts.push(box);
      }
      parts.push(errorLine());
      if (r.look_again && r.look_again.length) {
        parts.push(el(doc, "p", "quiet", NO_SCORE));
        parts.push(button("wide", "Look again at " + visits(r.look_again.length) + " you couldn't tell", function () { lookAgain(sittingId, r.look_again); }, "again"));
      }
      if (lastAgain || (ran && sitting.last_answered)) parts.push(button("wide", "Undo my last answer", undo, "undo"));
      if (pop) {
        const close = el(doc, "button", "wide", "Close");
        close.type = "button";
        close.setAttribute("data-hub-pop-close", "");      // hub-home.js closes it
        parts.push(close);
      } else {
        const home = el(doc, "a", "", "Back to the Hub");
        home.href = "/";
        parts.push(home);
      }
      show.apply(null, parts);
    }

    doc.addEventListener("visibilitychange", function () {
      if (doc.visibilityState === "visible" && shown()) catchUp();
    });

    doc.addEventListener("keydown", function (e) {
      if (!shown() || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName || "")) return;
      if (e.key === "Escape" && picking) return back();
      const action = KEYS[String(e.key).toLowerCase()];
      if (action) act(action);
    });

    // Opened again: the card she left is still there. From the start or the end page she gets a fresh start page.
    async function reopen() {
      shownAt = openedAt = Date.now();         // the second tap of a double tap on "Go on" must not answer the card under it
      if (busy) return;
      const wrong = missed;
      missed = "";
      if (at < 0) {
        // Nothing of the last sitting stays: U on the start page must not take back an answer of it.
        sitting = again = lastAgain = each = null;
        cards = [];
        people = [];
        picking = "";
        ran = done = false;
        await intro();
      } else await catchUp();
      openedAt = Date.now();        // the buttons were off until now
      if (wrong) say(wrong);
    }

    return pop ? { reopen: reopen } : intro();
  }

  // The Hub home: the card's line, and the sitting itself once its pop-up opens. hub-home.js opens and closes the pop-up.
  function mountHub(doc, win, fetchFn) {
    const pop = doc.getElementById("hubPopSitting"), status = doc.getElementById("sittingStatus"), go = doc.getElementById("sittingOpen");
    let ui = null, asked = 0, askedAt = 0;
    async function refresh() {
      const mine = ++asked;
      askedAt = Date.now();
      let line, label = "Start";
      try {
        const resp = await fetchFn("/api/sitting", {});
        const state = await resp.json();
        if (!resp.ok || !state.ok) line = "Could not load this. " + problem(state.detail);
        else {
          line = statusLine(state);
          label = state.open ? "Go on" : state.ready || state.who ? "Start" : "Open";
        }
      } catch (_e) {
        line = "Could not load this. The Hub did not answer.";
        label = "Open";
      }
      if (mine !== asked) return;       // a newer one is on its way
      status.textContent = line;
      go.textContent = label;
    }
    new win.MutationObserver(function () {
      if (pop.hidden) return refresh();
      if (!ui) ui = mount(doc, fetchFn, pop, refresh);
      ui.reopen();
    }).observe(pop, { attributes: true, attributeFilter: ["hidden"] });
    // She may have gone on with it on her phone.
    doc.addEventListener("visibilitychange", function () { if (doc.visibilityState === "visible" && pop.hidden && Date.now() - askedAt > 60000) refresh(); });
    return refresh();
  }

  const api = { statusLine: statusLine, thumbUrl: thumbUrl, problem: problem, introText: introText, nextCard: nextCard, otherPeople: otherPeople,
                countLine: countLine, whoLine: whoLine, mount: mount };
  global.OrionSitting = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document === "undefined") return;
  const get = global.fetch.bind(global);
  if (document.getElementById("hubPopSitting")) mountHub(document, global, get);
  else mount(document, get);
})(typeof window !== "undefined" ? window : globalThis);
