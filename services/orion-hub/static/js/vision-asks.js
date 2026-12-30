(function (global) {
  // "Orion is asking" card in the Vision panel (walkway camera idea 3,
  // docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md).
  // Lists open questions from GET /api/asks and posts Juniper's answer or
  // dismissal to /api/asks/{id}/answer | /dismiss (scripts/ask_routes.py).
  //
  // Polls instead of listening on a socket: the Hub has no push channel for
  // panels, and the orion_ask table is the only truth either way.
  //
  // Everything is rendered with textContent / DOM attributes, never
  // innerHTML: question text and image refs come from the database.
  //
  // Memory confirmation cards (2026-10-06, memory-episode spec sections 3/5):
  // a card whose source_kind is in RESOLVABLE_KINDS gets Confirm / Revise /
  // Reject instead of Answer / Dismiss, and posts to /api/asks/{id}/resolve.
  // Revise opens a box prefilled with the memory's current wording; it cannot
  // be sent empty. The panel is mounted at the top of the Hub home.
  //
  // Visual confirmation cards (2026-10-15): every picture in image_refs is
  // shown side by side (older rows have only image_ref). A "same person?"
  // card (source_kind vision_same_individual) shows both faces and answers
  // with Same person (yes) / Different people (no) / Not sure (dismiss).
  //
  // Names on visual cards (2026-10-15, Juniper): a "same person?" card is a
  // choice plus one Send button. "Same person" opens one optional name box for
  // both; "Different people" opens one optional name box under each face; the
  // names ride along as {names: {<individual_id>: name}}. A "who is this?" card
  // with several pictures asks, under every picture after the first, whether
  // it is the same person (the default), someone else (optionally named) or
  // not sure; that rides along as {pictures: [...]}. The main box still names
  // the first picture, which is the one the question is about.
  //
  // "I don't know" on "who is this?" cards (2026-10-27, Juniper): typed
  // non-answers ("no", "unsure") were being saved as names. The card now has an
  // explicit "I don't know" button. It is a dismissal that says why
  // (POST /dismiss {reason: "dont_know"}): no name is stored, and Orion may ask
  // again after the cooldown. Plain Dismiss still means "never ask again".
  // There is no word list on typed answers: the button is the fix.
  //
  // "How could you tell?" (2026-11-25, Juniper: "why doesnt the orion is asking
  // me have the clarifier of how did you know like we have on walkway cam?"):
  // "Who is this?" and "Is this <name>?" cards get the same optional box as the
  // walkway who-card. It rides along with the answer as {why} (never with Can't
  // tell / Dismiss) and becomes a how_you_could_tell fact on the person
  // (scripts/ask_routes.py WHY_KINDS; sql-writer person_record apply_card_reasons).
  const RESOLVABLE_KINDS = ["memory_confirmation", "open_question"];
  const EVAL_LABEL_REVIEW_KIND = "eval_label_review";
  const EMERGENCE_UNLOCK_KIND = "emergence_unlock";
  const WHY_MAX_CHARS = 1000;

  // The time a card was asked, on Juniper's clock ("Dec 16, 7:48 PM MST"). The raw value is UTC, which
  // put an evening card on the next day, under a question that names the right one.
  function askedAtText(value) {
    if (!value) return "";
    const at = new Date(value);
    if (Number.isNaN(at.getTime())) return String(value);
    return at.toLocaleString("en-US", {
      timeZone: "America/Denver", month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
      timeZoneName: "short", // says whose clock it is, to any viewer
    });
  }

  function isResolvable(ask) {
    return !!ask && RESOLVABLE_KINDS.indexOf(String(ask.source_kind || "")) >= 0;
  }

  function isEvalLabelReview(ask) {
    return !!ask && String(ask.source_kind || "") === EVAL_LABEL_REVIEW_KIND;
  }

  const POLL_MS = 60000;

  // "thumb:<sha256>" is orion-vision-host's crop thumbnail (one embedded box,
  // never the patio). The Hub serves it by hash from a read-only mount.
  const THUMB_REF = /^thumb:([0-9a-f]{64})$/;

  function askImageView(imageRef) {
    const ref = typeof imageRef === "string" ? imageRef.trim() : "";
    if (!ref) return { kind: "none", ref: "" };
    const thumb = THUMB_REF.exec(ref);
    if (thumb) return { kind: "img", ref: "/api/vision/crop-thumbs/" + thumb[1] };
    // Otherwise only a real web URL can be shown as a picture. Anything else
    // (a path on the vision host's disk, an embedding ref) is not something
    // this Hub can serve, so it is shown as text rather than a broken image.
    if (/^https?:\/\//i.test(ref)) return { kind: "img", ref: ref };
    return { kind: "text", ref: ref };
  }

  const SAME_PERSON_KIND = "vision_same_individual";
  // "Is this <name>?" (orion-sql-writer person learning, 2026-10-20): yes / no,
  // "Can't tell" is a dismissal. source_ref is "<individual_id>|<name>".
  const PERSON_CONFIRM_KIND = "vision_person_confirm";
  const WHO_IS_THIS_KIND = "vision_individual";
  // More than this many pictures would not fit a phone-width card.
  const MAX_IMAGES = 4;

  // "Orion wants to know" (2026-12-25, scripts/curiosity_ask_juniper.py): the one question a day a curiosity
  // run may leave for Juniper. It sits above the other cards, says why it matters and what Orion found, and
  // takes a long answer. "Pass" is a dismissal; Orion is told she passed, never that she said no.
  // A wonder sitting asks the same way (wonder_question). These cards stand in their own block above the checks.
  //
  // Orion may have guessed the answer first (2026-12-29, scripts/juniper_guess.py). Before she answers, the server
  // says only that there is a guess. The answer's own response brings two guesses without names; she taps the
  // closer one, and only then does the server say whose was whose.
  const OWN_QUESTION_KINDS = ["curiosity_question", "wonder_question"];
  const MAX_LONG_ANSWER = 2000;

  function isCuriosityQuestion(ask) {
    return !!ask && OWN_QUESTION_KINDS.indexOf(String(ask.source_kind || "")) >= 0;
  }

  const PICK_LINES = {
    orion: "That was Orion. This one counts for them.",
    stranger: "That was the stranger. Orion finds out they had you wrong.",
    both: "Both were close, so it doesn't count either way.",
    neither: "Neither was close. It doesn't count, but Orion still learns from it.",
    skip: "Skipped. It doesn't count either way.",
  };

  // Whose guess stood on that side, once she has tapped.
  function whoseGuess(side, leftIs) {
    return (side === "left") === (leftIs === "orion") ? "Orion" : "The stranger";
  }

  function isSamePerson(ask) {
    return !!ask && String(ask.source_kind || "") === SAME_PERSON_KIND;
  }

  function isPersonConfirm(ask) {
    return !!ask && String(ask.source_kind || "") === PERSON_CONFIRM_KIND;
  }

  // The name an "Is this <name>?" card asks about ("" when the ref has none).
  function personConfirmName(ask) {
    const ref = String((ask && ask.source_ref) || "");
    const i = ref.indexOf("|");
    return i > 0 ? ref.slice(i + 1).trim() : "";
  }

  // What an "Is this <name>?" card sends: yes / no, or a dismissal for "Can't tell".
  function personConfirmSubmission(choice) {
    if (choice === "yes" || choice === "no") return { action: "answer", answer: choice, extra: null };
    if (choice === "unsure") return { action: "dismiss", answer: "", extra: null };
    return null;
  }

  // What an "Is this <name>?" card with several pictures sends (2026-10-23):
  // choices[i] is "same" (it is <name>), "different" (it is not) or "unsure".
  // At least one <name> -> yes; none, but at least one "not" -> no; all "not
  // sure" -> null (nothing to send). Every picture rides along, so a card holding two
  // people can say which picture is <name>.
  function personConfirmPicturesSubmission(views, choices) {
    if (!views || views.length < 2) return null;
    const pictures = views.map(function (v, i) {
      return { image_ref: v.raw, verdict: choices[i] || "unsure" };
    });
    const verdicts = pictures.map(function (p) { return p.verdict; });
    if (verdicts.indexOf("same") >= 0) return { action: "answer", answer: "yes", extra: { pictures: pictures } };
    if (verdicts.indexOf("different") >= 0) return { action: "answer", answer: "no", extra: { pictures: pictures } };
    // Nothing chosen: refused, never a silent dismissal ("Can't tell" is its own button).
    return null;
  }

  // Every picture an ask shows, in order, no repeats: image_refs, else the
  // single image_ref of an older row.
  function askImageViews(ask) {
    const a = ask || {};
    const refs = Array.isArray(a.image_refs) && a.image_refs.length ? a.image_refs : [a.image_ref];
    const out = [];
    const seen = {};
    refs.forEach(function (r) {
      const view = askImageView(r);
      if (view.kind === "none" || seen[view.kind + ":" + view.ref]) return;
      seen[view.kind + ":" + view.ref] = true;
      // raw: the ref exactly as stored, which is what an answer names a picture by.
      out.push({ kind: view.kind, ref: view.ref, raw: String(r).trim() });
    });
    return out.slice(0, MAX_IMAGES);
  }

  function imageAlt(index, total, samePerson) {
    if (samePerson && total === 2) return index === 0 ? "Left face Orion is asking about" : "Right face Orion is asking about";
    if (total <= 1) return "What Orion is asking about";
    return "Picture " + (index + 1) + " of " + total + " of what Orion is asking about";
  }

  // The two individual ids of a "same person?" card, left then right
  // (source_ref is "<idA>|<idB>", the same order as image_refs).
  function pairIds(ask) {
    const parts = String((ask && ask.source_ref) || "").split("|");
    return parts.length === 2 && parts[0] && parts[1] ? parts : [];
  }

  function askCardViewModel(ask) {
    const a = ask || {};
    const images = askImageViews(a);
    return {
      pairIds: isSamePerson(a) ? pairIds(a) : [],
      whoIsThis: String(a.source_kind || "") === WHO_IS_THIS_KIND,
      askId: String(a.ask_id || ""),
      question: String(a.question || ""),
      image: images[0] || { kind: "none", ref: "" },
      images: images,
      samePerson: isSamePerson(a),
      curiosityQuestion: isCuriosityQuestion(a),
      why: a.why ? String(a.why) : "",
      found: a.found ? String(a.found) : "",
      hasGuess: a.has_guess === true,
      personConfirm: isPersonConfirm(a),
      personName: isPersonConfirm(a) ? personConfirmName(a) : "",
      askedAt: askedAtText(a.created_at),
      about: a.source_kind ? String(a.source_kind) + ": " + String(a.source_ref || "") : "",
      resolvable: isResolvable(a),
      evalLabelReview: isEvalLabelReview(a),
      evalMeta: a.eval_label_review || null,
      emergenceUnlock: String(a.source_kind || "") === EMERGENCE_UNLOCK_KIND,
      emergenceMeta: a.emergence_unlock || null,
      statement: a.memory_statement ? String(a.memory_statement) : "",
    };
  }

  function statusLine(asks) {
    const n = Array.isArray(asks) ? asks.length : 0;
    if (n === 0) return "Orion has no open questions for you.";
    if (n === 1) return "Orion has 1 question for you.";
    return "Orion has " + n + " questions for you.";
  }

  // Mirrors orion.memory.episode.confirmation.MIN_REVISION_WORDS / revision_problem: structural
  // checks only. A note that only says "no" belongs on Reject, which the hint says.
  const MIN_REVISION_WORDS = 6;

  function revisionProblem(note, current) {
    const words = String(note || "").split(/\s+/).filter(Boolean);
    if (words.length === 0) return "revised_needs_note";
    if (words.length < MIN_REVISION_WORDS) return "revised_too_short";
    const norm = function (t) { return String(t || "").split(/\s+/).filter(Boolean).join(" ").toLowerCase(); };
    if (current && norm(note) === norm(current)) return "revised_unchanged";
    return null;
  }

  function errorLine(status, detail) {
    if (detail === "revised_needs_note") return "Write how I should remember it first.";
    if (detail === "revised_too_short") return "Write it as a full sentence (at least " + MIN_REVISION_WORDS + " words). To drop it, press Reject.";
    if (detail === "revised_unchanged") return "That is the same as what I have. Change it, or press Confirm.";
    if (detail === "answer_too_long") return "That answer is too long for this card (500 characters at most).";
    if (detail === "answer_must_be_yes_or_no") return "Press Same person, Different people, or Not sure.";
    if (detail === "same_person_takes_one_name") return "Same person takes one name.";
    if (detail === "name_too_long") return "That name is too long (120 characters at most).";
    if (detail === "dont_know_only_on_who_is_this_cards") return "I don't know is only for \"who is this?\" questions.";
    if (detail === "juniper_guess_off") return "Guessing is switched off right now, so there is nothing to tap.";
    if (detail === "nothing_to_tap") return "That was tapped already, or the exchange was taken back.";
    if (detail === "pick_an_answer") return "Pick Same person, Different people, or Not sure first.";
    if (detail === "ask_not_open:withdrawn") return "I no longer ask this about them. Your answer was not kept.";
    if (status === 409) return "Someone already answered this one, or it expired.";
    if (status === 404) return "That question no longer exists.";
    if (status === 503) return "Can't reach the question store right now.";
    const text = typeof detail === "string" ? detail : "";
    return "Something went wrong" + (text ? ": " + text : ".");
  }

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function renderResolvable(doc, vm, onAction) {
    const card = el(doc, "div", "rounded-lg border border-violet-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "resolvable");
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));
    const row = el(doc, "div", "flex items-center gap-2");
    function btn(label, action, cls) {
      const b = el(doc, "button", "text-xs rounded px-3 py-1 " + cls, label);
      b.setAttribute("type", "button");
      b.setAttribute("data-ask-action", action);
      return b;
    }
    const confirmBtn = btn("Confirm", "confirm", "bg-emerald-700 hover:bg-emerald-600 text-white");
    const reviseBtn = btn("Revise", "revise", "bg-sky-700 hover:bg-sky-600 text-white");
    const rejectBtn = btn("Reject", "reject", "bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700");
    const revise = el(doc, "div", "space-y-1 hidden");
    revise.setAttribute("data-ask-revise", vm.askId);
    // The hidden attribute as well as the class: hidden must not depend on the stylesheet.
    revise.hidden = true;
    revise.appendChild(el(doc, "div", "text-[11px] text-gray-400",
      "How should I remember it? Rewrite it in full. If it should not be kept at all, press Reject instead."));
    const box = el(doc, "textarea", "w-full bg-gray-900 text-gray-100 text-xs rounded px-2 py-1 border border-gray-700");
    box.setAttribute("maxlength", "500");
    box.setAttribute("rows", "3");
    box.setAttribute("data-ask-input", vm.askId);
    const saveBtn = btn("Save revision", "save-revision", "bg-sky-700 hover:bg-sky-600 text-white");
    revise.appendChild(box);
    revise.appendChild(saveBtn);
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    const buttons = [confirmBtn, reviseBtn, rejectBtn, saveBtn];
    function run(resolution, text) {
      buttons.forEach(function (b) { b.disabled = true; });
      return Promise.resolve(onAction(vm.askId, "resolve", text, note, resolution)).finally(function () {
        buttons.forEach(function (b) { b.disabled = false; });
      });
    }
    confirmBtn.addEventListener("click", function () { return run("confirmed", ""); });
    rejectBtn.addEventListener("click", function () { return run("rejected", ""); });
    reviseBtn.addEventListener("click", function () {
      revise.classList.remove("hidden");
      revise.hidden = false;
      if (!String(box.value || "").trim()) box.value = vm.statement;
      if (box.focus) box.focus();
    });
    saveBtn.addEventListener("click", function () {
      const problem = revisionProblem(box.value, vm.statement);
      if (problem) {
        note.textContent = errorLine(422, problem);
        note.classList.remove("hidden");
        return;
      }
      return run("revised", box.value);
    });
    row.appendChild(confirmBtn);
    row.appendChild(reviseBtn);
    row.appendChild(rejectBtn);
    card.appendChild(row);
    card.appendChild(revise);
    card.appendChild(note);
    return card;
  }

  // Layout-critical styles are set inline as well as by class: side by side
  // must not depend on the Tailwind CDN having loaded.
  function setStyle(node, styles) {
    if (!node.style) return;
    Object.keys(styles).forEach(function (k) { node.style[k] = styles[k]; });
  }

  // The pictures, side by side. Each one shrinks to share the card width, so
  // two faces fit a phone screen; a single picture keeps its old size.
  // below(index, view): optional controls shown under that picture.
  function renderImages(doc, vm, below) {
    const row = el(doc, "div", "flex gap-2 items-start");
    setStyle(row, { display: "flex", gap: "0.5rem", alignItems: "flex-start" });
    row.setAttribute("data-ask-images", String(vm.images.length));
    const total = vm.images.length;
    vm.images.forEach(function (view, i) {
      if (view.kind === "img") {
        const fig = el(doc, "figure", total > 1 ? "flex-1 min-w-0 m-0" : "m-0");
        const img = el(doc, "img", (total > 1 ? "w-full " : "") + "max-h-48 object-contain rounded border border-gray-700");
        setStyle(fig, total > 1 ? { flex: "1 1 0", minWidth: "0", margin: "0" } : { margin: "0" });
        setStyle(img, total > 1 ? { width: "100%", maxHeight: "12rem", objectFit: "contain" }
          : { maxWidth: "100%", maxHeight: "12rem" });
        img.setAttribute("src", view.ref);
        img.setAttribute("alt", imageAlt(i, total, vm.samePerson));
        img.setAttribute("loading", "lazy");
        const gone = el(doc, "div", "text-[11px] text-gray-500 hidden", "Picture no longer available.");
        gone.hidden = true;
        // A pruned or missing thumbnail must not leave a broken-image icon;
        // say so instead, so a "same person?" card never looks like one face.
        img.addEventListener("error", function () {
          img.hidden = true;
          gone.hidden = false;
          if (gone.classList) gone.classList.remove("hidden");
        });
        fig.appendChild(img);
        fig.appendChild(gone);
        const extra = below ? below(i, view) : null;
        if (extra) fig.appendChild(extra);
        row.appendChild(fig);
      } else {
        const box = el(doc, "div", "text-[11px] text-gray-500 break-all", "Picture: " + view.ref);
        const extra = below ? below(i, view) : null;
        if (extra) {
          const wrap = el(doc, "div", total > 1 ? "flex-1 min-w-0" : "");
          if (total > 1) setStyle(wrap, { flex: "1 1 0", minWidth: "0" });
          wrap.appendChild(box);
          wrap.appendChild(extra);
          row.appendChild(wrap);
        } else {
          row.appendChild(box);
        }
      }
    });
    return row;
  }

  let uid = 0;
  function nextId(prefix) {
    uid += 1;
    return prefix + "-" + uid;
  }

  // A labelled text box. The label is a real <label for>, so a screen reader
  // reads it and a tap on it focuses the box.
  function nameField(doc, askId, labelText, dataName) {
    const wrap = el(doc, "div", "space-y-1");
    const id = nextId("ask-name");
    const label = el(doc, "label", "block text-[11px] text-gray-400", labelText);
    label.setAttribute("for", id);
    const input = el(doc, "input", "w-full bg-gray-900 text-gray-100 text-xs rounded px-2 py-1 border border-gray-700");
    setStyle(input, { width: "100%", boxSizing: "border-box", minWidth: "0" });
    input.setAttribute("id", id);
    input.setAttribute("type", "text");
    input.setAttribute("maxlength", "120");
    input.setAttribute("autocomplete", "off");
    input.setAttribute("data-ask-input", askId);
    if (dataName) input.setAttribute("data-ask-name", dataName);
    wrap.appendChild(label);
    wrap.appendChild(input);
    return { wrap: wrap, input: input };
  }

  // The optional "How could you tell?" box. data-ask-input keeps the 60 s poll
  // from re-rendering the card while she is typing in it.
  function whyField(doc, askId) {
    const wrap = el(doc, "div", "space-y-1");
    const id = nextId("ask-why");
    const label = el(doc, "label", "block text-[11px] text-gray-400", "How could you tell? (optional)");
    label.setAttribute("for", id);
    const input = el(doc, "textarea", "w-full min-h-[2.5rem] bg-gray-900 text-gray-100 text-xs rounded px-2 py-1 border border-gray-700");
    setStyle(input, { width: "100%", boxSizing: "border-box", minWidth: "0" });
    input.setAttribute("id", id);
    input.setAttribute("rows", "2");
    input.setAttribute("maxlength", String(WHY_MAX_CHARS));
    input.setAttribute("placeholder", "e.g. her red coat; he has no dog; not his build");
    input.setAttribute("data-ask-input", askId);
    input.setAttribute("data-ask-why", askId);
    wrap.appendChild(label);
    wrap.appendChild(input);
    return { wrap: wrap, input: input };
  }

  // Adds {why} to an answer's extra; a blank box adds nothing.
  function withWhy(extra, whyText) {
    const why = String(whyText || "").trim();
    if (!why) return extra;
    return Object.assign({}, extra || {}, { why: why });
  }

  function showNode(node, on) {
    node.hidden = !on;
    if (node.classList) {
      if (on) node.classList.remove("hidden");
      else node.classList.add("hidden");
    }
  }

  // What a "same person?" card sends for a choice and the typed names.
  // Not sure is a dismissal (no names); empty names are left out.
  function samePersonSubmission(choice, ids, sameName, leftName, rightName) {
    const clean = function (t) { return String(t || "").split(/\s+/).filter(Boolean).join(" "); };
    if (choice === "unsure") return { action: "dismiss", answer: "", extra: null };
    if (choice !== "same" && choice !== "different") return null;
    const names = {};
    if (ids.length === 2) {
      if (choice === "same" && clean(sameName)) {
        names[ids[0]] = clean(sameName);
        names[ids[1]] = clean(sameName);
      }
      if (choice === "different") {
        if (clean(leftName)) names[ids[0]] = clean(leftName);
        if (clean(rightName)) names[ids[1]] = clean(rightName);
      }
    }
    return {
      action: "answer",
      answer: choice === "same" ? "yes" : "no",
      extra: Object.keys(names).length ? { names: names } : null,
    };
  }

  function renderSamePerson(doc, vm, onAction) {
    const card = el(doc, "div", "rounded-lg border border-sky-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "same-person");
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    const canName = vm.pairIds.length === 2;
    // One optional name box under each face, shown for "Different people".
    const faceFields = [];
    const faceWraps = [];
    if (vm.images.length) {
      card.appendChild(renderImages(doc, vm, function (i) {
        if (!canName || i > 1) return null;
        const f = nameField(doc, vm.askId, (i === 0 ? "Left" : "Right") + " face: who is it? (optional)",
          i === 0 ? "left" : "right");
        faceFields[i] = f.input;
        faceWraps[i] = f.wrap;
        showNode(f.wrap, false);
        return f.wrap;
      }));
    }
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));

    // The choice: three radio buttons in one group, then one Send.
    const group = el(doc, "fieldset", "flex flex-wrap items-center gap-3 border-0 p-0 m-0");
    setStyle(group, { border: "0", padding: "0", margin: "0" });
    group.setAttribute("data-ask-choices", vm.askId);
    const legend = el(doc, "legend", "sr-only", "Are these the same person?");
    // Visually hidden without the stylesheet too; still read by a screen reader.
    setStyle(legend, { position: "absolute", width: "1px", height: "1px", overflow: "hidden",
      clip: "rect(0 0 0 0)", whiteSpace: "nowrap" });
    group.appendChild(legend);
    const groupName = nextId("ask-choice");
    const radios = {};
    [["same", "Same person"], ["different", "Different people"], ["unsure", "Not sure"]].forEach(function (c) {
      const label = el(doc, "label", "inline-flex items-center gap-1 text-xs text-gray-200");
      const radio = el(doc, "input", "");
      radio.setAttribute("type", "radio");
      radio.setAttribute("name", groupName);
      radio.setAttribute("value", c[0]);
      radio.setAttribute("data-ask-choice", c[0]);
      radio.addEventListener("change", function () { choose(c[0]); });
      radios[c[0]] = radio;
      label.appendChild(radio);
      label.appendChild(el(doc, "span", "", c[1]));
      group.appendChild(label);
    });
    card.appendChild(group);

    // One name box for both, shown for "Same person".
    const same = canName ? nameField(doc, vm.askId, "Who is this? (optional)", "same") : null;
    if (same) {
      showNode(same.wrap, false);
      card.appendChild(same.wrap);
    }
    let choice = "";
    function choose(c) {
      choice = c;
      Object.keys(radios).forEach(function (k) { radios[k].checked = k === c; });
      if (same) showNode(same.wrap, c === "same");
      faceWraps.forEach(function (w) { if (w) showNode(w, c === "different"); });
    }

    const sendBtn = el(doc, "button", "text-xs rounded px-3 py-1 bg-sky-700 hover:bg-sky-600 text-white", "Send");
    sendBtn.setAttribute("type", "button");
    sendBtn.setAttribute("data-ask-action", "send");
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    sendBtn.addEventListener("click", function () {
      const sub = samePersonSubmission(choice, vm.pairIds, same ? same.input.value : "",
        faceFields[0] ? faceFields[0].value : "", faceFields[1] ? faceFields[1].value : "");
      if (!sub) {
        note.textContent = errorLine(422, "pick_an_answer");
        note.classList.remove("hidden");
        return;
      }
      sendBtn.disabled = true;
      return Promise.resolve(onAction(vm.askId, sub.action, sub.answer, note, undefined, sub.extra)).finally(function () {
        sendBtn.disabled = false;
      });
    });
    card.appendChild(sendBtn);
    card.appendChild(note);
    return card;
  }

  function renderPersonConfirm(doc, vm, onAction) {
    if (vm.images.length > 1) return renderPersonConfirmByPicture(doc, vm, onAction);
    const card = el(doc, "div", "rounded-lg border border-sky-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "person-confirm");
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    if (vm.images.length) card.appendChild(renderImages(doc, vm, null));
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));

    const group = el(doc, "fieldset", "flex flex-wrap items-center gap-3 border-0 p-0 m-0");
    setStyle(group, { border: "0", padding: "0", margin: "0" });
    group.setAttribute("data-ask-choices", vm.askId);
    const legend = el(doc, "legend", "sr-only", vm.personName ? "Is this " + vm.personName + "?" : "Is this them?");
    setStyle(legend, { position: "absolute", width: "1px", height: "1px", overflow: "hidden",
      clip: "rect(0 0 0 0)", whiteSpace: "nowrap" });
    group.appendChild(legend);
    const groupName = nextId("ask-choice");
    let choice = "";
    const yesText = vm.personName ? "Yes, it is " + vm.personName : "Yes";
    [["yes", yesText], ["no", "No"], ["unsure", "Can't tell"]].forEach(function (c) {
      const label = el(doc, "label", "inline-flex items-center gap-1 text-xs text-gray-200");
      const radio = el(doc, "input", "");
      radio.setAttribute("type", "radio");
      radio.setAttribute("name", groupName);
      radio.setAttribute("value", c[0]);
      radio.setAttribute("data-ask-choice", c[0]);
      radio.addEventListener("change", function () { choice = c[0]; });
      label.appendChild(radio);
      label.appendChild(el(doc, "span", "", c[1]));
      group.appendChild(label);
    });
    card.appendChild(group);
    const why = whyField(doc, vm.askId);
    card.appendChild(why.wrap);

    const sendBtn = el(doc, "button", "text-xs rounded px-3 py-1 bg-sky-700 hover:bg-sky-600 text-white", "Send");
    sendBtn.setAttribute("type", "button");
    sendBtn.setAttribute("data-ask-action", "send");
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    sendBtn.addEventListener("click", function () {
      const sub = personConfirmSubmission(choice);
      if (sub && sub.action === "answer") sub.extra = withWhy(sub.extra, why.input.value);
      if (!sub) {
        note.textContent = errorLine(422, "pick_an_answer");
        note.classList.remove("hidden");
        return;
      }
      sendBtn.disabled = true;
      return Promise.resolve(onAction(vm.askId, sub.action, sub.answer, note, undefined, sub.extra)).finally(function () {
        sendBtn.disabled = false;
      });
    });
    card.appendChild(sendBtn);
    card.appendChild(note);
    return card;
  }

  // "Is this <name>?" with several pictures: one choice under each picture,
  // because the pictures can be of different people (2026-10-23, Juniper: "one
  // of the three is Emerald but I can't specify which").
  function renderPersonConfirmByPicture(doc, vm, onAction) {
    const name = vm.personName || "them";
    const card = el(doc, "div", "rounded-lg border border-sky-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "person-confirm");
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    card.appendChild(el(doc, "div", "text-[11px] text-gray-400",
      "These pictures may not all be the same person. Say for each one."));
    const choices = {};
    card.appendChild(renderImages(doc, vm, function (i) {
      const wrap = el(doc, "div", "space-y-1");
      const id = nextId("ask-pic");
      const label = el(doc, "label", "block text-[11px] text-gray-400", "Picture " + (i + 1) + ":");
      label.setAttribute("for", id);
      const select = el(doc, "select", "w-full bg-gray-900 text-gray-100 text-xs rounded px-1 py-1 border border-gray-700");
      setStyle(select, { width: "100%", minWidth: "0", boxSizing: "border-box" });
      select.setAttribute("id", id);
      select.setAttribute("data-ask-picture", String(i));
      [["unsure", "Not sure"], ["same", name], ["different", "Not " + name]].forEach(function (o) {
        const opt = el(doc, "option", "", o[1]);
        opt.setAttribute("value", o[0]);
        select.appendChild(opt);
      });
      select.value = "unsure";
      choices[i] = "unsure";
      select.addEventListener("change", function () { choices[i] = String(select.value || "unsure"); });
      wrap.appendChild(label);
      wrap.appendChild(select);
      return wrap;
    }));
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));
    const why = whyField(doc, vm.askId);
    card.appendChild(why.wrap);
    const sendBtn = el(doc, "button", "text-xs rounded px-3 py-1 bg-sky-700 hover:bg-sky-600 text-white", "Send");
    sendBtn.setAttribute("type", "button");
    sendBtn.setAttribute("data-ask-action", "send");
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    const cantTellBtn = el(doc, "button",
      "text-xs rounded px-3 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700", "Can't tell");
    cantTellBtn.setAttribute("type", "button");
    cantTellBtn.setAttribute("data-ask-action", "dismiss");
    const buttons = [sendBtn, cantTellBtn];
    function run(sub) {
      buttons.forEach(function (b) { b.disabled = true; });
      return Promise.resolve(onAction(vm.askId, sub.action, sub.answer, note, undefined, sub.extra)).finally(function () {
        buttons.forEach(function (b) { b.disabled = false; });
      });
    }
    sendBtn.addEventListener("click", function () {
      const sub = personConfirmPicturesSubmission(vm.images, choices);
      if (!sub) {
        note.textContent = "Choose " + name + " or Not " + name + " for at least one picture, or press Can't tell.";
        note.classList.remove("hidden");
        return;
      }
      sub.extra = withWhy(sub.extra, why.input.value);
      return run(sub);
    });
    cantTellBtn.addEventListener("click", function () { return run(personConfirmSubmission("unsure")); });
    const row = el(doc, "div", "flex items-center gap-2");
    row.appendChild(sendBtn);
    row.appendChild(cantTellBtn);
    card.appendChild(row);
    card.appendChild(note);
    return card;
  }

  // What a multi-picture "who is this?" card sends about pictures 2..n.
  // choices[i] is "same" | "different" | "unsure" for picture i (i >= 1).
  function pictureSubmission(views, choices, names) {
    if (!views || views.length < 2) return null;
    const out = [];
    for (let i = 1; i < views.length; i++) {
      const verdict = choices[i] || "same";
      const entry = { image_ref: views[i].raw, verdict: verdict };
      const name = String(names[i] || "").split(/\s+/).filter(Boolean).join(" ");
      if (verdict === "different" && name) entry.name = name;
      out.push(entry);
    }
    return out;
  }

  function renderEvalLabelReview(doc, vm, fetchFn, onDone) {
    const card = el(doc, "div", "rounded-lg border border-violet-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", EVAL_LABEL_REVIEW_KIND);
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    const meta = vm.evalMeta || {};
    const hint = el(doc, "div", "text-[11px] text-gray-400",
      (meta.item_count ? String(meta.item_count) : "10") + " labels · habit " + String(meta.habit || ""));
    card.appendChild(hint);
    const note = el(doc, "div", "text-[11px] text-amber-300");
    const btn = el(doc, "button", "text-xs bg-violet-700 hover:bg-violet-600 text-white rounded px-3 py-1", "Review labels");
    btn.setAttribute("type", "button");
    btn.addEventListener("click", function () {
      btn.disabled = true;
      note.textContent = "Loading…";
      openEvalLabelModal(doc, fetchFn, vm.askId, note, onDone).then(function () {
        btn.disabled = false;
      }).catch(function () {
        btn.disabled = false;
        note.textContent = "Could not open the review.";
      });
    });
    card.appendChild(btn);
    card.appendChild(note);
    return card;
  }

  function openEvalLabelModal(doc, fetchFn, askId, note, onDone) {
    return fetchFn("/api/asks/" + encodeURIComponent(askId) + "/eval-label-items").then(function (resp) {
      return resp.json().then(function (data) {
        if (!resp.ok) {
          note.textContent = errorLine(resp.status, data && data.detail);
          return false;
        }
        showEvalLabelModal(doc, fetchFn, askId, data, note, onDone);
        return true;
      });
    });
  }

  function showEvalLabelModal(doc, fetchFn, askId, data, note, onDone) {
    const win = doc.defaultView;
    const backdrop = el(doc, "div", "fixed inset-0 bg-black/70 flex items-center justify-center p-4");
    setStyle(backdrop, { zIndex: "80" });
    backdrop.setAttribute("data-eval-label-modal", askId);
    const panel = el(doc, "div", "bg-gray-900 border border-violet-700 rounded-lg p-4 max-w-3xl w-full max-h-[90vh] overflow-y-auto space-y-3");
    panel.appendChild(el(doc, "div", "text-lg text-white font-semibold", "Spot-check voice labels"));
    panel.appendChild(el(doc, "div", "text-xs text-gray-300 whitespace-pre-wrap", String(data.definition || "")));
    const marks = {};
    const token = String(data.review_token || "");
    (data.items || []).forEach(function (item) {
      const block = el(doc, "div", "border border-gray-700 rounded p-2 space-y-1");
      block.appendChild(el(doc, "div", "text-[11px] text-gray-400",
        "#" + item.index + " · labeler says " + (item.labeler_says ? "shows it" : "does not") +
        (item.certainty != null ? " (" + item.certainty + ")" : "") +
        (item.served_model ? " · " + item.served_model : "")));
      block.appendChild(el(doc, "div", "text-sm text-gray-100 whitespace-pre-wrap", String(item.reply_text || "")));
      const row = el(doc, "div", "flex gap-2");
      const agree = el(doc, "button", "text-xs bg-gray-800 border border-gray-600 rounded px-2 py-1 text-gray-200", "Agree");
      const disagree = el(doc, "button", "text-xs bg-gray-800 border border-gray-600 rounded px-2 py-1 text-gray-200", "Disagree");
      agree.setAttribute("type", "button");
      disagree.setAttribute("type", "button");
      function paint() {
        const v = marks[item.index];
        agree.style.borderColor = v === "agree" ? "#a78bfa" : "";
        disagree.style.borderColor = v === "disagree" ? "#a78bfa" : "";
      }
      agree.addEventListener("click", function () { marks[item.index] = "agree"; paint(); });
      disagree.addEventListener("click", function () { marks[item.index] = "disagree"; paint(); });
      row.appendChild(agree);
      row.appendChild(disagree);
      block.appendChild(row);
      panel.appendChild(block);
    });
    const actions = el(doc, "div", "flex flex-wrap gap-2 items-center pt-2");
    const submit = el(doc, "button", "text-xs bg-violet-700 hover:bg-violet-600 text-white rounded px-3 py-1", "Submit");
    const reject = el(doc, "button", "text-xs bg-gray-800 border border-amber-700 text-amber-200 rounded px-3 py-1", "Definition is wrong");
    const cancel = el(doc, "button", "text-xs bg-gray-800 border border-gray-600 text-gray-300 rounded px-3 py-1", "Close");
    const err = el(doc, "div", "text-[11px] text-amber-300");
    submit.setAttribute("type", "button");
    reject.setAttribute("type", "button");
    cancel.setAttribute("type", "button");
    function close() {
      if (backdrop.parentNode) backdrop.parentNode.removeChild(backdrop);
    }
    cancel.addEventListener("click", close);
    backdrop.addEventListener("click", function (ev) { if (ev.target === backdrop) close(); });
    function postBody(body) {
      return fetchFn("/api/asks/" + encodeURIComponent(askId) + "/eval-label-review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }).then(function (resp) {
        return resp.json().then(function (b) {
          if (!resp.ok) {
            err.textContent = errorLine(resp.status, b && b.detail);
            return false;
          }
          note.textContent = "Recorded: " + String((b && b.verdict) || "ok");
          close();
          if (typeof onDone === "function") onDone();
          return true;
        });
      });
    }
    submit.addEventListener("click", function () {
      const items = data.items || [];
      const reviewed = [];
      const disagreed = [];
      for (let i = 0; i < items.length; i++) {
        const idx = items[i].index;
        if (!marks[idx]) {
          err.textContent = "Mark Agree or Disagree on every item first.";
          return;
        }
        reviewed.push(idx);
        if (marks[idx] === "disagree") disagreed.push(idx);
      }
      submit.disabled = true;
      postBody({
        verdict: "reviewed",
        review_token: token,
        reviewed_indexes: reviewed,
        disagreed_indexes: disagreed,
      }).finally(function () { submit.disabled = false; });
    });
    reject.addEventListener("click", function () {
      const reason = (win && win.prompt) ? win.prompt("Why is the definition wrong? (max 64 chars, no quoting replies)") : "";
      if (reason == null) return;
      const cleaned = String(reason || "").trim();
      if (!cleaned) {
        err.textContent = "A one-line reason is required.";
        return;
      }
      reject.disabled = true;
      postBody({
        verdict: "definition_rejected",
        review_token: token,
        reason: cleaned.slice(0, 64),
      }).finally(function () { reject.disabled = false; });
    });
    actions.appendChild(submit);
    actions.appendChild(reject);
    actions.appendChild(cancel);
    panel.appendChild(actions);
    panel.appendChild(err);
    backdrop.appendChild(panel);
    doc.body.appendChild(backdrop);
    return Promise.resolve(false);
  }

  function renderCuriosityQuestion(doc, vm, onAction) {
    const card = el(doc, "div", "rounded-lg border-2 border-amber-600 bg-gray-800 p-4 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "curiosity-question");
    card.appendChild(el(doc, "h3", "text-sm font-semibold text-amber-300", "Orion wants to know"));
    const id = nextId("ask-answer");
    const question = el(doc, "label", "block text-base text-gray-100", vm.question);
    question.setAttribute("for", id);
    card.appendChild(question);
    if (vm.why) card.appendChild(el(doc, "div", "text-xs text-gray-300", "Why it matters to Orion: " + vm.why));
    if (vm.found) card.appendChild(el(doc, "div", "text-xs text-gray-300", "What Orion says they found so far: " + vm.found));
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));
    if (vm.hasGuess) {
      const sealed = el(doc, "div", "text-sm text-amber-200", "Orion has a guess. It opens after you answer.");
      sealed.setAttribute("data-ask-sealed", vm.askId);
      card.appendChild(sealed);
    }
    const box = el(doc, "textarea", "w-full bg-gray-900 text-gray-100 text-sm rounded px-2 py-1 border border-gray-700");
    // 16px: a phone's Safari zooms into any smaller box and stays there.
    setStyle(box, { width: "100%", boxSizing: "border-box", minWidth: "0", fontSize: "16px" });
    box.setAttribute("id", id);
    box.setAttribute("rows", "4");
    box.setAttribute("maxlength", String(MAX_LONG_ANSWER));
    box.setAttribute("data-ask-input", vm.askId);
    card.appendChild(box);
    const row = el(doc, "div", "flex items-center gap-2");
    const answerBtn = el(doc, "button", "text-xs bg-sky-700 hover:bg-sky-600 text-white rounded px-3 py-1", "Answer");
    answerBtn.setAttribute("type", "button");
    answerBtn.setAttribute("data-ask-action", "answer");
    const passBtn = el(doc, "button", "text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 rounded px-3 py-1 border border-gray-600", "Pass");
    passBtn.setAttribute("type", "button");
    passBtn.setAttribute("data-ask-action", "dismiss");
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    note.setAttribute("data-empty-hint", "Type an answer first, or press Pass.");
    function run(action, text) {
      answerBtn.disabled = true;
      passBtn.disabled = true;
      return Promise.resolve(onAction(vm.askId, action, text, note)).finally(function () {
        answerBtn.disabled = false;
        passBtn.disabled = false;
      });
    }
    answerBtn.addEventListener("click", function () { return run("answer", box.value); });
    passBtn.addEventListener("click", function () { return run("dismiss", ""); });
    row.appendChild(answerBtn);
    row.appendChild(passBtn);
    card.appendChild(row);
    card.appendChild(el(doc, "div", "text-[11px] text-gray-500",
      "Orion is shown your exact words later and remembers them. No answer is fine; this goes away after a week."));
    card.appendChild(note);
    return card;
  }

  function renderEmergenceUnlock(doc, vm, onAction) {
    const meta = vm.emergenceMeta || {};
    const card = el(doc, "div", "rounded-lg border border-amber-700 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.setAttribute("data-ask-kind", "emergence-unlock");
    card.appendChild(el(doc, "div", "text-xs font-semibold text-amber-300", "Emergence locked-door request"));
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    const scopeParts = [];
    if (meta.seed_ref) scopeParts.push("Seed: " + meta.seed_ref);
    if (meta.max_hops) scopeParts.push("Max hops: " + meta.max_hops);
    if (meta.pursuit_id) scopeParts.push("Pursuit: " + meta.pursuit_id);
    if (meta.unlock_id) scopeParts.push("Unlock id: " + meta.unlock_id);
    if (scopeParts.length) card.appendChild(el(doc, "div", "text-[11px] text-gray-300", scopeParts.join(" · ")));
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));
    const row = el(doc, "div", "flex items-center gap-2");
    const approveBtn = el(doc, "button", "text-xs rounded px-3 py-1 bg-emerald-700 hover:bg-emerald-600 text-white", "Approve & unlock");
    approveBtn.setAttribute("type", "button");
    approveBtn.setAttribute("data-ask-action", "emergence-approve");
    const declineBtn = el(doc, "button", "text-xs rounded px-3 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700", "Decline");
    declineBtn.setAttribute("type", "button");
    declineBtn.setAttribute("data-ask-action", "emergence-decline");
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    const buttons = [approveBtn, declineBtn];
    function run(action) {
      buttons.forEach(function (b) { b.disabled = true; });
      return Promise.resolve(onAction(vm.askId, action, "", note)).finally(function () {
        buttons.forEach(function (b) { b.disabled = false; });
      });
    }
    approveBtn.addEventListener("click", function () { return run("emergence-approve"); });
    declineBtn.addEventListener("click", function () { return run("emergence-decline"); });
    row.appendChild(approveBtn);
    row.appendChild(declineBtn);
    card.appendChild(row);
    card.appendChild(note);
    return card;
  }

  // The two guesses, open after her answer. onDone puts the card away. Its element carries no data-ask-id: it is not an
  // open question any more, and a refresh must not throw it out.
  function renderEnvelope(doc, fetchFn, askId, guesses, onDone) {
    const card = el(doc, "div", "rounded-lg border-2 border-amber-600 bg-gray-800 p-4 space-y-2");
    card.setAttribute("data-guess-envelope", askId);
    const alone = guesses.alone === true;
    card.appendChild(el(doc, "h3", "text-sm font-semibold text-amber-300", alone ? "Orion's guess" : "Which guess came closer?"));
    const said = el(doc, "div", "text-sm text-gray-100");
    said.setAttribute("aria-live", "polite");
    const button = function (label, cls) {
      const b = el(doc, "button", "text-sm rounded px-3 py-2 border " + cls, label);
      b.setAttribute("type", "button");
      setStyle(b, { minHeight: "44px", overflowWrap: "anywhere" });
      return b;
    };
    const close = button("Done", "bg-gray-800 border-gray-600 text-gray-200");
    close.setAttribute("data-guess-done", askId);
    close.addEventListener("click", onDone);
    if (alone) {
      card.appendChild(el(doc, "div", "text-base text-gray-100", String(guesses.orion || "")));
      card.appendChild(el(doc, "div", "text-xs text-gray-400", "There was no second guess this time, so there is nothing to compare."));
      card.appendChild(close);
      return card;
    }
    const buttons = [];
    const sides = {};
    const pair = el(doc, "div", "space-y-2");
    ["left", "right"].forEach(function (side) {
      const wrap = el(doc, "div", "");
      const b = button(String(guesses[side] || ""), "w-full text-left bg-gray-900 border-gray-600 text-gray-100");
      b.setAttribute("data-guess-pick", side);
      const name = el(doc, "div", "text-xs text-amber-200");
      wrap.appendChild(b);
      wrap.appendChild(name);
      pair.appendChild(wrap);
      buttons.push(b);
      sides[side] = name;
    });
    card.appendChild(pair);
    const row = el(doc, "div", "flex flex-wrap items-center gap-2");
    [["both", "Both"], ["neither", "Neither"], ["skip", "Skip"]].forEach(function (o) {
      const b = button(o[1], "bg-gray-800 border-gray-600 text-gray-200");
      b.setAttribute("data-guess-pick", o[0]);
      row.appendChild(b);
      buttons.push(b);
    });
    card.appendChild(row);
    card.appendChild(said);
    buttons.forEach(function (b) {
      b.addEventListener("click", async function () {
        buttons.forEach(function (x) { x.disabled = true; });
        let told = null;
        let line = "Can't reach the Hub; your tap was not saved.";
        try {
          const resp = await fetchFn("/api/asks/" + encodeURIComponent(askId) + "/closer", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pick: b.getAttribute("data-guess-pick") }),
          });
          const body = await resp.json();
          if (resp.ok) told = body;
          else line = errorLine(resp.status, body && body.detail);
          if (resp.status === 409) card.appendChild(close);
        } catch (_e) { /* the line says it */ }
        if (!told) {
          said.textContent = line;
          buttons.forEach(function (x) { x.disabled = false; });
          return;
        }
        ["left", "right"].forEach(function (side) { sides[side].textContent = whoseGuess(side, told.left_is); });
        said.textContent = (PICK_LINES[told.pick] || "") + " Later, when Orion has read it, their line shows up on the page of past questions.";
        card.removeChild(row);
        card.appendChild(close);
      });
    });
    return card;
  }

  function renderAsk(doc, ask, onAction, fetchFn, onDone) {
    const vm = askCardViewModel(ask);
    if (vm.curiosityQuestion) return renderCuriosityQuestion(doc, vm, onAction);
    if (vm.evalLabelReview) return renderEvalLabelReview(doc, vm, fetchFn || global.fetch.bind(global), onDone);
    if (vm.emergenceUnlock) return renderEmergenceUnlock(doc, vm, onAction);
    if (vm.resolvable) return renderResolvable(doc, vm, onAction);
    if (vm.samePerson) return renderSamePerson(doc, vm, onAction);
    if (vm.personConfirm) return renderPersonConfirm(doc, vm, onAction);
    const card = el(doc, "div", "rounded-lg border border-sky-800 bg-gray-800/60 p-3 space-y-2");
    card.setAttribute("data-ask-id", vm.askId);
    card.appendChild(el(doc, "div", "text-sm text-gray-100", vm.question));
    // Several pictures: each one after the first gets "is this the same
    // person?" (default yes), so one cluster holding two people can be said.
    const multi = vm.whoIsThis && vm.images.length > 1;
    const choices = {};
    const pictureNames = {};
    if (vm.images.length) {
      card.appendChild(renderImages(doc, vm, !multi ? null : function (i) {
        if (i === 0) return el(doc, "div", "text-[11px] text-gray-400", "The one I am asking about");
        const wrap = el(doc, "div", "space-y-1");
        const id = nextId("ask-pic");
        const label = el(doc, "label", "block text-[11px] text-gray-400", "Picture " + (i + 1) + " is:");
        label.setAttribute("for", id);
        const select = el(doc, "select", "w-full bg-gray-900 text-gray-100 text-xs rounded px-1 py-1 border border-gray-700");
        setStyle(select, { width: "100%", minWidth: "0", boxSizing: "border-box" });
        select.setAttribute("id", id);
        select.setAttribute("data-ask-picture", String(i));
        [["same", "The same person"], ["different", "Someone else"], ["unsure", "Not sure"]].forEach(function (o) {
          const opt = el(doc, "option", "", o[1]);
          opt.setAttribute("value", o[0]);
          select.appendChild(opt);
        });
        select.value = "same";
        const other = nameField(doc, vm.askId, "Who is it? (optional)", "picture-" + i);
        showNode(other.wrap, false);
        choices[i] = "same";
        pictureNames[i] = other.input;
        select.addEventListener("change", function () {
          choices[i] = String(select.value || "same");
          showNode(other.wrap, choices[i] === "different");
        });
        wrap.appendChild(label);
        wrap.appendChild(select);
        wrap.appendChild(other.wrap);
        return wrap;
      }));
    }
    if (vm.askedAt) card.appendChild(el(doc, "div", "text-[11px] text-gray-500", "Asked " + vm.askedAt));
    const row = el(doc, "div", "flex items-center gap-2");
    const input = el(doc, "input", "flex-1 bg-gray-900 text-gray-100 text-xs rounded px-2 py-1 border border-gray-700");
    setStyle(input, { minWidth: "0" });
    input.setAttribute("type", "text");
    input.setAttribute("maxlength", "500");
    input.setAttribute("placeholder", multi ? "Who is the first picture?" : "Your answer");
    input.setAttribute("aria-label", multi ? "Who is the first picture?" : "Your answer");
    input.setAttribute("data-ask-input", vm.askId);
    const answerBtn = el(doc, "button", "text-xs bg-sky-700 hover:bg-sky-600 text-white rounded px-3 py-1", "Answer");
    answerBtn.setAttribute("type", "button");
    answerBtn.setAttribute("data-ask-action", "answer");
    const dismissBtn = el(doc, "button", "text-xs bg-gray-800 hover:bg-gray-700 text-gray-300 rounded px-3 py-1 border border-gray-700", "Dismiss");
    dismissBtn.setAttribute("type", "button");
    dismissBtn.setAttribute("data-ask-action", "dismiss");
    // "I don't know": closes the card without a name (see the header comment).
    let dontKnowBtn = null;
    if (vm.whoIsThis) {
      dontKnowBtn = el(doc, "button", "text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 rounded px-3 py-1 border border-gray-600", "I don't know");
      dontKnowBtn.setAttribute("type", "button");
      dontKnowBtn.setAttribute("data-ask-action", "dont-know");
      dontKnowBtn.setAttribute("title", "No name is saved. Orion may ask again later.");
    }
    const note = el(doc, "div", "text-[11px] text-amber-300 hidden");
    // An empty Answer points at the button that says what she means.
    if (dontKnowBtn) note.setAttribute("data-empty-hint", "Type a name first, or press I don't know.");
    // Every button is locked while a request is in flight, so a double
    // click cannot send a second POST and flash a spurious 409.
    const buttons = dontKnowBtn ? [answerBtn, dontKnowBtn, dismissBtn] : [answerBtn, dismissBtn];
    function run(action, text, extra) {
      buttons.forEach(function (b) { b.disabled = true; });
      return Promise.resolve(onAction(vm.askId, action, text, note, undefined, extra)).finally(function () {
        buttons.forEach(function (b) { b.disabled = false; });
      });
    }
    const why = vm.whoIsThis ? whyField(doc, vm.askId) : null;
    answerBtn.addEventListener("click", function () {
      const whyText = why ? why.input.value : "";
      if (!multi) return run("answer", input.value, withWhy(undefined, whyText));
      const names = {};
      Object.keys(pictureNames).forEach(function (k) { names[k] = pictureNames[k].value; });
      return run("answer", input.value, withWhy({ pictures: pictureSubmission(vm.images, choices, names) }, whyText));
    });
    dismissBtn.addEventListener("click", function () {
      return run("dismiss", "");
    });
    if (dontKnowBtn) {
      // Closes the whole card: any per-picture choices are not sent (she does not know who it is).
      dontKnowBtn.addEventListener("click", function () {
        return run("dismiss", "", { dontKnow: true });
      });
    }
    row.appendChild(input);
    row.appendChild(answerBtn);
    if (dontKnowBtn) row.appendChild(dontKnowBtn);
    row.appendChild(dismissBtn);
    if (why) card.appendChild(why.wrap);
    card.appendChild(row);
    card.appendChild(note);
    return card;
  }

  // extra: optional {names} / {pictures} / {why} sent with an answer.
  async function submitAction(fetchFn, askId, action, answerText, resolution, extra) {
    const url = "/api/asks/" + encodeURIComponent(askId) + "/" + action;
    const init = { method: "POST", headers: { "Content-Type": "application/json" } };
    if (action === "emergence-approve" || action === "emergence-decline") {
      init.headers["X-Requested-With"] = "orion-hub";
      init.body = JSON.stringify(action === "emergence-decline" && answerText ? { reason: String(answerText).trim() } : {});
    }
    if (action === "answer") {
      const body = { answer: String(answerText || "").trim() };
      if (extra && extra.names && Object.keys(extra.names).length) body.names = extra.names;
      if (extra && Array.isArray(extra.pictures) && extra.pictures.length) body.pictures = extra.pictures;
      if (extra && typeof extra.why === "string" && extra.why.trim()) body.why = extra.why.trim();
      init.body = JSON.stringify(body);
    }
    if (action === "resolve") {
      init.body = JSON.stringify({ resolution: String(resolution || ""), note: String(answerText || "").trim() });
    }
    if (action === "dismiss" && extra && extra.dontKnow) {
      init.body = JSON.stringify({ reason: "dont_know" });
    }
    const resp = await fetchFn(url, init);
    let body = null;
    try {
      body = await resp.json();
    } catch (_e) {
      body = null;
    }
    return { ok: resp.ok, status: resp.status, body: body };
  }

  // At most this many questions show at once; the rest scroll inside the list so
  // a long queue cannot push the chat off the top of the Hub.
  const MAX_VISIBLE_ASKS = 2;

  // Pixel height of the first `max` cards plus the gaps between them, or null
  // when everything already fits (no cap needed).
  function visibleAsksMaxHeight(heights, gap, max) {
    const limit = max == null ? MAX_VISIBLE_ASKS : max;
    if (!heights || heights.length <= limit) return null;
    let total = 0;
    for (let i = 0; i < limit; i++) total += Number(heights[i]) || 0;
    return total + (Number(gap) || 0) * (limit - 1);
  }

  function capVisibleAsks(win, list) {
    const kids = Array.prototype.slice.call(list.children);
    // space-y-* spaces cards with margins, not row-gap.
    const gap = kids[1] ? parseFloat(win.getComputedStyle(kids[1]).marginTop) || 0 : 0;
    const px = visibleAsksMaxHeight(kids.map(function (k) { return k.offsetHeight; }), gap);
    // px of 0 means the Hub tab is hidden (nothing measurable): do not cap.
    list.style.maxHeight = !px ? "" : Math.ceil(px) + "px";
  }

  function mount(doc, fetchFn) {
    const list = doc.getElementById("visionAsksList");
    const status = doc.getElementById("visionAsksStatus");
    if (!list || !status) return null;
    // Real questions sit above the checks, in their own block.
    const own = doc.getElementById("ownQuestionsList") || list;
    const envelopes = [];

    // True while Juniper is mid-answer: a box has focus or unsent text. The
    // timed poll skips then, because refresh() rebuilds every card and would
    // wipe what she is typing.
    function isTyping() {
      const active = doc.activeElement;
      if (active && active.getAttribute && active.getAttribute("data-ask-input")) return true;
      return hasText(list) || hasText(own);
    }

    // A picked choice counts too: a rebuild would clear it.
    function hasText(node) {
      if (!node) return false;
      if (node.getAttribute && node.getAttribute("data-ask-input") && String(node.value || "").trim()) return true;
      if (node.getAttribute && node.getAttribute("data-ask-choice") && node.checked) return true;
      if (node.getAttribute && node.getAttribute("data-ask-picture") && node.value && node.value !== "same") return true;
      const kids = node.children || [];
      for (let i = 0; i < kids.length; i++) if (hasText(kids[i])) return true;
      return false;
    }

    async function refresh() {
      try {
        const resp = await fetchFn("/api/asks?status=open");
        if (!resp.ok) {
          status.textContent = errorLine(resp.status);
          return;
        }
        const data = await resp.json();
        const asks = (data && data.asks) || [];
        status.textContent = statusLine(asks);
        while (list.firstChild) list.removeChild(list.firstChild);
        while (own.firstChild) own.removeChild(own.firstChild);
        envelopes.forEach(function (node) { own.appendChild(node); });
        asks.forEach(function (ask) {
          (isCuriosityQuestion(ask) ? own : list).appendChild(renderAsk(doc, ask, onAction, fetchFn, refresh));
        });
        if (doc.defaultView) capVisibleAsks(doc.defaultView, list);
      } catch (_e) {
        status.textContent = "Can't reach the Hub to load Orion's questions.";
      }
    }

    async function onAction(askId, action, answerText, note, resolution, extra) {
      if (action === "answer" && !String(answerText || "").trim()) {
        note.textContent = (note.getAttribute && note.getAttribute("data-empty-hint")) || "Type an answer first, or press Dismiss.";
        note.classList.remove("hidden");
        return;
      }
      if (action === "resolve" && resolution === "revised" && !String(answerText || "").trim()) {
        note.textContent = errorLine(422, "revised_needs_note");
        note.classList.remove("hidden");
        return;
      }
      try {
        const res = await submitAction(fetchFn, askId, action, answerText, resolution, extra);
        if (!res.ok) {
          note.textContent = errorLine(res.status, res.body && res.body.detail);
          note.classList.remove("hidden");
          if (res.status !== 409 && res.status !== 404) return;
        }
        const guesses = res.ok && res.body && res.body.guesses;
        if (guesses) {
          const envelope = renderEnvelope(doc, fetchFn, askId, guesses, function () {
            envelopes.splice(envelopes.indexOf(envelope), 1);
            own.removeChild(envelope);
          });
          envelopes.push(envelope);
          // Before the refresh: if that one fails, her answered card is still gone and the guesses are still there.
          Array.from(own.children || []).forEach(function (c) { if (c.getAttribute("data-ask-id") === askId) own.removeChild(c); });
          own.appendChild(envelope);
        }
      } catch (_e) {
        note.textContent = "Can't reach the Hub; your answer was not saved.";
        note.classList.remove("hidden");
        return;
      }
      await refresh();
    }

    refresh();
    const timer = global.setInterval(function () {
      if (!doc.hidden && !isTyping()) refresh();
    }, POLL_MS);
    return { refresh: refresh, onAction: onAction, isTyping: isTyping, stop: function () { global.clearInterval(timer); } };
  }

  const api = {
    askImageView: askImageView,
    askImageViews: askImageViews,
    imageAlt: imageAlt,
    isSamePerson: isSamePerson,
    isCuriosityQuestion: isCuriosityQuestion,
    renderEnvelope: renderEnvelope,
    whoseGuess: whoseGuess,
    PICK_LINES: PICK_LINES,
    pairIds: pairIds,
    samePersonSubmission: samePersonSubmission,
    isPersonConfirm: isPersonConfirm,
    personConfirmName: personConfirmName,
    personConfirmSubmission: personConfirmSubmission,
    personConfirmPicturesSubmission: personConfirmPicturesSubmission,
    pictureSubmission: pictureSubmission,
    askCardViewModel: askCardViewModel,
    statusLine: statusLine,
    errorLine: errorLine,
    isResolvable: isResolvable,
    revisionProblem: revisionProblem,
    submitAction: submitAction,
    renderAsk: renderAsk,
    mount: mount,
    visibleAsksMaxHeight: visibleAsksMaxHeight,
    askedAtText: askedAtText,
  };

  global.OrionVisionAsks = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () {
      api.mount(document, global.fetch.bind(global));
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
