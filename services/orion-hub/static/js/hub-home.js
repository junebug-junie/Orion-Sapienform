(function (global) {
  // Hub home, tidier layout (2026-12-22). This file moves nothing and draws no Orion words of its own:
  // every count and teaser is read from what the older modules already wrote into the page
  // (app.js, vision-asks.js, chores.js, people.js, sitting.js, memory-pages.js, projects.js, arcs.js, wants.js, shown.js, way-round.js, self-tests.js, pursuits.js).
  //   - top bar: three buttons with counts that open pop-ups (attention, notifications, schedules)
  //   - World Pulse ticker and reader, from the run app.js loaded (event orion:world-pulse)
  //   - thirteen tiles over one swipeable deck, which can also open large (three of them only while their switch is on)
  //   - chat card: "Orion is asking", the more menu, the turn settings line
  //   - Walkway stories / history as two tabs of one card
  const UNKNOWN = "–";
  const NOT_LOADED = /loading|could not|can't reach|did not load|went wrong|not set up|unread|no work-in-play page yet|daily write is off/i;

  function leadingNumber(text) {
    const m = /^\s*(\d+)/.exec(String(text || ""));
    return m ? Number(m[1]) : null;
  }

  // status: the schedule list's own line. null: a refresh is under way, so what is shown stands.
  function scheduleCount(text, hidden, status) {
    if (/^Loading/.test(status)) return null;
    if (!/^Last refresh/.test(status)) return UNKNOWN;
    const n = hidden ? 0 : leadingNumber(text);
    return n === null ? UNKNOWN : n;
  }

  // rows: how many cards the list holds; status: the card's own status line.
  function tileCount(kind, status, rows) {
    // The card's own total comes first: a list may be capped, or hold people joined into others.
    // Arcs/wiki leftover cards must not paint a number when the status is unread or not loaded.
    if ((kind === "arcs" || kind === "wiki") && NOT_LOADED.test(String(status || ""))) return UNKNOWN;
    const n = leadingNumber(status);
    if (n !== null) return String(n);
    if (kind === "chores" || kind === "sitting") return UNKNOWN;
    const known = kind === "people" && String(status || "").match(/\d+(?= (?:person|people|animals?)\b)/g);
    if (known) return String(known.reduce(function (sum, x) { return sum + Number(x); }, 0));
    if (!rows && (!String(status || "").trim() || NOT_LOADED.test(status))) return UNKNOWN;
    return String(rows);
  }

  function sectionName(category) {
    return String(category || "").replace(/_/g, " ").trim().replace(/\b(us|ai|gpu)\b/g, function (w) { return w.toUpperCase(); });
  }

  // What a line says beyond the headline. The digest often repeats the headline and adds "(1 articles across 1 sources)".
  function beyond(title, line) {
    const s = String(line || "").trim();
    return s.indexOf(title) === 0 ? s.slice(title.length).replace(/^[\s.(]+|[\s)]+$/g, "") : s;
  }

  // Stories with a title only: a blank headline is not shown.
  function pulseStories(payload) {
    const digest = payload && payload.digest;
    const items = digest && Array.isArray(digest.items) ? digest.items : [];
    return items.filter(function (i) { return i && String(i.title || "").trim(); }).map(function (i) {
      const title = String(i.title).trim(), summary = beyond(title, i.summary), why = beyond(title, i.why_it_matters);
      return { section: sectionName(i.category), title: title, summary: summary, why: why === summary ? "" : why };
    });
  }

  function pulseSections(stories) {
    return stories.map(function (s) { return s.section; }).filter(function (s, i, all) { return s && all.indexOf(s) === i; });
  }

  // The day the run was made, and its age once that is more than a day and a half: old news must say so.
  function pulseDay(payload, now) {
    const made = new Date(String((payload && payload.digest && payload.digest.generated_at) || ""));
    if (isNaN(made)) return { text: "", old: false };
    const hours = (now - made) / 3600000, days = Math.floor(hours / 24);
    return { text: made.toLocaleDateString("en-US", { month: "short", day: "numeric" }) + (hours > 36 ? " · " + days + (days === 1 ? " day old" : " days old") : ""), old: hours > 36 };
  }

  // payload undefined: app.js has not said yet; null: it found no run, and its status line says why.
  function pulseNote(payload, status, now) {
    if (payload === undefined) return "Loading World Pulse…";
    if (payload === null) return status;
    return "The World Pulse of " + (pulseDay(payload, now).text || "an unknown day") + " has no stories.";
  }

  function storyQuote(story, runId) {
    // The run id goes with the words, so a claim can be traced to its run later.
    return ["> World Pulse" + (runId ? " (run " + runId + ")" : "") + ": " + story.title].concat(story.summary ? ["> " + story.summary.replace(/\s*\n\s*/g, " ")] : []).join("\n") + "\n\n";
  }

  function settingsSummary(s) {
    const on = function (v) { return v ? "on" : "off"; };
    return ["Recall " + on(s.recall), "No-write " + on(s.noWrite), "TTS " + on(s.tts), "Social room " + on(s.room), s.room && s.posture]
      .filter(Boolean).join(" · ");
  }

  const api = {
    scheduleCount: scheduleCount, tileCount: tileCount, pulseStories: pulseStories, pulseSections: pulseSections,
    pulseDay: pulseDay, pulseNote: pulseNote, storyQuote: storyQuote, settingsSummary: settingsSummary, mount: mount,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.OrionHubHome = api;

  function el(doc, tag, cls, text) {
    const n = doc.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function mount(doc, win) {
    const $ = function (id) { return doc.getElementById(id); };
    const text = function (id) { const n = $(id); return n ? n.textContent.trim() : ""; };
    const watch = function (id, fn, attrs) {
      const n = $(id);
      if (!n) return;
      const opts = { childList: true, subtree: true, characterData: true };
      if (attrs) { opts.attributes = true; opts.attributeFilter = ["class", "hidden"]; }
      new win.MutationObserver(fn).observe(n, opts);
      fn();
    };

    // ---- pop-ups ----
    let open = null, opener = null;
    function closePop() {
      if (!open) return;
      if (open === $("hubDecks")) { open.classList.remove("is-large"); open.removeAttribute("role"); open.removeAttribute("aria-modal"); $("hubDeckLarge").textContent = "Open larger"; }
      else open.hidden = true;
      // The bell counts what the severity filter shows, so a filter does not outlive its pop-up.
      const sieve = open === $("hubPopNotifications") && $("notificationFilter");
      if (sieve && sieve.value !== "all") { sieve.value = "all"; sieve.dispatchEvent(new win.Event("change", { bubbles: true })); }
      open = null;
      doc.body.classList.remove("hub-pop-open");
      if (opener && opener.focus) opener.focus();
      opener = null;
    }
    function openPop(node, from) {
      if (!node) return;
      closePop();
      open = node; opener = from || null;
      if (node === $("hubDecks")) { node.classList.add("is-large"); node.setAttribute("role", "dialog"); node.setAttribute("aria-modal", "true"); $("hubDeckLarge").textContent = "Close"; $("hubDeckLarge").focus(); }
      else { node.hidden = false; const p = node.querySelector(".hub-pop__panel"); if (p) p.focus(); }
      doc.body.classList.add("hub-pop-open");
    }
    doc.querySelectorAll("[data-hub-pop-open]").forEach(function (b) {
      b.addEventListener("click", function () { openPop($(b.getAttribute("data-hub-pop-open")), b); });
    });
    doc.querySelectorAll(".hub-pop").forEach(function (p) {
      p.addEventListener("click", function (ev) { if (ev.target === p || ev.target.closest("[data-hub-pop-close]")) closePop(); });
    });
    win.addEventListener("hashchange", function () {
      // Reply and "Open chat" from another tab: app.js focuses the chat box before its tab is shown, which does nothing.
      const toChat = win.location.hash === "#chat" && (open === $("hubPopAttention") || open === $("hubPopNotifications"));
      if (toChat) opener = null;
      closePop();
      if (toChat && $("chatInput")) win.setTimeout(function () { $("chatInput").focus(); }, 0);
    });
    // Reply on a message, and anything else that puts the cursor in the chat box, needs the chat in sight.
    if ($("chatInput")) $("chatInput").addEventListener("focus", function () { opener = null; closePop(); });
    // Notify settings is a side drawer that lies under the pop-ups, so its pop-up makes way.
    if ($("settingsOpenButton")) $("settingsOpenButton").addEventListener("click", function () { opener = null; closePop(); });
    // An older modal opened from a pop-up lies over it and keeps its own keys.
    function onTop() { const at = open && doc.elementFromPoint(win.innerWidth / 2, win.innerHeight / 2); return !!at && open.contains(at); }
    function holdTab(ev) {
      const stops = Array.from(open.querySelectorAll("a[href], button, input, select, textarea, summary, [tabindex='0']"))
        .filter(function (n) { return !n.disabled && n.tabIndex >= 0 && n.getClientRects().length; });
      if (!stops.length) return;
      const first = stops[0], last = stops[stops.length - 1], now = doc.activeElement;
      const outside = !open.contains(now);
      if (ev.shiftKey ? (outside || now === first || !stops.includes(now)) : (outside || now === last)) { ev.preventDefault(); (ev.shiftKey ? last : first).focus(); }
    }

    // ---- top bar counts ----
    function badge(id, value) {
      const n = $(id);
      if (!n) return;
      n.textContent = String(value);
      n.classList.toggle("is-zero", value === 0 || value === "0");
      const b = n.closest("[data-hub-label]");
      if (b) b.title = b.getAttribute("data-hub-label") + ": " + (value === UNKNOWN ? "not loaded" : value);
      if (b) b.setAttribute("aria-label", b.title);
    }
    // Both lists stay empty until their first good load: they write a "none" line when there is nothing.
    const counted = function (n) { return n === null ? UNKNOWN : n; };
    const drawn = function (id) { return $(id).childElementCount > 0; };
    watch("attentionList", function () { badge("hubCountAttention", drawn("attentionList") ? counted(leadingNumber(text("attentionCount"))) : UNKNOWN); });
    watch("notificationList", function () { badge("hubCountNotifications", drawn("notificationList") ? $("notificationList").querySelectorAll("[data-tray-row]").length : UNKNOWN); });
    const paintSchedules = function () {
      const n = scheduleCount(text("scheduleAttentionSummary"), $("scheduleAttentionSummary").classList.contains("hidden"), text("scheduleInventoryStatus"));
      if (n !== null) badge("hubCountSchedules", n);
    };
    watch("scheduleAttentionSummary", paintSchedules, true);
    watch("scheduleInventoryStatus", paintSchedules);

    // ---- tiles and decks ----
    const body = $("hubDeckBody");
    const KINDS = {
      asks: ["visionAsksStatus", "visionAsksList", "[data-ask-id]", "ownQuestionsList"], chores: ["choresStatus", null, ""],
      people: ["peopleStatus", "peopleList", "[data-person-id]"], sitting: ["sittingStatus", null, ""], pages: ["memoryPagesStatus", "memoryPagesTabs", "button"],
      wiki: ["wikiStatus", "wikiList", "[data-wiki-slug]"],
      projects: ["projectsStatus", "projectsList", "[data-project-id]"],
      arcs: ["arcsStatus", "arcsList", "[data-arc-id]"],
      wants: ["wantsStatus", "wantsList", "[data-want-id]"],
      shown: ["shownStatus", "shownList", "[data-shown-id]"],
      round: ["roundStatus", "roundList", "[data-round-id]"],
      selftests: ["selfTestsStatus", "selfTestsList", "[data-self-test-id]"],
      pursuits: ["pursuitsStatus", "pursuitsList", "[data-pursuit-id]"],
    };
    function rail() { const k = KINDS[body.getAttribute("data-deck")]; return k && k[1] && k[1] !== "memoryPagesTabs" && k[1] !== "wikiList" ? $(k[1]) : null; }
    function pick(kind) {
      body.setAttribute("data-deck", kind);
      doc.querySelectorAll("[data-hub-tile]").forEach(function (t) { t.setAttribute("aria-pressed", String(t.getAttribute("data-hub-tile") === kind)); });
      const list = rail();
      if (list) list.scrollLeft = 0;
      $("hubDeckPrev").hidden = $("hubDeckNext").hidden = !list;
    }
    // The older modules redraw their cards every minute. Each card scrolls by itself here, so its place is put back.
    function keepPlaces(list, sel) {
      if (!list) return;
      const attr = sel.slice(1, -1), places = new Map();
      const idOf = function (card) { const n = card.matches(sel) ? card : card.querySelector(sel); return n && n.getAttribute(attr); };
      list.addEventListener("scroll", function (ev) { if (ev.target.parentElement === list) places.set(idOf(ev.target), ev.target.scrollTop); }, true);
      new win.MutationObserver(function () {
        Array.from(list.children).forEach(function (c) { const at = places.get(idOf(c)); if (at && !c.scrollTop) c.scrollTop = at; });
      }).observe(list, { childList: true });
    }
    if (body) {
      doc.querySelectorAll("[data-hub-tile]").forEach(function (tile) {
        const kind = tile.getAttribute("data-hub-tile"), k = KINDS[kind];
        tile.addEventListener("click", function () { pick(kind); });
        const paint = function () {
          const list = k[1] && $(k[1]);
          // Orion's own questions stand in a block above the checks (vision-asks.js). They wait for her too.
          const cards = [list, k[3] && $(k[3])].reduce(function (all, box) { return all.concat(box ? Array.from(box.children) : []); }, []);
          const rows = cards.filter(function (c) { return c.matches(k[2]) || c.querySelector(k[2]); }).length;
          const n = tileCount(kind, text(k[0]), rows);
          tile.querySelector("[data-hub-tile-count]").textContent = n;
          tile.querySelector("[data-hub-tile-teaser]").textContent = text(k[0]);
          if (kind === "asks") { badge("hubAsksCount", n); $("hubAsksButton").classList.toggle("is-quiet", n === "0" || n === UNKNOWN); }
        };
        watch(k[0], paint);
        if (k[1]) watch(k[1], paint);
        if (k[3] && $(k[3])) watch(k[3], paint);
        if (k[1] && kind !== "pages" && kind !== "wiki") keepPlaces($(k[1]), k[2]);
      });
      const step = function (d) { const l = rail(); if (l) l.scrollBy({ left: d * Math.max(240, l.clientWidth * 0.8), behavior: "smooth" }); };
      $("hubDeckPrev").addEventListener("click", function () { step(-1); });
      $("hubDeckNext").addEventListener("click", function () { step(1); });
      $("hubDeckLarge").addEventListener("click", function (ev) { if (open === $("hubDecks")) closePop(); else openPop($("hubDecks"), ev.currentTarget); });
      $("hubAsksButton").addEventListener("click", function (ev) { pick("asks"); openPop($("hubDecks"), ev.currentTarget); });
      pick("asks");
    }

    // ---- chat card ----
    const more = $("hubChatMoreButton"), menu = $("hubChatMenu");
    function setMenu(on) { menu.hidden = !on; more.setAttribute("aria-expanded", String(on)); }
    if (more && menu) {
      more.addEventListener("click", function () { setMenu(menu.hidden); });
      menu.addEventListener("click", function (ev) { if (ev.target.closest("button")) setMenu(false); });
      doc.addEventListener("click", function (ev) { if (!menu.hidden && !menu.contains(ev.target) && !more.contains(ev.target)) setMenu(false); });
      // The live-turn Cockpit button sits in this menu: a dot says it is there.
      watch("cockpitLiveButton", function () { more.classList.toggle("has-live", !$("cockpitLiveButton").classList.contains("hidden")); }, true);
    }
    const setBtn = $("hubTurnSettingsButton"), setBox = $("hubTurnSettings");
    if (setBtn && setBox) {
      setBtn.addEventListener("click", function () { setBox.hidden = !setBox.hidden; setBtn.setAttribute("aria-expanded", String(!setBox.hidden)); });
      const paintSettings = function () {
        const on = function (id) { const n = $(id); return !!(n && n.checked); };
        const sel = $("socialRedactionPostureSelect");
        const next = settingsSummary({ recall: on("recallToggle"), noWrite: on("noWriteToggle"), tts: on("textToSpeechToggle"), room: on("socialRoomToggle"),
          posture: sel && sel.selectedOptions[0] ? sel.selectedOptions[0].textContent.trim() : "" });
        if ($("hubTurnSettingsSummary").textContent !== next) $("hubTurnSettingsSummary").textContent = next;
      };
      setBox.addEventListener("change", paintSettings);
      paintSettings();
      // app.js also sets these switches from code, which fires no event.
      win.setInterval(function () { if (!doc.hidden) paintSettings(); }, 2000);
    }

    // ---- walkway tabs ----
    const pane = $("walkwayPane");
    if (pane) pane.querySelectorAll("[data-walkway-tab]").forEach(function (b) {
      b.addEventListener("click", function () {
        pane.setAttribute("data-tab", b.getAttribute("data-walkway-tab"));
        pane.querySelectorAll("[data-walkway-tab]").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      });
    });

    // ---- World Pulse ----
    let stories = [], filter = "", pulse;
    function askAbout(story) {
      const input = $("chatInput");
      if (!input) return;
      input.value = storyQuote(story, pulse && ((pulse.digest || {}).run_id || (pulse.run || {}).run_id)) + input.value; // into the box, never sent
      input.dispatchEvent(new win.Event("input", { bubbles: true }));
      opener = null;
      closePop();
      input.focus();
    }
    function paintReader() {
      const chips = $("hubPulseFilters"), cards = $("hubPulseCards");
      chips.replaceChildren(); cards.replaceChildren();
      const sections = pulseSections(stories);
      if (stories.length) [""].concat(sections).forEach(function (s) {
        const b = el(doc, "button", "hub-seg", s || "All");
        b.type = "button";
        b.setAttribute("aria-pressed", String(s === filter));
        b.addEventListener("click", function () { filter = s; paintReader(); });
        chips.appendChild(b);
      });
      stories.filter(function (s) { return !filter || s.section === filter; }).forEach(function (s) {
        const c = el(doc, "article", "hub-pulse-card");
        if (s.section) c.appendChild(el(doc, "div", "hub-kicker", s.section));
        c.appendChild(el(doc, "h3", "", s.title));
        if (s.summary) c.appendChild(el(doc, "p", "", s.summary));
        if (s.why) { const w = el(doc, "p", "hub-pulse-why"); w.append(el(doc, "strong", "", "Why it matters: "), s.why); c.appendChild(w); }
        const ask = el(doc, "button", "hub-button", "Ask Orion about this");
        ask.type = "button";
        ask.addEventListener("click", function () { askAbout(s); });
        c.appendChild(ask);
        cards.appendChild(c);
      });
    }
    function paintTicker() {
      const track = $("hubTickerTrack");
      track.replaceChildren();
      $("hubTickerAll").textContent = stories.length ? "Read all " + stories.length : "Read";
      if (!stories.length) { track.classList.add("is-still"); track.appendChild(el(doc, "span", "hub-ticker__note", pulseNote(pulse, text("worldPulseStatus"), new Date()))); return; }
      track.classList.remove("is-still");
      // Two copies make the loop seamless; the second is hidden from readers and the Tab key.
      [false, true].forEach(function (copy) {
        const run = el(doc, "div", "hub-ticker__run");
        if (copy) run.setAttribute("aria-hidden", "true");
        stories.forEach(function (s) {
          const b = el(doc, "button", "hub-ticker__item");
          b.type = "button";
          if (copy) b.tabIndex = -1;
          if (s.section) b.appendChild(el(doc, "span", "hub-kicker", s.section));
          b.appendChild(el(doc, "span", "", s.title));
          b.addEventListener("click", function () { filter = s.section; paintReader(); openPop($("hubPopPulse"), b); });
          run.appendChild(b);
        });
        track.appendChild(run);
      });
      track.style.animationDuration = Math.max(40, stories.length * 9) + "s";
    }
    function paintDay() {
      const day = pulseDay(stories.length ? pulse : null, new Date());
      $("hubTickerDate").textContent = day.text;
      $("hubTickerDate").classList.toggle("is-old", day.old);
    }
    // app.js sends this once per load, and when it finds a newer run later. A run that is starting or has failed sends nothing, so the last stories stay.
    function onPulse(payload) {
      pulse = payload;
      stories = pulseStories(pulse); filter = "";
      paintDay(); paintTicker(); paintReader();
    }
    if ($("hubTickerTrack")) {
      win.addEventListener("orion:world-pulse", function (ev) { onPulse(ev.detail); });
      onPulse(undefined);
      win.setInterval(paintDay, 3600000); // a page left open overnight
      const pause = $("hubTickerPause");
      pause.addEventListener("click", function () {
        const on = $("hubTickerTrack").classList.toggle("is-paused");
        const label = on ? "Play the ticker" : "Pause the ticker";
        pause.textContent = on ? "▶" : "❚❚";
        pause.setAttribute("aria-label", label); pause.title = label;
      });
    }

    // Capture: decided before an older modal's own Escape handler takes it off the top.
    doc.addEventListener("keydown", function (ev) {
      if (ev.key === "Tab" && open && onTop()) return holdTab(ev);
      if (ev.key !== "Escape") return;
      if (menu && !menu.hidden) { setMenu(false); more.focus(); } else if (onTop()) closePop();
    }, true);
  }

  if (global.document && global.document.addEventListener) {
    global.document.addEventListener("DOMContentLoaded", function () { mount(global.document, global); });
  }
})(typeof window !== "undefined" ? window : globalThis);
