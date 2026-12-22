(function (global) {
  // Consults in Hub chat (scripts/consult_loop.py,
  // docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md).
  //
  // Orion takes a plumbing question to Claude before Juniper. Each turn arrives
  // live on the chat socket as kind "consult_turn"; the brief as
  // "consult_brief", with Yes / No / No-because buttons that POST to
  // /api/consults/{id}/decision, and "Needs discussion", which POSTs to
  // /api/consults/{id}/discussion and leaves the brief open. A yes or a
  // discussion files one GitHub ticket; the line under the buttons links it, or
  // says why it was not filed and offers to try again. Live turns of one consult fold into a single
  // line (who spoke last, how many turns, the first sentence). That line stays
  // pinned to the top of the thread while the consult is open. A click on it,
  // or a click in the open text, folds the chain at once. A drag selects text
  // and does not fold it.
  // A brief waiting for her answer starts open; its words and its conversation
  // fold the same way, and its buttons stay. Hub chat keeps no history
  // across a reload, so on page load GET /api/consults?recent_hours=48 brings
  // back: every brief still waiting for her answer (in full, with its
  // buttons), and every other consult touched in the last 48 h as ONE
  // collapsed line with its status, failures included. A click opens its
  // status and turns.
  //
  // Not in Orion's context: consult rows carry no turnId and no
  // data-message-body, so the memory bridge and Ask Claude skip them, and
  // consult turns are never written to chat history.
  //
  // Everything is rendered with textContent, never innerHTML: the text comes
  // from two models.
  //
  // Ref id (2026-11-25, Juniper: "why don't we have an id ref number so I can
  // talk to orion in chat about what the hell this is about"): every brief and
  // summary line shows "ref consult <id>". Orion opens it in chat with
  // `python -P -m orion.dig consult <id>` (orion/dig/consults.py).

  const shownBriefs = new Set();
  const shownSummaries = new Set();
  const RECENT_HOURS = 48;
  const DISCUSSING = "You asked to discuss this first. You can still answer Yes or No here.";
  const FOLD_HINT = "Click the text or the top line to fold. Drag to copy.";
  const PREVIEW_CLASS = "consult-chain-pin block w-full text-left text-xs font-semibold";

  function conversation(doc) {
    return (doc || global.document).getElementById("conversation");
  }

  function label(doc, text, cls) {
    const el = doc.createElement("div");
    el.className = "text-xs font-semibold " + cls;
    el.textContent = text;
    return el;
  }

  function body(doc, text) {
    const el = doc.createElement("div");
    el.className = "text-sm text-white select-text";
    el.style.whiteSpace = "pre-wrap";
    el.textContent = String(text || "");
    return el;
  }

  function speakerColour(speaker) {
    if (speaker === "Claude") return "text-amber-300";
    if (speaker === "Orion") return "text-green-300";
    return "text-slate-400";
  }

  function firstSentence(text) {
    const flat = String(text || "").replace(/\s+/g, " ").trim();
    if (!flat) return "";
    const end = flat.search(/[.!?](\s|$)/);
    const sentence = end === -1 ? flat : flat.slice(0, end + 1);
    return sentence.length > 140 ? sentence.slice(0, 139) + "…" : sentence;
  }

  function childWith(parent, key) {
    const kids = parent.children || [];
    for (let i = 0; i < kids.length; i++) {
      if (kids[i].dataset && kids[i].dataset[key]) return kids[i];
    }
    return null;
  }

  function findChain(container, consultId) {
    if (!consultId) return null;
    const kids = container.children || [];
    for (let i = 0; i < kids.length; i++) {
      const n = kids[i];
      if (n.dataset && n.dataset.role === "consult-chain" && n.dataset.consultId === consultId) return n;
    }
    return null;
  }

  function refText(consultId) {
    return "ref consult " + consultId + " · in chat: \"open consult " + consultId + "\"";
  }

  function refLine(doc, consultId) {
    const el = doc.createElement("div");
    el.className = "text-[11px] text-slate-400 select-all";
    el.dataset.consultRef = consultId;
    el.textContent = refText(consultId);
    return el;
  }

  let lastSingleClickAt = -Infinity;
  let lastFoldAt = -Infinity;
  // A real double-click's second press arrives within about a second. After that,
  // a detail-2 click is a new gesture whose first press this thread never saw.
  const DOUBLE_CLICK_BOUND_MS = 1000;

  // One capture-phase click listener on the thread, installed once. It runs
  // before any button inside the thread sees the click. A fold moves what is
  // under her cursor. If the OS still counts her next click as part of the same
  // double-click (detail 2 or more) and a fold fired on or after its first
  // click, that click was meant for the text that is gone. It is dropped, so it
  // cannot press a button that moved under the cursor.
  // A click's own timeStamp is the clock for this. performance.now() is only
  // the fallback when a click has no timeStamp. Date.now() is the fallback
  // outside a browser.
  function clock() {
    const perf = global.performance;
    return perf && typeof perf.now === "function" ? perf.now() : Date.now();
  }
  function clickTime(e) {
    return typeof e.timeStamp === "number" && e.timeStamp > 0 ? e.timeStamp : clock();
  }
  // 4px is the Windows default drag box (SM_CXDRAG). A headless click moves 0.
  // Her own trackpad has not been measured. A real drag that selects words
  // moves much further than this.
  function pointerMoved(down, e) {
    if (!down || !e) return false;
    // Enter or Space fires a click with detail 0. That is not a drag, even if
    // an earlier mouse press was never released inside this chain.
    if (e.detail === 0) return false;
    return Math.abs((e.clientX || 0) - down.x) > 4 || Math.abs((e.clientY || 0) - down.y) > 4;
  }
  // Stamp the fold with the click's own time, not a later clock read. A busy
  // page can run the handler late. Using that later time would drop the second
  // click of a double-click that started after the fold.
  function markFold(e) {
    lastFoldAt = e ? clickTime(e) : clock();
  }

  function guardClicks(container) {
    if (!container || container.consultClickGuard || typeof container.addEventListener !== "function") return;
    container.consultClickGuard = true;
    container.addEventListener("click", function (e) {
      if (!e) return;
      const at = clickTime(e);
      if (!(e.detail > 1)) { lastSingleClickAt = at; return; }
      // A fold on that first click counts, including when both land on the same
      // clock tick. A later double-click, whose first click is newer than the
      // fold, is left alone.
      if (!(Number.isFinite(lastSingleClickAt) && lastFoldAt >= lastSingleClickAt)) return;
      if (at - lastSingleClickAt > DOUBLE_CLICK_BOUND_MS) return;
      if (typeof e.stopPropagation === "function") e.stopPropagation();
      if (typeof e.preventDefault === "function") e.preventDefault();
    }, true);
  }

  // After a fold the open text is gone, so the browser no longer knows where she
  // was reading. Bring the folded line into the thread's view if it left it, so
  // she lands on the consult she just closed, not somewhere else in the chat.
  function keepLineInView(container, line) {
    if (!container || !line || line.isConnected === false || typeof line.getBoundingClientRect !== "function" ||
        typeof container.getBoundingClientRect !== "function") return;
    const c = container.getBoundingClientRect();
    const r = line.getBoundingClientRect();
    if (r.top < c.top) container.scrollTop -= c.top - r.top;
    else if (r.bottom > c.bottom) container.scrollTop += r.bottom - c.bottom;
  }

  const presses = [];
  // One mouseup listener for the whole page, not one per consult. A removed
  // chain drops out of the list the next time the mouse button comes up.
  function installPointerGuard(doc) {
    if (!doc || doc.consultPointerGuard || typeof doc.addEventListener !== "function") return;
    doc.consultPointerGuard = true;
    doc.addEventListener("mouseup", function (e) {
      for (let i = presses.length - 1; i >= 0; i--) {
        const p = presses[i];
        if (p.root.isConnected === false) { presses.splice(i, 1); continue; }
        if (!e || !e.target || typeof p.root.contains !== "function" || !p.root.contains(e.target)) p.clear();
      }
    });
  }

  // One fold rule for a live chain and a page-load summary line. A stationary
  // click in the open text folds at once. The page used to wait, and then throw
  // the click away if the browser had selected the words under it, so a tap on
  // the text did not fold. A drag (the pointer moved) does not fold, so the
  // text can be copied. The 2nd and 3rd click of a double- or triple-click do
  // not fold. A click outside the text calls onLine (null when the line has
  // its own handler).
  function foldFromBody(root, line, detail, doc, onLine) {
    let down = null;
    guardClicks(conversation(doc));
    root.addEventListener("mousedown", function (e) {
      down = e ? { x: e.clientX || 0, y: e.clientY || 0 } : null;
      root.consultPointer = down;
    });
    // A drag that is released outside this chain never clicks it, so the press
    // would stay and the next keyboard activation would look like a drag.
    installPointerGuard(doc);
    presses.push({
      root: root,
      clear: function () { down = null; root.consultPointer = null; }
    });
    root.addEventListener("click", function (e) {
      const start = down;
      down = null;
      root.consultPointer = null;
      if (e && e.detail > 1) return;
      // Shift+click extends a selection she dragged. It is not a fold.
      if (e && e.shiftKey) return;
      if (pointerMoved(start, e)) return;
      const inBody = detail.style.display !== "none" && e && e.target &&
        typeof detail.contains === "function" && detail.contains(e.target);
      if (!inBody) { if (onLine) onLine(e); return; }
      detail.style.display = "none";
      markFold(e);
      keepLineInView(conversation(doc), line);
    });
  }

  // A line and the text under it: a click on the line opens or folds it, a click
  // in the open text folds it. Used by page-load summaries, briefs, a brief's
  // conversation, and session threads (session-threads.js). onOpen runs on each open.
  function foldable(root, line, detail, doc, onOpen) {
    line.addEventListener("click", function (e) {
      // The 2nd click of a double-click is not a new open or fold, as on a live chain's line.
      // A drag selects the line's words and does not open or fold it. The pointer
      // is cleared here so a later Enter or Space (clientX 0, no new press) is
      // not compared with the last mouse press and dropped as a drag.
      const start = root.consultPointer;
      root.consultPointer = null;
      if (e && e.detail > 1) return undefined;
      if (pointerMoved(start, e)) return undefined;
      if (detail.style.display !== "none") {
        detail.style.display = "none";
        markFold(e);
        keepLineInView(conversation(doc), line);
        return undefined;
      }
      detail.style.display = "";
      const opened = onOpen ? onOpen() : undefined;
      if (!opened || typeof opened.then !== "function") return opened;
      return opened.then(function () { global.OrionChatScroll.measure(conversation(doc)); });
    });
    // The line keeps its own handler, so foldFromBody gets no onLine.
    foldFromBody(root, line, detail, doc, null);
  }

  // A summary line she is reading stays, and the live row lands at the end like any news.
  // The consult's next live turn removes it once it is off screen; beside a brief, which
  // has no next turn, it stays until she reloads.
  function dropSummary(container, consultId, place) {
    Array.prototype.slice.call(container.children || []).forEach(function (n) {
      if (n.dataset && n.dataset.role === "consult-summary" && n.dataset.consultId === consultId && !place.reading(n)) n.remove();
    });
  }

  function renderTurn(frame, doc, fetchFn) {
    doc = doc || global.document;
    const container = conversation(doc);
    if (!container) return null;
    const speaker = String(frame.speaker || "");
    const consultId = String(frame.consult_id || "");
    // The consult loop always sends an id (scripts/consult_loop.py _push_turn). A frame
    // without one cannot be folded or named, so it is dropped.
    if (!consultId) return null;
    const text = String(frame.llm_response || "");
    const place = global.OrionChatScroll.before(container);
    // A consult shown as a summary line at page load whose turns arrive live: the live chain
    // replaces it, and a later page-load pass must not paint the summary again.
    shownSummaries.add(consultId);
    dropSummary(container, consultId, place);
    let chain = findChain(container, consultId);
    const isNew = !chain;
    if (!chain) {
      chain = doc.createElement("div");
      chain.className = "mb-3 pl-3 border-l-2 border-slate-600 cursor-pointer";
      chain.title = FOLD_HINT;
      chain.dataset.role = "consult-chain";
      chain.dataset.consultId = consultId;
      const preview = doc.createElement("button");   // a button, so Enter opens and folds it too
      preview.type = "button";
      // consult-chain-pin (style.css) keeps the line at the top of the thread
      // while its own chain scrolls past, so a long consult does not make her
      // scroll back up to find the close line. A folded chain is one line
      // tall, so its pin has no room to move.
      preview.className = PREVIEW_CLASS;
      preview.dataset.consultPreview = consultId;
      const detail = doc.createElement("div");
      detail.dataset.consultDetail = consultId;
      detail.style.display = "none";
      chain.appendChild(preview);
      chain.appendChild(detail);
      // A click on the top line opens or folds at once. A click in the open
      // text folds too (foldFromBody), so she can close it where she is reading.
      foldFromBody(chain, preview, detail, doc, function (e) {
        if (detail.style.display === "none") { detail.style.display = ""; return; }
        detail.style.display = "none";
        markFold(e);
        keepLineInView(conversation(doc), preview);
      });
    }
    // Each new turn moves the chain to the bottom of the thread, so a consult that
    // advances is seen advancing. A chain she is reading stays put (chat-scroll.js).
    place.toEnd(chain);
    const detail = childWith(chain, "consultDetail");
    const turnNo = Number(frame.turn_no) || 0;
    if (!(turnNo && hasTurn(detail, turnNo))) placeTurn(detail, turnRow(doc, consultId, speaker, text, turnNo));
    refreshPreview(chain);
    // A chain that starts past turn 1 (the page loaded mid-consult) fetches the turns before it,
    // so replacing the page-load summary line never hides the consult's earlier turns.
    if (isNew && turnNo > 1) chain.backfill = backfill(chain, consultId, doc, fetchFn || (global.fetch && global.fetch.bind(global)));
    place.settle();
    return chain;
  }

  function turnRow(doc, consultId, speaker, text, turnNo) {
    const turn = doc.createElement("div");
    turn.className = "mt-2";
    turn.dataset.role = "consult";
    turn.dataset.consultId = consultId;
    turn.dataset.sender = speaker;
    if (turnNo) turn.dataset.turnNo = String(turnNo);
    turn.appendChild(label(doc, "Consult · " + speaker, speakerColour(speaker)));
    turn.appendChild(body(doc, text));
    return turn;
  }

  function hasTurn(detail, turnNo) {
    return Array.prototype.some.call(detail.children || [], function (n) {
      return n.dataset && Number(n.dataset.turnNo) === turnNo;
    });
  }

  // Rows stay in turn order. A row with no turn number goes last.
  function placeTurn(detail, row) {
    const no = Number(row.dataset.turnNo) || 0;
    const kids = Array.prototype.slice.call(detail.children || []);
    const after = no ? kids.find(function (n) { return n.dataset && Number(n.dataset.turnNo) > no; }) : null;
    if (after) detail.insertBefore(row, after);
    else detail.appendChild(row);
  }

  // The line shows the latest turn: its speaker, the turn count, its first sentence.
  function refreshPreview(chain) {
    const detail = childWith(chain, "consultDetail");
    const preview = childWith(chain, "consultPreview");
    const rows = Array.prototype.filter.call(detail.children || [], function (n) { return n.dataset && n.dataset.role === "consult"; });
    const last = rows[rows.length - 1];
    if (!last) return;
    const speaker = String(last.dataset.sender || "");
    const lastBody = last.children && last.children[1];
    const text = lastBody ? lastBody.textContent : "";
    preview.className = PREVIEW_CLASS + " " + speakerColour(speaker);
    preview.textContent = "Consult · " + speaker + (rows.length > 1 ? " · " + rows.length : "") + " · " + firstSentence(text);
    chain.dataset.sender = speaker;
  }

  async function backfill(chain, consultId, doc, fetchFn) {
    if (!fetchFn) return 0;
    try {
      const resp = await fetchFn("/api/consults/" + encodeURIComponent(consultId));
      const data = resp.ok ? await resp.json() : null;
      const detail = childWith(chain, "consultDetail");
      let added = 0;
      (data && data.turns || []).forEach(function (t) {
        const no = Number(t.turn_no) || 0;
        if (!no || hasTurn(detail, no)) return;
        placeTurn(detail, turnRow(doc, consultId, String(t.speaker || ""), t.text || t.error || "", no));
        added++;
      });
      refreshPreview(chain);
      // She opened it before these turns came: she reads from the top, not the bottom.
      if (added && detail.style.display !== "none") global.OrionChatScroll.measure(conversation(doc));
      return added;
    } catch (_e) {
      return 0;
    }
  }

  async function post(fetchFn, consultId, path, payload) {
    try {
      const resp = await fetchFn("/api/consults/" + encodeURIComponent(consultId) + path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      let data = null;
      try { data = await resp.json(); } catch (_e) { data = null; }
      return { ok: resp.ok, status: resp.status, body: data };
    } catch (_e) {
      return { ok: false, status: "no reply", body: { detail: "Hub did not answer. Reload to see if it was saved." } };
    }
  }

  function ticketText(c) {
    switch (String((c && c.ticket_state) || "")) {
      case "filed": return "Ticket filed.";
      case "nothing_to_file": return c.decision === "yes" ? "Nothing to build, so no ticket." : "";
      case "failed": return "Ticket not filed: " + (c.ticket_error || "unknown reason") + ". Your answer is saved.";
      case "waiting": case "filing": return "Filing the ticket…";
      default: return "";
    }
  }

  // Hub saves her answer first and files the ticket after, so the page asks for the result:
  // quickly at first, then slower, and for about four minutes in all.
  const TICKET_POLLS = 20;
  function pollDelay(n) { return Math.min(15000, 1500 * Math.pow(1.5, n)); }

  // The ticket's state, its link, and a retry button when it is not filed.
  function ticketLine(doc, consultId, c, fetchFn) {
    const el = doc.createElement("div");
    el.className = "text-xs text-slate-300 mt-2";
    el.dataset.consultTicket = consultId;
    let painted = 0;
    async function poll(turn, n) {
      if (turn !== painted || el.isConnected === false) return;
      let data = null;
      try {
        const resp = await fetchFn("/api/consults/" + encodeURIComponent(consultId));
        data = resp.ok ? await resp.json() : null;
      } catch (_e) { data = null; }
      // A newer answer was painted while this one was asking.
      if (turn === painted) paint((data && data.consult) || { ticket_state: "waiting" }, n + 1);
    }
    function paint(row, n) {
      n = n || 0;
      const turn = ++painted;
      el.textContent = "";
      const words = ticketText(row);
      if (!words) return;
      const line = doc.createElement("span");
      line.textContent = words + " ";
      el.appendChild(line);
      const url = String(row.ticket_url || "");
      if (url.indexOf("https://github.com/") === 0) {
        const a = doc.createElement("a");
        a.href = url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.className = "underline text-sky-300";
        a.textContent = "Open ticket " + url.split("/").pop();
        el.appendChild(a);
      }
      if (row.ticket_state === "filed" || row.ticket_state === "nothing_to_file") return;
      if (row.ticket_state !== "failed") {
        if (n < TICKET_POLLS) { global.setTimeout(function () { poll(turn, n); }, pollDelay(n)); return; }
        line.textContent = "Ticket not filed yet. Hub is still trying. ";
      }
      const again = button(doc, "File the ticket again", async function (e) {
        // Inside a folded summary line, a click would also fold it.
        if (e && typeof e.stopPropagation === "function") e.stopPropagation();
        again.disabled = true;
        line.textContent = "Filing… ";
        const result = await post(fetchFn, consultId, "/ticket", {});
        if (result.ok && result.body && result.body.consult) { paint(result.body.consult); return; }
        again.disabled = false;
        if (result.body && result.body.detail === "tried_less_than_10_minutes_ago") {
          // GitHub may still be saving the last try's ticket. A try now could file a second one.
          line.textContent = "Hub tried less than 10 minutes ago. Try again after that. ";
          return;
        }
        line.textContent = "Ticket not filed (" + result.status + "). ";
      });
      el.appendChild(again);
    }
    paint(c || {});
    el.paint = paint;
    return el;
  }

  function button(doc, text, onClick) {
    const b = doc.createElement("button");
    b.type = "button";
    b.className = "mr-2 mt-2 px-3 py-1 rounded bg-slate-700 hover:bg-slate-600 text-white text-xs";
    b.textContent = text;
    if (onClick) b.addEventListener("click", onClick);
    return b;
  }

  function renderBrief(consultId, text, doc, fetchFn, row) {
    doc = doc || global.document;
    fetchFn = fetchFn || global.fetch.bind(global);
    const container = conversation(doc);
    if (!container || !consultId || shownBriefs.has(consultId)) return null;
    shownBriefs.add(consultId);
    const place = global.OrionChatScroll.before(container);
    // A consult shown as a summary line at page load whose brief arrives live: the brief replaces it.
    dropSummary(container, consultId, place);
    const div = doc.createElement("div");
    div.className = "mb-4 p-3 rounded border border-amber-500/60 bg-slate-800/60";
    div.dataset.role = "consult-brief";
    div.dataset.consultId = consultId;
    // The brief's words fold to their top line. The buttons sit outside, so a
    // folded brief can still be answered. The wrapper ends the pin with the words.
    const words = doc.createElement("div");
    words.className = "cursor-pointer";
    words.title = FOLD_HINT;
    const first = firstSentence(text);
    const top = button(doc, "Orion & Claude → Juniper" + (first ? " · " + first : ""), null);
    top.className = "consult-chain-pin consult-brief-pin block w-full text-left text-xs font-semibold text-amber-300";
    top.dataset.briefLine = consultId;
    const detail = doc.createElement("div");
    detail.dataset.briefDetail = consultId;
    detail.appendChild(body(doc, text));
    words.appendChild(top);
    words.appendChild(detail);
    foldable(words, top, detail, doc, null);
    div.appendChild(words);
    // Outside the wrapper: inside it, the pinned line covers the ref after a fold.
    div.appendChild(refLine(doc, consultId));

    const status = doc.createElement("div");
    status.className = "text-xs text-slate-400 mt-2";
    const actions = doc.createElement("div");
    const reasonBox = doc.createElement("textarea");
    reasonBox.className = "w-full mt-2 p-2 rounded bg-slate-900 text-white text-sm";
    reasonBox.placeholder = "Why not?";
    reasonBox.style.display = "none";

    const ticket = ticketLine(doc, consultId, row, fetchFn);
    const hint = doc.createElement("div");
    hint.className = "text-xs text-slate-400 mt-2";
    hint.textContent = "Yes files a ticket if there is work to do. Needs discussion files one too, and you can still answer later. The board is public.";
    const noteBox = doc.createElement("textarea");
    noteBox.className = reasonBox.className;
    noteBox.placeholder = "What do you want to discuss? Optional. It goes in the public ticket.";
    noteBox.style.display = "none";
    let sending = false;

    async function sendDiscussion() {
      if (sending) return;
      sending = true;
      status.textContent = "Sending…";
      const result = await post(fetchFn, consultId, "/discussion", { note: noteBox.value.trim() || null });
      sending = false;
      if (result.ok) {
        discuss.remove();
        noteBox.remove();
        status.textContent = DISCUSSING;
        ticket.paint((result.body && result.body.consult) || {});
      } else {
        status.textContent = "Not saved (" + result.status + "): " + ((result.body && result.body.detail) || "error");
      }
    }

    async function send(decision) {
      if (sending) return;
      const reason = decision === "no_because" ? reasonBox.value.trim() : "";
      if (decision === "no_because" && !reason) {
        status.textContent = "Say why, then send.";
        return;
      }
      sending = true;
      status.textContent = "Sending…";
      const result = await post(fetchFn, consultId, "/decision", { decision: decision, reason: reason || null });
      sending = false;
      if (result.ok) {
        actions.remove();
        reasonBox.remove();
        noteBox.remove();
        hint.remove();
        ticket.paint((result.body && result.body.consult) || {});
        status.textContent = "Answered: " + (decision === "no_because" ? "no, because " + reason : decision) +
          ". Orion sees it at their next curiosity run.";
      } else {
        status.textContent = "Not saved (" + result.status + "): " + ((result.body && result.body.detail) || "error");
      }
    }

    actions.appendChild(button(doc, "Yes", function () { send("yes"); }));
    actions.appendChild(button(doc, "No", function () { send("no"); }));
    const because = button(doc, "No, because…", function () {
      if (reasonBox.style.display === "none") {
        reasonBox.style.display = "";
        because.textContent = "Send “no, because”";
        reasonBox.focus();
      } else {
        send("no_because");
      }
    });
    actions.appendChild(because);
    const discuss = button(doc, "Needs discussion", function () {
      if (noteBox.style.display === "none") {
        noteBox.style.display = "";
        discuss.textContent = "Send “needs discussion”";
        noteBox.focus();
      } else {
        sendDiscussion();
      }
    });
    if (row && row.discussion_at) status.textContent = DISCUSSING;
    else actions.appendChild(discuss);

    const transcript = doc.createElement("div");
    transcript.className = "mt-2";
    // Once loaded, the conversation has its own line that opens and folds it, so
    // the button goes. The line stays after she answers and the buttons are gone.
    const show = button(doc, "Show the conversation", async function () {
      show.disabled = true;
      let turns = null;   // null: the load failed. An empty list is a real state: no turns stored.
      try {
        const resp = await fetchFn("/api/consults/" + encodeURIComponent(consultId));
        const data = resp.ok ? await resp.json() : null;
        turns = data ? data.turns || [] : null;
      } catch (_e) { turns = null; }
      show.disabled = false;
      if (!turns) { show.textContent = "Show the conversation (could not load it, try again)"; return; }
      if (!turns.length) { show.textContent = "Show the conversation (no turns stored for this consult)"; return; }
      show.remove();
      transcript.title = FOLD_HINT;
      const line = button(doc, "Conversation · " + turns.length + (turns.length === 1 ? " turn" : " turns"), null);
      line.className = "consult-chain-pin consult-brief-pin block w-full text-left text-xs text-slate-300 hover:text-white";
      const talk = doc.createElement("div");
      talk.className = "cursor-pointer";
      transcript.appendChild(line);
      transcript.appendChild(talk);
      foldable(transcript, line, talk, doc, null);
      turns.forEach(function (t) {
        const row = doc.createElement("div");
        row.className = "mt-2 pl-3 border-l-2 border-slate-600";
        row.appendChild(label(doc, t.speaker, t.speaker === "Claude" ? "text-amber-300" : "text-green-300"));
        row.appendChild(body(doc, t.text || t.error || ""));
        talk.appendChild(row);
      });
      global.OrionChatScroll.measure(container);
    });
    actions.appendChild(show);

    div.appendChild(actions);
    div.appendChild(reasonBox);
    div.appendChild(noteBox);
    div.appendChild(hint);
    div.appendChild(status);
    div.appendChild(ticket);
    div.appendChild(transcript);
    container.appendChild(div);
    place.settle();
    return div;
  }

  // One plain sentence for where a consult stands. Failures say why.
  function beliefText(c) {
    const priors = Array.isArray(c.belief_prior_ids) ? c.belief_prior_ids : [];
    switch (String(c.belief_state || "")) {
      case "recorded": return " Orion recorded it on " + (priors.length === 1 ? "belief " : "beliefs ") + priors.join(", ") + ".";
      case "not_recorded": return " Orion did not record it on a belief (offered " + String(c.belief_offers || 0) + " times).";
      case "waiting": return " Not yet recorded on Orion's beliefs.";
      default: return "";
    }
  }

  function statusText(c) {
    return statusOnly(c) + beliefText(c);
  }

  function statusOnly(c) {
    const reason = String(c.status_reason || "");
    switch (String(c.status || "")) {
      case "pending": return "Waiting to start.";
      case "open":
        if (reason === "awaiting_claude") return "Waiting for Claude's reply.";
        if (reason.indexOf("budget:") === 0) return "Waiting for Claude budget (" + reason.slice(7) + ").";
        return "Orion is working on their turn.";
      case "answered": return "Answered. Nothing for you." + (c.answer ? " Answer: " + c.answer : "");
      case "brief_sent":
        return c.decision ? "Brief sent. You said: " + (c.decision === "no_because" ? "no, because " + (c.decision_reason || "") : c.decision) + "."
          : "Brief sent. Waiting for your answer." + (c.discussion_at ? " You asked to discuss it first." : "");
      case "brief_refused": return "Stopped: the brief failed its check (" + reason + "). Nothing was sent.";
      case "failed": return "Failed: " + reason + ".";
      case "expired": return "Expired: " + (reason || "never started") + ".";
      default: return String(c.status || "unknown") + (reason ? " (" + reason + ")" : "") + ".";
    }
  }

  function renderSummary(c, doc, fetchFn) {
    doc = doc || global.document;
    fetchFn = fetchFn || global.fetch.bind(global);
    const container = conversation(doc);
    const consultId = String(c.consult_id || "");
    if (!container || !consultId || shownSummaries.has(consultId) || shownBriefs.has(consultId)) return null;
    shownSummaries.add(consultId);
    const div = doc.createElement("div");
    div.className = "mb-2 pl-3 border-l-2 border-slate-700";
    div.title = FOLD_HINT;
    div.dataset.role = "consult-summary";
    div.dataset.consultId = consultId;
    const question = String(c.question || "").replace(/\s+/g, " ");
    const line = button(doc, "Consult " + consultId + " · " + String(c.status || "") + " · " +
      (c.ticket_state === "failed" ? "ticket not filed · " : "") +
      (question.length > 100 ? question.slice(0, 100) + "…" : question), null);
    // The same pin as a live chain's line (style.css consult-chain-pin).
    line.className = "consult-chain-pin block w-full text-left text-xs text-slate-400 hover:text-slate-200";
    const detail = doc.createElement("div");
    detail.style.display = "none";
    let loaded = false;
    foldable(div, line, detail, doc, async function () {
      if (loaded) return;
      loaded = true;
      detail.appendChild(refLine(doc, consultId));
      detail.appendChild(label(doc, statusText(c), "text-slate-300"));
      if (ticketText(c)) detail.appendChild(ticketLine(doc, consultId, c, fetchFn));
      if (c.brief_text) detail.appendChild(body(doc, c.brief_text));
      try {
        const resp = await fetchFn("/api/consults/" + encodeURIComponent(consultId));
        const data = resp.ok ? await resp.json() : null;
        (data && data.turns || []).forEach(function (t) {
          const row = doc.createElement("div");
          row.className = "mt-2 pl-3 border-l-2 border-slate-600";
          row.appendChild(label(doc, t.speaker, t.speaker === "Claude" ? "text-amber-300" : "text-green-300"));
          row.appendChild(body(doc, t.text || t.error || ""));
          detail.appendChild(row);
        });
      } catch (_e) {
        detail.appendChild(label(doc, "Could not load the turns.", "text-red-300"));
      }
    });
    div.appendChild(line);
    div.appendChild(detail);
    container.appendChild(div);
    return div;
  }

  function onFrame(frame) {
    if (!frame || typeof frame !== "object") return;
    if (frame.kind === "consult_turn") renderTurn(frame);
    if (frame.kind === "consult_brief") renderBrief(String(frame.consult_id || ""), frame.llm_response);
  }

  // Oldest first, so the newest ends up at the bottom like the rest of chat.
  async function loadRecentConsults(fetchFn, doc) {
    fetchFn = fetchFn || global.fetch.bind(global);
    const container = conversation(doc);
    if (!container) return 0;
    try {
      const resp = await fetchFn("/api/consults?recent_hours=" + RECENT_HOURS + "&limit=100");
      if (!resp.ok) return 0;
      const data = await resp.json();
      const rows = (data && data.consults) || [];
      const place = global.OrionChatScroll.before(container);
      // The API puts waiting briefs first (so the limit never drops one); show oldest first.
      rows.slice().sort(function (a, b) { return String(a.created_at || "").localeCompare(String(b.created_at || "")); }).forEach(function (c) {
        if (c.status === "brief_sent" && !c.decision && c.brief_text) renderBrief(String(c.consult_id), c.brief_text, doc, fetchFn, c);
        else renderSummary(c, doc, fetchFn);
      });
      place.settle();
      return rows.length;
    } catch (_e) {
      return 0;
    }
  }

  global.OrionConsult = { onFrame: onFrame, renderTurn: renderTurn, renderBrief: renderBrief, renderSummary: renderSummary,
    statusText: statusText, refText: refText, foldable: foldable, loadRecentConsults: loadRecentConsults };
  if (global.document && global.document.addEventListener) {
    global.document.addEventListener("DOMContentLoaded", function () { loadRecentConsults(); });
  }
})(typeof window !== "undefined" ? window : globalThis);
