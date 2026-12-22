(function (global) {
  // Chores board (docs/superpowers/specs/2026-12-18-orion-chores-design.md).
  // GET /api/chores, PUT /api/chores/order with actor "juniper" only.
  // The save answer is an ack. The new order is painted before the request returns.
  // Cards are textContent. A link is set only for a github.com https URL.

  const POLL_MS = 60000;

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  // `to` is the index the card should land at.
  function reorder(numbers, from, to) {
    const list = numbers.slice();
    if (!Number.isInteger(from) || !Number.isInteger(to)) return list;
    if (from < 0 || to < 0 || from >= list.length || to >= list.length || from === to) return list;
    const item = list.splice(from, 1)[0];
    list.splice(to, 0, item);
    return list;
  }

  // Open-column arrows and drags name places among Open cards. The saved order
  // still holds cards that have left Open, so those places are not the same indexes.
  function reorderOpen(numbers, cards, from, to) {
    const byNumber = {};
    (cards || []).forEach(function (card) {
      if (card && card.number != null) byNumber[card.number] = card;
    });
    const slots = [];
    (numbers || []).forEach(function (number, index) {
      const card = byNumber[number];
      if (!card) return;
      if ((card.column || "open") === "open") slots.push(index);
    });
    const openNumbers = slots.map(function (index) { return numbers[index]; });
    const moved = reorder(openNumbers, from, to);
    const next = (numbers || []).slice();
    slots.forEach(function (fullIndex, index) { next[fullIndex] = moved[index]; });
    return next;
  }

  function issueHref(url) {
    return /^https:\/\/github\.com\//.test(String(url || "")) ? String(url) : "";
  }

  // Drag writes Juniper's order. When Orion has ranked, that drag is only on her own view,
  // even when the two lists currently show the same cards.
  function dragAllowed(orionCount, view) {
    return !(orionCount > 0 && view !== "mine");
  }

  function statusLine(body) {
    if (!body) return "The board did not load.";
    const cards = body.cards || [];
    if (body.issues_error && !cards.length) return String(body.issues_error);
    // A merged card can stay after its issue closes. It is not still an open issue.
    const n = cards.filter(function (card) { return (card.column || "open") !== "done"; }).length;
    const over = (body.orion_overrode || []).length;
    let line = n + (n === 1 ? " open issue" : " open issues") + " on the board.";
    if (over) line += " Orion's order leads on " + over + ".";
    if (body.not_running) line += " " + body.not_running;
    if (body.outside_window) line += " " + body.outside_window;
    if (body.issues_error) line += " " + body.issues_error;
    if (body.order_error) line += " " + body.order_error;
    return line;
  }

  // One save at a time. A second click waits, and the later list is the one that is sent.
  function savePlan(state, numbers) {
    const list = numbers.slice();
    if (state && state.inflight) return { inflight: true, pending: list, send: null };
    return { inflight: true, pending: null, send: list };
  }

  function saveSettled(state) {
    if (state && state.pending) return { inflight: true, pending: null, send: state.pending.slice() };
    return { inflight: false, pending: null, send: null };
  }

  // Her new order is on the board before GitHub answers. Orion's places stay put.
  function applyMineOrder(current, numbers) {
    const next = Object.assign({}, current || {});
    next.my_order = numbers.slice();
    if (!(next.orion_overrode || []).length) next.prime_order = numbers.slice();
    return next;
  }

  function mount(doc, fetchImpl) {
    const cardStatus = doc.getElementById("choresStatus");
    const openBtn = doc.getElementById("choresOpen");
    const modal = doc.getElementById("choresModal");
    const panel = doc.getElementById("choresPanel");
    const closeBtn = doc.getElementById("choresClose");
    const lead = doc.getElementById("choresModalLead");
    const note = doc.getElementById("choresModalNote");
    const viewBtn = doc.getElementById("choresMyOrder");
    const viewLabel = doc.getElementById("choresViewLabel");
    const columns = doc.getElementById("choresColumns");
    if (!cardStatus || !openBtn || !modal || !columns) return { refresh: function () {}, stop: function () {} };

    let body = null;
    let view = "prime";
    let dragging = false;
    let dragFrom = -1;
    let epoch = 0;
    let saveState = { inflight: false, pending: null };

    function numbersFor(which) {
      if (!body) return [];
      return (which === "mine" ? body.my_order : body.prime_order) || [];
    }

    function cardsIn(order) {
      const byNumber = {};
      (body.cards || []).forEach(function (card) { byNumber[card.number] = card; });
      const listed = order.map(function (number) { return byNumber[number]; }).filter(Boolean);
      const seen = {};
      listed.forEach(function (card) { seen[card.number] = true; });
      // A merged issue leaves the open list, so it is in neither order. Done still paints it.
      (body.cards || []).forEach(function (card) {
        if (!card || seen[card.number]) return;
        if ((card.column || "open") !== "done") return;
        seen[card.number] = true;
        listed.push(card);
      });
      return listed;
    }

    function paint() {
      cardStatus.textContent = statusLine(body);
      if (lead) lead.textContent = body && body.encouragement ? body.encouragement : "";
      if (note) note.textContent = body && body.not_running ? body.not_running : "";
      const mine = numbersFor("mine");
      const prime = numbersFor("prime");
      const orionCount = (body && body.orion_overrode ? body.orion_overrode : []).length;
      if (!orionCount) view = "prime";
      const showingMine = view === "mine" && orionCount > 0;
      const drag = dragAllowed(orionCount, showingMine ? "mine" : "prime");
      if (viewBtn) {
        viewBtn.hidden = orionCount === 0;
        viewBtn.textContent = showingMine ? "Show the order Prime sees" : "Show my order";
      }
      if (viewLabel) {
        viewLabel.textContent = showingMine
          ? "Your order. Saving it does not move a card Orion ranked."
          : (orionCount
              ? "The order Prime sees. Orion's ranked cards lead."
              : "This is your order. Orion has not ranked these.");
      }
      columns.textContent = "";
      const order = showingMine ? mine : prime;
      const listed = cardsIn(order);
      (body && body.columns ? body.columns : []).forEach(function (col) {
        const box = el(doc, "section", "min-w-[16rem] max-w-xs flex-1 rounded-xl border border-gray-800 bg-gray-900 p-2 space-y-2");
        box.appendChild(el(doc, "h3", "text-sm font-semibold text-white", col.title));
        box.appendChild(el(doc, "p", "text-xs text-gray-500", col.detail));
        const inColumn = listed.filter(function (card) {
          return (card.column || "open") === col.id;
        });
        const list = el(doc, "ol", "space-y-2 max-h-[60vh] overflow-y-auto pr-1");
        const columnDrag = col.id === "open" && drag;
        if (!inColumn.length) {
          const empty = col.id === "open"
            ? (body && body.issues_error ? body.issues_error : "No open issues in this window.")
            : "Nothing here.";
          list.appendChild(el(doc, "li", "text-xs text-gray-500", empty));
        }
        inColumn.forEach(function (card, index) {
          list.appendChild(renderCard(card, index, inColumn.length, columnDrag));
        });
        box.appendChild(list);
        columns.appendChild(box);
      });
    }

    function renderCard(card, index, total, drag) {
      const li = el(doc, "li", "rounded-lg border border-gray-700 bg-gray-800 p-2 space-y-1");
      // The arrows sit outside the draggable handle. A dragstart on the handle
      // reports the handle as its target, so a button check there never sees the click.
      const handle = el(doc, "div", drag ? "space-y-1 cursor-grab" : "space-y-1");
      handle.draggable = !!drag;
      handle.dataset.issue = String(card.number);
      const title = el(doc, "div", "text-sm text-white");
      const href = issueHref(card.url);
      const label = "#" + card.number + " " + (card.title || "");
      if (href) {
        const a = el(doc, "a", "text-white underline", label);
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        // A link drag would steal the card drag. The handle is the drag source.
        a.draggable = false;
        title.appendChild(a);
      } else {
        title.textContent = label;
      }
      handle.appendChild(title);
      if (issueHref(card.pr)) {
        const pr = el(doc, "a", "block text-[11px] text-gray-400 underline", "Pull request");
        pr.href = issueHref(card.pr);
        pr.target = "_blank";
        pr.rel = "noopener noreferrer";
        pr.draggable = false;
        handle.appendChild(pr);
      }
      if (card.orion_overrode && view !== "mine") {
        handle.appendChild(el(doc, "div", "text-[11px] text-amber-200", "Orion ranked this"));
      }
      if ((card.labels || []).length) {
        handle.appendChild(el(doc, "div", "text-[11px] text-gray-400", card.labels.join(", ")));
      }
      li.appendChild(handle);
      if (drag) {
        const row = el(doc, "div", "flex gap-2");
        const up = el(doc, "button", "text-[11px] px-2 py-0.5 rounded border border-gray-600 text-gray-200", "Up");
        const down = el(doc, "button", "text-[11px] px-2 py-0.5 rounded border border-gray-600 text-gray-200", "Down");
        up.type = "button";
        down.type = "button";
        up.disabled = index === 0;
        down.disabled = index === total - 1;
        up.setAttribute("aria-label", "Move issue " + card.number + " up");
        down.setAttribute("aria-label", "Move issue " + card.number + " down");
        up.addEventListener("click", function () { saveOpenMove(index, index - 1); });
        down.addEventListener("click", function () { saveOpenMove(index, index + 1); });
        handle.addEventListener("dragstart", function (event) {
          dragging = true;
          dragFrom = index;
          if (event.dataTransfer) {
            event.dataTransfer.effectAllowed = "move";
            event.dataTransfer.setData("text/plain", String(card.number));
          }
        });
        handle.addEventListener("dragend", function () { dragging = false; dragFrom = -1; });
        li.addEventListener("dragover", function (event) { event.preventDefault(); });
        li.addEventListener("drop", function (event) {
          event.preventDefault();
          let from = dragFrom;
          if (from < 0 && event.dataTransfer) {
            const dragged = Number(event.dataTransfer.getData("text/plain"));
            from = openIndexOf(dragged);
          }
          dragFrom = -1;
          dragging = false;
          if (from < 0 || from === index) return;
          saveOpenMove(from, index);
        });
        row.appendChild(up);
        row.appendChild(down);
        li.appendChild(row);
      }
      return li;
    }

    function currentNumbers() {
      return numbersFor(view === "mine" ? "mine" : "prime").slice();
    }

    function saveOpenMove(from, to) {
      saveOrder(reorderOpen(currentNumbers(), (body && body.cards) || [], from, to));
    }

    function openIndexOf(number) {
      const cards = (body && body.cards) || [];
      const byNumber = {};
      cards.forEach(function (card) {
        if (card && card.number != null) byNumber[card.number] = card;
      });
      let openIndex = 0;
      const order = currentNumbers();
      for (let i = 0; i < order.length; i += 1) {
        const card = byNumber[order[i]];
        if (!card || (card.column || "open") !== "open") continue;
        if (order[i] === number) return openIndex;
        openIndex += 1;
      }
      return -1;
    }

    async function saveOrder(numbers) {
      body = applyMineOrder(body, numbers);
      const planned = savePlan(saveState, numbers);
      saveState = { inflight: true, pending: planned.pending };
      paint();
      if (!planned.send) return;
      await sendSave(planned.send);
    }

    async function sendSave(numbers) {
      const mine = ++epoch;
      cardStatus.textContent = "Saving your order…";
      let res = null;
      let failed = false;
      try {
        res = await fetchImpl("/api/chores/order", {
          method: "PUT",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ actor: "juniper", issue_numbers: numbers }),
        });
      } catch (err) {
        failed = true;
      }
      if (mine !== epoch) return;
      const settled = saveSettled(saveState);
      saveState = { inflight: settled.inflight, pending: settled.pending };
      if (settled.send) {
        await sendSave(settled.send);
        return;
      }
      if (failed || !res || !res.ok) {
        await refresh();
        // paint() inside refresh writes the status line. Put the failure back after it.
        if (!saveState.inflight && mine === epoch) {
          cardStatus.textContent = "That did not save. Please try again.";
        }
        return;
      }
      paint();
    }

    async function refresh() {
      if (saveState.inflight || dragging) return;
      const seen = epoch;
      let res;
      try {
        res = await fetchImpl("/api/chores");
      } catch (err) {
        if (seen !== epoch || saveState.inflight) return;
        cardStatus.textContent = "The board did not load.";
        return;
      }
      if (seen !== epoch || saveState.inflight || dragging) return;
      if (!res.ok) {
        cardStatus.textContent = "The board did not load.";
        return;
      }
      body = await res.json();
      paint();
    }

    function setOpen(open) {
      modal.hidden = !open;
      if (open && closeBtn) closeBtn.focus();
      else openBtn.focus();
    }

    openBtn.addEventListener("click", function () { setOpen(true); refresh(); });
    if (closeBtn) closeBtn.addEventListener("click", function () { setOpen(false); });
    modal.addEventListener("click", function (event) {
      if (event.target === modal) setOpen(false);
    });
    if (panel) panel.addEventListener("click", function (event) { event.stopPropagation(); });
    doc.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !modal.hidden) setOpen(false);
    });
    if (viewBtn) viewBtn.addEventListener("click", function () {
      view = view === "mine" ? "prime" : "mine";
      paint();
    });

    refresh();
    const timer = global.setInterval(function () {
      // One load paints the card. Further GitHub reads happen only while the board is open.
      if (!doc.hidden && !dragging && !modal.hidden && !saveState.inflight) refresh();
    }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); }, reorder: reorder, statusLine: statusLine };
  }

  const api = { reorder: reorder, reorderOpen: reorderOpen, dragAllowed: dragAllowed, issueHref: issueHref,
                statusLine: statusLine, savePlan: savePlan, saveSettled: saveSettled,
                applyMineOrder: applyMineOrder, mount: mount };
  global.OrionChores = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
