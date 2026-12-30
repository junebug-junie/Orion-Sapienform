(function (global) {
  // "Tests on Orion's mind" card (docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md).
  // Each test from GET /api/self-tests (scripts/self_test_routes.py): the hunch, what is left out, the dates, and the answer once
  // there is one. Juniper can say yes to one test, or stop it. Both ask once more before they are sent. Which run drew what is never
  // sent, and neither is a count before the end. The tile stays hidden while the switch is off. Everything is textContent.

  const POLL_MS = 60000;
  const STATE = { asked: "Needs your yes", waiting: "Starts with the next run", running: "Running", stopped: "Stopped", answered: "Ended" };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function day(iso) {
    const d = new Date(iso || "");
    return isNaN(d.getTime()) ? "?" : d.toISOString().slice(0, 10);
  }

  function statusLine(body) {
    const tests = (body && body.tests) || [], n = Number((body && body.open) || 0);
    if (!tests.length) return n + " open. No test is stored yet.";
    return n + " open. " + tests.length + (tests.length === 1 ? " test" : " tests") + " in all.";
  }

  function whenLine(t) {
    if (t.state === "asked") return "No run is changed before your yes.";
    if (t.state === "waiting") return "You said yes on " + day(t.yes_at) + ".";
    if (t.state === "running") return "Since " + day(t.started_at) + ", until " + day(t.ends_at) + ". Which runs go without the feed is hidden until the end, from you too.";
    if (t.state === "stopped") return "Stopped by " + (t.stopped_by === "orion" ? "Orion" : "you") + " on " + day(t.ended_at) + ". There is no answer.";
    return "Ended on " + day(t.ended_at) + ". Orion reads this answer too:";
  }

  // What her yes also holds back. One sentence for the size of it, from the 45 days before 2026-12-30: 4 of 45 changes came by this way.
  const HELD_BACK = "Your yes also holds something back for eight weeks: the runs in this test do not show Orion their pinned questions (such as who matters to them, " +
    "what they care about) in the list of open questions, so such a run cannot change those answers. The questions are still asked in their own " +
    "runs, about once a week, and Orion can change the answers there as always.";

  // [words, post path, what the second press says]
  function choices(t) {
    const no = ["No", "stop", "No, close this test"];
    if (t.state === "asked") return (t.needs || []).length ? [no] : [["Yes, start this test", "yes", "Yes, start it"], no];
    if (t.state === "waiting" || t.state === "running") return [["Stop this test", "stop", "Yes, stop it. It has no answer then"]];
    return [];
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("selfTestsStatus"), listEl = doc.getElementById("selfTestsList");
    const tile = doc.querySelector('[data-hub-tile="selftests"]');
    if (!status || !listEl) return null;
    let busy = false;       // a press is open or on its way: a redraw would take it away

    function renderTest(t) {
      const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-2 break-words");
      card.setAttribute("data-self-test-id", String(t.test_id || ""));
      const head = el(doc, "div", "flex items-start justify-between gap-2");
      head.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100", (t.added_by === "orion" ? "Orion's hunch: “" : "Your hunch: “") + t.because + "”"));
      head.appendChild(el(doc, "span", "text-[11px] " + (t.state === "asked" ? "text-amber-300" : "text-gray-400"), t.state === "asked" && (t.needs || []).length ? "Not ready yet" : STATE[t.state] || t.state));
      card.appendChild(head);
      card.appendChild(el(doc, "div", "text-xs text-gray-300", t.losses + " of every " + t.of + " curiosity and self-inquiry runs that take part start without the feed of what their other organs lived, for eight weeks. " +
        "Expected: new ideas go " + t.expects + "." + (t.size ? " Orion says a change of " + Number(t.size).toFixed(2) + " of the usual spread, or more, counts." : "")));
      card.appendChild(el(doc, "div", "text-xs text-gray-200", whenLine(t)));
      if (t.few) card.appendChild(el(doc, "div", "text-xs text-amber-300", "Fewer runs than expected are taking part."));
      (t.words || []).forEach(function (w) { card.appendChild(el(doc, "div", "text-xs text-gray-200", w)); });
      if (t.state === "asked") card.appendChild(el(doc, "div", "text-xs text-gray-200", HELD_BACK));
      (t.needs || []).forEach(function (w) { card.appendChild(el(doc, "div", "text-xs text-amber-300", "It cannot start yet. " + w)); });
      const note = el(doc, "div", "text-xs text-amber-300", "");
      note.setAttribute("role", "status");
      const row = el(doc, "div", "flex flex-wrap gap-2");
      choices(t).forEach(function (c) {
        const b = el(doc, "button", "min-h-[44px] rounded border border-gray-600 px-3 text-sm text-gray-100", c[0]);
        b.type = "button";
        b.addEventListener("click", function () { confirm(t, c, row, note); });
        row.appendChild(b);
      });
      if (row.firstChild) card.appendChild(row);
      card.appendChild(note);
      return card;
    }

    function confirm(t, c, row, note) {
      busy = true;
      while (row.firstChild) row.removeChild(row.firstChild);
      const yes = el(doc, "button", "min-h-[44px] rounded border border-indigo-400 px-3 text-sm text-gray-100", c[2]);
      const back = el(doc, "button", "min-h-[44px] rounded border border-gray-600 px-3 text-sm text-gray-300", "Back");
      yes.type = back.type = "button";
      back.addEventListener("click", function () { busy = false; refresh(); });
      yes.addEventListener("click", async function () {
        yes.disabled = back.disabled = true;
        let said;
        try {
          const resp = await fetchFn("/api/self-tests/" + encodeURIComponent(t.test_id) + "/" + c[1] + (c[1] === "yes" ? "?size=" + encodeURIComponent(t.size) : ""), { method: "POST", headers: { Accept: "application/json" } });
          said = resp.ok ? "" : resp.status === 409 ? "Nothing changed. " + ((await resp.json().catch(function () { return {}; })).detail || "The test is not in that state any more.") : "Nobody knows whether it was stored. Look at its state before you try again.";
        } catch (_e) {
          said = "Nobody knows whether it was stored. Look at its state before you try again.";
        }
        busy = false;
        await refresh();
        const now = listEl.querySelector('[data-self-test-id="' + t.test_id + '"] [role="status"]');
        if (said && now) now.textContent = said;
      });
      row.appendChild(yes);
      row.appendChild(back);
      if (yes.focus) yes.focus();
    }

    async function refresh() {
      if (busy) return;
      try {
        const resp = await fetchFn("/api/self-tests", { headers: { Accept: "application/json" } });
        const body = await resp.json();
        if (busy) return;
        if (resp.ok && body && body.ok && !body.enabled) {
          if (tile) tile.hidden = true;
          return;
        }
        if (tile) tile.hidden = false;
        if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
        const cards = (body.tests || []).map(renderTest);
        status.textContent = statusLine(body);
        while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
        cards.forEach(function (c) { listEl.appendChild(c); });
      } catch (_e) {
        if (tile) tile.hidden = false;       // not read is not switched off
        status.textContent = "Could not load the tests." + (listEl.firstChild ? " Below is the last good read." : "");
      }
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { statusLine: statusLine, whenLine: whenLine, choices: choices, mount: mount };
  global.OrionSelfTests = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
