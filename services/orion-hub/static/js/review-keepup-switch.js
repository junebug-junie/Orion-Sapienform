(function (global) {
  // More chat tools: turn automatic Claude keep-up on session code reviews off, or back on.
  // Hub stores the switch (scripts/review_keepup_routes.py). Keep-up cron reads GET /api/review-keepup.

  const JSON_HEADERS = { "Content-Type": "application/json", "X-Requested-With": "orion-hub" };

  function button(doc) {
    return (doc || global.document).getElementById("reviewKeepupButton");
  }

  function label(enabled) {
    return enabled ? "Claude filling in reviews: on" : "Claude filling in reviews: off";
  }

  function paint(btn, enabled) {
    if (!btn) return;
    btn.textContent = label(enabled);
    btn.setAttribute("aria-pressed", enabled ? "true" : "false");
    btn.dataset.enabled = enabled ? "1" : "0";
  }

  // Not known: no on or off is shown, in words or in aria-pressed.
  function unknown(btn, words) {
    btn.dataset.known = "0";
    btn.removeAttribute("aria-pressed");
    btn.textContent = "Claude filling in reviews: " + words;
  }

  async function read(fetchFn) {
    const resp = await fetchFn("/api/review-keepup");
    if (!resp.ok) throw new Error("Hub answered " + resp.status);
    const data = await resp.json();
    if (!data || typeof data.enabled !== "boolean") throw new Error("Hub gave no on or off");
    return data.enabled;
  }

  async function write(fetchFn, enabled) {
    const resp = await fetchFn("/api/review-keepup", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ enabled: enabled }),
    });
    if (!resp.ok) throw new Error("Hub answered " + resp.status);
    const data = await resp.json();
    if (!data || typeof data.enabled !== "boolean") throw new Error("Hub gave no on or off");
    return data.enabled;
  }

  async function refresh(doc, fetchFn) {
    const btn = button(doc);
    if (!btn) return;
    btn.disabled = true;
    try {
      paint(btn, await read(fetchFn || global.fetch.bind(global)));
      btn.dataset.known = "1";
    } catch (e) {
      unknown(btn, "could not read");
    }
    btn.disabled = false;
  }

  function wire(doc, fetchFn) {
    doc = doc || global.document;
    fetchFn = fetchFn || global.fetch.bind(global);
    const btn = button(doc);
    if (!btn || btn.dataset.wired === "1") return;
    btn.dataset.wired = "1";
    btn.addEventListener("click", async function (ev) {
      ev.stopPropagation();
      if (btn.dataset.known !== "1") {
        await refresh(doc, fetchFn);
        return;
      }
      const next = btn.dataset.enabled !== "1";
      btn.disabled = true;
      try {
        paint(btn, await write(fetchFn, next));
        btn.dataset.known = "1";
      } catch (e) {
        unknown(btn, "could not change");
      }
      btn.disabled = false;
    });
    const more = doc.getElementById("hubChatMoreButton");
    if (more) more.addEventListener("click", function () { refresh(doc, fetchFn); });
    refresh(doc, fetchFn);
  }

  global.OrionReviewKeepupSwitch = { wire: wire, refresh: refresh, label: label };
  if (global.document && global.document.addEventListener) {
    global.document.addEventListener("DOMContentLoaded", function () { wire(); });
  }
})(typeof window !== "undefined" ? window : globalThis);
