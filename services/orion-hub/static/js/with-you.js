(function (global) {
  // One red card between the chat thread and the composer. Consults stay amber.
  // Reply stores her words and keeps the pin. Yes is a separate click.
  // Rendered with textContent, never innerHTML.

  function pinEl(doc) {
    return doc.getElementById("withYouPin");
  }

  function label(doc, text, cls) {
    const el = doc.createElement("div");
    el.className = cls || "";
    el.textContent = text;
    return el;
  }

  function button(doc, text, onClick) {
    const b = doc.createElement("button");
    b.type = "button";
    b.textContent = text;
    if (onClick) b.addEventListener("click", onClick);
    return b;
  }

  async function post(fetchFn, url, body) {
    const resp = await fetchFn(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let json = {};
    try { json = await resp.json(); } catch (_e) { json = {}; }
    return { ok: resp.ok, status: resp.status, body: json };
  }

  function provenance(ask) {
    const bits = [];
    if (ask.want_id) bits.push(ask.want_id);
    if (ask.source_ref) bits.push(ask.source_ref);
    if (ask.want_state === "met") bits.push("the want was met");
    else if (ask.want_state === "dropped") bits.push("the want was dropped");
    else if (ask.want_state === "changed") bits.push("the want was changed");
    if (ask.try_event_id) {
      if (ask.try_unread || ask.try_state === "unread") bits.push("the try could not be read");
      else if (ask.try_state === "replaced") bits.push("try " + ask.try_event_id + ": a newer try took its place");
      else if (ask.try_open || ask.try_state === "open") bits.push("try " + ask.try_event_id + " is open");
      else bits.push("try " + ask.try_event_id + " was answered");
    }
    return bits.join(" · ");
  }

  function showError(doc, pin, text) {
    if (!pin) return;
    pin.appendChild(label(doc, text, "with-you-error"));
  }

  function paint(doc, fetchFn, chat, asks, enabled) {
    const pin = pinEl(doc);
    if (!pin) return;
    pin.textContent = "";
    pin.className = "with-you-pin";
    if (enabled === false) {
      pin.hidden = true;
      pin.style.display = "none";
      return;
    }
    pin.hidden = false;
    pin.style.display = "";
    const held = (asks || []).find(function (a) { return a && a.pin_held && a.status === "waiting"; });
    const waiting = (asks || []).filter(function (a) { return a && a.status === "waiting"; });
    if (!held && waiting.length === 0) return;
    const shown = held || waiting[0];
    pin.appendChild(label(doc, "With you", "with-you-title"));
    pin.appendChild(label(doc, shown.words || "", "with-you-words"));
    pin.appendChild(label(doc, "ref with-you " + shown.ask_id, "with-you-ref"));
    const why = shown.why_juniper ? "why: " + shown.why_juniper : "";
    if (why) pin.appendChild(label(doc, why, "with-you-why"));
    pin.appendChild(label(doc, provenance(shown), "with-you-prov"));
    if (shown.reply_text) pin.appendChild(label(doc, "Your reply: " + shown.reply_text, "with-you-reply"));
    if (shown.pin_stale_at) pin.appendChild(label(doc, "pin stale", "with-you-stale"));
    pin.appendChild(askActions(doc, pin, fetchFn, chat, shown));
    const others = waiting.filter(function (a) { return a.ask_id !== shown.ask_id; });
    if (others.length > 0) {
      const more = button(doc, others.length + " more waiting", function () {
        if (pin.querySelector && pin.querySelector(".with-you-others")) return;
        const box = doc.createElement("div");
        box.className = "with-you-others";
        others.forEach(function (ask) {
          box.appendChild(label(doc, (ask.words || "") + " · ref with-you " + ask.ask_id, "with-you-other"));
          if (ask.reply_text) box.appendChild(label(doc, "Your reply: " + ask.reply_text, "with-you-reply"));
          box.appendChild(askActions(doc, pin, fetchFn, chat, ask));
        });
        pin.appendChild(box);
      });
      more.className = "with-you-more";
      pin.appendChild(more);
    }
  }

  function askActions(doc, pin, fetchFn, chat, ask) {
    const wrap = doc.createElement("div");
    const actions = doc.createElement("div");
    actions.className = "with-you-actions";
    const reasonBox = doc.createElement("textarea");
    reasonBox.style.display = "none";
    actions.appendChild(button(doc, "Reply", function () {
      if (wrap.querySelector && wrap.querySelector("textarea.with-you-reply-box")) return;
      const replyBox = doc.createElement("textarea");
      replyBox.className = "with-you-reply-box";
      const sendReply = button(doc, "Send", async function () {
        const text = String(replyBox.value || "").trim();
        if (!text) return;
        const result = await post(fetchFn, "/api/with-you/" + encodeURIComponent(ask.ask_id) + "/reply", { text: text });
        if (!result.ok) {
          showError(doc, pin, "Hub could not store that reply.");
          return;
        }
        let chatErr = null;
        if (chat && typeof chat.say === "function") {
          try {
            await chat.say("with-you " + ask.ask_id + ": " + text);
          } catch (err) {
            chatErr = err;
          }
        }
        await load(doc, fetchFn, chat);
        if (chatErr) showError(doc, pinEl(doc), "Reply stored. Chat did not send.");
      });
      wrap.appendChild(replyBox);
      wrap.appendChild(sendReply);
      replyBox.focus();
    }));
    async function decide(body) {
      const result = await post(fetchFn, "/api/with-you/" + encodeURIComponent(ask.ask_id) + "/decision", body);
      if (!result.ok) {
        showError(doc, pin, "Hub could not store that answer.");
        return;
      }
      await load(doc, fetchFn, chat);
    }
    actions.appendChild(button(doc, "Yes", async function () {
      await decide({ decision: "yes", reason: null });
    }));
    actions.appendChild(button(doc, "No", async function () {
      await decide({ decision: "no", reason: null });
    }));
    const because = button(doc, "No, because…", async function () {
      if (reasonBox.style.display === "none") {
        reasonBox.style.display = "";
        because.textContent = "Send “no, because”";
        reasonBox.focus();
        return;
      }
      const reason = String(reasonBox.value || "").trim();
      if (!reason) return;
      await decide({ decision: "no_because", reason: reason });
    });
    actions.appendChild(because);
    wrap.appendChild(actions);
    wrap.appendChild(reasonBox);
    return wrap;
  }

  async function load(doc, fetchFn, chat) {
    doc = doc || global.document;
    fetchFn = fetchFn || (global.fetch && global.fetch.bind(global));
    chat = chat || global.OrionHubChat;
    if (!doc || !fetchFn) return 0;
    try {
      const resp = await fetchFn("/api/with-you?waiting=1");
      if (!resp || !resp.ok) {
        showError(doc, pinEl(doc), "Hub could not read the with-you pin.");
        return 0;
      }
      const data = await resp.json();
      paint(doc, fetchFn, chat, (data && data.asks) || [], data && data.enabled);
      return ((data && data.asks) || []).length;
    } catch (_e) {
      showError(doc, pinEl(doc), "Hub could not read the with-you pin.");
      return 0;
    }
  }

  function onFrame(frame, doc, fetchFn, chat) {
    doc = doc || global.document;
    if (!frame || frame.kind !== "with_you_ask") return;
    if (frame.asks) {
      paint(doc, fetchFn || global.fetch.bind(global), chat || global.OrionHubChat, frame.asks, frame.enabled);
      return;
    }
    load(doc, fetchFn, chat);
  }

  const api = { load: load, onFrame: onFrame, paint: paint };
  global.OrionWithYou = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (global.document && global.document.addEventListener) {
    global.document.addEventListener("DOMContentLoaded", function () {
      load(global.document, global.fetch && global.fetch.bind(global), global.OrionHubChat);
    });
  }
})(typeof window !== "undefined" ? window : globalThis);
