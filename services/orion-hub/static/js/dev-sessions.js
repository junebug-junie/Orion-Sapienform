// Hub "Sessions" tab: the Claude universe sessions table, read through Hub's
// GET /api/dev-universe/sessions (server-side read of the map server's /sessions.json).
// Open and Resume open the map server's own sessions page in a new tab, focused on the
// row: the terminal and the resume route need that origin's pairing cookie, and Hub
// never proxies them (issue #4193).
(function (root) {
  "use strict";
  const ZONE = "America/Denver";

  function ago(iso, nowMs) {
    const t = Date.parse(iso || "");
    if (!Number.isFinite(t)) return "unknown";
    const m = Math.max(0, Math.round((nowMs - t) / 60000));
    if (m < 1) return "just now";
    if (m < 60) return m + " min ago";
    if (m < 48 * 60) return Math.round(m / 60) + " h ago";
    return Math.round(m / 1440) + " d ago";
  }

  function local(iso) {
    const t = Date.parse(iso || "");
    if (!Number.isFinite(t)) return "unknown";
    return new Intl.DateTimeFormat("en-US", { timeZone: ZONE, month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" }).format(new Date(t));
  }

  function liveText(row) {
    const l = row.live || {};
    if (l.state === "live") return "live · " + (l.status || "?");
    if (l.state === "tmux") return l.attached ? "open in tmux" : "waiting in tmux";
    return l.state === "unknown" ? "unknown" : "ended";
  }

  // What the row's button does from Hub. Always a new tab on the map server's own origin.
  function hubAction(row, mapUrl) {
    const l = row.live || {};
    const focus = mapUrl + "/sessions?focus=" + encodeURIComponent(row.id) + (row.headless ? "&headless=show" : "");
    if ((l.state === "live" || l.state === "tmux") && l.tmux) return { label: "Open…", href: focus };
    if (row.resume && row.resume.available) return { label: "Resume…", href: focus, note: row.resume.note || "" };
    return { label: null, why: (row.resume && row.resume.why_not) || l.why_not_open || "" };
  }

  // A mixed-content frame (https Hub, http map) is blocked by every browser: say so instead.
  function canFrame(pageProtocol, mapUrl) {
    return !!mapUrl && !(pageProtocol === "https:" && /^http:/i.test(mapUrl));
  }

  function safeGithubUrl(u) {
    return /^https:\/\/github\.com\//.test(String(u || "")) ? u : null;
  }

  const api = { ago, local, liveText, hubAction, canFrame, safeGithubUrl, ZONE };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; return; }
  root.HubDevSessions = api;

  const API_BASE = (root.__HUB_CFG__ && root.__HUB_CFG__.apiBaseOverride) || "";
  const MAP_URL = ((root.__HUB_CFG__ && root.__HUB_CFG__.devUniverseUrl) || "").replace(/\/+$/, "");
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const el = (id) => document.getElementById(id);
  let rows = [];
  let timer = null;
  let visible = false;
  let framed = false;

  function setupMap() {
    const link = el("devSessionsMapLink");
    if (link) link.href = MAP_URL ? MAP_URL + "/sessions" : "#";
    const note = el("devSessionsMapNote");
    const box = el("devSessionsMapBox");
    const frame = el("devSessionsMapFrame");
    if (!MAP_URL) { if (note) note.textContent = "HUB_DEV_UNIVERSE_URL is not set."; return; }
    if (canFrame(location.protocol, MAP_URL)) {
      if (frame && !framed) { frame.src = MAP_URL + "/"; framed = true; }
      if (box) box.classList.remove("hidden");
      if (note) note.innerHTML = 'Framed from <a class="underline" target="_blank" rel="noopener" href="' + esc(MAP_URL + "/") + '">' + esc(MAP_URL) + "</a>. Its Open button works only in its own tab.";
    } else if (note) {
      note.innerHTML = "Hub is served over https and the map server over plain http, so the browser blocks framing it here. " +
        '<a class="underline" target="_blank" rel="noopener" href="' + esc(MAP_URL + "/") + '">Open the 3D map in a new tab</a>.';
    }
  }

  function render(data) {
    const now = Date.now();
    rows = data.sessions || [];
    const c = data.counts || {};
    const typedUnread = data.typed_ledger === "UNREAD";
    const noSave = el("devSessionsLive").value === "on-screen" && data.on_screen_saved === false;
    el("devSessionsStatus").textContent = (c.shown ?? rows.length) + " shown of " + (c.total ?? "?") + " (" + (c.claude ?? "?") + " Claude, " + (c.cursor ?? "?") + " Cursor, " + (c.running ?? "?") + " running; " + (c.headless ?? 0) + " headless runs " + (data.headless_filter === "hide" ? "hidden" : "shown") + ") · snapshot " + ago(data.snapshot_built_at, now) + (typedUnread ? " · prompt ledger unread" : "") + (noSave ? " · no on-screen set is saved" : "");
    el("devSessionsRows").innerHTML = rows.map((r, i) => {
      const act = hubAction(r, MAP_URL);
      const gh = (r.prs || []).map((p) => ({ ...p, k: "PR" })).concat((r.issues || []).map((x) => ({ ...x, k: "issue" })))
        .map((x) => { const u = safeGithubUrl(x.url); const t = x.k + " #" + x.number + (x.state ? " " + String(x.state).toLowerCase() : ""); return u ? '<a class="underline" target="_blank" rel="noopener" href="' + esc(u) + '">' + esc(t) + "</a>" : esc(t); }).join("<br>");
      const btn = act.label ? '<a class="px-2 py-0.5 rounded border border-gray-600 bg-gray-800" target="_blank" rel="noopener" href="' + esc(act.href) + '">' + esc(act.label) + "</a>" + (act.note ? '<div class="text-gray-500">' + esc(act.note) + "</div>" : "") : '<span class="text-gray-500">' + esc(act.why) + "</span>";
      return '<tr class="border-t border-gray-800 align-top">' +
        '<td class="p-2 max-w-sm"><div class="text-gray-100 font-semibold">' + esc(r.title) + '</div><div class="text-gray-500">' + esc(r.id.slice(0, 8)) + " · title from " + esc(String(r.title_source || "").replace("_", " ")) + "</div></td>" +
        '<td class="p-2"><span class="' + (r.source === "cursor" ? "text-teal-300" : "text-indigo-300") + '">' + (r.source === "cursor" ? "Cursor" : "Claude") + "</span>" + (r.headless ? '<div class="text-amber-300" title="' + esc(r.kind_label || "") + '">headless · Orion run?</div>' : "") + "</td>" +
        '<td class="p-2 ' + (r.live && (r.live.state === "live" || r.live.state === "tmux") ? "text-emerald-300" : "text-gray-500") + '">' + esc(liveText(r)) + "</td>" +
        '<td class="p-2">' + esc(r.last_typed_at ? ago(r.last_typed_at, now) : (typedUnread && r.source !== "cursor" ? "unread" : "never typed")) + '<div class="text-gray-500">' + esc(r.last_typed_at ? local(r.last_typed_at) : "") + "</div></td>" +
        '<td class="p-2 text-gray-400">' + esc(local(r.first_at)) + "</td>" +
        '<td class="p-2">' + esc(r.workstream || "") + (r.branch ? '<div class="text-gray-500">' + esc(r.branch) + "</div>" : "") + "</td>" +
        '<td class="p-2 text-gray-400">' + esc(r.model || "unknown") + "</td>" +
        '<td class="p-2">' + esc(r.prompts ?? "") + "</td>" +
        '<td class="p-2">' + gh + "</td>" +
        '<td class="p-2 text-gray-400">' + (r.cost_estimate_usd == null ? "" : "est. $" + Number(r.cost_estimate_usd).toFixed(2) + (r.cost_includes_parent ? " (incl. parent)" : "")) + "</td>" +
        '<td class="p-2 text-gray-400 max-w-xs">' + esc(r.last_prompt || "") + "</td>" +
        '<td class="p-2 whitespace-nowrap">' + btn + '<div><button type="button" class="mt-1 underline text-gray-300" data-dev-copy="' + i + '">Copy command</button></div></td>' +
        "</tr>";
    }).join("");
  }

  async function load() {
    const p = new URLSearchParams({ q: el("devSessionsQuery").value, source: el("devSessionsSource").value, live: el("devSessionsLive").value, headless: el("devSessionsHeadless").value, limit: "100" });
    try {
      const r = await fetch(API_BASE + "/api/dev-universe/sessions?" + p.toString());
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
      render(data);
    } catch (err) {
      el("devSessionsStatus").textContent = "Sessions unavailable: " + (err.message || err);
    }
  }

  function start() {
    if (timer) return;
    setupMap();
    load();
    timer = setInterval(() => { if (visible && !document.hidden) load(); }, 10000);
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (!el("dev-sessions")) return;
    let debounce = null;
    el("devSessionsQuery").addEventListener("input", () => { clearTimeout(debounce); debounce = setTimeout(load, 300); });
    el("devSessionsSource").addEventListener("change", load);
    el("devSessionsLive").addEventListener("change", load);
    el("devSessionsHeadless").addEventListener("change", load);
    el("devSessionsRows").addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-dev-copy]");
      if (!b) return;
      const row = rows[+b.getAttribute("data-dev-copy")];
      if (!row) return;
      const done = () => { b.textContent = "Copied"; setTimeout(() => { b.textContent = "Copy command"; }, 1500); };
      const fallback = () => {  // navigator.clipboard is missing on plain-http pages
        const ta = document.createElement("textarea");
        ta.value = row.resume.shell; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (_) { window.prompt("Copy this command:", row.resume.shell); }
        ta.remove();
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(row.resume.shell).then(done, fallback);
      else fallback();
    });
    if (!el("dev-sessions").classList.contains("hidden")) { visible = true; start(); }
  });
  window.addEventListener("hub:dev-sessions-visible", (ev) => {
    visible = !!(ev.detail && ev.detail.visible);
    if (visible) { start(); load(); }
  });
})(typeof self !== "undefined" ? self : this);
