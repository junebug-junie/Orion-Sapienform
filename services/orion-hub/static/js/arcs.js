(function (global) {
  // "Work in play" card. Re-reads the stored daily page from GET /api/arcs
  // (scripts/arcs_routes.py). It does not ask GitHub. Stale means that page
  // was not written today. Read-only.
  //
  // Everything is rendered with textContent, never innerHTML: spec paths,
  // PR titles and session titles come from the stored page.

  const POLL_MS = 60000;

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function filename(spec) {
    const text = String(spec || "");
    const at = text.lastIndexOf("/");
    return at >= 0 ? text.slice(at + 1) : text;
  }

  function sourcesOf(body) {
    return (body && body.sources) || ((body && body.payload) || {}).sources || null;
  }

  function sourceUnread(sources, name) {
    if (!sources || !sources[name]) return { unread: true, reason: "" };
    const src = sources[name] || {};
    if (String(src.status || "") === "ok") return { unread: false, reason: "" };
    return { unread: true, reason: String(src.reason || "") };
  }

  function prDerivedLeft(item) {
    const text = String(item);
    return text === "no PR yet" || text.indexOf("open PR #") === 0 || text.indexOf("draft PR #") === 0;
  }

  function visibleLeft(items, githubUnread) {
    return (items || []).map(String).filter(function (item) {
      return !(githubUnread && prDerivedLeft(item));
    });
  }

  function countLine(n) {
    return n + (n === 1 ? " arc" : " arcs") + " in play.";
  }

  function snapshotBit(body) {
    const universe = (sourcesOf(body) || {}).universe || {};
    if (String(universe.status || "") !== "ok") return "";
    const built = universe.snapshot_built_at;
    if (!built) return "";
    const parsed = Date.parse(String(built));
    const age = Number.isNaN(parsed) ? universe.snapshot_age_seconds : Math.max(0, Math.floor((Date.now() - parsed) / 1000));
    return " universe snapshot " + String(built) + (age !== undefined && age !== null ? " " + String(age) + " s old" : "");
  }

  function unreadStatus(body) {
    const sources = sourcesOf(body);
    const github = sourceUnread(sources, "github");
    const universe = sourceUnread(sources, "universe");
    const parts = [];
    if (github.unread) parts.push(("github UNREAD " + github.reason).trim());
    if (universe.unread) parts.push(("universe UNREAD " + universe.reason).trim());
    let line = parts.join(". ") + ".";
    if (body.stale) line += " Page is stale: " + String(body.day || "") + ".";
    else if (body.written_at) line += " Written " + String(body.written_at) + ".";
    return line + snapshotBit(body);
  }

  function withWriteOff(body, line) {
    if (!body || body.write_enabled !== false) return line;
    if (!line) return "The daily write is off.";
    if (/daily write is off/i.test(line)) return line;
    return "The daily write is off. " + line;
  }

  function statusLine(body, fail) {
    if (!body) return fail || "Could not load work in play.";
    const notes = body.notes || [];
    if (notes.indexOf("orion_dev_arc_roundup_unavailable") >= 0) {
      return withWriteOff(body, "The work-in-play table is not set up yet.");
    }
    if (notes.indexOf("no_page_yet") >= 0) {
      return body.write_enabled === false ? "The daily write is off." : "No work-in-play page yet.";
    }
    const sources = sourcesOf(body);
    if (sourceUnread(sources, "github").unread || sourceUnread(sources, "universe").unread) {
      return withWriteOff(body, unreadStatus(body));
    }
    const n = (((body.payload || {}).main_arcs) || []).length;
    const head = countLine(n);
    const snap = snapshotBit(body);
    if (body.stale) return withWriteOff(body, head + " Page is stale: " + String(body.day || "") + "." + snap);
    if (body.written_at) return withWriteOff(body, head + " Written " + String(body.written_at) + "." + snap);
    return withWriteOff(body, head + snap);
  }

  function prLine(pr) {
    const bits = ["PR #" + pr.number, pr.title || "", pr.state || ""];
    if (pr.merged_at) bits.push(String(pr.merged_at).slice(0, 10));
    if (pr.files_cut) bits.push("file list cut, a spec may be missing");
    if (pr.files_unread) bits.push("file list unread, a spec may be missing");
    return bits.filter(Boolean).join("  ");
  }

  function sessionLine(sess) {
    const state = sess.running_unknown ? "unknown" : (sess.running ? "running" : "ended");
    const bits = [sess.title || sess.id || "", sess.source || "", state];
    if (sess.headless) bits.push("headless");
    if (sess.branch) bits.push(String(sess.branch));
    if (sess.worktree) bits.push(String(sess.worktree));
    const prs = sess.prs || [];
    if (prs.length) bits.push(prs.map(function (n) { return "PR #" + n; }).join(" "));
    return bits.filter(Boolean).join("  ");
  }

  function mainArcLine(arc, githubUnread, universeUnread) {
    const parts = [filename(arc.spec)];
    if (githubUnread) parts.push("PRs UNREAD");
    else if (arc.status) parts.push(String(arc.status));
    if (arc.session_running) parts.push("session running");
    if (universeUnread) parts.push("sessions UNREAD");
    const left = visibleLeft(arc.left, githubUnread).join(", ");
    if (left) parts.push(left);
    return parts.join("  ");
  }

  function add(doc, parent, cls, text) {
    if (!text) return null;
    const node = el(doc, "div", cls, text);
    parent.appendChild(node);
    return node;
  }

  function renderArc(doc, arc, githubUnread, universeUnread) {
    const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-3 space-y-1 text-[11px] text-gray-300");
    card.setAttribute("data-arc-id", String(arc.spec || ""));
    const head = [filename(arc.spec)];
    if (!githubUnread && arc.status) head.push(String(arc.status));
    if (arc.session_running) head.push("session running");
    if (universeUnread) head.push("sessions UNREAD");
    card.appendChild(el(doc, "div", "text-sm font-semibold text-gray-100 break-words", head.join("  ")));
    add(doc, card, "text-gray-500 break-words", String(arc.spec || ""));
    const shared = arc.shared_with || [];
    if (shared.length) add(doc, card, "text-gray-400", "shared with " + shared.map(filename).join(", "));
    if (githubUnread) add(doc, card, "text-amber-300", "PRs UNREAD");
    else (arc.prs || []).forEach(function (pr) { add(doc, card, "break-words", prLine(pr)); });
    if (universeUnread) add(doc, card, "text-amber-300", "sessions UNREAD");
    else (arc.sessions || []).forEach(function (sess) { add(doc, card, "break-words", sessionLine(sess)); });
    if (!githubUnread && (arc.done || []).length) {
      add(doc, card, "text-gray-400", "done: " + arc.done.map(function (n) { return "PR #" + n; }).join(", "));
    }
    const left = visibleLeft(arc.left, githubUnread);
    if (left.length) add(doc, card, "text-gray-400", "left: " + left.join(", "));
    return card;
  }

  function renderPage(doc, listEl, body) {
    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
    const payload = (body && body.payload) || null;
    if (!payload) return;
    const sources = sourcesOf(body);
    const github = sourceUnread(sources, "github");
    const universe = sourceUnread(sources, "universe");
    if (github.unread) add(doc, listEl, "text-[11px] text-amber-300", ("github UNREAD " + github.reason).trim());
    if (universe.unread) add(doc, listEl, "text-[11px] text-amber-300", ("universe UNREAD " + universe.reason).trim());

    const filesUnread = (payload.files_unread || []).length;
    if (filesUnread && !github.unread) {
      add(doc, listEl, "text-[11px] text-amber-300", filesUnread + " PR file list(s) UNREAD, an arc may be missing a PR");
    }

    add(doc, listEl, "text-[11px] text-gray-400", "Main arcs");
    (payload.main_arcs || []).forEach(function (arc) {
      add(doc, listEl, "text-[11px] text-gray-200 break-words", mainArcLine(arc, github.unread, universe.unread));
    });

    (payload.arcs || []).forEach(function (arc) {
      listEl.appendChild(renderArc(doc, arc, github.unread, universe.unread));
    });

    const noSpec = payload.no_spec || {};
    add(doc, listEl, "text-[11px] text-gray-400", "no spec");
    if (github.unread) add(doc, listEl, "text-[11px] text-amber-300", "PRs UNREAD");
    else (noSpec.prs || []).forEach(function (pr) { add(doc, listEl, "text-[11px] text-gray-300 break-words", prLine(pr)); });
    if (universe.unread) add(doc, listEl, "text-[11px] text-amber-300", "sessions UNREAD");
    else (noSpec.sessions || []).forEach(function (sess) { add(doc, listEl, "text-[11px] text-gray-300 break-words", sessionLine(sess)); });

    add(doc, listEl, "text-[11px] text-gray-400", "sessions with no arc");
    if (universe.unread) add(doc, listEl, "text-[11px] text-amber-300", "sessions UNREAD");
    else (payload.unmatched_sessions || []).forEach(function (sess) {
      add(doc, listEl, "text-[11px] text-gray-300 break-words", sessionLine(sess));
    });

    (payload.cuts || []).forEach(function (cut) {
      add(doc, listEl, "text-[11px] text-gray-500", "cut: " + (cut.list || "") + " left out " + cut.left_out);
    });
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("arcsStatus");
    const listEl = doc.getElementById("arcsList");
    if (!status || !listEl) return null;

    async function refresh() {
      try {
        const resp = await fetchFn("/api/arcs", { headers: { Accept: "application/json" } });
        const body = await resp.json();
        if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
        status.textContent = statusLine(body);
        renderPage(doc, listEl, body);
      } catch (_e) {
        status.textContent = statusLine(null, "Could not load work in play.");
      }
    }

    refresh();
    const timer = global.setInterval(function () { if (!doc.hidden) refresh(); }, POLL_MS);
    return { refresh: refresh, stop: function () { global.clearInterval(timer); } };
  }

  const api = { statusLine: statusLine, renderPage: renderPage, mount: mount };
  global.OrionArcs = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
