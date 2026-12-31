(function (global) {
  // "Orion's memory pages" card (issue #3588,
  // docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md).
  // Every version of page:juniper, page:origin, page:lately and page:anchor from
  // GET /api/memory-pages/<slug> (scripts/memory_page_routes.py). Opening a version shows its
  // sentences with their cites, a diff to the previous version or to the fixed anchor (toggle),
  // and the flattening guard's flags (issue #3553). "Mark reviewed" tells the next fold this
  // version is the one to measure drift against. "Veto" rejects one sentence's claim (or one quote
  // of her words in it); the next fold is refused if one sentence repeats most of the claim's words
  // (guard.veto_check: 75% of its words outside quotes). A claim reworded in new words can pass. A
  // vetoed version cannot be marked reviewed.
  //
  // Rendered with textContent only, never innerHTML: page text comes from the database.

  const FLAG_TEXT = {
    steady_shrink: "The page has been getting shorter, and no correction explains it.",
    uncorrected_cite_loss: "A record the page rested on was dropped, though the record still stands.",
    anchor_claims_missing: "Something the anchor version said is gone, and nothing corrected it.",
    large_rewrite: "More than half of the text changed since the previous version.",
    pinned_quote_released: "A quote of your words left the page: its record left the page's sources, or the pinned quotes passed their word budget.",
    quote_not_hers: "A quote on the page is in quotation marks, but the words are Orion's, not yours.",
  };
  const OP_MARK = { same: " ", recited: "~", added: "+", removed: "−" };
  const OP_CLASS = {
    same: "text-gray-300",
    recited: "text-sky-300",
    added: "text-emerald-300",
    removed: "text-rose-300 line-through",
  };

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function flagText(flag) {
    return FLAG_TEXT[flag] || flag;
  }

  // "episode_memory:5f1c..." -> "memory 5f1c2a"; ids are long uuids, the kind tells her what it is.
  function shortRef(ref) {
    const s = String(ref || "");
    const i = s.indexOf(":");
    if (i < 0) return s;
    const kind = s.slice(0, i);
    // "self_concept_history:self-definition:5e00ee5c62fe": the id is the last part.
    const id = s.slice(s.lastIndexOf(":") + 1);
    const name = { episode_memory: "memory", person_fact: "fact", stance: "message",
                   self_concept_history: "self-definition", chat_history_log: "chat" }[kind] || kind;
    return name + " " + id.slice(0, 6);
  }

  // A tab says flags (⚠), or that the newest version has no guard reading at all (?): an empty flag
  // list must never read as an all-clear when the guard did not run.
  function noReading(p) {
    return !!(p.reviewable && p.latest_version && !p.latest_guarded && !(p.latest_flags || []).length);
  }

  // The newest fold attempt came after the newest version and did not fold. "rejected" (a veto, a
  // pinned quote or the cite check refused the page) is marked ✕: the page has stopped moving, which
  // must not look like a quiet night. Other outcomes (llm_failed, publish_failed, error) are named, not marked.
  function unfolded(p) {
    const a = p.latest_attempt;
    // veto_fallback published a version too (the vetoed sentence dropped, no model call, #4157).
    if (!a || a.decision === "folded" || a.decision === "veto_fallback" || !a.attempted_at) return false;
    return !p.latest_at || Date.parse(a.attempted_at) > Date.parse(p.latest_at);
  }

  function refused(p) {
    return unfolded(p) && p.latest_attempt.decision === "rejected";
  }

  function attemptText(a) {
    return a.decision + ((a.error_kinds || []).length ? " (" + a.error_kinds.join(", ") + ")" : "");
  }

  function tabLabel(p) {
    return p.slug.charAt(0).toUpperCase() + p.slug.slice(1) + (p.latest_version ? " (v" + p.latest_version + ")" : "") +
      ((p.latest_flags || []).length ? " ⚠" : noReading(p) ? " ?" : "") + (refused(p) ? " ✕" : "");
  }

  function tabTitle(p) {
    const since = p.latest_version ? "The page has not moved since v" + p.latest_version + "." : "The page has no version yet.";
    const stopped = !unfolded(p) ? "" : (refused(p) ? " The last fold attempt was refused: " : " The last fold attempt did not fold: ") +
      attemptText(p.latest_attempt) + ". " + since;
    return tabTitleBase(p) + stopped;
  }

  function tabTitleBase(p) {
    if ((p.latest_flags || []).length) return "The guard flagged the newest version: " + p.latest_flags.map(flagText).join(" ");
    if (!noReading(p)) return p.reviewable && p.latest_guarded ? "The guard read the newest version: no flags." : "";
    const a = p.latest_attempt;
    return "No guard reading for the newest version." + (a && !unfolded(p) ? " Last fold attempt: " + attemptText(a) + "." : "");
  }

  // The newest version still holds a claim or quote she vetoed: Orion reads that version in every
  // prompt until a fold without it passes (a refused fold leaves it live). Said plainly, so "vetoed"
  // is not read as "gone".
  function liveVetoLine(page) {
    const last = (page.versions || [])[page.versions.length - 1];
    if (!last || !last.has_veto) return "";
    const set = (last.vetoes_hit || []).map(function (h) { return h.version; })
      .filter(function (v, i, a) { return a.indexOf(v) === i; }).sort(function (a, b) { return a - b; });
    const where = set.length ? " on v" + set.join(", v") : "";
    return " The live page (v" + last.version + ") still says something you vetoed" + where +
      ": Orion reads it until a fold without it passes. Undo is in the veto list below.";
  }

  // The page's active vetoes, one line each, newest last, for the list under the tabs (each with Undo).
  function vetoListRows(page) {
    return (page.vetoes || []).map(function (x) {
      const what = x.quote ? "quote “" + x.quote + "”" : "claim: " + (x.claim || "");
      return { vetoId: x.veto_id, version: x.version, text: "v" + x.version + " · " + what };
    });
  }

  function versionLine(v) {
    const day = v.created_at ? String(v.created_at).slice(0, 10) : "";
    return "v" + v.version + (day ? " · " + day : "") + " · " + v.chars + " chars · " + v.cites + " cites";
  }

  // The rows the diff shows. mode "prev" or "anchor"; with no diff (v1, or the anchor itself) the
  // version's own sentences, all "same".
  function diffRows(version, mode) {
    const ops = mode === "anchor" ? version.diff_anchor : version.diff_prev;
    if (!ops) {
      return (version.sentences || []).map(function (s) {
        return { op: "same", text: s.text, refs: s.refs || [], index: s.index };
      });
    }
    return ops.map(function (o) {
      return { op: o.op, text: o.text, refs: o.refs || [], refsBefore: o.refs_before || null,
               index: o.index === undefined ? null : o.index };
    });
  }

  function countsLine(counts) {
    if (!counts) return "";
    return counts.added + " added, " + counts.removed + " removed, " + counts.recited + " re-cited, " +
      counts.same + " unchanged";
  }

  // Why a version shows no diff in the chosen mode.
  function noDiffLine(v, page, mode) {
    if (mode === "anchor") {
      return v.version === page.fixed_anchor_version ? "This is the anchor version." :
        "This version is older than the anchor (v" + page.fixed_anchor_version + ").";
    }
    return page.truncated && page.versions.length && page.versions[0].version === v.version ?
      "Its previous version is older than this list." : "First version.";
  }

  // The newest review is the anchor; an older reviewed version can be made the anchor again.
  function reviewLabel(v) {
    if (v.anchor_candidate === false) return "Not written by the nightly fold: it cannot be the anchor";
    if (v.is_anchor && v.reviewed) return "Reviewed (the current anchor)";
    if (v.reviewed) return "Reviewed before: make it the anchor again";
    return "I read this version: mark it reviewed";
  }

  function vetoRequest(slug, version, index, quote) {
    const body = { sentence_index: Number(index) };
    if (quote) body.quote = String(quote);
    return { url: "/api/memory-pages/" + encodeURIComponent(slug) + "/versions/" + Number(version) + "/veto",
             method: "POST", body: body };
  }

  function revokeRequest(slug, vetoId) {
    return { url: "/api/memory-pages/" + encodeURIComponent(slug) + "/vetoes/" + encodeURIComponent(vetoId) + "/revoke",
             method: "POST" };
  }

  function smallButton(doc, text, cls) {
    return el(doc, "button", "ml-2 px-1 rounded border text-[11px] " + (cls || "border-gray-700 text-gray-400"), text);
  }

  // The veto controls for one shown sentence (not for a removed one: it is no longer on the page).
  function vetoControls(doc, sentence, actions) {
    const box = el(doc, "span", "");
    if (!sentence || !actions) return box;
    if (sentence.veto_id) {
      box.appendChild(el(doc, "span", "ml-2 text-[11px] text-rose-400", "vetoed"));
      const undo = smallButton(doc, "Undo");
      undo.dataset.action = "revoke";
      undo.dataset.vetoId = sentence.veto_id;
      undo.addEventListener("click", function () { return actions.revoke(sentence.veto_id); });
      box.appendChild(undo);
    } else {
      const veto = smallButton(doc, "Veto this claim", "border-rose-800 text-rose-300");
      veto.dataset.action = "veto";
      veto.dataset.index = String(sentence.index);
      veto.addEventListener("click", function () { return actions.veto(sentence.index, null); });
      box.appendChild(veto);
    }
    (sentence.quotes || []).forEach(function (q) {
      const done = (sentence.vetoed_quotes || []).find(function (x) { return x.quote === q; });
      if (done) {
        box.appendChild(el(doc, "span", "ml-2 text-[11px] text-rose-400", "quote vetoed"));
        const undoQ = smallButton(doc, "Undo");
        undoQ.dataset.action = "revoke";
        undoQ.dataset.vetoId = done.veto_id;
        undoQ.addEventListener("click", function () { return actions.revoke(done.veto_id); });
        box.appendChild(undoQ);
      } else {
        const vq = smallButton(doc, "Veto quote “" + q + "”", "border-rose-800 text-rose-300");
        vq.dataset.action = "veto-quote";
        vq.dataset.index = String(sentence.index);
        vq.addEventListener("click", function () { return actions.veto(sentence.index, q); });
        box.appendChild(vq);
      }
    });
    return box;
  }

  function reviewRequest(slug, version) {
    return { url: "/api/memory-pages/" + encodeURIComponent(slug) + "/versions/" + Number(version) + "/review",
             method: "POST" };
  }

  function renderDiff(doc, version, mode, actions) {
    const box = el(doc, "div", "space-y-1");
    box.dataset.diffMode = mode;
    diffRows(version, mode).forEach(function (row) {
      const line = el(doc, "div", "text-sm " + (OP_CLASS[row.op] || ""));
      line.dataset.op = row.op;
      line.appendChild(el(doc, "span", "font-mono text-gray-500 mr-1", OP_MARK[row.op] || " "));
      line.appendChild(el(doc, "span", "", row.text));
      if (row.op !== "removed" && row.index !== null && row.index !== undefined) {
        line.appendChild(vetoControls(doc, (version.sentences || [])[row.index], actions));
      }
      const cites = el(doc, "div", "text-[11px] text-gray-500 font-mono ml-4");
      let refsText = row.refs.length ? "cites: " + row.refs.map(shortRef).join(", ") : "no cites";
      if (row.refsBefore) refsText += "  (was: " + row.refsBefore.map(shortRef).join(", ") + ")";
      cites.textContent = refsText;
      line.appendChild(cites);
      box.appendChild(line);
    });
    return box;
  }

  function renderWikiLinks(doc, version) {
    const items = (version.wiki_link_status && version.wiki_link_status.length)
      ? version.wiki_link_status
      : (version.wiki_links || []).map(function (s) { return { slug: s, target: "unchecked" }; });
    if (!items.length) return null;
    const box = el(doc, "div", "text-xs text-gray-400 my-1 flex flex-wrap gap-2");
    box.dataset.wikiLinks = String(items.length);
    box.appendChild(el(doc, "span", "text-gray-500", "Wiki links:"));
    const cls = {
      core: "text-sky-300",
      scratch: "text-emerald-300",
      archived: "text-gray-400",
      stale: "text-rose-300",
      missing: "text-amber-300",
      unchecked: "text-gray-400",
    };
    items.forEach(function (item) {
      const chip = el(doc, "span", "font-mono " + (cls[item.target] || "text-gray-400"),
        "[[" + item.slug + "]] (" + (item.target || "unchecked") + ")");
      chip.dataset.wikiLinkTarget = item.target || "unchecked";
      box.appendChild(chip);
    });
    return box;
  }

  function renderGuard(doc, version) {
    const box = el(doc, "div", "text-xs space-y-1");
    const g = version.guard;
    if (!g) {
      box.appendChild(el(doc, "div", "text-gray-500", "No guard reading for this version."));
      return box;
    }
    if (g.veto_fallback) {
      box.appendChild(el(doc, "div", "text-sky-300", "Written without the model: every fold that night was refused for " +
        "your veto, so the fold dropped " + g.veto_fallback + " vetoed sentence(s)" +
        (g.veto_fallback_removed_facts ? " and " + g.veto_fallback_removed_facts + " sentence(s) citing a removed fact" : "") +
        " from the page and kept the rest word for word."));
    }
    if (!g.flags.length) box.appendChild(el(doc, "div", "text-emerald-400", "No drift flags."));
    g.flags.forEach(function (f) {
      const row = el(doc, "div", "text-amber-300", "⚠ " + flagText(f));
      row.dataset.flag = f;
      box.appendChild(row);
    });
    const a = g.fixed_anchor;
    if (g.her_words_unchecked) {
      box.appendChild(el(doc, "div", "text-gray-400",
        "At this fold, whose words the quotes are could not be checked, so a quote of Orion's could not be flagged."));
    }
    if (a && g.anchor_moved) {
      const moved = el(doc, "div", "text-sky-300",
        "You moved the anchor to v" + a.version + " after the previous fold. The anchor flags on this version can " +
        "include changes made before this fold, not only tonight's.");
      moved.dataset.anchorMoved = "1";
      box.appendChild(moved);
    }
    if (a) {
      box.appendChild(el(doc, "div", "text-gray-400",
        "At fold time, against its anchor (v" + a.version + "): " + (a.change_pct > 0 ? "+" : "") + a.change_pct + "% length, " +
        a.cites_lost + " cites lost, " + a.cites_recited + " re-cited, " + a.claims_missing + " claims missing"));
    }
    return box;
  }

  function mount(doc, fetchFn) {
    const status = doc.getElementById("memoryPagesStatus");
    const tabs = doc.getElementById("memoryPagesTabs");
    const list = doc.getElementById("memoryPagesVersions");
    const detail = doc.getElementById("memoryPagesDetail");
    const vetoBox = doc.getElementById("memoryPagesVetoes");   // optional: the page-level veto list
    if (!status || !tabs || !list || !detail) return null;
    const state = { slug: null, page: null, version: null, mode: "prev" };

    async function getJson(url) {
      const resp = await fetchFn(url);
      const body = await resp.json();
      if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
      return body;
    }

    async function loadList() {
      try {
        const body = await getJson("/api/memory-pages");
        clear(tabs);
        body.pages.forEach(function (p) {
          const b = el(doc, "button", "px-2 py-1 rounded-lg border border-gray-700 bg-gray-800 text-xs text-gray-200", tabLabel(p));
          b.title = tabTitle(p);
          b.dataset.slug = p.slug;
          b.addEventListener("click", function () { loadPage(p.slug); });
          tabs.appendChild(b);
        });
        status.textContent = "Pick a page to see its versions.";
      } catch (_e) {
        status.textContent = "Could not load Orion's memory pages.";
      }
    }

    async function loadPage(slug, keepVersion) {
      try {
        state.page = await getJson("/api/memory-pages/" + encodeURIComponent(slug));
        state.slug = slug;
      } catch (_e) {
        status.textContent = "Could not load that page.";
        return;
      }
      const page = state.page;
      status.textContent = page.concept_id + ": " + page.versions.length + " versions. Anchor: v" +
        page.fixed_anchor_version + (page.fixed_anchor_kind === "reviewed" ? " (you reviewed it)" : " (first version)") +
        liveVetoLine(page);
      renderVetoList(page);
      clear(list);
      page.versions.slice().reverse().forEach(function (v) {
        const row = el(doc, "button", "block w-full text-left text-xs px-2 py-1 rounded hover:bg-gray-800 text-gray-300");
        row.dataset.version = String(v.version);
        let text = versionLine(v);
        if (v.reviewed) text += " · reviewed";
        if (v.guard && v.guard.flags.length) text += " · ⚠ " + v.guard.flags.length;
        row.textContent = text;
        row.addEventListener("click", function () { openVersion(v.version); });
        list.appendChild(row);
      });
      const last = page.versions[page.versions.length - 1];
      openVersion(keepVersion || (last ? last.version : null));
    }

    function openVersion(number) {
      const page = state.page;
      const v = page && page.versions.find(function (x) { return x.version === number; });
      clear(detail);
      if (!v) return;
      state.version = v.version;
      detail.appendChild(el(doc, "div", "text-sm font-semibold text-white", versionLine(v)));
      const toggle = el(doc, "div", "flex gap-2 my-2");
      const modes = [["prev", "Changes since the previous version"],
                     ["anchor", "Changes since the anchor (v" + page.fixed_anchor_version + ")"]];
      modes.forEach(function (m) {
        const b = el(doc, "button", "px-2 py-1 rounded border text-xs " +
          (state.mode === m[0] ? "border-sky-500 text-sky-300" : "border-gray-700 text-gray-400"), m[1]);
        b.dataset.diffToggle = m[0];
        b.addEventListener("click", function () { state.mode = m[0]; openVersion(v.version); });
        toggle.appendChild(b);
      });
      detail.appendChild(toggle);
      const counts = state.mode === "anchor" ? v.diff_anchor_counts : v.diff_prev_counts;
      detail.appendChild(el(doc, "div", "text-[11px] text-gray-500 mb-1",
        counts ? countsLine(counts) : noDiffLine(v, page, state.mode)));
      detail.appendChild(renderDiff(doc, v, state.mode, page.reviewable ? {
        veto: function (index, quote) { return veto(v.version, index, quote); },
        revoke: function (vetoId) { return revoke(vetoId); },
      } : null));
      const linksBox = renderWikiLinks(doc, v);
      if (linksBox) detail.appendChild(linksBox);
      detail.appendChild(renderGuard(doc, v));
      if (page.reviewable) {
        const review = el(doc, "button", "mt-2 px-2 py-1 rounded border border-emerald-700 text-xs text-emerald-300",
          reviewLabel(v));
        review.dataset.action = "review";
        review.disabled = (!!v.is_anchor && page.fixed_anchor_kind === "reviewed") || !!v.has_veto ||
          v.anchor_candidate === false;
        if (v.has_veto && v.anchor_candidate !== false) review.textContent = "Has a veto: it cannot be the anchor";
        review.addEventListener("click", function () { markReviewed(v.version); });
        detail.appendChild(review);
      }
    }

    async function post(req, keepVersion) {
      let ok = false;
      try {
        const init = { method: req.method };
        if (req.body) {
          init.headers = { "Content-Type": "application/json" };
          init.body = JSON.stringify(req.body);
        }
        const resp = await fetchFn(req.url, init);
        ok = !!(resp && resp.ok);
      } catch (_e) {
        ok = false;
      }
      if (!ok) {
        status.textContent = "That did not save. Please try again.";
        return false;
      }
      await loadPage(state.slug, keepVersion);
      return true;
    }

    async function veto(version, index, quote) {
      const ask = quote ? "Veto this quote of your words? The next fold will leave it out." :
        "Veto this claim? The next fold is told to leave it out, and is refused if one sentence repeats most " +
        "of its words. A claim said again in new words can still get through.";
      if (typeof global.confirm === "function" && !global.confirm(ask)) return false;
      return post(vetoRequest(state.slug, version, index, quote), version);
    }

    function renderVetoList(page) {
      if (!vetoBox) return;
      clear(vetoBox);
      const rows = vetoListRows(page);
      if (!rows.length) return;
      vetoBox.appendChild(el(doc, "div", "text-[11px] text-gray-400", "Your vetoes on this page (" + rows.length + "):"));
      rows.forEach(function (r) {
        const line = el(doc, "div", "text-xs text-rose-300");
        line.appendChild(el(doc, "span", "", r.text));
        const undo = el(doc, "button", "ml-2 px-1 rounded border border-gray-700 text-[11px] text-gray-300", "Undo");
        undo.dataset.action = "undo-veto-list";
        undo.dataset.vetoId = r.vetoId;
        undo.addEventListener("click", function () { return revoke(r.vetoId); });
        line.appendChild(undo);
        vetoBox.appendChild(line);
      });
    }

    async function revoke(vetoId) {
      return post(revokeRequest(state.slug, vetoId), state.version);
    }

    async function markReviewed(version) {
      const req = reviewRequest(state.slug, version);
      let ok = false;
      try {
        const resp = await fetchFn(req.url, { method: req.method });
        ok = !!(resp && resp.ok);
      } catch (_e) {
        ok = false;
      }
      if (!ok) {
        status.textContent = "That did not save. Please try again.";
        return;
      }
      await loadPage(state.slug, version);
    }

    loadList();
    return { loadList: loadList, loadPage: loadPage, openVersion: openVersion, markReviewed: markReviewed,
             veto: veto, revoke: revoke, state: state };
  }

  const api = { flagText: flagText, shortRef: shortRef, tabLabel: tabLabel, tabTitle: tabTitle, versionLine: versionLine, diffRows: diffRows,
                countsLine: countsLine, reviewRequest: reviewRequest, reviewLabel: reviewLabel,
                noDiffLine: noDiffLine, liveVetoLine: liveVetoLine, vetoListRows: vetoListRows, vetoRequest: vetoRequest, revokeRequest: revokeRequest, mount: mount };
  global.OrionMemoryPages = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { api.mount(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
