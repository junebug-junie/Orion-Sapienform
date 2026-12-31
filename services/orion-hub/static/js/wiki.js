(function (global) {
  // "Orion's scratch wiki" read-only shelf (Swing 2,
  // docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md).
  // Reads GET /api/wiki, GET /api/wiki/{slug}, and GET /api/wiki/{slug}/versions/{n}
  // (scripts/wiki_routes.py). Visually separate from core memory pages; read-only;
  // reading here never writes .opens.jsonl or restores an archived page.
  //
  // Rendered with textContent only, never innerHTML: page text comes from Orion's disk.

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function shortDate(iso) {
    if (!iso) return "";
    return String(iso).slice(0, 10);
  }

  function encodeSlug(slug) {
    return String(slug || "").split("/").map(encodeURIComponent).join("/");
  }

  function folderOf(p) {
    if (p && typeof p.folder === "string") return p.folder;
    const slug = String((p && p.slug) || "");
    const idx = slug.lastIndexOf("/");
    return idx >= 0 ? slug.slice(0, idx) : "";
  }

  function leafOf(slug) {
    const s = String(slug || "");
    const idx = s.lastIndexOf("/");
    return idx >= 0 ? s.slice(idx + 1) : s;
  }

  function statusLine(data, errMsg) {
    if (errMsg) return errMsg;
    if (!data || !Array.isArray(data.pages)) return "Could not load Orion's scratch wiki.";
    const pages = data.pages;
    const archived = pages.filter(function (p) { return !!p.archived; }).length;
    const active = pages.length - archived;
    const unlisted = Number(data.unlisted_count) || 0;
    const guardSkipped = Number(data.guard_skipped_count) || 0;
    const extras = [];
    if (archived) extras.push(archived + " archived");
    if (unlisted) extras.push(unlisted + " unlisted");
    if (guardSkipped) extras.push(guardSkipped + " guard-skipped");
    if (!pages.length && !extras.length) return "0 scratch pages yet.";
    const noun = active === 1 ? "scratch page" : "scratch pages";
    return active + " " + noun + (extras.length ? " (" + extras.join(", ") + ")" : "") + ".";
  }

  function shelfWarnings(data) {
    if (!data) return [];
    const out = [];
    const unlisted = Number(data.unlisted_count) || 0;
    const guardSkipped = Number(data.guard_skipped_count) || 0;
    const corrupt = Number(data.moves_corrupt_lines) || 0;
    const collisions = data.alias_collisions && typeof data.alias_collisions === "object"
      ? Object.keys(data.alias_collisions).length
      : 0;
    if (unlisted) out.push(unlisted + " file(s) under wiki/ skipped from listing (off-grammar name or depth > 4; in mesh-edge guard).");
    if (guardSkipped) out.push("Warning: " + guardSkipped + " entry/entries under wiki/ refused by mesh-edge guard (dot-dir, symlink, unreadable, or too deep).");
    if (corrupt) out.push("Warning: " + corrupt + " malformed line(s) in .moves.jsonl skipped.");
    if (collisions) out.push("Warning: " + collisions + " header-slug collision(s); history was not reassigned.");
    return out;
  }

  function badge(doc, text, cls) {
    return el(doc, "span", "inline-block px-1.5 py-0.5 rounded text-[10px] font-semibold " + cls, text);
  }

  function metaSig(p) {
    if (!p) return "";
    return [p.slug, p.title, p.version, p.updated_at, !!p.archived, !!p.stale, p.opens || 0].join("|");
  }

  function renderPageButton(doc, p, selected, onSelect, insideFolder) {
    const active = p.slug === selected;
    const btn = el(
      doc,
      "button",
      "w-full text-left p-2.5 rounded-lg border transition " + (
        active
          ? "border-amber-400/70 bg-amber-950/30 text-white"
          : "border-gray-700/80 bg-gray-800/50 text-gray-200 hover:border-amber-500/40"
      ),
    );
    btn.type = "button";
    btn.setAttribute("data-wiki-slug", p.slug);
    btn.setAttribute("aria-pressed", String(active));

    const top = el(doc, "div", "flex items-center justify-between gap-2");
    top.appendChild(el(doc, "span", "font-semibold text-sm truncate", p.title || leafOf(p.slug)));
    const pills = el(doc, "span", "flex items-center gap-1 shrink-0");
    if (p.archived) pills.appendChild(badge(doc, "Archived", "bg-gray-700 text-gray-300"));
    else pills.appendChild(badge(doc, "Draft", "bg-amber-900/60 text-amber-200"));
    if (p.stale) pills.appendChild(badge(doc, "Stale", "bg-rose-900/60 text-rose-200"));
    top.appendChild(pills);
    btn.appendChild(top);

    const displaySlug = insideFolder ? leafOf(p.slug) : p.slug;
    const meta = displaySlug + " · v" + p.version + " · " + (p.opens || 0) + " opens" +
      (p.updated_at ? " · " + shortDate(p.updated_at) : "");
    btn.appendChild(el(doc, "div", "text-[11px] text-gray-400 mt-0.5 truncate", meta));
    if (onSelect) btn.addEventListener("click", function () { onSelect(p.slug); });
    return btn;
  }

  function renderList(doc, listEl, pages, opts) {
    const prevScroll = listEl.scrollTop || 0;
    clear(listEl);
    const warnings = (opts && Array.isArray(opts.warnings)) ? opts.warnings : [];
    if (warnings.length) {
      const box = el(doc, "div", "mb-2 p-2 rounded-lg border border-rose-500/40 bg-rose-950/30 text-[11px] text-rose-200 space-y-1");
      box.setAttribute("data-wiki-warnings", String(warnings.length));
      warnings.forEach(function (msg) {
        box.appendChild(el(doc, "div", "", msg));
      });
      listEl.appendChild(box);
    }
    const showArchived = !!(opts && opts.showArchived);
    const selected = (opts && opts.selectedSlug) || null;
    const onSelect = opts && opts.onSelect;
    const visible = showArchived ? pages : pages.filter(function (p) { return !p.archived; });
    if (!visible.length) {
      const msg = pages.length && !showArchived
        ? "All " + pages.length + " scratch page(s) are archived. Show archived to read them."
        : "Orion has not written a scratch wiki page yet.";
      listEl.appendChild(el(doc, "p", "text-xs text-gray-400 italic", msg));
      return;
    }

    const groups = new Map();
    visible.forEach(function (p) {
      const f = folderOf(p);
      if (!groups.has(f)) groups.set(f, []);
      groups.get(f).push(p);
    });
    const folderNames = Array.from(groups.keys()).filter(Boolean).sort();
    const hasFolders = folderNames.length > 0;

    if (!hasFolders) {
      visible.forEach(function (p) {
        listEl.appendChild(renderPageButton(doc, p, selected, onSelect, false));
      });
      listEl.scrollTop = prevScroll;
      return;
    }

    const rootPages = groups.get("") || [];
    if (rootPages.length) {
      const sec = el(doc, "div", "space-y-1.5");
      sec.setAttribute("data-wiki-folder", "");
      sec.appendChild(el(doc, "div", "text-[11px] font-semibold uppercase tracking-wide text-gray-400 px-1", "Top level (" + rootPages.length + ")"));
      rootPages.forEach(function (p) {
        sec.appendChild(renderPageButton(doc, p, selected, onSelect, false));
      });
      listEl.appendChild(sec);
    }

    folderNames.forEach(function (fname) {
      const items = groups.get(fname) || [];
      const sec = el(doc, "div", "space-y-1.5 mt-2");
      sec.setAttribute("data-wiki-folder", fname);
      sec.appendChild(el(doc, "div", "text-[11px] font-semibold text-amber-300/90 px-1 truncate", fname + "/ (" + items.length + ")"));
      const inner = el(doc, "div", "space-y-1.5 pl-2 border-l border-amber-500/25");
      items.forEach(function (p) {
        inner.appendChild(renderPageButton(doc, p, selected, onSelect, true));
      });
      sec.appendChild(inner);
      listEl.appendChild(sec);
    });
    listEl.scrollTop = prevScroll;
  }

  function renderDetail(doc, detailEl, page, opts) {
    clear(detailEl);
    if (!page) {
      detailEl.appendChild(el(doc, "p", "text-xs text-gray-400", "Pick a scratch page on the left to read it."));
      return;
    }
    const rawVersionView = (opts && opts.versionView) || null;
    const versionView = rawVersionView && rawVersionView.slug === page.slug ? rawVersionView : null;
    const shownVersion = versionView ? versionView.version : page.version;
    const shownTitle = versionView ? versionView.title : page.title;
    const shownBody = versionView ? versionView.body : page.body;
    const shownUpdated = versionView ? versionView.updated_at : page.updated_at;
    const shownLinks = versionView ? versionView.links : page.links;
    const shownMissing = versionView ? versionView.missing : page.missing;
    const onVersion = opts && opts.onVersion;

    const head = el(doc, "div", "flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-gray-800");
    const titleWrap = el(doc, "div", "space-y-0.5");
    titleWrap.appendChild(el(doc, "h3", "text-base font-bold text-amber-100", shownTitle || page.slug));
    const sub = "wiki:" + page.slug + " · v" + shownVersion +
      (shownUpdated ? " · written " + shownUpdated : "") +
      " · " + (page.opens || 0) + " Orion opens";
    titleWrap.appendChild(el(doc, "div", "text-[11px] text-gray-400", sub));
    head.appendChild(titleWrap);

    const badges = el(doc, "div", "flex flex-wrap items-center gap-1.5");
    badges.appendChild(badge(doc, "Scratch draft (not a core page)", "bg-amber-900/50 text-amber-200 border border-amber-500/30"));
    const pageFolder = folderOf(page);
    if (pageFolder) badges.appendChild(badge(doc, pageFolder + "/", "bg-gray-800 text-amber-200 border border-gray-700"));
    if (page.archived) badges.appendChild(badge(doc, "Archived", "bg-gray-700 text-gray-200"));
    if (page.stale) badges.appendChild(badge(doc, "Stale slug", "bg-rose-900/60 text-rose-200"));
    head.appendChild(badges);
    detailEl.appendChild(head);

    if (Array.isArray(page.versions) && page.versions.length > 0) {
      const bar = el(doc, "div", "flex flex-wrap items-center gap-1.5 mt-2");
      bar.appendChild(el(doc, "span", "text-[11px] text-gray-400 mr-1", "Versions:"));
      page.versions.forEach(function (v) {
        const isCurrent = v.version === shownVersion;
        const vb = el(
          doc,
          "button",
          "px-2 py-0.5 rounded text-xs border " + (
            isCurrent
              ? "border-amber-400 bg-amber-900/50 text-amber-100 font-semibold"
              : "border-gray-700 bg-gray-800 text-gray-300 hover:border-amber-500/50"
          ),
          "v" + v.version,
        );
        vb.type = "button";
        vb.setAttribute("data-wiki-version", String(v.version));
        vb.setAttribute("aria-pressed", String(isCurrent));
        if (onVersion) vb.addEventListener("click", function () { onVersion(page.slug, v.version); });
        bar.appendChild(vb);
      });
      detailEl.appendChild(bar);
    }

    const bodyBox = el(
      doc,
      "pre",
      "mt-3 p-3 rounded-lg bg-gray-950/70 border border-gray-800 text-sm text-gray-100 whitespace-pre-wrap font-sans leading-relaxed",
      shownBody || "",
    );
    bodyBox.setAttribute("data-wiki-body", page.slug);
    detailEl.appendChild(bodyBox);

    if (Array.isArray(shownLinks) && shownLinks.length) {
      detailEl.appendChild(el(doc, "div", "mt-2 text-xs text-sky-300", "Links: " + shownLinks.join(", ")));
    }
    if (Array.isArray(shownMissing) && shownMissing.length) {
      detailEl.appendChild(el(doc, "div", "mt-1 text-xs text-amber-300", "Missing links: " + shownMissing.join(", ")));
    }
  }

  function mount(doc, fetchFn, setIntervalFn) {
    const statusEl = doc.getElementById("wikiStatus");
    const listEl = doc.getElementById("wikiList");
    const detailEl = doc.getElementById("wikiDetail");
    const toggleBtn = doc.getElementById("wikiShowArchived");
    if (!statusEl || !listEl || !detailEl) return null;

    const fetcher = fetchFn || global.fetch.bind(global);
    const interval = setIntervalFn || global.setInterval.bind(global);
    let pages = [];
    let listWarnings = [];
    let lastListSig = null;
    let selectedSlug = null;
    let selectedMetaSig = null;
    let selectedPage = null;
    let versionView = null;
    let showArchived = false;
    let detailErrored = false;
    let pageReq = 0;
    let versionReq = 0;

    function updateToggle() {
      if (!toggleBtn) return;
      const archived = pages.filter(function (p) { return !!p.archived; }).length;
      toggleBtn.hidden = archived === 0;
      toggleBtn.textContent = (showArchived ? "Hide archived (" : "Show archived (") + archived + ")";
      toggleBtn.setAttribute("aria-pressed", String(showArchived));
    }

    function paintList() {
      updateToggle();
      renderList(doc, listEl, pages, {
        showArchived: showArchived,
        selectedSlug: selectedSlug,
        onSelect: selectPage,
        warnings: listWarnings,
      });
    }

    function paintDetail() {
      renderDetail(doc, detailEl, selectedPage, {
        versionView: versionView,
        onVersion: selectVersion,
      });
    }

    async function selectVersion(slug, version) {
      if (!selectedPage || selectedPage.slug !== slug) return;
      const tok = ++versionReq;
      if (version === selectedPage.version) {
        versionView = null;
        detailErrored = false;
        paintDetail();
        return;
      }
      try {
        const res = await fetcher("/api/wiki/" + encodeSlug(slug) + "/versions/" + encodeURIComponent(String(version)));
        if (tok !== versionReq || selectedSlug !== slug) return;
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        if (tok !== versionReq || selectedSlug !== slug) return;
        versionView = data;
        detailErrored = false;
      } catch (_err) {
        if (tok !== versionReq || selectedSlug !== slug) return;
        detailErrored = true;
        clear(detailEl);
        detailEl.appendChild(el(doc, "p", "text-xs text-rose-300", "Could not load version v" + version + "."));
        return;
      }
      paintDetail();
    }

    async function selectPage(slug, opts) {
      const keepVersion = !!(opts && opts.keepVersion);
      const tok = ++pageReq;
      if (!keepVersion) {
        versionReq++;
        versionView = null;
      }
      selectedSlug = slug;
      const match = pages.find(function (p) { return p.slug === slug; }) || null;
      selectedMetaSig = metaSig(match);
      paintList();
      try {
        const res = await fetcher("/api/wiki/" + encodeSlug(slug));
        if (tok !== pageReq || selectedSlug !== slug) return;
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        if (tok !== pageReq || selectedSlug !== slug) return;
        selectedPage = data;
        if (versionView && versionView.slug !== slug) versionView = null;
        detailErrored = false;
      } catch (_err) {
        if (tok !== pageReq || selectedSlug !== slug) return;
        selectedPage = null;
        detailErrored = true;
        clear(detailEl);
        detailEl.appendChild(el(doc, "p", "text-xs text-rose-300", "Could not load scratch page " + slug + "."));
        return;
      }
      paintDetail();
    }

    async function load() {
      try {
        const res = await fetcher("/api/wiki");
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        const nextPages = Array.isArray(data.pages) ? data.pages : [];
        const nextWarnings = shelfWarnings(data);
        const nextListSig = nextPages.map(metaSig).join("\n") + "\nW:" + nextWarnings.join("|");
        pages = nextPages;
        listWarnings = nextWarnings;
        statusEl.textContent = statusLine(data);
        const visible = showArchived ? pages : pages.filter(function (p) { return !p.archived; });
        if (!selectedSlug && visible.length) {
          lastListSig = nextListSig;
          await selectPage(visible[0].slug);
          return;
        }
        if (selectedSlug) {
          const match = pages.find(function (p) { return p.slug === selectedSlug; }) || null;
          if (!match) {
            selectedSlug = null;
            selectedMetaSig = null;
            selectedPage = null;
            versionView = null;
            detailErrored = false;
            lastListSig = nextListSig;
            paintList();
            paintDetail();
            return;
          }
          const nextMeta = metaSig(match);
          if (nextMeta !== selectedMetaSig) {
            lastListSig = nextListSig;
            await selectPage(selectedSlug, { keepVersion: !!versionView });
            return;
          }
        }
        if (nextListSig !== lastListSig) {
          lastListSig = nextListSig;
          paintList();
          if (!selectedSlug && !detailErrored) paintDetail();
        }
      } catch (_err) {
        statusEl.textContent = statusLine(null, "Could not load Orion's scratch wiki.");
      }
    }

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        showArchived = !showArchived;
        paintList();
      });
    }

    load();
    interval(function () { if (!doc.hidden) load(); }, 60000);
    return { load: load, selectPage: selectPage, selectVersion: selectVersion };
  }

  const api = { statusLine: statusLine, renderList: renderList, renderDetail: renderDetail, mount: mount };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.OrionWikiShelf = api;

  if (global.document) {
    if (global.document.readyState === "loading") {
      global.document.addEventListener("DOMContentLoaded", function () { mount(global.document); });
    } else if (global.document.getElementById) {
      mount(global.document);
    }
  }
})(typeof window !== "undefined" ? window : globalThis);
