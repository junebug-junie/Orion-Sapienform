/**
 * Reverie tab -- historical, human-visible view of both reverie chains.
 * Self-contained module (same lifecycle contract as attention-organ.js):
 * window.OrionReverie = { activate, deactivate, refresh }.
 *
 * No continuous polling -- this is a historical browsing tool, not a live
 * telemetry dashboard (the text chain ticks every ~90s, the visual chain
 * every ~600s; a manual refresh is the honest cadence for "look back at what
 * happened", not a fast poll loop). One fetch on activate(), and whenever
 * the operator clicks Refresh, switches sub-view, or pages.
 *
 * Backed by services/orion-hub/scripts/reverie_routes.py
 * (/api/reverie/visual/recent, /api/reverie/visual/image/{sha256},
 * /api/reverie/text/recent).
 *
 * Visual cockpit layout (this file's real subject): a static pipeline
 * diagram (PIPELINE_STAGES below, one node per real function this chain
 * actually calls -- see services/orion-thought/app/visual_chain.py, the
 * ground truth this diagram is drawn from, not an idealized version of it),
 * then one detail card per run showing the exact prompt used, the image it
 * produced, the caption/description that came back, and this run's real
 * egress -- what happens to the output, including the honest disclosure
 * that nothing consumes it further today (design doc §8, Patch 3
 * territory). Real offset-based pagination, not a single fixed-limit fetch.
 */
(function () {
  let active = false;
  let subview = "visual"; // "visual" | "text"
  let loaded = { visual: false, text: false };
  const VISUAL_PAGE_SIZE = 9;
  let diagramRendered = false;
  // Cursor-based paging (review finding: OFFSET has no stable meaning
  // against a table that gets a new row every ~600s from the live worker --
  // a concurrent insert shifts every row's offset mid-session). cursorStack
  // holds the `before` value used to fetch each page already visited --
  // index 0 is always null (first/newest page) -- so "← Newer" replays an
  // already-known cursor instead of re-deriving one, and "Older →" only
  // ever needs the cursor the server just handed back (`next_before`).
  let cursorStack = [null];
  let pageIndex = 0;
  let visualHasMore = false;
  // Out-of-order fetch guard (review finding): a double Prev/Next click or a
  // Refresh mid-flight can let an older request's response resolve after a
  // newer one already rendered. Only the response matching the most recently
  // issued request is allowed to touch the DOM.
  let visualRequestSeq = 0;

  function el(id) {
    return document.getElementById(id);
  }

  function escapeHtml(s) {
    if (s === null || s === undefined) return "";
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString();
    } catch (e) {
      return iso;
    }
  }

  function setStatus(msg) {
    const s = el("reverieStatus");
    if (s) s.textContent = msg;
  }

  // --- Pipeline diagram ---------------------------------------------------
  //
  // One node per real call this chain makes, in call order. `file` is a
  // repo-relative path:function pointer so this diagram stays inspectable
  // evidence (CLAUDE.md §0A "if Orion says it reasoned... there must be
  // inspectable evidence") rather than a decorative illustration -- click a
  // node to see exactly which function produced that stage.

  const PIPELINE_STAGES = [
    {
      id: "input",
      title: "1 · Continuity + context inputs",
      desc:
        "The previous run's own caption (reverie_visual_chain.prior_description), Orion's own " +
        "newest accepted reverie question (context_text), a real quantified " +
        "self-study observation (self_study_text), a governed episode memory (memory_text), " +
        "how many consecutive runs have used continuity so far (continuity_streak), and which " +
        "context-seed's turn it is next (context_slot_rotation).",
      detail:
        'Fixed seed only when NONE of prior_description/context_text/self_study_text/memory_text ' +
        'exist (fresh install, no history yet): "a calm orion, soft abstract light, dreaming". ' +
        "Every later run reads all these from Postgres, concurrently.",
      file: "services/orion-thought/app/store.py :: load_latest_visual_chain_continuity_state, load_latest_reverie_question_context, load_latest_self_study_reflection, load_episode_memory_seed",
    },
    {
      id: "continuity-cap",
      title: "2 · Continuity cap check",
      desc:
        "After ORION_VISUAL_CHAIN_CONTINUITY_MAX_RUNS (default 3) consecutive runs carrying " +
        "continuity forward, THIS run forces continuity to drop from its own prompt.",
      detail:
        "Patch 4 (shipped 2026-08-27): live-caught the same day Juniper reported identical " +
        "\"Roman aqueduct\" imagery unbroken for 10+ runs -- a short context_text clause has " +
        "nowhere near the prompt weight of a long, concrete continuity description, so context-" +
        "seeding alone never actually redirected the diffusion model. This is a mechanical " +
        "guarantee instead of a prompt-reweighting guess: no off switch by design (0 resets " +
        "every run). A reset run still seeds from context_text when real narration exists.",
      file: "services/orion-thought/app/visual_chain.py :: resolve_visual_chain_continuity",
    },
    {
      id: "prompt",
      title: "3 · Context-seed rotation + prompt construction",
      desc:
        "ONE of the three context-seeds is picked (round-robin, whichever have real content), " +
        "then blended with the (possibly reset) continuity input into one prompt text -- " +
        "continuity keeps the image chain visually coherent frame-to-frame when allowed to " +
        "run, the selected context-seed keeps it grounded in what Orion is actually narrating, " +
        "observing, or remembering.",
      detail:
        "Patch 3 (shipped): a deliberately narrow first context-seed slice -- Orion's own " +
        "reverie question (since 2026-11-24), already surfaced by this tab's Questions sub-view (no new " +
        "privacy surface). Patch 5 (shipped): a second, richer context-seed from the self-study " +
        "analysis system's real quantified self-observation. Patch 6 (shipped): a third, from " +
        "the Recall system's memory_crystallizations table -- real shared-life content, " +
        "unfiltered by content (this route has no external audience beyond its one viewer, " +
        "who is also that content's original source). Patch 7 (shipped 2026-08-28, real bug): " +
        "concatenating all three into one prompt silently exceeded SDXL-turbo's 77-token text-" +
        "encoder budget (verified live: a real prompt hit 191 tokens; everything past 77 was " +
        "invisible to the model, including memory_text and the style suffix, no matter how " +
        "correct that content was). Now only ONE context-seed enters the prompt per run -- " +
        "round-robin among whichever currently have content -- so whichever wins actually gets " +
        "seen. Falls back to the fixed seed string only when both continuity and the selected " +
        "seed are empty.",
      file: "services/orion-thought/app/visual_chain.py :: select_context_slot, build_visual_prompt",
    },
    {
      id: "generate",
      title: "4 · Generate",
      desc: "POST {prompt} to orion-diffusion-host's /generate -- returns raw PNG bytes.",
      detail:
        "A non-2xx response (including diffusion-host's documented 429 busy-reject) or a network " +
        "failure ends the run here: terminal_reason=generation_failed, no image, no artifact row.",
      file: "services/orion-thought/app/visual_chain.py :: call_diffusion_generate",
    },
    {
      id: "store",
      title: "5 · Store + upload (parallel)",
      desc:
        "The same PNG bytes are content-addressed to local disk AND uploaded to " +
        "orion-percept-store (hash-verified both ways) at the same time.",
      detail:
        "A store failure is a real generation failure (nothing to persist). An upload failure only " +
        "degrades the next stage -- the image is still kept and gets an artifact row with no caption.",
      file: "services/orion-thought/app/visual_chain.py :: run_visual_chain_once",
    },
    {
      id: "observe",
      title: "6 · Observe (caption)",
      desc:
        "RPC to orion-vision-host's existing caption_frame task, over the shared bus request/reply " +
        "channel -- the same captioner used elsewhere in the system, not a dedicated model.",
      detail:
        "Best-effort: timeout, decode failure, ok=false, or an empty caption all return no caption " +
        "rather than raising or fabricating one. A failed observation still keeps the image.",
      file: "services/orion-thought/app/visual_chain.py :: request_caption",
    },
    {
      id: "persist",
      title: "7 · Persist",
      desc: "reverie_visual_chain (this run) and reverie_visual_artifact (the image) rows are written.",
      detail:
        "Only a real, non-empty caption advances continuity -- a failed observation carries the " +
        "*previous* run's prior_description forward unchanged instead of losing the thread. " +
        "continuity_streak/continuity_reset are recorded here too, on both this path and " +
        "generation_failed, so a failed run still records the correct streak for whichever run " +
        "next picks continuity back up.",
      file: "services/orion-thought/app/store.py :: persist_reverie_visual_chain / persist_reverie_visual_artifact",
    },
    {
      id: "loop",
      title: "↺ Loops back to 1",
      desc: "This run's caption becomes the next run's continuity input, ~600s later.",
      detail: "ORION_VISUAL_CHAIN_INTERVAL_SEC controls the cadence (default 600s).",
      file: "services/orion-thought/app/visual_chain.py :: run_visual_chain_worker",
    },
  ];

  const EGRESS_NODE = {
    id: "egress",
    title: "Egress",
    desc:
      "Nothing else consumes this today. No bus publish about the run, no downstream trigger. " +
      "Honest dead end, not a hidden one -- Patch 3 territory.",
    detail:
      "Design spec §8 non-goals. The image is real (stored + captioned) but the only thing reading " +
      "it back is this same loop's own next prompt, and this Hub tab.",
    file: "docs/superpowers/specs/2026-08-20-reverie-visual-chain-design.md",
  };

  function stageNodeHtml(stage, extraClass) {
    return `
      <button type="button" class="reverie-diagram-node text-left rounded-lg border border-gray-700 bg-gray-950/60 px-3 py-2 hover:border-indigo-500 transition-colors ${extraClass || ""}"
              data-stage="${stage.id}">
        <div class="text-[11px] font-semibold text-gray-200">${escapeHtml(stage.title)}</div>
        <div class="text-[11px] text-gray-500 mt-1 leading-snug">${escapeHtml(stage.desc)}</div>
      </button>`;
  }

  function renderPipelineDiagram() {
    const container = el("reverieVisualDiagram");
    if (!container) return;
    const arrow = `<div class="text-gray-600 text-lg leading-none px-1 select-none" aria-hidden="true">→</div>`;
    const chainNodes = PIPELINE_STAGES.map((s) => stageNodeHtml(s)).join(arrow);
    container.innerHTML = `
      <div class="rounded-xl border border-gray-800 bg-gray-950/30 p-3">
        <div class="text-xs text-gray-400 mb-2">
          Generate → store → observe → interpret, one real function call per stage. Click a node for the exact code it runs.
        </div>
        <div class="flex flex-wrap items-stretch gap-1">${chainNodes}</div>
        <div class="flex items-center gap-1 mt-2">
          <div class="text-gray-600 text-lg leading-none px-1 select-none" aria-hidden="true">⇥</div>
          ${stageNodeHtml(EGRESS_NODE, "border-amber-800/60")}
        </div>
        <div id="reverieDiagramDetail" class="text-xs text-gray-400 mt-3 min-h-[2.5rem] border-t border-gray-800 pt-2">
          Click any stage above for what it actually does and the exact function it runs.
        </div>
      </div>`;

    const detailBox = el("reverieDiagramDetail");
    container.querySelectorAll(".reverie-diagram-node").forEach((btn) => {
      btn.addEventListener("click", () => {
        const stage =
          PIPELINE_STAGES.find((s) => s.id === btn.dataset.stage) ||
          (EGRESS_NODE.id === btn.dataset.stage ? EGRESS_NODE : null);
        if (!stage || !detailBox) return;
        detailBox.innerHTML = `
          <div class="text-gray-200 font-semibold mb-1">${escapeHtml(stage.title)}</div>
          <div class="mb-1">${escapeHtml(stage.detail)}</div>
          <code class="text-gray-500">${escapeHtml(stage.file)}</code>`;
      });
    });
  }

  // --- Visual panel ---------------------------------------------------------

  function renderVisualChain(chain) {
    const artifact = (chain.artifacts && chain.artifacts[0]) || null;

    if (chain.error) {
      return `
        <div class="rounded-xl border border-red-900/60 bg-red-950/10 p-3 flex flex-col gap-2">
          <div class="text-xs text-red-400 font-semibold">Generation failed -- no image produced</div>
          <p class="text-xs text-gray-400">${escapeHtml(chain.error)}</p>
          ${chain.prompt ? `<p class="text-xs text-gray-500">attempted prompt: <span class="text-gray-400">${escapeHtml(chain.prompt)}</span></p>` : ""}
          <div class="flex justify-between items-center mt-1 text-[11px] text-gray-500">
            <span>${fmtTime(chain.created_at)}</span>
            <span class="px-2 py-0.5 rounded-full border border-red-800 text-red-400">${escapeHtml(chain.terminal_reason)}</span>
          </div>
        </div>`;
    }

    const img = artifact
      ? `<img src="${artifact.image_url}" loading="lazy" class="rounded-lg w-full object-cover" style="max-height: 280px;" alt="reverie image" />`
      : `<div class="text-xs text-gray-500 italic p-4">no image stored for this chain</div>`;
    const caption = artifact && artifact.description
      ? `<p class="text-sm text-gray-200 mt-2">“${escapeHtml(artifact.description)}”</p>`
      : `<p class="text-xs text-gray-500 italic mt-2">not captioned (re-observation failed or was rejected -- honest null, not fabricated)</p>`;
    // Patch 7: only ONE of these three ever actually reached the prompt
    // this run (chain.context_slot_used names which) -- the other two are
    // still shown (still real, still computed) but visually marked as
    // "not used this run" rather than implying all three shaped the image,
    // which the 77-token text-encoder budget makes impossible.
    const slotUsedBadge = (slotName) =>
      chain.context_slot_used === slotName
        ? `<span class="ml-1 text-[9px] uppercase tracking-wide text-emerald-500">used this run</span>`
        : chain.context_slot_used
          ? `<span class="ml-1 text-[9px] uppercase tracking-wide text-gray-600">not used this run</span>`
          : "";
    // Patch 8: the metacog interpretation step's own output for context_slot_used's raw text
    // this run -- the direct, visible answer to "how does this translate into fluffy cloud??".
    // Only ever rendered directly under the ONE slot block that was actually used this run
    // (review finding: an earlier version of this rendered it once, unconditionally, after
    // all three raw blocks -- two positions below the one it actually interprets whenever a
    // different slot wasn't this run's selection). Empty for the other two slots, and empty
    // for the used slot too when nothing was selected, interpretation is off, or the call
    // failed/timed out -- in which case the raw clause went into the prompt unchanged (Patch 7
    // behavior), and no block renders rather than implying a translation happened.
    const interpretedBlockFor = (slotName) =>
      chain.context_slot_used === slotName && chain.context_slot_interpreted
        ? `<div class="mt-1 rounded border border-emerald-900/50 bg-emerald-950/10 px-2 py-1.5">
             <div class="text-[10px] uppercase tracking-wide text-emerald-600">Interpreted as (what actually went into the image prompt)</div>
             <div class="text-xs text-gray-300 mt-0.5">${escapeHtml(chain.context_slot_interpreted)}</div>
           </div>`
        : "";
    const contextBlock = chain.context_text
      ? `<div class="mt-2 rounded border border-gray-800 bg-gray-950/40 px-2 py-1.5">
           <div class="text-[10px] uppercase tracking-wide text-gray-600">Context-seed (Orion's own reverie thought)${slotUsedBadge("context")}</div>
           <div class="text-xs text-gray-400 mt-0.5">${escapeHtml(chain.context_text)}</div>
         </div>${interpretedBlockFor("context")}`
      : "";
    const selfStudyBlock = chain.self_study_text
      ? `<div class="mt-2 rounded border border-gray-800 bg-gray-950/40 px-2 py-1.5">
           <div class="text-[10px] uppercase tracking-wide text-gray-600">Self-study observation (real quantified finding)${slotUsedBadge("self_study")}</div>
           <div class="text-xs text-gray-400 mt-0.5">${escapeHtml(chain.self_study_text)}</div>
         </div>${interpretedBlockFor("self_study")}`
      : "";
    const memoryLabel = chain.memory_source_kind === "episode_memory"
      ? "Memory (validated episode)"
      : "Memory (legacy shared-life crystallization)";
    const memoryBlock = chain.memory_text
      ? `<div class="mt-2 rounded border border-gray-800 bg-gray-950/40 px-2 py-1.5">
           <div class="text-[10px] uppercase tracking-wide text-gray-600">${memoryLabel}${slotUsedBadge("memory")}</div>
           <div class="text-xs text-gray-400 mt-0.5">${escapeHtml(chain.memory_text)}</div>
         </div>${interpretedBlockFor("memory")}`
      : "";
    const continuityLabel = chain.continuity_reset
      ? "Prompt used (continuity RESET this run -- seeded fresh from the selected context-seed above)"
      : `Prompt used (blends the prior caption with the selected context-seed above` +
        (typeof chain.continuity_streak === "number"
          ? `; continuity streak ${chain.continuity_streak}`
          : "") +
        `)`;
    const promptBlock = chain.prompt
      ? `<div class="mt-2 rounded border ${chain.continuity_reset ? "border-amber-800/60" : "border-gray-800"} bg-gray-950/40 px-2 py-1.5">
           <div class="text-[10px] uppercase tracking-wide ${chain.continuity_reset ? "text-amber-600" : "text-gray-600"}">${escapeHtml(continuityLabel)}</div>
           <div class="text-xs text-gray-400 mt-0.5">${escapeHtml(chain.prompt)}</div>
         </div>`
      : "";
    const egressLine = artifact && artifact.description
      ? `stored on disk + orion-percept-store, captioned via orion-vision-host, this caption becomes the <em>next</em> run's prompt input. Nothing else reads it today.`
      : artifact
        ? `stored on disk + orion-percept-store; captioning failed so the previous run's caption carries forward instead. Nothing else reads this image today.`
        : `no image was produced this run.`;

    return `
      <div class="rounded-xl border border-gray-800 bg-gray-950/40 p-3 flex flex-col gap-1">
        ${img}
        ${caption}
        ${contextBlock}
        ${selfStudyBlock}
        ${memoryBlock}
        ${promptBlock}
        <div class="text-[11px] text-gray-600 mt-1">egress: ${egressLine}</div>
        <div class="flex justify-between items-center mt-2 text-[11px] text-gray-500">
          <span>${fmtTime(chain.created_at)}</span>
          <span class="px-2 py-0.5 rounded-full border border-gray-700">${escapeHtml(chain.terminal_reason)}</span>
        </div>
      </div>`;
  }

  function renderVisualPager() {
    const pager = el("reverieVisualPager");
    if (!pager) return;
    const hasPrev = pageIndex > 0;
    const hasNext = visualHasMore;
    pager.innerHTML = `
      <span>Page ${pageIndex + 1}</span>
      <span class="flex gap-2">
        <button type="button" id="reveriePagerPrev" class="px-2 py-1 rounded border border-gray-700 ${hasPrev ? "hover:bg-gray-800 text-gray-300" : "opacity-40 cursor-not-allowed text-gray-600"}" ${hasPrev ? "" : "disabled"}>← Newer</button>
        <button type="button" id="reveriePagerNext" class="px-2 py-1 rounded border border-gray-700 ${hasNext ? "hover:bg-gray-800 text-gray-300" : "opacity-40 cursor-not-allowed text-gray-600"}" ${hasNext ? "" : "disabled"}>Older →</button>
      </span>`;
    const prevBtn = el("reveriePagerPrev");
    const nextBtn = el("reveriePagerNext");
    if (prevBtn && hasPrev) {
      prevBtn.addEventListener("click", () => {
        pageIndex = Math.max(0, pageIndex - 1);
        loadVisual();
      });
    }
    if (nextBtn && hasNext) {
      nextBtn.addEventListener("click", () => {
        // Only ever pages forward into a cursor the server itself just
        // handed back in the current page's response (pushed in loadVisual
        // below) -- never derived/guessed client-side.
        pageIndex = pageIndex + 1;
        loadVisual();
      });
    }
  }

  async function loadVisual() {
    const container = el("reverieVisualGrid");
    if (!container) return;
    if (!diagramRendered) {
      renderPipelineDiagram();
      diagramRendered = true;
    }
    setStatus("Loading visual reverie chain…");
    const seq = ++visualRequestSeq;
    const before = cursorStack[pageIndex];
    try {
      const url = before
        ? `/api/reverie/visual/recent?limit=${VISUAL_PAGE_SIZE}&before=${encodeURIComponent(before)}`
        : `/api/reverie/visual/recent?limit=${VISUAL_PAGE_SIZE}`;
      const resp = await fetch(url);
      const data = await resp.json();
      if (seq !== visualRequestSeq) return; // a newer request already won -- discard this stale response
      if (!data.ok) throw new Error("bad response");
      if (!data.chains.length) {
        container.innerHTML = pageIndex === 0
          ? `<div class="text-sm text-gray-500 italic p-4">No visual reverie chains yet -- ORION_VISUAL_CHAIN_ENABLED may be off, or none have run.</div>`
          : `<div class="text-sm text-gray-500 italic p-4">No more runs on this page.</div>`;
      } else {
        container.innerHTML = data.chains.map(renderVisualChain).join("");
      }
      visualHasMore = !!data.has_more;
      if (data.next_before && cursorStack[pageIndex + 1] === undefined) {
        cursorStack[pageIndex + 1] = data.next_before;
      }
      renderVisualPager();
      loaded.visual = true;
      setStatus(`Loaded ${data.chains.length} visual chain(s) (page ${pageIndex + 1}).`);
    } catch (e) {
      if (seq !== visualRequestSeq) return;
      setStatus("Failed to load visual reverie chain: " + e.message);
    }
  }

  // --- Questions panel (reveries that ask; the old text chain is retired) ---

  function renderQuestion(q) {
    let body;
    if (q.state === "asked") {
      body = `<p class="text-sm text-gray-100">${escapeHtml(q.question)}</p>` +
        (q.why ? `<p class="text-[11px] text-gray-400">why: ${escapeHtml(q.why)}</p>` : "");
    } else if (q.state === "refused") {
      body = `<p class="text-sm text-gray-500 line-through">${escapeHtml(q.question || "")}</p>` +
        `<p class="text-[11px] text-red-400">refused by code: ${escapeHtml(q.refused_reason)}${q.refused_detail ? " (" + escapeHtml(q.refused_detail) + ")" : ""}</p>`;
    } else {
      body = `<p class="text-sm text-gray-400 italic">no question: ${escapeHtml(q.none_reason || "")}</p>`;
    }
    const routed = String(q.routed_to || "none").startsWith("focus:")
      ? `<span class="px-2 py-0.5 rounded-full border border-emerald-700 text-emerald-400 text-[11px]">sent to curiosity</span>`
      : q.offer_status === "waiting"
        ? `<span class="px-2 py-0.5 rounded-full border border-amber-700 text-amber-400 text-[11px]" title="${escapeHtml(q.route_note || "")}">${escapeHtml(q.routed_words || "waiting to be offered again")}</span>`
        : `<span class="px-2 py-0.5 rounded-full border border-gray-700 text-gray-500 text-[11px]">${escapeHtml(q.route_note || "not sent")}</span>`;
    return `
      <div class="rounded-xl border border-gray-800 bg-gray-950/40 p-3 flex flex-col gap-2">
        <div class="flex justify-between items-center text-[11px] text-gray-500">
          <span>${fmtTime(q.created_at)} · from <span class="text-gray-400">${escapeHtml(q.seed_kind)}</span></span>
          ${routed}
        </div>
        ${body}
        <details class="text-[11px] text-gray-500"><summary>material</summary>
          <p class="whitespace-pre-wrap">${escapeHtml(q.seed_material)}</p>
          <p>${(q.seed_refs || []).map(escapeHtml).join(", ")}</p>
        </details>
      </div>`;
  }

  async function loadText() {
    const container = el("reverieTextGrid");
    if (!container) return;
    setStatus("Loading reverie questions…");
    try {
      const resp = await fetch("/api/reverie/questions/recent?limit=30");
      const data = await resp.json();
      if (!data.ok) throw new Error("bad response");
      if (!data.questions.length) {
        container.innerHTML = `<div class="text-sm text-gray-500 italic p-4">No reverie questions yet. A reverie runs only in a quiet stretch.</div>`;
      } else {
        container.innerHTML = data.questions.map(renderQuestion).join("");
      }
      loaded.text = true;
      setStatus(`Loaded ${data.questions.length} reverie question(s).`);
    } catch (e) {
      setStatus("Failed to load reverie questions: " + e.message);
    }
  }

  // --- Sub-view switching ---------------------------------------------------

  function showSubview(name) {
    subview = name;
    const visualPanel = el("reverieVisualPanel");
    const textPanel = el("reverieTextPanel");
    const visualBtn = el("reverieSubtabVisual");
    const textBtn = el("reverieSubtabText");
    if (visualPanel) visualPanel.classList.toggle("hidden", subview !== "visual");
    if (textPanel) textPanel.classList.toggle("hidden", subview !== "text");
    if (visualBtn) visualBtn.classList.toggle("bg-gray-700", subview === "visual");
    if (textBtn) textBtn.classList.toggle("bg-gray-700", subview === "text");
    if (subview === "visual" && !loaded.visual) loadVisual();
    if (subview === "text" && !loaded.text) loadText();
  }

  function refresh() {
    if (subview === "visual") {
      cursorStack = [null];
      pageIndex = 0;
      loaded.visual = false;
      loadVisual();
    } else {
      loaded.text = false;
      loadText();
    }
  }

  let wired = false;

  function wireOnce() {
    // Idempotency guard (review finding): activate() also calls this, and a
    // tab can be activated many times in one session -- without the guard,
    // click listeners accumulate unboundedly and a single click fires the
    // handler once per prior activation.
    if (wired) return;
    wired = true;
    const visualBtn = el("reverieSubtabVisual");
    const textBtn = el("reverieSubtabText");
    const refreshBtn = el("reverieRefreshBtn");
    if (visualBtn) visualBtn.addEventListener("click", () => showSubview("visual"));
    if (textBtn) textBtn.addEventListener("click", () => showSubview("text"));
    if (refreshBtn) refreshBtn.addEventListener("click", refresh);
  }

  function activate() {
    active = true;
    wireOnce();
    if (subview === "visual" && !loaded.visual) loadVisual();
    if (subview === "text" && !loaded.text) loadText();
  }

  function deactivate() {
    active = false;
    // Rendered DOM stays in place -- same contract as Attention Organ.
  }

  document.addEventListener("DOMContentLoaded", wireOnce);

  window.OrionReverie = { activate, deactivate, refresh };
})();
