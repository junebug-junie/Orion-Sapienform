/* Claude universe: pure helpers (layout, search, docking bundle). No DOM, no three.js.
 * Tested by universe-core.test.js with node:test. Loaded in the browser as window.UniverseCore. */
(function (root) {
  'use strict';

  // FNV-1a, 32 bit. The same id always lands in the same place between rebuilds.
  function hash32(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }
  function unit(str) { return hash32(str) / 4294967296; }

  const ORBIT = { worktree: 9, pr: 13, spec: 16, issue: 19, tangent: 23 };
  const KINDS = ['worktree', 'pr', 'spec', 'issue', 'tangent'];
  // A sub-idea orbits its parent tangent this close. Three or more sessions on one tangent draw it larger.
  const SUB_ORBIT = 2.4;
  const BIG_TANGENT_PARKED = 3;

  function ageFraction(iso, nowMs, windowDays) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return 1;
    const span = Math.max(1, windowDays) * 86400000;
    return Math.min(1, Math.max(0, (nowMs - t) / span));
  }

  // Galaxy centre. Direction comes from the id; distance from Prime grows with
  // how long ago the galaxy was last active, so stale work drifts outward.
  function galaxyCenter(galaxy, nowMs, windowDays) {
    const theta = 2 * Math.PI * unit(galaxy.id + ':t');
    const phi = Math.acos(2 * unit(galaxy.id + ':p') - 1);
    const r = 60 + 240 * ageFraction(galaxy.last_at, nowMs, windowDays);
    const sky = [r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi) * 0.55, r * Math.sin(phi) * Math.sin(theta)];
    const board = [r * Math.cos(theta), 0, r * Math.sin(theta)];
    return { sky, board, r };
  }

  function layout(snap, nowMs) {
    const windowDays = snap.window_days || 14;
    const nodes = [];
    const edges = [];
    const byId = new Map();
    const add = (n) => { nodes.push(n); byId.set(n.id, n); return n; };
    const sessionGalaxy = new Map();

    add({ id: 'prime', kind: 'prime', label: 'Claude Prime', center: { sky: [0, 0, 0], board: [0, 0, 0] }, orbit: null, data: { ...(snap.prime || {}), repo: snap.repo || null } });

    for (const g of snap.galaxies || []) {
      const c = galaxyCenter(g, nowMs, windowDays);
      add({ id: g.id, kind: 'galaxy', label: g.label, center: c, orbit: null, data: g });
      edges.push({ a: 'prime', b: g.id, kind: 'prime' });
      const n = g.sessions.length;
      g.sessions.forEach((sid, i) => {
        sessionGalaxy.set(sid, g.id);
        const sess = (snap.sessions || []).find((s) => s.id === sid) || { id: sid };
        add({
          id: 'session:' + sid, kind: 'session', galaxy: g.id, label: sess.display_title || sess.title || sid.slice(0, 8), data: sess,
          center: c, orbit: n === 1 ? null : { radius: 3.5, angle0: (2 * Math.PI * i) / n, incl: 0, speed: 0.05 },
        });
        if (i > 0) edges.push({ a: 'session:' + g.sessions[i - 1], b: 'session:' + sid, kind: 'lineage' });
      });
    }

    // Sub-ideas go last, so their parent tangent is already placed.
    const bodies = snap.bodies || [];
    // A sub-idea of a sub-idea waits until its own parent is placed. A sub-idea whose parent
    // is not drawn orbits its own galaxy like any tangent.
    const isSub = (b) => b.kind === 'tangent' && b.parent && bodies.some((p) => p.id === b.parent);
    let subs = bodies.filter(isSub);
    const order = bodies.filter((x) => !isSub(x));
    const placed = new Set(order.map((x) => x.id));
    while (subs.length) {
      const ready = subs.filter((s) => placed.has(s.parent));
      if (!ready.length) { order.push(...subs); break; }
      for (const s of ready) { order.push(s); placed.add(s.id); }
      subs = subs.filter((s) => !ready.includes(s));
    }
    for (const b of order) {
      const parent = b.kind === 'tangent' && b.parent ? byId.get(b.parent) : null;
      if (parent) {
        // A sub-idea: a small body orbiting its parent tangent, wherever the parent is.
        add({
          id: b.id, kind: b.kind, galaxy: parent.galaxy, label: b.title || b.id, data: b, center: parent.center, anchor: parent.id, sub: true,
          orbit: { radius: SUB_ORBIT, angle0: 2 * Math.PI * unit(b.id), incl: (unit(b.id + ':i') - 0.5) * 0.9, speed: 0.25 },
        });
        edges.push({ a: parent.id, b: b.id, kind: 'subidea' });
        continue;
      }
      const threads = b.kind === 'tangent' ? tangentGalaxies(b, sessionGalaxy, byId) : null;
      const home = homeGalaxy(b, sessionGalaxy, byId) || (threads && threads.length ? byId.get(threads[0]) : null);
      if (!home) continue;
      const h = unit(b.id);
      const node = add({
        id: b.id, kind: b.kind, galaxy: home.id, label: b.title || b.id, data: b, center: home.center,
        orbit: { radius: ORBIT[b.kind] || 20, angle0: 2 * Math.PI * h, incl: (unit(b.id + ':i') - 0.5) * 0.9, speed: 0.02 + 0.06 * unit(b.id + ':s') },
      });
      if (b.kind === 'tangent') {
        node.big = (b.parked_by || []).length >= BIG_TANGENT_PARKED;
        // One amber thread to every galaxy that parked it (agreement shows as several threads).
        for (const g of threads) edges.push({ a: g, b: b.id, kind: 'tangent' });
        continue;
      }
      for (const s of b.sessions || []) {
        const g = sessionGalaxy.get(s);
        edges.push({ a: 'session:' + s, b: b.id, kind: g === home.id ? 'orbit' : 'shared' });
      }
    }

    for (const o of snap.overlaps || []) {
      if (byId.has('session:' + o.a) && byId.has('session:' + o.b)) {
        edges.push({ a: 'session:' + o.a, b: 'session:' + o.b, kind: 'overlap', score: o.score, shared: o.shared_count, files: o.shared_files });
      }
    }
    return { nodes, edges, byId };
  }

  // A body shared by several galaxies orbits the one with the most of its sessions;
  // ties go to the most recently active galaxy, then to the id, so the answer is stable.
  function homeGalaxy(body, sessionGalaxy, byId) {
    const counts = new Map();
    for (const s of body.sessions || []) {
      const g = sessionGalaxy.get(s);
      if (g) counts.set(g, (counts.get(g) || 0) + 1);
    }
    if (!counts.size) return null;
    const ranked = [...counts.entries()].sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      const ta = (byId.get(a[0]).data.last_at || ''), tb = (byId.get(b[0]).data.last_at || '');
      if (ta !== tb) return ta < tb ? 1 : -1;
      return a[0] < b[0] ? -1 : 1;
    });
    return byId.get(ranked[0][0]);
  }

  // The galaxies whose sessions parked a tangent, each once, in parked_by order. body.galaxies
  // (from the snapshot) adds the galaxy of a parker outside the window whose lineage is still
  // on the map, such as a predecessor whose successor took over.
  function tangentGalaxies(body, sessionGalaxy, byId) {
    const out = [];
    for (const s of body.parked_by || body.sessions || []) {
      const g = sessionGalaxy.get(s);
      if (g && !out.includes(g)) out.push(g);
    }
    for (const g of body.galaxies || []) {
      if ((!byId || byId.has(g)) && !out.includes(g)) out.push(g);
    }
    return out;
  }

  // What the tangent panel shows: who parked it (and in which galaxy), its sub-ideas, and the
  // one command that takes it off the map.
  function tangentInfo(model, id) {
    const n = model.byId.get(id);
    if (!n || n.kind !== 'tangent') return null;
    const d = n.data || {};
    const parkedBy = (d.parked_by || []).map((s) => {
      const sn = model.byId.get('session:' + s);
      return { session: s, label: sn ? sn.label : null, galaxy: sn ? sn.galaxy : null };
    });
    const subs = (d.children || []).filter((c) => model.byId.has(c));
    const tid = d.tangent_id || String(id).replace(/^tangent:/, '');
    return {
      id: tid, title: d.title || '', parkedBy, subs, parent: d.parent && model.byId.has(d.parent) ? d.parent : null,
      sources: d.sources || [], big: !!n.big,
      resolve: d.resolve || ('scripts/universe tangent resolve ' + tid + ' --built <PR> | --filed <issue> | --killed "<reason>"'),
    };
  }

  // Docked ids that no longer exist after a refresh are dropped, not crashed on.
  function pruneDocked(model, ids) {
    return (ids || []).filter((id) => model.byId.has(id));
  }

  // Only GitHub links become clickable; anything else is shown as text.
  // "2 shared files, Jaccard 0.20": the number behind a red thread's brightness.
  function overlapLabel(e) {
    const n = e.shared ?? (e.files || []).length;
    const j = typeof e.score === 'number' ? e.score.toFixed(2) : '?';
    return n + ' shared file' + (n === 1 ? '' : 's') + ', Jaccard ' + j;
  }

  // One sentence on whether red threads are more common than chance in THIS snapshot,
  // from snapshot.overlap_baseline (files dealt out again at random between sessions).
  // A level counts as "more than chance" when at most 5% of shuffled deals reach it.
  function baselineText(b) {
    if (!b) return 'No chance floor computed: not in this snapshot (an older server built it). Treat these overlaps as unchecked.';
    if (b.status !== 'ok') return 'No chance floor computed (' + (b.reason || b.status) + '; issue #4675), so these overlaps are not checked against chance: one shared file can be a coincidence.';
    // Only "more than chance" is a verdict. Pair counts can miss overlap that clusters on a few
    // pairs (issue #4811), so a count at or under the shuffled mean is shown as numbers with
    // that caveat, never as "no more than chance".
    let hidden = false;
    const parts = [1, 2].map((m) => {
      const x = b['shared_ge_' + m];
      if (!x) return null;
      const p = '(' + (x.p_shuffled_ge_seen === 0 ? 'p < ' + (1 / b.trials) : 'p ' + x.p_shuffled_ge_seen) + ')';
      const head = 'pairs sharing ' + m + (m === 1 ? '+ file: ' : '+ files: ') + x.seen + ' seen, ' + x.shuffled_mean + ' by chance';
      if (x.p_shuffled_ge_seen <= 0.05) return head + ', more than chance ' + p;
      if (x.seen <= x.shuffled_mean) { hidden = true; return head + ' ' + p; }
      return head + ', not clearly more than chance ' + p;
    }).filter(Boolean);
    const how = b.method === 'deal' ? 'files dealt out again' : b.method === 'hypergeometric' ? 'every trial drawn per pair (hypergeometric), which reads chance as lower'
      : b.method ? b.method + ', ' + (b.trials_hypergeometric || 0) + ' of them drawn per pair' : null;
    const caveat = hidden ? ' Pair counts can hide overlap that clusters on a few pairs (issue #4811), so this does not show the threads are chance.' : '';
    return 'In this snapshot, ' + parts.join('; ') + '. Shuffled ' + b.trials + ' times' + (how ? ' (method: ' + how + ')' : '') + '.' + caveat;
  }

  function safeUrl(url) {
    return typeof url === 'string' && url.startsWith('https://github.com/') ? url : null;
  }

  // Live state from /live.json, keyed by session id. Reports ids the map does not know yet,
  // so the page can rebuild the snapshot when a new session starts.
  function mergeLive(model, live) {
    const bySession = new Map();
    const unknown = [];
    for (const s of (live && live.sessions) || []) {
      bySession.set(s.session_id, s);
      if (s.kind === 'interactive' && !model.byId.has('session:' + s.session_id)) unknown.push(s.session_id);
    }
    return { bySession, unknown };
  }

  // Position at time t (seconds) for a blend m between sky (0) and board (1).
  // byId (optional): a sub-idea (node.anchor) orbits its parent's current position.
  function positionAt(node, t, m, byId) {
    const parent = node.anchor && byId ? byId.get(node.anchor) : null;
    let c;
    if (parent) c = positionAt(parent, t, m, byId);
    else {
      const c0 = node.center.sky, c1 = node.center.board;
      c = [c0[0] + (c1[0] - c0[0]) * m, c0[1] + (c1[1] - c0[1]) * m, c0[2] + (c1[2] - c0[2]) * m];
    }
    if (!node.orbit) return c;
    const o = node.orbit;
    const a = o.angle0 + o.speed * t;
    const incl = o.incl * (1 - m);
    const x = o.radius * Math.cos(a);
    const z = o.radius * Math.sin(a);
    return [c[0] + x, c[1] + z * Math.sin(incl), c[2] + z * Math.cos(incl)];
  }

  function nodeText(node) {
    const d = node.data || {};
    const parts = [node.label, d.title, d.last_prompt, d.workstream, d.branch, d.path, d.name, d.state,
      d.number != null ? '#' + d.number : '', ...(d.labels || []), ...(d.files || []), d.id, d.tangent_id];
    return parts.filter(Boolean).join(' ').toLowerCase();
  }

  // Every token must appear. Returns matched node ids, matches per galaxy, and the
  // bodies that tie two or more galaxies together (where work overlaps).
  // live (optional): /live.json. A running session also matches its tmux name
  // (cc-main-9f40) and its Claude name, which are not in the snapshot.
  function search(model, query, live) {
    const tokens = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
    const liveText = new Map();
    for (const s of (live && live.sessions) || []) {
      liveText.set('session:' + s.session_id, [s.name, s.open && s.open.tmux].filter(Boolean).join(' ').toLowerCase());
    }
    const matched = new Set();
    const perGalaxy = new Map();
    if (!tokens.length) return { tokens, matched, perGalaxy, overlaps: [] };
    for (const n of model.nodes) {
      if (n.kind === 'prime') continue;
      const text = nodeText(n) + ' ' + (liveText.get(n.id) || '');
      if (tokens.every((t) => text.includes(t))) {
        matched.add(n.id);
        const g = n.kind === 'galaxy' ? n.id : n.galaxy;
        if (g) perGalaxy.set(g, (perGalaxy.get(g) || 0) + 1);
      }
    }
    const overlaps = [];
    for (const id of matched) {
      const n = model.byId.get(id);
      if (!n || !n.data || !Array.isArray(n.data.sessions) || n.kind === 'galaxy') continue;
      const galaxies = new Set(n.data.sessions.map((s) => (model.byId.get('session:' + s) || {}).galaxy).filter(Boolean));
      if (galaxies.size >= 2) overlaps.push({ id, galaxies: [...galaxies].sort() });
    }
    return { tokens, matched, perGalaxy, overlaps };
  }

  // What you paste into a Claude session after docking: ids and pointers, not content.
  function contextBundle(model, dockedIds) {
    const lines = ['# Docked context (Claude universe)', ''];
    for (const id of dockedIds) {
      const n = model.byId.get(id);
      if (!n) continue;
      const d = n.data || {};
      if (n.kind === 'session') {
        lines.push('- Session ' + d.id + ' (' + (d.workstream || '?') + '): ' + (d.title || ''));
        lines.push('  - transcript: ' + d.transcript_path);
        if (d.prs && d.prs.length) lines.push('  - PRs: ' + d.prs.map((p) => '#' + p).join(', '));
        if (d.issues_filed && d.issues_filed.length) lines.push('  - issues filed: ' + d.issues_filed.map((p) => '#' + p).join(', '));
        if (d.specs && d.specs.length) lines.push('  - specs: ' + d.specs.join(', '));
      } else if (n.kind === 'galaxy') {
        lines.push('- Galaxy ' + n.label + ': sessions ' + (d.sessions || []).join(', '));
      } else if (n.kind === 'pr' || n.kind === 'issue') {
        lines.push('- ' + (n.kind === 'pr' ? 'PR' : 'Issue') + ' #' + d.number + ' [' + (d.state || 'state unknown') + '] ' + (d.title || '') + ' ' + (d.url || ''));
      } else if (n.kind === 'spec') {
        lines.push('- Spec ' + d.path);
      } else if (n.kind === 'worktree') {
        lines.push('- Worktree ' + (d.path || '../Orion-Sapienform-' + d.name) + (d.branch ? ' on ' + d.branch : ' (removed or unknown branch)'));
      } else if (n.kind === 'tangent') {
        lines.push('- Tangent ' + (d.tangent_id || n.id) + (d.parent ? ' (sub-idea of ' + String(d.parent).replace(/^tangent:/, '') + ')' : '') + ': ' + (d.title || '') +
          ' (parked by ' + ((d.parked_by || []).join(', ') || 'unknown') + ')');
        for (const s of d.sources || []) lines.push('  - transcript: ' + s);
      } else if (n.kind === 'prime') {
        const r = d.repo || {};
        lines.push('- Repo (GitHub, fetched ' + (r.fetched_at || 'time unknown') + '; not Prime\'s work): ' + (r.open_issues ?? '?') + ' open issues, ' + (r.needs_juniper ?? '?') + ' need Juniper, ' + (r.open_prs ?? '?') + ' open PRs');
      }
    }
    return lines.join('\n') + '\n';
  }

  function ago(iso, nowMs) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return 'unknown';
    const m = Math.round((nowMs - t) / 60000);
    if (m < 60) return m + ' min ago';
    if (m < 48 * 60) return Math.round(m / 60) + ' h ago';
    return Math.round(m / 1440) + ' d ago';
  }

  const api = { mergeLive, hash32, ageFraction, galaxyCenter, layout, homeGalaxy, tangentGalaxies, tangentInfo, pruneDocked, safeUrl, overlapLabel, baselineText, positionAt, search, contextBundle, ago, KINDS, ORBIT, SUB_ORBIT, BIG_TANGENT_PARKED };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.UniverseCore = api;
})(typeof self !== 'undefined' ? self : this);
