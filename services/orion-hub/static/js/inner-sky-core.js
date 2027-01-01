(function (global) {
  // Pure logic for the Inner Sky page (static/inner-sky.html). No DOM, no WebGL: tested by inner-sky-core.test.js.

  // Insert into an array kept sorted by key(item); equal keys keep arrival order. Returns the index used.
  function insertSorted(arr, item, key) {
    var k = key(item), lo = 0, hi = arr.length;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (key(arr[mid]) <= k) lo = mid + 1; else hi = mid;
    }
    arr.splice(lo, 0, item);
    return lo;
  }

  // Message rates from two readings of cumulative counts. prev: {key: {n, t}} from the last call (or null).
  // A key seen for the first time, or whose count went down (the counter was reset), has no rate yet:
  // it is left out, never guessed.
  function countRates(prev, items, keyOf, now) {
    var next = {}, rates = {};
    for (var i = 0; i < items.length; i++) {
      var it = items[i], key = keyOf(it), p = prev ? prev[key] : null;
      next[key] = { n: it.n, t: now };
      if (p && now > p.t && it.n >= p.n) rates[key] = (it.n - p.n) / (now - p.t);
    }
    return { rates: rates, next: next };
  }

  // How many new messages each key carried since the last reading (same rules as countRates: a first
  // reading or a reset counter gives nothing, never a guess). Used to draw one light per real message.
  function countDeltas(prev, items, keyOf) {
    var next = {}, deltas = {};
    for (var i = 0; i < items.length; i++) {
      var it = items[i], key = keyOf(it), p = prev ? prev[key] : null;
      next[key] = { n: it.n };
      if (p && it.n >= p.n) deltas[key] = it.n - p.n;
    }
    return { deltas: deltas, next: next };
  }

  // Events per bin over [t0, t1). Events outside the range are not counted.
  function binCounts(events, t0, t1, nBins) {
    var bins = new Array(nBins).fill(0), span = (t1 - t0) / nBins;
    for (var i = 0; i < events.length; i++) {
      var b = Math.floor((events[i].t - t0) / span);
      if (b >= 0 && b < nBins) bins[b]++;
    }
    return bins;
  }

  // A service is live when it published within `liveSec` of the server's own clock.
  function isLive(service, serverNow, liveSec) {
    return service.last != null && serverNow - service.last < liveSec;
  }

  // The bus always talks: when no service has a newer time than this, the graph's recorder stopped, not the services.
  // Returns the newest stored time when the graph is stale, else null. Same rule as GRAPH_STALE_SEC in resolve.py.
  function graphStaleSince(services, serverNow, staleSec) {
    var newest = null;
    (services || []).forEach(function (s) { if (s.last != null && (newest === null || s.last > newest)) newest = s.last; });
    return newest !== null && serverNow - newest > staleSec ? newest : null;
  }

  // ---------------------------------------------------------------- pocket (one browser's scratch tray)
  // Items are {ref, title, at, severity, pinned_at}; times are epoch seconds. Only refs and titles are kept:
  // the dossier is fetched fresh whenever an item is used. Lists are kept oldest-pinned first.
  var POCKET_KEY = 'orion.sky.pocket.v1', POCKET_MAX = 12, POCKET_TTL_SEC = 24 * 3600;
  var SEVERITIES = { red: 1, amber: 1, normal: 1, unknown: 1 };

  function pocketClean(item) {
    if (!item || typeof item.ref !== 'string' || !item.ref) return null;
    return {
      ref: item.ref,
      title: typeof item.title === 'string' && item.title ? item.title : item.ref,
      at: typeof item.at === 'number' ? item.at : null,
      severity: SEVERITIES[item.severity] ? item.severity : 'unknown',
      pinned_at: typeof item.pinned_at === 'number' ? item.pinned_at : 0,
    };
  }
  // Drop items pinned more than 24 h ago (and anything malformed).
  function pocketPrune(items, now) {
    var out = [];
    for (var i = 0; i < (items || []).length; i++) {
      var it = pocketClean(items[i]);
      if (it && now - it.pinned_at < POCKET_TTL_SEC) out.push(it);
    }
    return out;
  }
  // Pin an item now. The same ref pinned again moves to the newest end (no duplicates); past 12 the
  // oldest-pinned items drop out.
  function pocketAdd(items, item, now) {
    var it = pocketClean(item);
    var kept = pocketPrune(items, now);
    if (!it) return kept;
    it.pinned_at = now;
    kept = kept.filter(function (x) { return x.ref !== it.ref; });
    kept.push(it);
    kept.sort(function (a, b) { return a.pinned_at - b.pinned_at; });
    return kept.slice(Math.max(0, kept.length - POCKET_MAX));
  }
  function pocketRemove(items, ref) {
    return (items || []).filter(function (x) { return x && x.ref !== ref; });
  }
  function pocketSerialize(items) { return JSON.stringify(items || []); }
  // Read what localStorage held; anything unreadable is an empty pocket, and old items are pruned.
  function pocketParse(text, now) {
    var raw;
    try { raw = JSON.parse(text || '[]'); } catch (_e) { return []; }
    if (!Array.isArray(raw)) return [];
    var kept = pocketPrune(raw, now);
    kept.sort(function (a, b) { return a.pinned_at - b.pinned_at; });
    return kept.slice(Math.max(0, kept.length - POCKET_MAX));
  }

  // ---------------------------------------------------------------- "> sky:" chat block
  function pad2(n) { return (n < 10 ? '0' : '') + n; }
  function defaultTime(t) { return new Date(t * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }); }
  function defaultDate(t) { var d = new Date(t * 1000); return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()); }
  function oneLine(s) { return String(s == null ? '' : s).replace(/\s*\n\s*/g, ' ').trim(); }

  // The text Ask Orion puts in the chat box for one dossier (spec section 6). It is a snapshot, so the
  // first line carries the date it was read. opts.time / opts.date format epoch seconds (local by default).
  // The page colours a thing from its last poll; the card reads it fresh. When the trouble has passed in between,
  // this says why it was drawn that way. null = nothing to add (not drawn as trouble, or the card explains it).
  function drawnWhy(drawn, severity, time) {
    if (!drawn || severity === 'red' || severity === 'amber') return null;
    if (drawn.kind === 'link') {
      return 'Drawn amber: the hop at ' + time(drawn.last) + ' was slow for this link: ' + Number(drawn.z).toFixed(1) + ' times its normal spread above its average.'
        + ' The newest hop is no longer slow.';
    }
    if (drawn.kind === 'organ') return 'Its last problem on the page was at ' + time(drawn.last) + ': ' + drawn.label;
    return 'Drawn red: it had gone an hour without a message.';
  }
  function formatSkyBlock(d, opts) {
    var o = opts || {}, fmtTime = o.time || defaultTime, fmtDate = o.date || defaultDate;
    var st = d.status || {}, sev = st.severity || 'unknown';
    var head = ['> sky: ' + d.ref];
    if (typeof d.at === 'number') head.push(fmtTime(d.at));
    head.push(sev + (st.rule ? ' (' + oneLine(st.rule) + ')' : ''));
    if (typeof d.read_at === 'number') head.push('read ' + fmtDate(d.read_at));
    var lines = [head.join(' · ')];
    var plain = String(d.plain || '').trim();
    if (plain) lines.push('> ' + plain.replace(/\n/g, '\n> '));
    var trail = (d.trail || []).map(function (h) { return oneLine(h && h.label); }).filter(Boolean).slice(0, 3);
    var gaps = (d.gaps || []).map(oneLine).filter(Boolean);
    if (trail.length) lines.push('> Trail: ' + trail.join(' · '));
    // A Hub-only part (a row Orion's role cannot read) always says so, so Orion knows dig sky will not show it.
    var shown = trail.length ? gaps.filter(function (g) { return g.indexOf('hub-only:') === 0; }) : gaps;
    if (shown.length) lines.push('> Gaps: ' + shown.join(' · '));
    lines.push('> Open further: ' + (d.dig || 'dig sky ' + d.ref));
    return lines.join('\n');
  }

  // ---------------------------------------------------------------- 2D hit tests (screen space)
  // Distance from p to the segment a-b, and the nearest point on it (t in [0, 1] along a->b).
  function segmentDistance(p, a, b) {
    var dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
    var t = len2 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    var x = a.x + t * dx, y = a.y + t * dy;
    return { d: Math.hypot(p.x - x, p.y - y), t: t, x: x, y: y };
  }
  // Shortest distance from p to a polyline (a bus link is drawn as a curve of short segments).
  function polylineDistance(p, pts) {
    var best = Infinity;
    for (var i = 0; i + 1 < (pts || []).length; i++) best = Math.min(best, segmentDistance(p, pts[i], pts[i + 1]).d);
    if (pts && pts.length === 1) best = Math.hypot(p.x - pts[0].x, p.y - pts[0].y);
    return best;
  }
  // Index of the point nearest to p, if it is closer than radius; else -1. Points marked hidden are skipped.
  function nearestWithin(points, p, radius) {
    var best = -1, bd = radius;
    for (var i = 0; i < (points || []).length; i++) {
      var q = points[i];
      if (!q || q.hidden) continue;
      var d = Math.hypot(q.x - p.x, q.y - p.y);
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  // One cite line for the feed (plain text; the caller escapes). A cite code wrote (via "seed"/"arc") is never shown
  // as the citing organ's own use (#4090 / #4241): it says code linked the experience to that organ's work.
  function citeText(c) {
    var nice = function (s) { return String(s).replace(/_/g, ' '); };
    var label = c.label ? ': ' + String(c.label).slice(0, 90) : '';
    if (c.via && c.via !== 'model') {
      return 'code linked a ' + nice(c.from) + ' experience to ' + nice(c.by) + "'s work (via " + c.via + ")" + label;
    }
    return nice(c.by) + ' used a ' + nice(c.from) + ' experience' + label;
  }

  // One colour per organ, the same in the sky and in the Mind view.
  var ORGAN_COLORS = {
    camera: '#3fa9ff', body: '#ff8a5c', prediction: '#5cf2c4', metacognition: '#c9d3ff',
    reverie: '#b48cff', dream: '#7a8cff', memory: '#f2a65a', reading: '#9be564',
    curiosity: '#ffd166', painting: '#ff7ac6', play: '#ff5d73', chat: '#7cf0ff',
    prime: '#ffe9a8', intention: '#a0ffea', personality: '#ff9ee5', day_letter: '#d9c49a',
    pursuit: '#e63bff',
    chores: '#887034', exploration: '#28f440', feeling: '#a05864', field_goals: '#889410',
    physical_body: '#f41010', projects: '#1088a0', rhythm: '#407c40', understanding: '#7c64a0',
    wants: '#e8e810',
    with_you: '#a01028',
    unregistered: '#888888',
  };

  var api = {
    ORGAN_COLORS: ORGAN_COLORS,
    citeText: citeText,
    insertSorted: insertSorted, countRates: countRates, countDeltas: countDeltas, binCounts: binCounts, isLive: isLive, graphStaleSince: graphStaleSince,
    POCKET_KEY: POCKET_KEY, POCKET_MAX: POCKET_MAX, POCKET_TTL_SEC: POCKET_TTL_SEC,
    pocketAdd: pocketAdd, pocketPrune: pocketPrune, pocketRemove: pocketRemove, pocketSerialize: pocketSerialize, pocketParse: pocketParse,
    drawnWhy: drawnWhy, formatSkyBlock: formatSkyBlock, segmentDistance: segmentDistance, polylineDistance: polylineDistance, nearestWithin: nearestWithin,
  };
  global.OrionInnerSkyCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
