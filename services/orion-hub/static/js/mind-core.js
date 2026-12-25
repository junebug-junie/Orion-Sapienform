// Pure logic for the Mind view (static/mind.html). No DOM, no three.js: tested by mind-core.test.js.
// Every number here comes from a row or from the map file; nothing is made up to fill a gap.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api; else root.OrionMindCore = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const STATUS = {
    running: { word: 'running', color: '#7fb8ff', says: 'Its newest row is as recent as usual.' },
    quiet: { word: 'quiet', color: '#8790b8', says: 'No row for longer than usual. The service that stores it is up. Quiet does not mean calm.' },
    writer_not_seen: { word: 'writer not seen', color: '#ff5d73', says: 'No row for longer than usual, and the service that stores it has not been seen on the bus for an hour.' },
    not_known: { word: 'not known', color: '#d0a6ff', says: 'No row for longer than usual, and the service that stores it could not be checked.' },
    rare: { word: 'rare or late', color: '#c9b98a', says: 'Too few rows, or rows that arrive too late, to say what is usual.' },
    never: { word: 'never', color: '#5b6488', says: 'No row was ever stored.' },
    retired: { word: 'retired', color: '#4a5170', says: 'Nothing makes this kind any more.' },
  };
  const ORDER = ['running', 'quiet', 'writer_not_seen', 'not_known', 'rare', 'never', 'retired'];

  function ago(sec) {
    if (sec == null || !isFinite(sec)) return 'never';
    sec = Math.max(0, sec);
    if (sec < 90) return Math.round(sec) + ' s';
    if (sec < 5400) return Math.round(sec / 60) + ' min';
    if (sec < 172800) return Math.round(sec / 3600) + ' h';
    return Math.round(sec / 86400) + ' days';
  }
  function span(sec) {
    if (sec == null) return '';
    if (sec < 10) return sec.toFixed(1) + ' s';
    if (sec < 120) return Math.round(sec) + ' s';
    if (sec < 7200) return Math.floor(sec / 60) + ' min ' + Math.round(sec % 60) + ' s';
    return (sec / 3600).toFixed(1) + ' h';
  }

  // [["running", 4], ["quiet", 1]]: a part lists its feeds and is never one word.
  function tally(feeds) {
    const n = {};
    feeds.forEach((f) => { n[f.status] = (n[f.status] || 0) + 1; });
    return ORDER.filter((s) => n[s]).map((s) => [s, n[s]]);
  }

  // The short form on a box. A silent kind is always counted. Rare and never-seen kinds stand only when there is nothing else.
  function boxTally(feeds) {
    const all = tally(feeds).filter(([s]) => s !== 'retired'), told = all.filter(([s]) => s !== 'rare' && s !== 'never');
    return told.length ? told : all;
  }

  function hash01(s, salt) {
    let h = 2166136261 ^ salt;
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    h = Math.imul(h ^ (h >>> 15), 2246822507);
    return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
  }

  // One light per row. Left is the start of the window, right is now, and each feed keeps its own lane.
  function placeLights(lanes, size, now, windowSec) {
    const out = [], pad = 0.12, w = size[0] - pad * 2, h = size[1] - pad * 2, d = size[2] - pad * 2;
    lanes.forEach((lane, i) => {
      const mid = lanes.length > 1 ? (i + 0.5) / lanes.length : 0.5, room = h / Math.max(1, lanes.length);
      lane.times.forEach((t, k) => {
        const age = (now - t) / windowSec;
        if (age < 0 || age > 1) return;
        const key = lane.key + '|' + t + '|' + k;
        out.push({ lane: i, t, x: (0.5 - age) * w, y: (0.5 - mid) * h + (hash01(key, 1) - 0.5) * room * 0.8, z: (hash01(key, 2) - 0.5) * d });
      });
    });
    return out;
  }

  // When each beat plays, in screen seconds. Real waits are squeezed, and the true time stays in the beat's t.
  function schedule(beats) {
    const at = []; let clock = 0;
    beats.forEach((b, i) => {
      at.push(clock);
      const next = beats[i + 1], wait = next ? Math.max(0, next.t - b.t) : 0;
      clock += b.hole ? 1.1 : 0.55 + 0.22 * Math.log1p(wait) + 0.08 * Math.log1p(b.n || 1);
    });
    return { at, total: clock };
  }
  function beatAt(plan, clock) {
    let lo = 0, hi = plan.at.length - 1;
    if (hi < 0) return -1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (plan.at[mid] <= clock) lo = mid; else hi = mid - 1; }
    return lo;
  }

  // Where the comet is. It rests on the box of the newest step, then crosses to the next one. At a hole it waits.
  function whereAt(beats, plan, clock) {
    const i = beatAt(plan, clock);
    if (i < 0) return null;
    let from = null;
    for (let k = i; k >= 0 && !from; k--) from = beats[k].target || null;
    const next = beats[i + 1], to = next && next.target ? next.target : null;
    const end = i + 1 < plan.at.length ? plan.at[i + 1] : plan.total, len = Math.max(1e-6, end - plan.at[i]);
    const f = Math.min(1, Math.max(0, (clock - plan.at[i]) / len)), v = Math.min(1, Math.max(0, (f - 0.45) / 0.55));
    return { i, from: from || to, to, u: to && from ? v * v * (3 - 2 * v) : 0, hole: beats[i].hole || null };
  }
  // target -> stored steps played up to and including beat i.
  function litSoFar(beats, i) {
    const n = {};
    for (let k = 0; k <= i && k < beats.length; k++) if (beats[k].target) n[beats[k].target] = (n[beats[k].target] || 0) + beats[k].n;
    return n;
  }

  function holeText(b) {
    if (b.hole === 'pause') return 'No stored step for ' + span(b.seconds) + '. ' + (b.restart ? 'The bus recorder restarted here, so steps may be missing.' : 'Work that stays inside one service is not stored.');
    return b.missing + (b.missing === 1 ? ' step is' : ' steps are') + ' missing here: ' + b.stored + ' of ' + (b.stored + b.missing) + ' stored (' + b.why + ').';
  }
  function countText(c) {
    const s = [c.placed + ' of ' + c.stored + ' stored steps light a part'];
    if (c.shared) s.push(c.shared + ' on shared machinery');
    if (c.outside) s.push(c.outside + ' outside the mind');
    if (c.unmapped) s.push(c.unmapped + ' not on the map');
    if (c.missing) s.push(c.missing + ' happened and were not stored');
    return s.join(', ') + '.';
  }

  // What it cost, in one line when there is no table to draw. Null: draw the table.
  function costText(w) {
    if (!w || (w.tokens == null && w.gpu_sec == null)) return 'Tokens and GPU time: not read yet.';
    if (!w.tokens && !w.gpu_sec && !w.partial) return 'No model call and no GPU time.';
    return null;
  }
  // Under the exchange list: what it does not hold. `clock` turns epoch seconds into words.
  function listNote(d, shown, clock) {
    if (d.cut) return (shown ? 'Listed back to ' : 'None found back to ') + clock(d.back_to) + '. Older ones in this window were not looked at.';
    return shown ? '' : 'No exchange with a stored path matches in this window.';
  }

  // #replay/<id> and #part/<name>: a view that can be sent as a link.
  function parseHash(hash) {
    let h; try { h = decodeURIComponent(String(hash || '').replace(/^#/, '')); } catch (_e) { return null; } // a broken link opens the plain view
    const m = /^(replay|part)\/(.+)$/.exec(h);
    return m ? { view: m[1], id: m[2] } : null;
  }
  return { STATUS, ORDER, ago, span, tally, boxTally, placeLights, schedule, beatAt, whereAt, litSoFar, holeText, countText, costText, listNote, parseHash, hash01 };
});
