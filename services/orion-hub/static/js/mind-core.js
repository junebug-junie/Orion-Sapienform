// Pure logic for the Mind view (static/mind.html). No DOM, no three.js: tested by mind-core.test.js.
// Every number here comes from a row or from the map file; nothing is made up to fill a gap.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api; else root.OrionMindCore = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const STATUS = {
    running: { word: 'running', color: '#7fb8ff', says: 'Its newest row is as recent as usual.' },
    quiet: { word: 'quiet', color: '#8790b8', says: 'No row for longer than usual. Quiet does not mean calm.' },
    writer_not_seen: { word: 'writer not seen', color: '#ff5d73', says: 'No row for longer than usual, and the service that stores it has not been seen on the bus for an hour.' },
    not_known: { word: 'not known', color: '#d0a6ff', says: 'No row for longer than usual, and the service that stores it could not be checked.' },
    rare: { word: 'rare or late', color: '#c9b98a', says: 'It comes too seldom, or its rows arrive too late, to say whether it runs now.' },
    never: { word: 'never', color: '#5b6488', says: 'No row was ever stored.' },
    retired: { word: 'retired', color: '#4a5170', says: 'Nothing makes this kind any more.' },
    not_read: { word: 'not read', color: '#d0a6ff', says: 'What is usual for it is still being read. That takes a moment after Hub starts.' },
  };
  const ORDER = ['running', 'quiet', 'writer_not_seen', 'not_known', 'not_read', 'rare', 'never', 'retired'];

  const MIN_ROWS = 30; // the same number as in orion/integration/mind_map.py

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

  // Why a feed has its status. `stores` counts the kinds of row its writer keeps: one service keeps every row of the now,
  // so its sighting says nothing about the organ behind one kind.
  function why(f, now, stores) {
    if (f.not_read === 'failed') return f.why_not ? 'Its rows could not be read: ' + f.why_not + '.' : 'Its rows could not be read. Hub\'s log has the reason.';
    if (f.status === 'rare' && f.rows_28d < MIN_ROWS) return STATUS.rare.says + ' Below ' + MIN_ROWS + ' rows in 28 days there is no "usual", so a kind near that number can change its word from day to day.';
    const says = STATUS[f.status].says, many = stores > 1 ? ' It stores ' + stores + ' kinds of row, so this says nothing about ' + (f.organ ? 'the organ itself.' : 'this one.') : '';
    if (f.status === 'quiet' && f.writer) return says + ' ' + f.writer + ', which stores it, was on the bus ' + ago(now - f.writer_last) + ' ago.' + many;
    if (f.status === 'writer_not_seen' && f.writer) return says + (stores > 1 ? ' That is ' + f.writer + ', and it stores ' + stores + ' kinds: one fault, not ' + stores + '.' : ' That is ' + f.writer + '.');
    return says;
  }
  // One line for the top of the page when a service that stores many kinds is gone. Null: none is.
  function storeFault(feeds) {
    const n = {};
    feeds.forEach((f) => { if (f.writer && f.status === 'writer_not_seen') n[f.writer] = (n[f.writer] || 0) + 1; });
    const worst = Object.entries(n).filter(([, k]) => k > 1).sort((a, b) => b[1] - a[1])[0];
    return worst ? worst[0] + ' has not been seen on the bus for an hour. It stores ' + worst[1] + ' of the silent kinds: one fault, not ' + worst[1] + '.' : null;
  }
  // The newest row of a box where nothing can be called running. Null: something is, or there is no row.
  function lastRow(feeds, now) {
    if (feeds.some((f) => f.status === 'running')) return null;
    const t = Math.max(...feeds.map((f) => f.last_happened || 0));
    return t > 0 ? 'last ' + ago(now - t) + ' ago' : null;
  }

  // How an arrow is drawn, and what is said about it. `seen` is {n, last} from the rows, null before it is read.
  const MANY = 30; // below this, "every row does" says little: one row of one is also every row
  function joinState(j, seen, now) {
    // `built`: the code is there and the rows were read. An arrow whose rows could not be read has shown nothing, whatever the map says.
    if (j.state === 'not_built') return { solid: false, built: false, says: 'not built' };
    if (j.state === 'unproven') return { solid: false, built: false, says: 'no row shows it' };
    if (!seen) return { solid: false, built: false, says: 'its rows are not read yet' };
    if (seen.n == null) return { solid: false, built: false, says: 'not known: ' + (seen.why || 'its rows could not be read') };
    const span = seen.since ? 'since ' + new Date(seen.since * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'long' }) + ', when this began to be stored,' : 'in 28 days';
    if (!seen.total) return { solid: false, built: true, says: 'built, and in 28 days there were no ' + j.proof[0] + ' that could show it' };
    const of = ' of ' + seen.total.toLocaleString() + ' ' + j.proof[0] + ' ' + span + ' ' + j.proof[1];
    if (!seen.n) return { solid: false, built: true, says: 'built, and 0' + of };
    const all = seen.total >= MANY && seen.n / seen.total >= 0.99 ? '. ' + (seen.n === seen.total ? 'Every' : 'Nearly every') + ' row does. That is how the row is written: it shows that this arrives, not that it changes anything' : '';
    return { solid: true, built: true, says: seen.n.toLocaleString() + of + ', newest ' + ago(now - seen.last) + ' ago' + all };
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
  // Said beside every replay: most boxes stay dark in one, and that is not news about them.
  const DARK = 'Most of a path is the turn itself and shared machinery. A dark box was not on this path. That does not make it quiet.';

  // What it cost, in one line when there is no table to draw. Null: draw the table.
  function costText(w) {
    if (!w || (w.tokens == null && w.gpu_sec == null)) return 'Tokens and GPU time: not read yet.';
    if (!w.tokens && !w.gpu_sec && !w.partial) return 'No model call and no GPU time.';
    return null;
  }
  // Live plays an exchange once, so it waits until the whole path is stored.
  function canPlay(e) { return !!e.steps && e.settled !== false; }
  // Under the exchange list: what it does not hold. `clock` turns epoch seconds into words.
  function listNote(d, shown, clock) {
    if (d.cut) return (shown ? 'Listed back to ' : 'None found back to ') + clock(d.back_to) + '. Older ones in this window were not looked at.';
    return shown ? '' : 'No exchange with a stored path matches in this window.';
  }

  // How many of Prime's notes the "shown" counts were read from. '' when that was not read.
  function notesText(n) {
    if (!n) return '';
    return ' Counted from ' + n.parsed + ' of ' + n.acts + " acts of Prime: the ones whose note lists what was shown." + (n.marked > n.parsed ? ' ' + (n.marked - n.parsed) + ' more have a list that could not be read.' : '');
  }

  // #replay/<id> and #part/<name>: a view that can be sent as a link.
  function parseHash(hash) {
    let h; try { h = decodeURIComponent(String(hash || '').replace(/^#/, '')); } catch (_e) { return null; } // a broken link opens the plain view
    const m = /^(replay|part)\/(.+)$/.exec(h);
    return m ? { view: m[1], id: m[2] } : null;
  }
  return { STATUS, ORDER, DARK, ago, span, tally, boxTally, why, storeFault, lastRow, joinState, placeLights, schedule, beatAt, whereAt, litSoFar, holeText, countText, costText, canPlay, listNote, notesText, parseHash, hash01 };
});
