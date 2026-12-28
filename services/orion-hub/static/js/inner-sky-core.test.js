const test = require('node:test');
const assert = require('node:assert/strict');
const core = require('./inner-sky-core.js');

test('insertSorted keeps order and returns the index used, ties after existing rows', () => {
  const arr = [{ t: 1 }, { t: 3 }, { t: 3 }, { t: 5 }];
  const late = { t: 3, late: true };
  assert.equal(core.insertSorted(arr, late, (e) => e.t), 3);
  assert.deepEqual(arr.map((e) => e.t), [1, 3, 3, 3, 5]);
  assert.equal(arr[3], late);
  assert.equal(core.insertSorted(arr, { t: 0 }, (e) => e.t), 0);
  assert.equal(core.insertSorted(arr, { t: 9 }, (e) => e.t), arr.length - 1);
});

test('countRates: first reading and a reset counter give no rate, never a guess', () => {
  const key = (l) => l.a + '>' + l.b;
  const first = core.countRates(null, [{ a: 'x', b: 'y', n: 100 }], key, 1000);
  assert.deepEqual(first.rates, {});
  const second = core.countRates(first.next, [{ a: 'x', b: 'y', n: 160 }, { a: 'p', b: 'q', n: 5 }], key, 1020);
  assert.equal(second.rates['x>y'], 3);
  assert.equal('p>q' in second.rates, false);
  const reset = core.countRates(second.next, [{ a: 'x', b: 'y', n: 10 }], key, 1040);
  assert.equal('x>y' in reset.rates, false);
});

test('countRates: an idle link reads zero, which is calm, not missing', () => {
  const key = (s) => s.id;
  const a = core.countRates(null, [{ id: 's', n: 7 }], key, 0);
  const b = core.countRates(a.next, [{ id: 's', n: 7 }], key, 20);
  assert.equal(b.rates.s, 0);
});

test('countDeltas: one light per real message; first reading and a reset counter draw nothing', () => {
  const key = (l) => l.a + '>' + l.b;
  const first = core.countDeltas(null, [{ a: 'x', b: 'y', n: 100 }], key);
  assert.deepEqual(first.deltas, {});
  const second = core.countDeltas(first.next, [{ a: 'x', b: 'y', n: 107 }, { a: 'new', b: 'z', n: 3 }], key);
  assert.deepEqual(second.deltas, { 'x>y': 7 });
  const reset = core.countDeltas(second.next, [{ a: 'x', b: 'y', n: 2 }], key);
  assert.deepEqual(reset.deltas, {});
});

test('binCounts drops events outside the window', () => {
  const ev = [{ t: -1 }, { t: 0 }, { t: 4.9 }, { t: 5 }, { t: 9.99 }, { t: 10 }];
  assert.deepEqual(core.binCounts(ev, 0, 10, 2), [2, 2]);
});

test('isLive uses the server clock and treats a never-seen service as dead', () => {
  assert.equal(core.isLive({ last: 990 }, 1000, 3600), true);
  assert.equal(core.isLive({ last: 990 - 3600 }, 1000, 3600), false);
  assert.equal(core.isLive({ last: null }, 1000, 3600), false);
});

test('graphStaleSince: one fresh service means the recorder works; none means it stopped', () => {
  assert.equal(core.graphStaleSince([{ last: 100 }, { last: 990 }], 1000, 300), null);
  assert.equal(core.graphStaleSince([{ last: 100 }, { last: 600 }, { last: null }], 1000, 300), 600);
  assert.equal(core.graphStaleSince([], 1000, 300), null);
});

// ---------------------------------------------------------------- pocket
const item = (n, extra) => ({ ref: 'experience:k:' + n, title: 'thing ' + n, at: 100 + n, severity: 'normal', ...extra });

test('pocket: the 13th item drops the oldest-pinned one', () => {
  let items = [];
  for (let n = 1; n <= 13; n++) items = core.pocketAdd(items, item(n), 1000 + n);
  assert.equal(items.length, 12);
  assert.equal(items[0].ref, 'experience:k:2');
  assert.equal(items[11].ref, 'experience:k:13');
  assert.equal(items[11].pinned_at, 1013);
});

test('pocket: pinning the same ref again moves it to the newest end, no duplicate', () => {
  let items = core.pocketAdd([], item(1), 10);
  items = core.pocketAdd(items, item(2), 20);
  items = core.pocketAdd(items, item(1, { title: 'thing 1 again' }), 30);
  assert.deepEqual(items.map((x) => x.ref), ['experience:k:2', 'experience:k:1']);
  assert.equal(items[1].title, 'thing 1 again');
  assert.equal(items[1].pinned_at, 30);
});

test('pocket: a 25-hour-old item is gone after a reload (parse) and after prune', () => {
  const now = 200000;
  const items = [
    { ...item(1), pinned_at: now - 25 * 3600 },
    { ...item(2), pinned_at: now - 23 * 3600 },
  ];
  const text = core.pocketSerialize(items);
  assert.deepEqual(core.pocketParse(text, now).map((x) => x.ref), ['experience:k:2']);
  assert.deepEqual(core.pocketPrune(items, now).map((x) => x.ref), ['experience:k:2']);
});

test('pocket: unreadable storage is an empty pocket; malformed items and severities are cleaned', () => {
  assert.deepEqual(core.pocketParse('not json', 5), []);
  assert.deepEqual(core.pocketParse('{"ref":"x"}', 5), []);
  assert.deepEqual(core.pocketParse(null, 5), []);
  const got = core.pocketParse(JSON.stringify([{ ref: '', pinned_at: 5 }, { ref: 'organ:dream', severity: 'purple', pinned_at: 5 }]), 6);
  assert.deepEqual(got, [{ ref: 'organ:dream', title: 'organ:dream', at: null, severity: 'unknown', pinned_at: 5 }]);
  assert.deepEqual(core.pocketRemove(got, 'organ:dream'), []);
});

// ---------------------------------------------------------------- "> sky:" block
const dossier = {
  ref: 'experience:gpu_wait:006ff733dece4f9186431049a51e0b80',
  title: 'Reading run waited 11 min for a GPU',
  plain: 'A background reading run waited 11 min 10 s for the agent GPU, then got it.',
  at: 1764459000, read_at: 1764460000,
  status: { severity: 'normal', rule: 'granted', detail: null },
  facts: [], row: null,
  trail: [
    { ref: 'experience:reading:1', relation: 'requested by', label: 'reading arxiv.org/pdf/2611.12197 (asked by world pulse)', source: 'reading_durable_turn' },
    { ref: null, relation: 'held the card', label: 'card held by http:anthropic 16 min', source: 'gpu_pool_events' },
    { ref: null, relation: 'x', label: 'third', source: 's' },
    { ref: null, relation: 'x', label: 'fourth is cut', source: 's' },
  ],
  dig: 'dig sky experience:gpu_wait:006ff733dece4f9186431049a51e0b80',
  gaps: ['ignored when the trail has hops'],
};
const fmt = { time: () => '4:30 PM', date: () => '2026-11-29' };

test('formatSkyBlock: the spec section 6 shape, at most three trail labels', () => {
  assert.equal(core.formatSkyBlock(dossier, fmt), [
    '> sky: experience:gpu_wait:006ff733dece4f9186431049a51e0b80 · 4:30 PM · normal (granted) · read 2026-11-29',
    '> A background reading run waited 11 min 10 s for the agent GPU, then got it.',
    '> Trail: reading arxiv.org/pdf/2611.12197 (asked by world pulse) · card held by http:anthropic 16 min · third',
    '> Open further: dig sky experience:gpu_wait:006ff733dece4f9186431049a51e0b80',
  ].join('\n'));
});

test('formatSkyBlock: no trail -> the gaps line instead; no trail and no gaps -> neither line', () => {
  const pruned = { ...dossier, trail: [], gaps: ['not found: probably pruned', 'no correlation id'], status: { severity: 'unknown', rule: 'not_found', detail: null } };
  const lines = core.formatSkyBlock(pruned, fmt).split('\n');
  assert.equal(lines[0], '> sky: ' + dossier.ref + ' · 4:30 PM · unknown (not_found) · read 2026-11-29');
  assert.equal(lines[2], '> Gaps: not found: probably pruned · no correlation id');
  assert.equal(lines.length, 4);
  const bare = core.formatSkyBlock({ ...pruned, gaps: [] }, fmt).split('\n');
  assert.equal(bare.length, 3);
  assert.ok(!bare.some((l) => l.startsWith('> Trail') || l.startsWith('> Gaps')));
});

test('formatSkyBlock: default date is YYYY-MM-DD and a multi-line plain keeps the quote marks', () => {
  const out = core.formatSkyBlock({ ...dossier, plain: 'one\ntwo' });
  assert.match(out.split('\n')[0], / · read \d{4}-\d{2}-\d{2}$/);
  assert.deepEqual(out.split('\n').slice(1, 3), ['> one', '> two']);
});

// ---------------------------------------------------------------- hit tests
test('segmentDistance: perpendicular, clamped to the ends, and a zero-length segment', () => {
  const a = { x: 0, y: 0 }, b = { x: 10, y: 0 };
  assert.deepEqual(core.segmentDistance({ x: 4, y: 3 }, a, b), { d: 3, t: 0.4, x: 4, y: 0 });
  assert.equal(core.segmentDistance({ x: 13, y: 4 }, a, b).d, 5);
  assert.equal(core.segmentDistance({ x: -3, y: -4 }, a, b).t, 0);
  assert.equal(core.segmentDistance({ x: 3, y: 4 }, a, a).d, 5);
});

test('polylineDistance and nearestWithin pick the closest thing inside the radius only', () => {
  const curve = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }];
  assert.equal(core.polylineDistance({ x: 12, y: 5 }, curve), 2);
  const pts = [{ x: 0, y: 0 }, { x: 5, y: 0 }, { x: 6, y: 0, hidden: true }];
  assert.equal(core.nearestWithin(pts, { x: 6, y: 0 }, 3), 1);
  assert.equal(core.nearestWithin(pts, { x: 50, y: 0 }, 3), -1);
});

test('formatSkyBlock: a hub-only gap shows even when there is a trail; other gaps do not', () => {
  const d = { ref: 'experience:metacog_observation:m1', plain: 'Red.', status: { severity: 'red', rule: 'critical' },
    trail: [{ label: 'part of arc x' }],
    gaps: ['hub-only: orion_readonly has no read grant on orion_metacog', 'no correlation id on this row'] };
  const lines = core.formatSkyBlock(d, { time: () => 't', date: () => 'd' }).split('\n');
  assert.ok(lines.includes('> Gaps: hub-only: orion_readonly has no read grant on orion_metacog'));
  assert.ok(!lines.some((l) => l.includes('no correlation id')));
});

test('citeText: a code-written seed cite is never shown as the organ\'s own use (#4090)', () => {
  const model = { by: 'reverie', from: 'memory', label: 'kept a memory' };
  assert.equal(core.citeText(model), 'reverie used a memory experience: kept a memory');
  const seed = { ...model, via: 'seed' };
  assert.equal(core.citeText(seed), "code linked a memory experience to reverie's work (via seed): kept a memory");
  assert.ok(!core.citeText(seed).startsWith('reverie used'));
});

test('citeText: a code-written arc cite is never shown as the organ\'s own use (#4241)', () => {
  const model = { by: 'reverie', from: 'memory', label: 'kept a memory' };
  const arc = { ...model, via: 'arc', by: 'chat' };
  assert.equal(core.citeText(arc), "code linked a memory experience to chat's work (via arc): kept a memory");
  assert.ok(!core.citeText(arc).startsWith('chat used'));
});

test('drawnWhy: a slow link that recovered before the click still says why it was amber', () => {
  const drawn = { kind: 'link', sev: 'amber', z: 161.23, last: 5 };
  assert.match(core.drawnWhy(drawn, 'normal', () => '5:26'), /hop at 5:26 was slow for this link: 161\.2 times its normal spread above its average\. .* no longer slow/);
  assert.equal(core.drawnWhy(drawn, 'amber', () => 't'), null); // the card explains it itself
  assert.equal(core.drawnWhy(null, 'normal', () => 't'), null);
  assert.match(core.drawnWhy({ kind: 'organ', sev: 'amber', last: 5, label: 'timed out' }, 'normal', () => '5:26'), /last problem on the page was at 5:26: timed out/);
  assert.match(core.drawnWhy({ kind: 'service', sev: 'red' }, 'normal', () => 't'), /an hour without a message/);
});

test('a pursuit has a colour of its own, clearly apart from every other organ', () => {
  const lab = (hex) => {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92));
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const [x, y, z] = [(0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505, 0.2126 * r + 0.7152 * g + 0.0722 * b, (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089].map(f);
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
  };
  const { pursuit, ...others } = core.ORGAN_COLORS;
  for (const [organ, colour] of Object.entries(others)) {
    const a = lab(pursuit), b = lab(colour);
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > 40, organ);
  }
});

test('every ORGAN_COLORS entry is a distinct #rrggbb hex colour, non-grey, and perceptually separated (all-pairs ΔE >= 16)', () => {
  const lab = (hex) => {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92));
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const [x, y, z] = [(0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505, 0.2126 * r + 0.7152 * g + 0.0722 * b, (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089].map(f);
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
  };
  const seen = new Set();
  const registered = [];
  for (const [organ, colour] of Object.entries(core.ORGAN_COLORS)) {
    assert.match(colour, /^#[0-9a-f]{6}$/i, organ);
    const key = colour.toLowerCase();
    assert.equal(seen.has(key), false, 'duplicate colour ' + colour + ' on ' + organ);
    seen.add(key);
    if (organ !== 'unregistered') {
      assert.notEqual(key, '#888888', organ);
      assert.notEqual(key, '#9aa3c7', organ);
      registered.push([organ, colour, lab(colour)]);
    }
  }
  for (let i = 0; i < registered.length; i += 1) {
    for (let j = i + 1; j < registered.length; j += 1) {
      const [o1, c1, a] = registered[i];
      const [o2, c2, b] = registered[j];
      const dE = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      assert.ok(dE >= 16.0, `${o1} (${c1}) and ${o2} (${c2}) are too close: ΔE=${dE.toFixed(1)} < 16.0`);
    }
  }
});
