const test = require('node:test');
const assert = require('node:assert/strict');
const U = require('./universe-core.js');

const NOW = Date.parse('2026-12-02T00:00:00Z');
const snap = {
  window_days: 14,
  prime: { open_issues: 3 },
  galaxies: [
    { id: 'galaxy:a', label: 'sky', sessions: ['a', 'c'], last_at: '2026-12-01T23:00:00Z' },
    { id: 'galaxy:b', label: 'ground', sessions: ['b'], last_at: '2026-11-20T00:00:00Z' },
  ],
  sessions: [
    { id: 'a', title: 'build the inner sky', workstream: 'sky', files: ['hub/sky.js'], prs: [7], transcript_path: '/t/a.jsonl', issues_filed: [1], specs: [] },
    { id: 'b', title: 'ground work', workstream: 'ground', files: ['hub/sky.js'], prs: [7], transcript_path: '/t/b.jsonl', issues_filed: [], specs: [] },
    { id: 'c', title: 'sky again', workstream: 'sky', files: [], prs: [], transcript_path: '/t/c.jsonl', issues_filed: [], specs: [] },
  ],
  bodies: [
    { id: 'pr:7', kind: 'pr', number: 7, title: 'Sky panel', state: 'OPEN', sessions: ['a', 'b'] },
    { id: 'issue:1', kind: 'issue', number: 1, title: 'parked: sky colours', state: 'OPEN', sessions: ['a'] },
    { id: 'pr:99', kind: 'pr', number: 99, sessions: ['gone'] },
  ],
  overlaps: [{ a: 'a', b: 'b', shared_files: ['hub/sky.js'], score: 0.5 }],
};

test('layout is stable: same snapshot, same positions', () => {
  const m1 = U.layout(snap, NOW), m2 = U.layout(snap, NOW);
  assert.deepEqual(m1.nodes.map((n) => U.positionAt(n, 3, 0)), m2.nodes.map((n) => U.positionAt(n, 3, 0)));
});

test('stale galaxies sit farther from Prime than fresh ones', () => {
  const m = U.layout(snap, NOW);
  assert.ok(m.byId.get('galaxy:b').center.r > m.byId.get('galaxy:a').center.r);
});

test('a body whose sessions are all outside the window is not drawn', () => {
  const m = U.layout(snap, NOW);
  assert.equal(m.byId.has('pr:99'), false);
});

test('a body shared by two galaxies gets a shared edge; overlaps become edges', () => {
  const m = U.layout(snap, NOW);
  const kinds = m.edges.filter((e) => e.b === 'pr:7').map((e) => e.kind).sort();
  assert.deepEqual(kinds, ['orbit', 'shared']);
  assert.ok(m.edges.some((e) => e.kind === 'overlap' && e.a === 'session:a' && e.b === 'session:b'));
  assert.ok(m.edges.some((e) => e.kind === 'lineage' && e.a === 'session:a' && e.b === 'session:c'));
});

test('board view flattens every node onto the plane', () => {
  const m = U.layout(snap, NOW);
  for (const n of m.nodes) assert.equal(Math.abs(U.positionAt(n, 5, 1)[1]) < 1e-9, true, n.id);
});

test('search needs every word, and reports bodies shared between galaxies', () => {
  const m = U.layout(snap, NOW);
  const r = U.search(m, 'sky panel');
  assert.deepEqual([...r.matched], ['pr:7']);
  assert.deepEqual(r.overlaps, [{ id: 'pr:7', galaxies: ['galaxy:a', 'galaxy:b'] }]);
  assert.equal(U.search(m, '').matched.size, 0);
  assert.ok(U.search(m, 'SKY').matched.has('session:a'));
});

test('context bundle carries pointers, not invented content', () => {
  const m = U.layout(snap, NOW);
  const text = U.contextBundle(m, ['session:a', 'pr:7', 'prime', 'missing']);
  assert.match(text, /Session a \(sky\): build the inner sky/);
  assert.match(text, /transcript: \/t\/a\.jsonl/);
  assert.match(text, /PR #7 \[OPEN\] Sky panel/);
  assert.match(text, /Prime: 3 open issues, \? need Juniper/);
});

test('ago reads unknown for a missing time instead of guessing', () => {
  assert.equal(U.ago(null, NOW), 'unknown');
  assert.equal(U.ago('2026-12-01T23:30:00Z', NOW), '30 min ago');
});
