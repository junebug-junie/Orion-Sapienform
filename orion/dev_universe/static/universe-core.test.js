const test = require('node:test');
const assert = require('node:assert/strict');
const U = require('./universe-core.js');

const NOW = Date.parse('2026-12-02T00:00:00Z');
const snap = {
  window_days: 14,
  prime: { status: 'not_running' },
  repo: { open_issues: 3, fetched_at: '2026-12-02T00:00:00Z' },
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

test('a refused handoff stays on the predecessor session node', () => {
  const s = JSON.parse(JSON.stringify(snap));
  s.sessions[0].handoff_refused = 'already handed off to tmux cc-x, which still runs';
  const m = U.layout(s, NOW);
  assert.equal(m.byId.get('session:a').data.handoff_refused, s.sessions[0].handoff_refused);
  assert.equal(m.byId.get('session:b').data.handoff_refused, undefined);
});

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

test('search finds a running session by its tmux name or Claude name', () => {
  const m = U.layout(snap, NOW);
  assert.equal(U.search(m, 'cc-main-9f40').matched.size, 0);
  const live = { status: 'ok', sessions: [{ session_id: 'a', kind: 'interactive', name: 'orion-sapienform-66', open: { tmux: 'cc-main-9f40', attached: 0 } }] };
  assert.deepEqual([...U.search(m, 'cc-main-9f40', live).matched], ['session:a']);
  assert.deepEqual([...U.search(m, 'CC-MAIN-9F40', live).matched], ['session:a']);
  assert.ok(U.search(m, 'orion-sapienform-66', live).matched.has('session:a'));
});

test('context bundle carries pointers, not invented content', () => {
  const m = U.layout(snap, NOW);
  const text = U.contextBundle(m, ['session:a', 'pr:7', 'prime', 'missing']);
  assert.match(text, /Session a \(sky\): build the inner sky/);
  assert.match(text, /transcript: \/t\/a\.jsonl/);
  assert.match(text, /PR #7 \[OPEN\] Sky panel/);
  assert.match(text, /Repo \(GitHub, fetched 2026-12-02T00:00:00Z; not Prime's work\): 3 open issues, \? need Juniper/);
});

test('ago reads unknown for a missing time instead of guessing', () => {
  assert.equal(U.ago(null, NOW), 'unknown');
  assert.equal(U.ago('2026-12-01T23:30:00Z', NOW), '30 min ago');
});

test('a shared body orbits the galaxy with most of its sessions, not the first id', () => {
  const s2 = JSON.parse(JSON.stringify(snap));
  s2.galaxies[1].sessions = ['b', 'd', 'e'];
  s2.sessions.push({ id: 'd', title: 'x', files: [] }, { id: 'e', title: 'y', files: [] });
  s2.bodies[0].sessions = ['a', 'b', 'd', 'e'];
  const m = U.layout(s2, NOW);
  assert.equal(m.byId.get('pr:7').galaxy, 'galaxy:b');
});

test('docked ids that vanished after a refresh are dropped', () => {
  const m = U.layout(snap, NOW);
  assert.deepEqual(U.pruneDocked(m, ['galaxy:a', 'galaxy:gone', 'pr:7']), ['galaxy:a', 'pr:7']);
});

test('only GitHub links become clickable', () => {
  assert.equal(U.safeUrl('https://github.com/junebug-junie/Orion-Sapienform/pull/7'), 'https://github.com/junebug-junie/Orion-Sapienform/pull/7');
  assert.equal(U.safeUrl('javascript:alert(1)'), null);
  assert.equal(U.safeUrl(undefined), null);
});

test('context bundle uses the worktree real path when known', () => {
  const s2 = JSON.parse(JSON.stringify(snap));
  s2.bodies.push({ id: 'worktree:w1', kind: 'worktree', name: 'w1', path: '/mnt/scripts/Orion-Sapienform/.worktrees/w1', sessions: ['a'] });
  const m = U.layout(s2, NOW);
  assert.match(U.contextBundle(m, ['worktree:w1']), /Worktree \/mnt\/scripts\/Orion-Sapienform\/\.worktrees\/w1 \(removed/);
});

test('mergeLive indexes live sessions and reports ones the map has not drawn yet', () => {
  const m = U.layout(snap, NOW);
  const r = U.mergeLive(m, { sessions: [
    { session_id: 'a', kind: 'interactive' }, { session_id: 'new', kind: 'interactive' }, { session_id: 'bg', kind: 'background' },
  ] });
  assert.equal(r.bySession.size, 3);
  assert.deepEqual(r.unknown, ['new']);
  assert.deepEqual(U.mergeLive(m, null).unknown, []);
});

test('an overlap thread names its shared-file count and Jaccard value', () => {
  const m = U.layout(snap);
  const e = m.edges.find((x) => x.kind === 'overlap');
  assert.equal(e.shared, undefined); // an older snapshot without shared_count falls back to the file list
  assert.equal(U.overlapLabel(e), '1 shared file, Jaccard 0.50');
  assert.equal(U.overlapLabel({ shared: 3, score: 0.2, files: ['x'] }), '3 shared files, Jaccard 0.20');
  const withCount = U.layout({ ...snap, overlaps: [{ ...snap.overlaps[0], shared_count: 2 }] });
  assert.equal(withCount.edges.find((x) => x.kind === 'overlap').shared, 2);
});

test('baselineText reports this snapshot, not a remembered one', () => {
  const b = { status: 'ok', trials: 200, seed: 0,
    shared_ge_1: { seen: 17, shuffled_mean: 26.7, p_shuffled_ge_seen: 0.99 },
    shared_ge_2: { seen: 5, shuffled_mean: 1.3, p_shuffled_ge_seen: 0.01 } };
  // Seen at or under the shuffled mean: numbers and the issue #4811 caveat, never "no more than chance".
  assert.equal(U.baselineText(b),
    'In this snapshot, pairs sharing 1+ file: 17 seen, 26.7 by chance (p 0.99); ' +
    'pairs sharing 2+ files: 5 seen, 1.3 by chance, more than chance (p 0.01). Shuffled 200 times. ' +
    'Pair counts can hide overlap that clusters on a few pairs (issue #4811), so this does not show the threads are chance.');
  assert.doesNotMatch(U.baselineText(b), /no more than chance/);
  // The method the snapshot used is named, so a per-pair fallback is never hidden (issue #4675).
  assert.match(U.baselineText({ ...b, method: 'deal' }), /Shuffled 200 times \(method: files dealt out again\)\. Pair counts/);
  assert.match(U.baselineText({ ...b, method: 'deal+hypergeometric', trials_hypergeometric: 7 }), /\(method: deal\+hypergeometric, 7 of them drawn per pair\)/);
  assert.match(U.baselineText({ ...b, method: 'hypergeometric' }), /reads chance as lower/);
  const none = { ...b, shared_ge_2: { ...b.shared_ge_2, p_shuffled_ge_seen: 0 } };
  assert.match(U.baselineText(none), /more than chance \(p < 0\.005\)/); // no deal reached it: a bound, not certainty
  assert.match(U.baselineText({ status: 'skipped', reason: 'could not deal files without repeats' }),
    /^No chance floor computed \(could not deal files without repeats; issue #4675\)/);
  assert.match(U.baselineText(undefined), /not in this snapshot/);
});

test('baselineText never says "no more than chance" while issue #4811 is open', () => {
  const both = (x1, x2) => U.baselineText({ status: 'ok', trials: 200, shared_ge_1: x1, shared_ge_2: x2 });
  // Equal to the shuffled mean still gets the caveat.
  const eq = both({ seen: 4, shuffled_mean: 4, p_shuffled_ge_seen: 0.6 }, { seen: 3, shuffled_mean: 0.4, p_shuffled_ge_seen: 0.02 });
  assert.match(eq, /4 seen, 4 by chance \(p 0\.6\)/);
  assert.match(eq, /issue #4811\), so this does not show the threads are chance\.$/);
  // Above the mean but not significant: no confident verdict either way, and no #4811 caveat.
  const above = both({ seen: 30, shuffled_mean: 26.7, p_shuffled_ge_seen: 0.2 }, { seen: 3, shuffled_mean: 0.4, p_shuffled_ge_seen: 0.02 });
  assert.match(above, /30 seen, 26\.7 by chance, not clearly more than chance \(p 0\.2\)/);
  assert.doesNotMatch(above, /#4811/);
  for (const t of [eq, above]) assert.doesNotMatch(t, /no more than chance/);
});


// ----- tangents (Patch 2 + 3) -----
function withTangents() {
  const s2 = JSON.parse(JSON.stringify(snap));
  s2.galaxies.push({ id: 'galaxy:d', label: 'third', sessions: ['d'], last_at: '2026-12-01T00:00:00Z' });
  s2.sessions.push({ id: 'd', title: 'third work', files: [] });
  s2.bodies.push(
    { id: 'tangent:t-aaaaaa', kind: 'tangent', tangent_id: 't-aaaaaa', title: 'Retry the Hub tab on 502', parked_by: ['a', 'c', 'b'], sessions: ['a', 'c', 'b'],
      parent: null, children: ['tangent:t-cccccc'], sources: ['a#u1'], resolve: 'scripts/universe tangent resolve t-aaaaaa --built <PR> | --filed <issue> | --killed "<reason>"' },
    // Listed before its parent on purpose: a sub-of-sub must still find its parent.
    { id: 'tangent:t-000000', kind: 'tangent', tangent_id: 't-000000', title: 'smaller still', parked_by: ['d'], sessions: ['d'], parent: 'tangent:t-cccccc', children: [], sources: [] },
    { id: 'tangent:t-cccccc', kind: 'tangent', tangent_id: 't-cccccc', title: 'Show warming up', parked_by: ['a'], sessions: ['a'], parent: 'tangent:t-aaaaaa', children: ['tangent:t-000000'], sources: [] },
    { id: 'tangent:t-dddddd', kind: 'tangent', tangent_id: 't-dddddd', title: 'one session only', parked_by: ['d'], sessions: ['d'], parent: null, children: [], sources: [] },
  );
  return s2;
}

test('a tangent gets one thread per galaxy that parked it, and is drawn larger at 3+ sessions', () => {
  const m = U.layout(withTangents(), NOW);
  const t = m.byId.get('tangent:t-aaaaaa');
  assert.equal(t.kind, 'tangent');
  assert.equal(t.galaxy, 'galaxy:a'); // two of its three sessions are in galaxy a
  const threads = m.edges.filter((e) => e.kind === 'tangent' && e.b === 'tangent:t-aaaaaa').map((e) => e.a);
  assert.deepEqual(threads, ['galaxy:a', 'galaxy:b']); // one per galaxy, not per session
  assert.equal(t.big, true);
  assert.equal(m.byId.get('tangent:t-dddddd').big, false);
  assert.equal(m.edges.some((e) => e.b === 'tangent:t-aaaaaa' && (e.kind === 'orbit' || e.kind === 'shared')), false);
});

test('sub-ideas orbit their parent tangent, close, even when listed before it', () => {
  const m = U.layout(withTangents(), NOW);
  const sub = m.byId.get('tangent:t-cccccc'), subsub = m.byId.get('tangent:t-000000');
  assert.equal(sub.anchor, 'tangent:t-aaaaaa');
  assert.equal(subsub.anchor, 'tangent:t-cccccc');
  assert.ok(m.edges.some((e) => e.kind === 'subidea' && e.a === 'tangent:t-aaaaaa' && e.b === 'tangent:t-cccccc'));
  for (const t of [0, 7.5, 40]) {
    const p = U.positionAt(m.byId.get('tangent:t-aaaaaa'), t, 0, m.byId), q = U.positionAt(sub, t, 0, m.byId);
    const dist = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    assert.ok(Math.abs(dist - U.SUB_ORBIT) < 1e-9, 'sub-idea stays on its small orbit at t=' + t);
  }
  for (const n of m.nodes) assert.ok(Math.abs(U.positionAt(n, 5, 1, m.byId)[1]) < 1e-9, n.id); // board flattens sub-ideas too
});

test('tangentInfo names who parked it, its sub-ideas, and the command that takes it off the map', () => {
  const m = U.layout(withTangents(), NOW);
  const info = U.tangentInfo(m, 'tangent:t-aaaaaa');
  assert.deepEqual(info.parkedBy.map((p) => [p.session, p.galaxy]), [['a', 'galaxy:a'], ['c', 'galaxy:a'], ['b', 'galaxy:b']]);
  assert.deepEqual(info.subs, ['tangent:t-cccccc']);
  assert.match(info.resolve, /^scripts\/universe tangent resolve t-aaaaaa --built <PR> \| --filed <issue> \| --killed "<reason>"$/);
  assert.equal(U.tangentInfo(m, 'pr:7'), null);
  // An older body without a resolve line still gets the command.
  assert.match(U.tangentInfo(m, 'tangent:t-dddddd').resolve, /resolve t-dddddd --built/);
});

test('a tangent whose sessions are all outside the window is not drawn; search and the bundle see tangents', () => {
  const s2 = withTangents();
  s2.bodies.push({ id: 'tangent:t-eeeeee', kind: 'tangent', tangent_id: 't-eeeeee', title: 'orphan', parked_by: ['gone'], sessions: ['gone'], children: [] });
  // Parked by a predecessor outside the window whose successor sits in galaxy b: drawn there.
  s2.bodies.push({ id: 'tangent:t-ffffff', kind: 'tangent', tangent_id: 't-ffffff', title: 'from the page', parked_by: ['pred'], sessions: ['pred'], galaxies: ['galaxy:b', 'galaxy:gone'], children: [] });
  const m = U.layout(s2, NOW);
  assert.equal(m.byId.has('tangent:t-eeeeee'), false);
  assert.equal(m.byId.get('tangent:t-ffffff').galaxy, 'galaxy:b');
  assert.deepEqual(m.edges.filter((e) => e.b === 'tangent:t-ffffff').map((e) => e.a), ['galaxy:b']);
  assert.ok(U.search(m, 't-aaaaaa').matched.has('tangent:t-aaaaaa'));
  assert.ok(U.search(m, 'warming').matched.has('tangent:t-cccccc'));
  const text = U.contextBundle(m, ['tangent:t-aaaaaa', 'tangent:t-cccccc']);
  assert.match(text, /- Tangent t-aaaaaa: Retry the Hub tab on 502 \(parked by a, c, b\)/);
  assert.match(text, /transcript: a#u1/);
  assert.match(text, /- Tangent t-cccccc \(sub-idea of t-aaaaaa\): Show warming up/);
});
