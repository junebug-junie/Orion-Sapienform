const test = require('node:test');
const assert = require('node:assert/strict');
const core = require('./body-voyage-core.js');

const node = (id) => ({ id });
const ids = (list) => list.map((n) => n.id);

test('a cut frame says how many, of how many, and who picked them; a whole one gives no reason', () => {
  const counts = [
    { what: 'flows', shown: 24, total: 1567, picked_by: 'highest weight' },
    { what: 'hosts', shown: 4, total: 4, picked_by: 'live ones' },
  ];
  assert.deepEqual(core.countLines(counts, {}), [
    { cut: true, text: '24 of 1,567 flows · highest weight' },
    { cut: false, text: '4 of 4 hosts' },
  ]);
});

test('what the page really drew wins over what the server sent', () => {
  const counts = [{ what: 'members', shown: 24, total: 88, picked_by: 'server rule' }];
  assert.equal(core.countLines(counts, { members: { shown: 8 } })[0].text, '8 of 88 members · server rule');
  assert.equal(core.countLines(counts, { members: { shown: 8, picked_by: 'page rule' } })[0].text, '8 of 88 members · page rule');
});

test('a drawn number with no total is not shown, and neither is an empty total', () => {
  assert.deepEqual(core.countLines([], { hosts: { shown: 3 }, 'gone parts named': { shown: 0, total: 0 } }), []);
  assert.equal(core.countLines(undefined, { 'born parts named': { shown: 3, total: 9 } })[0].text, '3 of 9 born parts named');
  assert.deepEqual(core.countLines(undefined, undefined), []);
});

test('spokes come strongest first even when the payload lists nodes by id', () => {
  const organ = { cites: ['hub', 'z', 'm', 'a'], facts: { hub: 'hub' } };
  const got = core.pickSpokes(['a', 'hub', 'm', 'z'].map(node), organ, null, 2);
  assert.equal(got.hub.id, 'hub');
  assert.deepEqual(ids(got.spokes), ['z', 'm']);
  assert.equal(got.pickedBy, 'hub, then strongest first');
});

test('a low-ranked focused part or S2 holder is still drawn, and named in the reason', () => {
  const members = ['a', 'b', 'c', 'hub', 'weak'].map(node);
  const cites = ['hub', 'a', 'b', 'c', 'weak'];
  const held = core.pickSpokes(members, { cites, facts: { hub: 'hub', holder: 'weak' } }, 'organ:x', 2);
  assert.deepEqual(ids(held.spokes), ['weak', 'a']);
  assert.equal(held.pickedBy, 'hub, then the S2 holder, then strongest first');
  const focused = core.pickSpokes(members, { cites, facts: { hub: 'hub', holder: 'c' } }, 'weak', 2);
  assert.deepEqual(ids(focused.spokes), ['weak', 'a']);
  assert.equal(focused.pickedBy, 'hub, then the focused part, then strongest first');
});

test('a hub that is the focus is not drawn twice, and no hub is not called one', () => {
  const organ = { cites: ['a', 'b'], facts: { hub: 'a', holder: 'a' } };
  const got = core.pickSpokes(['a', 'b'].map(node), organ, 'a', 5);
  assert.deepEqual([got.hub.id, ids(got.spokes), got.pickedBy], ['a', ['b'], 'hub, then strongest first']);
  assert.equal(core.pickSpokes(['a', 'b'].map(node), { cites: ['b', 'a'] }, null, 5).pickedBy, 'strongest first');
  assert.deepEqual(core.pickSpokes([], { cites: [] }, null, 5), { hub: null, spokes: [], pickedBy: 'strongest first' });
});

test('Frame 5 picks wired members from hub/holder instead of disconnected alphabetical nodes', () => {
  const nodes = [
    ...Array.from({ length: 12 }, (_, i) => ({ id: `part:a-${String(i).padStart(2, '0')}`, status: 'live', facts: {} })),
    { id: 'part:z-hub', status: 'live', facts: { is_hub: true } },
    { id: 'part:z-wire-1', status: 'live', facts: {} },
    { id: 'part:z-wire-2', status: 'live', facts: {} },
    { id: 'part:z-dim-wired', status: 'dormant', facts: {} },
    { id: 'part:a-dim-isolated', status: 'dormant', facts: {} },
  ];
  const edges = [
    { source: 'part:z-hub', target: 'part:z-wire-1', weight: 10 },
    { source: 'part:z-wire-1', target: 'part:z-wire-2', weight: 8 },
    { source: 'part:z-hub', target: 'part:z-dim-wired', weight: 5 },
  ];
  const picked = core.pickMemberBoxes(nodes, edges, 6, 1);
  const pickedIds = ids(picked.shown);
  assert.ok(pickedIds.includes('part:z-hub'));
  assert.ok(pickedIds.includes('part:z-wire-1'));
  assert.ok(pickedIds.includes('part:z-wire-2'));
  assert.ok(pickedIds.includes('part:z-dim-wired'));
  assert.ok(!pickedIds.includes('part:a-dim-isolated'));
  assert.match(picked.pickedBy, /strongest internal flows/);
});
