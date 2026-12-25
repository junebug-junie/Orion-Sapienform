// node --test services/orion-hub/static/js/mind-core.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const core = require('./mind-core.js');

test('a busy feed does not hide a silent one', () => {
  assert.deepEqual(core.tally([{ status: 'running' }, { status: 'writer_not_seen' }, { status: 'running' }]), [['running', 2], ['writer_not_seen', 1]]);
});
test('one light per row inside the window, newest on the right, none outside the box', () => {
  const lanes = [{ key: 'a', times: [100, 550, 1000] }, { key: 'b', times: [1000, 1001, -50] }];
  const got = core.placeLights(lanes, [4, 2, 1], 1000, 1000);
  assert.equal(got.length, 4); // 1001 is the future and -50 is before the window
  const a = got.filter((p) => p.lane === 0);
  assert.ok(a[0].x < a[1].x && a[1].x < a[2].x);
  got.forEach((p) => { assert.ok(Math.abs(p.x) <= 2 && Math.abs(p.y) <= 1 && Math.abs(p.z) <= 0.5); });
  assert.ok(Math.min(...a.map((p) => p.y)) > Math.max(...got.filter((p) => p.lane === 1).map((p) => p.y)));
});
test('two rows in the same second are two lights', () => {
  const got = core.placeLights([{ key: 'a', times: [5, 5] }], [4, 2, 1], 10, 10);
  assert.equal(got.length, 2);
  assert.notEqual(got[0].z, got[1].z);
});
test('the replay clock finds the beat, and a long wait is squeezed but still longer', () => {
  const plan = core.schedule([{ t: 0, n: 1 }, { t: 1, n: 1 }, { t: 600, n: 1 }]);
  assert.equal(core.beatAt(plan, 0), 0);
  assert.equal(core.beatAt(plan, plan.at[1] + 0.01), 1);
  assert.equal(core.beatAt(plan, 1e9), 2);
  assert.ok(plan.at[2] - plan.at[1] > plan.at[1] - plan.at[0]);
  assert.ok(plan.total < 10);
  assert.equal(core.beatAt(core.schedule([]), 0), -1);
});
test('a pause says nothing was lost and a cut says how many', () => {
  assert.match(core.holeText({ hole: 'pause', seconds: 540 }), /9 min 0 s\. Nothing was lost/);
  assert.match(core.holeText({ hole: 'cut', missing: 4, stored: 5, why: 'x' }), /4 steps are missing here: 5 of 9 stored/);
});
test('the counts never drop a step in silence', () => {
  assert.equal(core.countText({ stored: 9, placed: 4, shared: 3, outside: 1, unmapped: 1, missing: 2 }),
    '4 of 9 stored steps light a part, 3 on shared machinery, 1 outside the mind, 1 not on the map, 2 happened and were not stored.');
});
test('links', () => {
  assert.deepEqual(core.parseHash('#replay/abc-1'), { view: 'replay', id: 'abc-1' });
  assert.deepEqual(core.parseHash('#replay/experience%3Agpu_wait%3A1'), { view: 'replay', id: 'experience:gpu_wait:1' });
  assert.equal(core.parseHash('#mind'), null);
});
