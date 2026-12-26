// node --test services/orion-hub/static/js/mind-core.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const core = require('./mind-core.js');

test('a busy feed does not hide a silent one', () => {
  assert.deepEqual(core.tally([{ status: 'running' }, { status: 'writer_not_seen' }, { status: 'running' }]), [['running', 2], ['writer_not_seen', 1]]);
});
test('live waits for a chat turn whose run is not stored yet', () => {
  assert.deepEqual([{ steps: 3, settled: false }, { steps: 174, settled: true }, { steps: null, settled: true }].map(core.canPlay), [false, true, false]);
});
test('a box label drops rare kinds only when others speak, and never a silent one', () => {
  const f = (...s) => s.map((status) => ({ status }));
  assert.deepEqual(core.boxTally(f('running', 'rare', 'quiet', 'retired')), [['running', 1], ['quiet', 1]]);
  assert.deepEqual(core.boxTally(f('rare', 'never')), [['rare', 1], ['never', 1]]);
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
test('a pause never claims that nothing was lost, names a restart, and a cut says how many', () => {
  assert.match(core.holeText({ hole: 'pause', seconds: 540 }), /No stored step for 9 min 0 s\. Work that stays inside one service is not stored/);
  assert.match(core.holeText({ hole: 'pause', seconds: 24, restart: true }), /recorder restarted here, so steps may be missing/);
  assert.doesNotMatch(core.holeText({ hole: 'pause', seconds: 540 }), /lost/);
  assert.match(core.holeText({ hole: 'cut', missing: 4, stored: 5, why: 'x' }), /4 steps are missing here: 5 of 9 stored/);
});
test('the counts never drop a step in silence', () => {
  assert.equal(core.countText({ stored: 9, placed: 4, shared: 3, outside: 1, unmapped: 1, missing: 2 }),
    '4 of 9 stored steps light a part, 3 on shared machinery, 1 outside the mind, 1 not on the map, 2 happened and were not stored.');
});
test('a quiet kind names the service that was checked, and one fault is not counted once per kind', () => {
  const f = { status: 'quiet', writer: 'durable-runs', writer_last: 940, organ: 'dream' };
  assert.match(core.why(f, 1000, 45), /durable-runs, which stores it, was on the bus 60 s ago\. It stores 45 kinds of row, so this says nothing about the organ itself/);
  assert.match(core.why({ ...f, status: 'writer_not_seen' }, 1000, 45), /one fault, not 45/);
  assert.match(core.why({ status: 'not_read', not_read: 'failed' }, 1000, 1), /could not be read/);
  assert.equal(core.storeFault([{ writer: 'a', status: 'writer_not_seen' }, { writer: 'b', status: 'quiet' }]), null);
  assert.match(core.storeFault([{ writer: 'a', status: 'writer_not_seen' }, { writer: 'a', status: 'writer_not_seen' }]), /^a has not been seen.*2 of the silent kinds: one fault/);
});
test('a box with nothing running says how old its newest row is', () => {
  assert.equal(core.lastRow([{ status: 'rare', last_happened: 0 }, { status: 'rare', last_happened: 1000 }], 1000 + 86400 * 9), 'last 9 days ago');
  assert.equal(core.lastRow([{ status: 'running', last_happened: 1 }], 10), null);
  assert.equal(core.lastRow([{ status: 'never' }], 10), null);
});
test('an arrow is solid only while a row shows it', () => {
  const j = { state: 'built', proof: ['acts', 'name a turn'] };
  assert.deepEqual(core.joinState(j, { n: 23, total: 46, last: 940 }, 1000), { solid: true, built: true, says: '23 of 46 acts in 28 days name a turn, newest 60 s ago' });
  assert.match(core.joinState(j, { n: 35, total: 35, last: 940 }, 1000).says, /Every row does. That is how the row is written/);
  assert.match(core.joinState(j, { n: 647, total: 649, last: 940 }, 1000).says, /Nearly every row does/);
  assert.equal(core.joinState(j, { n: 0, total: 5, last: null }, 1000).solid, false);
  assert.doesNotMatch(core.joinState(j, { n: 1, total: 1, last: 940 }, 1000).says, /Every row/); // one row of one says nothing about every row
  assert.match(core.joinState(j, { n: 257, total: 257, last: 940, since: Date.UTC(2026, 11, 11, 12) / 1000 }, 1000).says, /^257 of 257 acts since 11 December, when this began to be stored, name a turn/);
  assert.match(core.joinState(j, { n: 0, total: 0, last: null }, 1000).says, /there were no acts that could show it/);
  const unread = core.joinState(j, { n: null, why: 'table x is not in this database' }, 1000);
  assert.deepEqual(unread, { solid: false, built: false, says: 'not known: table x is not in this database' });
  assert.equal(core.joinState(j, null, 1000).solid, false); // nothing was read yet, so nothing was shown yet
  assert.equal(core.joinState({ state: 'unproven' }, null, 0).says, 'no row shows it');
  assert.equal(core.joinState({ state: 'not_built' }, null, 0).solid, false);
});
test('links', () => {
  assert.deepEqual(core.parseHash('#replay/abc-1'), { view: 'replay', id: 'abc-1' });
  assert.deepEqual(core.parseHash('#replay/experience%3Agpu_wait%3A1'), { view: 'replay', id: 'experience:gpu_wait:1' });
  assert.equal(core.parseHash('#mind'), null);
  assert.equal(core.parseHash('#replay/100%'), null); // a broken link must not stop the page
});
test('read and none is not the same as not read yet', () => {
  assert.match(core.costText({ tokens: null, gpu_sec: null, partial: true }), /not read yet/);
  assert.match(core.costText({ tokens: 0, gpu_sec: 0, partial: false }), /No model call and no GPU time/);
  assert.equal(core.costText({ tokens: 0, gpu_sec: 0, partial: true }), null);
  assert.equal(core.costText({ tokens: 5, gpu_sec: 0, partial: false }), null);
});
test('a list that stopped early says how far back it goes, also when it found nothing', () => {
  const clock = (t) => 'at ' + t;
  assert.match(core.listNote({ cut: true, back_to: 7 }, 200, clock), /Listed back to at 7/);
  assert.match(core.listNote({ cut: true, back_to: 7 }, 0, clock), /None found back to at 7/);
  assert.match(core.listNote({ cut: false }, 0, clock), /No exchange with a stored path/);
  assert.equal(core.listNote({ cut: false }, 3, clock), '');
});
test('the comet only crosses between two stored steps, and waits at a hole', () => {
  const beats = [{ t: 0, n: 1, target: 't1' }, { t: 1, n: 2, target: 'prime' }, { t: 1, hole: 'pause', seconds: 200 }, { t: 201, n: 1, target: 't10' }];
  const plan = core.schedule(beats), end = (i) => (plan.at[i + 1] ?? plan.total) - 1e-4;
  assert.deepEqual([core.whereAt(beats, plan, 0).from, core.whereAt(beats, plan, 0).u], ['t1', 0]);
  assert.ok(core.whereAt(beats, plan, end(0)).u > 0.99 && core.whereAt(beats, plan, end(0)).to === 'prime');
  assert.deepEqual([core.whereAt(beats, plan, end(1)).to, core.whereAt(beats, plan, end(1)).u], [null, 0]); // next is a hole
  const hole = core.whereAt(beats, plan, plan.at[2] + 0.01);
  assert.deepEqual([hole.hole, hole.from], ['pause', 'prime']);
  assert.equal(core.whereAt(beats, plan, 1e9).from, 't10');
  assert.equal(core.whereAt([], core.schedule([]), 0), null);
  assert.deepEqual(core.litSoFar(beats, 1), { t1: 1, prime: 2 });
});
test('a path cut before its first stored step starts on that step', () => {
  const beats = [{ t: 0, hole: 'cut', missing: 4, stored: 5, why: 'x' }, { t: 1, n: 1, target: 't6' }];
  assert.equal(core.whereAt(beats, core.schedule(beats), 0).from, 't6');
});
test('a kind near the floor says why its word can change, and a list says how many notes it was read from', () => {
  assert.match(core.why({ status: 'rare', rows_28d: 29 }, 0, 1), /Below 30 rows/);
  assert.doesNotMatch(core.why({ status: 'rare', rows_28d: 200 }, 0, 1), /Below 30 rows/);
  assert.match(core.why({ status: 'not_read', not_read: 'failed', why_not: 'table x is not in this database' }, 0, 1), /table x is not in this database/);
  assert.match(core.notesText({ acts: 782, marked: 234, parsed: 230 }), /230 of 782 acts.*4 more have a list that could not be read/);
  assert.equal(core.notesText(null), '');
});
