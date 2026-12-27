const test = require('node:test');
const assert = require('node:assert/strict');
const { createContinuer, contextReady } = require('./continuer.js');

function page(over = {}) {
  const log = { played: [], cuts: 0, reports: [] };
  const state = { blocked: null, ready: true, clock: 0, ...over };
  const c = createContinuer({
    blockedBy: (own) => (typeof state.blocked === 'function' ? state.blocked(own) : state.blocked),
    soundReady: async () => (typeof state.ready === 'function' ? state.ready() : state.ready),
    play: (clip) => log.played.push(clip),
    cut: () => { log.cuts += 1; },
    report: (m) => log.reports.push([m.continuer_id, m.status, m.reason]),
    now: () => state.clock,
    setTimer: (fn) => { state.giveUp = fn; },
  });
  return { c, log, state };
}
const frame = (id = 'continuer-1', more = {}) => ({ kind: 'continuer', continuer_id: id, audio_response: 'AAA', play_within_sec: 3, ...more });

test('a free page plays it at once and reports when it sounds, not when it arrives', async () => {
  const { c, log } = page();
  await c.receive(frame());
  assert.equal(log.played.length, 1);
  assert.equal(log.played[0].corr, 'continuer-1');
  assert.deepEqual(log.reports, []);
  assert.equal(c.wanted('continuer-1'), true);
  c.started('continuer-1');
  c.ended('continuer-1');
  assert.deepEqual(log.reports, [['continuer-1', 'played', null]]);
});

for (const why of ['voice_off', 'mic_open', 'voice_busy']) {
  test('dropped and never queued: ' + why, async () => {
    const { c, log } = page({ blocked: why });
    await c.receive(frame());
    assert.equal(log.played.length, 0);
    assert.deepEqual(log.reports, [['continuer-1', 'skipped', why]]);
  });
}

test('a page that may not make sound says so, and does not play later', async () => {
  const { c, log } = page({ ready: false });
  await c.receive(frame());
  assert.equal(log.played.length, 0);
  assert.deepEqual(log.reports, [['continuer-1', 'skipped', 'autoplay_blocked']]);
  assert.equal(c.wanted('continuer-1'), false);
});

test('the reply arrives while the clip is still being decoded: no sound', async () => {
  const { c, log } = page();
  await c.receive(frame());
  c.drop('reply_first');
  assert.equal(c.wanted('continuer-1'), false);
  assert.equal(log.cuts, 0);
  assert.deepEqual(log.reports, [['continuer-1', 'skipped', 'reply_first']]);
});

test('the reply arrives while the clip sounds: it is cut, and stays reported as played', async () => {
  const { c, log } = page();
  await c.receive(frame());
  c.started('continuer-1');
  c.drop('reply_first');
  c.ended('continuer-1');
  assert.equal(log.cuts, 1);
  assert.deepEqual(log.reports, [['continuer-1', 'played', null]]);
});

test('a newer one replaces one that waits for sound permission', async () => {
  let allow;
  const { c, log, state } = page({ ready: () => new Promise((r) => { allow = r; }) });
  const first = c.receive(frame('continuer-1'));
  const allowFirst = allow;
  state.ready = true;
  await c.receive(frame('continuer-2'));
  allowFirst(true);
  await first;
  assert.deepEqual(log.played.map((p) => p.corr), ['continuer-2']);
  assert.deepEqual(log.reports, [['continuer-1', 'skipped', 'newer_message']]);
});

test('too late to start: dropped, also when only the decoding was slow', async () => {
  const { c, log, state } = page();
  await c.receive(frame());
  state.clock = 3001;
  assert.equal(c.wanted('continuer-1'), false);
  c.ended('continuer-1');
  assert.deepEqual(log.reports, [['continuer-1', 'skipped', 'late']]);
});

test('a frame without a clip is only the mark', async () => {
  const { c, log } = page();
  await c.receive({ kind: 'continuer', continuer_id: 'continuer-1' });
  assert.deepEqual(log, { played: [], cuts: 0, reports: [] });
});

test('a resume() that never answers ends with "no"', async () => {
  let fire;
  const ctx = { state: 'suspended', resume: () => new Promise(() => {}) };
  const answer = contextReady(ctx, { setTimer: (fn) => { fire = fn; } });
  fire();
  assert.equal(await answer, false);
  assert.equal(await contextReady({ state: 'running' }), true);
  assert.equal(await contextReady(null), false);
  const wakes = { state: 'interrupted', resume: async () => { wakes.state = 'running'; } };
  assert.equal(await contextReady(wakes, { setTimer: () => {} }), true);
});

// What app.js holds: a clip is in the player from play() until its end arrives, a moment after a cut.
function player() {
  const p = page();
  p.state.blocked = (own) => (p.state.inPlayer && !own ? 'voice_busy' : null);
  return p;
}

for (const sounding of [true, false]) {
  test('a second one replaces its own older clip, ' + (sounding ? 'already sounding' : 'still being decoded'), async () => {
    const { c, log, state } = player();
    await c.receive(frame('continuer-1'));
    state.inPlayer = true;
    if (sounding) c.started('continuer-1');
    const second = c.receive(frame('continuer-2'));
    await new Promise((r) => { setImmediate(r); });
    assert.equal(log.played.length, 1, 'never two clips in the player at once');
    c.ended('continuer-1');
    state.inPlayer = false;
    await second;
    assert.deepEqual(log.played.map((clip) => clip.corr), ['continuer-1', 'continuer-2']);
    c.started('continuer-2');
    assert.deepEqual(log.reports, [['continuer-1', ...(sounding ? ['played', null] : ['skipped', 'newer_message'])], ['continuer-2', 'played', null]]);
  });
}

test('a reply that comes while the older clip ends still wins', async () => {
  const { c, log, state } = player();
  await c.receive(frame('continuer-1'));
  c.started('continuer-1');
  const second = c.receive(frame('continuer-2'));
  c.drop('reply_first');
  c.ended('continuer-1');
  await second;
  assert.equal(log.played.length, 1);
  assert.deepEqual(log.reports.at(-1), ['continuer-2', 'skipped', 'reply_first']);
});

test('an older clip whose end never comes does not hold the next one for ever', async () => {
  const { c, log, state } = player();
  await c.receive(frame('continuer-1'));
  state.inPlayer = true;
  c.started('continuer-1');
  const second = c.receive(frame('continuer-2'));
  await new Promise((r) => { setImmediate(r); });
  state.giveUp();
  await second;
  assert.deepEqual(log.reports.at(-1), ['continuer-2', 'skipped', 'voice_busy']);
});
