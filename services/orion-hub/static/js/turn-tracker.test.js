const test = require('node:test');
const assert = require('node:assert');

const { createTurnTracker, retryText, serviceText } = require('./turn-tracker.js');

function tracker() {
  const clock = { t: 1000 };
  return { clock, turns: createTurnTracker({ now: () => clock.t }) };
}

test('two turns keep their own start, name and end', () => {
  const { clock, turns } = tracker();
  const chat = turns.start();
  clock.t = 4000;
  const deep = turns.start();
  assert.notStrictEqual(chat.id, deep.id);
  turns.name({ clientTurnId: deep.id, correlationId: 'corr-deep' });
  turns.name({ clientTurnId: chat.id, correlationId: 'corr-chat' });
  clock.t = 9000;
  turns.finish(turns.find({ clientTurnId: chat.id }));
  clock.t = 60000;
  assert.strictEqual(turns.elapsedMs(chat), 8000);
  assert.strictEqual(turns.elapsedMs(deep), 56000);
  assert.deepStrictEqual(turns.running().map((t) => t.correlationId), ['corr-deep']);
});

test('a finished turn is found by neither id and cannot finish twice', () => {
  const { turns } = tracker();
  const turn = turns.start();
  turns.name({ clientTurnId: turn.id, correlationId: 'c1' });
  assert.strictEqual(turns.finish(turn), turn);
  assert.strictEqual(turns.finish(turn), null);
  assert.strictEqual(turns.find({ clientTurnId: turn.id }), null);
  assert.strictEqual(turns.find({ correlationId: 'c1' }), null);
});

test('a step frame names the only unnamed turn', () => {
  const { turns } = tracker();
  const turn = turns.start();
  assert.strictEqual(turns.name({ correlationId: 'c1' }), turn);
  // The next step of the same turn finds it again instead of renaming another.
  const later = turns.start();
  assert.strictEqual(turns.name({ correlationId: 'c1' }), turn);
  assert.strictEqual(later.correlationId, null);
});

test('a step frame with two unnamed turns names neither', () => {
  const { turns } = tracker();
  const a = turns.start();
  const b = turns.start();
  assert.strictEqual(turns.name({ correlationId: 'c1' }), null);
  assert.deepStrictEqual([a.correlationId, b.correlationId], [null, null]);
});

test('a name for a message this page did not send touches nothing', () => {
  const { turns } = tracker();
  const mine = turns.start();
  assert.strictEqual(turns.name({ clientTurnId: 'someone-else', correlationId: 'c9' }), null);
  assert.strictEqual(mine.correlationId, null);
});

test('an http turn is never named by a socket frame and is not a socket turn', () => {
  const { turns } = tracker();
  const http = turns.start({ owner: 'http' });
  assert.strictEqual(turns.name({ correlationId: 'c1' }), null);
  assert.deepStrictEqual(turns.running('ws'), []);
  assert.deepStrictEqual(turns.running(), [http]);
});

test('the top Cockpit opens the newest turn that has a name', () => {
  const { turns } = tracker();
  assert.strictEqual(turns.newestNamed(), null);
  const a = turns.start();
  const b = turns.start();
  turns.start();
  turns.name({ clientTurnId: a.id, correlationId: 'ca' });
  turns.name({ clientTurnId: b.id, correlationId: 'cb' });
  assert.strictEqual(turns.newestNamed(), b);
  turns.finish(b);
  assert.strictEqual(turns.newestNamed(), a);
});

test('a closed socket holds the turns Hub can give back and lets the others go', () => {
  const { turns } = tracker();
  const named = turns.start();
  const unnamed = turns.start();
  const answered = turns.start();
  const http = turns.start({ owner: 'http' });
  turns.name({ clientTurnId: named.id, correlationId: 'c1' });
  turns.name({ clientTurnId: answered.id, correlationId: 'c2' });
  answered.ended = true;
  const { done, lost } = turns.disconnect();
  assert.deepStrictEqual([done, lost], [[answered], [unnamed]]);
  assert.deepStrictEqual(turns.reconnecting(), [named]);
  assert.strictEqual(http.reconnecting, false);
});

test('of the held turns, those Hub names go on and the rest are lost', () => {
  const { clock, turns } = tracker();
  const mine = turns.start();
  const gone = turns.start();
  turns.name({ clientTurnId: mine.id, correlationId: 'c1' });
  turns.name({ clientTurnId: gone.id, correlationId: 'c2' });
  turns.disconnect();
  // Sent on the new socket before Hub's list came: not a held turn, so the list does not end it.
  const later = turns.start();
  const other = { correlation_id: 'c3', message: 'from before the refresh' };
  const { added, lost } = turns.resume([{ correlation_id: 'c1' }, other, {}, null]);
  assert.deepStrictEqual([added, lost], [[other], [gone]]);
  assert.deepStrictEqual([mine.reconnecting, later.reconnecting], [false, false]);
  assert.deepStrictEqual(turns.resume(undefined), { added: [], lost: [gone], stop: [] });
  clock.t = 61000;
  assert.strictEqual(turns.elapsedMs(turns.start({ startedAt: 1000 })), 60000);
  assert.strictEqual(turns.elapsedMs(turns.start({ startedAt: NaN })), 0);
});

test('records are asked for with the id of the attempt that runs now', () => {
  const { turns } = tracker();
  const turn = turns.start();
  turns.name({ clientTurnId: turn.id, correlationId: 'c1' });
  assert.strictEqual(turns.recordId(turn), 'c1');
  assert.strictEqual(turns.nameAttempt(turn, undefined), null); // a live turn has no attempts
  assert.strictEqual(turns.nameAttempt(turn, 'a1'), 'c1');
  assert.strictEqual(turns.nameAttempt(turn, 'a1'), null);
  assert.strictEqual(turns.nameAttempt(turn, 'a2'), 'a1');
  assert.strictEqual(turns.recordId(turn), 'a2');
  assert.strictEqual(turns.find({ correlationId: 'c1' }), turn);
  assert.strictEqual(turns.recordId(null), '');
});

test('a retry says which attempt failed, why, and what comes next', () => {
  assert.strictEqual(retryText({ attempt: 1, next_attempt: 2, max_attempts: 3, reason: 'governor_gone' }),
    'Attempt 1 gave no reply (governor_gone). Trying again: attempt 2 of 3.');
  assert.strictEqual(retryText({ attempt: 2, reason: 'cut_short_will_retry' }),
    'Attempt 2 gave no reply (it was cut off before the end). Trying again: attempt 3.');
});

test('a retry that waits for a GPU says so and counts no attempt', () => {
  const said = retryText({ attempt: 1, next_attempt: 1, max_attempts: 3, waits_for_gpu: true, reason: 'cabinet_hot' });
  assert.ok(said.startsWith('No GPU was free for your message (cabinet_hot).') && said.includes('does not use up an attempt'));
  assert.ok(!said.includes('attempt 1'));
});

test('Stop on a turn that waits for the next socket is kept for it', () => {
  const { turns } = tracker();
  const mine = turns.start();
  const gone = turns.start();
  turns.name({ clientTurnId: mine.id, correlationId: 'c1' });
  turns.name({ clientTurnId: gone.id, correlationId: 'c2' });
  assert.deepStrictEqual(turns.stop(mine, true), { wanted: [mine], later: [], now: true });
  mine.stopWanted = false; // Hub took it
  turns.disconnect();
  // The old connection id is still there: it is not asked.
  assert.deepStrictEqual(turns.stop(null, true), { wanted: [mine, gone], later: [mine, gone], now: false });
  const fresh = turns.start();
  assert.deepStrictEqual(turns.stop(fresh, true).now, true);
  fresh.stopWanted = false;
  assert.deepStrictEqual(turns.resume([{ correlation_id: 'c1' }]).stop, [mine]);
});

test('Stop asks Hub when the page knows of no turn, and nobody when there is no connection', () => {
  const { turns } = tracker();
  assert.strictEqual(turns.stop(null, true).now, true);
  assert.strictEqual(turns.stop(null, false).now, false);
});

test('a service that is away is named, with what happens to the message', () => {
  const away = serviceText({ service: 'orion-durable-runs', reachable: false });
  assert.ok(away.startsWith('Hub can not reach orion-durable-runs') && away.includes('press Stop'));
  assert.strictEqual(serviceText({ service: 'orion-durable-runs', reachable: true }), 'orion-durable-runs answers again. Your message goes on.');
});
