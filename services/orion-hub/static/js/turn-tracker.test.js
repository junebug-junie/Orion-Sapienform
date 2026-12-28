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

test('a retry after pool_unreachable says the GPU pool could not be reached, not that no GPU was free', () => {
  for (const reason of [
    'stance_react_failed: gpu_pool_unavailable:pool_unreachable',
    'pool_bus_unavailable',
    `${'x'.repeat(240)} gpu_pool_bus_unavailable`,
    'gpu pool unreachable: bus not connected',
  ]) {
    const said = retryText({ attempt: 1, next_attempt: 1, max_attempts: 3, waits_for_gpu: true, reason });
    assert.ok(said.startsWith('Could not reach the GPU pool for your message ('), said);
    assert.ok(said.includes('does not use up an attempt') && !said.includes('No GPU was free'));
  }
  const structured = retryText({ attempt: 1, next_attempt: 1, max_attempts: 3, waits_for_gpu: true, pool_unreachable: true, reason: 'short' });
  assert.strictEqual(structured, 'Could not reach the GPU pool for your message (short). It waits and is tried again by itself. This does not use up an attempt. You can also press Stop.');
});

function named(turns, ...ids) {
  return ids.map((correlationId) => {
    const turn = turns.start();
    turns.name({ clientTurnId: turn.id, correlationId });
    return turn;
  });
}

test('Stop on a turn that waits for the next socket asks its old one at once, and is kept until Hub says yes', () => {
  const { turns } = tracker();
  const [mine, gone] = named(turns, 'c1', 'c2');
  turns.disconnect('conn-1');
  const fresh = turns.start();
  assert.deepStrictEqual(turns.stop(null, 'conn-2').asks, [
    { connectionId: 'conn-1', turn: mine, turns: [mine] },
    { connectionId: 'conn-1', turn: gone, turns: [gone] },
    { connectionId: 'conn-2', turn: null, turns: [fresh] },
  ]);
  assert.deepStrictEqual([mine.stopHeld, gone.stopHeld, fresh.stopHeld], [true, true, false]);
  turns.stopAnswered([mine], []); // Hub restarted: it does not know the old connection
  turns.stopAnswered([gone], ['c2']);
  const { lost, stop } = turns.resume([{ correlation_id: 'c1' }]);
  assert.deepStrictEqual([lost, stop], [[gone], [mine]]);
  assert.strictEqual(gone.stopped, true); // so it ends as stopped, not as lost
});

test('a turn Hub stopped and gives back all the same is stopped again, once', () => {
  const { turns } = tracker();
  const [mine] = named(turns, 'c1');
  turns.disconnect('conn-1');
  turns.stop(mine, null);
  turns.stopAnswered([mine], [mine.id]);
  assert.deepStrictEqual(turns.resume([{ correlation_id: 'c1' }]).stop, [mine]);
  assert.deepStrictEqual(turns.resume([{ correlation_id: 'c1' }]).stop, []);
});

test('a second drop before Hub answered still asks the socket the turn is on', () => {
  const { turns } = tracker();
  const [mine] = named(turns, 'c1');
  turns.disconnect('conn-1');
  turns.disconnect('conn-2');
  assert.strictEqual(turns.stop(mine, null).asks[0].connectionId, 'conn-1');
});

test('a Stop Hub did not take is kept for the next socket for a minute, not for twenty', () => {
  for (const [later, kept] of [[30 * 1000, true], [20 * 60 * 1000, false]]) {
    const { clock, turns } = tracker();
    const [mine] = named(turns, 'c1');
    turns.stop(mine, 'conn-1');
    turns.stopAnswered([mine], []);
    assert.strictEqual(mine.stopHeld, false);
    clock.t += later;
    turns.disconnect('conn-1');
    clock.t += 5 * 60 * 1000; // the outage itself does not end it
    assert.deepStrictEqual(turns.resume([{ correlation_id: 'c1' }]).stop, kept ? [mine] : []);
  }
});

test('the socket going away under the click keeps the Stop', () => {
  const { turns } = tracker();
  const [mine] = named(turns, 'c1');
  turns.stop(mine, 'conn-1');
  turns.disconnect('conn-1');
  turns.stopAnswered([mine], []);
  assert.strictEqual(mine.stopHeld, true);
});

test('Stop all marks only the turns Hub stopped: a running Quick turn goes on', () => {
  const { turns } = tracker();
  const [mine] = named(turns, 'c1');
  const quick = turns.start();
  const [ask] = turns.stop(null, 'conn-1').asks;
  turns.stopAnswered(ask.turns, ['c1']);
  assert.deepStrictEqual([mine.stopped, quick.stopped], [true, false]);
});

test('Stop asks Hub when the page knows of no turn, and nobody when there is no connection', () => {
  const { turns } = tracker();
  assert.deepStrictEqual(turns.stop(null, 'conn-1'), { wanted: [], asks: [{ connectionId: 'conn-1', turn: null, turns: [] }] });
  assert.deepStrictEqual(turns.stop(null, null).asks, []);
  const turn = turns.start(); // sent before Hub named this connection
  assert.deepStrictEqual(turns.stop(turn, null).asks, []);
  assert.deepStrictEqual(turns.resume([]).stop, [turn]);
});

test('a service that is away is named, with what happens to the message', () => {
  const away = serviceText({ service: 'orion-durable-runs', reachable: false });
  assert.ok(away.startsWith('Hub can not reach orion-durable-runs') && away.includes('press Stop'));
  assert.strictEqual(serviceText({ service: 'orion-durable-runs', reachable: true }), 'orion-durable-runs answers again. Your message goes on.');
});
