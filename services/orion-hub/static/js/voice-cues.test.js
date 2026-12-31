const test = require('node:test');
const assert = require('node:assert/strict');

const {
  PULSE_FIRST_DELAY_MS, PULSE_PERIOD_MS, secondsToHold, createSpeechGate, createWaitingPulse, playChime,
} = require('./voice-cues.js');

function fakeAudio(state = 'running') {
  const notes = [];
  const param = () => ({ value: 1, setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {}, setTargetAtTime(v) { this.value = v; } });
  const ctx = {
    state, currentTime: 10, destination: {}, gains: [],
    createGain() { const g = { gain: param(), connect() {} }; ctx.gains.push(g); return g; },
    createOscillator() { return { frequency: {}, connect() {}, start(t) { notes.push(t); }, stop() {} }; },
  };
  return { ctx, notes };
}

function fakeTimers() {
  const live = new Map();
  let id = 0;
  return {
    setTimer: (fn, ms) => { id += 1; live.set(id, { fn, ms }); return id; },
    clearTimer: (n) => live.delete(n),
    live,
    fire() { const [n, t] = [...live][0]; live.delete(n); t.fn(); return t.ms; },
  };
}

const CHUNKS = [132, 200, 360, 353]; // the 1:15pm reply, 2026-12-23
const clip = (index, durationSec, renderSec, corr = 'a', chunkChars = CHUNKS) => ({ corr, index, chunkChars, durationSec, renderSec });

test('the pulse is three notes inside a second, then again every few seconds', () => {
  const { ctx, notes } = fakeAudio();
  const timers = fakeTimers();
  const pulse = createWaitingPulse({ getContext: () => ctx, ...timers });
  pulse.set(true);
  pulse.set(true);
  assert.equal(timers.live.size, 1, 'asking twice does not start two pulses');
  assert.equal(timers.fire(), PULSE_FIRST_DELAY_MS);
  assert.equal(notes.length, 3);
  assert.ok(notes[2] - notes[0] <= 1);
  assert.equal(timers.fire(), PULSE_PERIOD_MS);
  assert.equal(notes.length, 6);
});

test('stopping the pulse stops its timer and fades the notes already on their way', () => {
  const { ctx } = fakeAudio();
  const timers = fakeTimers();
  const pulse = createWaitingPulse({ getContext: () => ctx, ...timers });
  pulse.set(true);
  timers.fire();
  pulse.set(false);
  assert.equal(timers.live.size, 0);
  assert.equal(pulse.isOn(), false);
  assert.equal(ctx.gains[0].gain.value, 0);
});

test('a page that may not make sound yet stays silent and keeps waiting', () => {
  const { ctx, notes } = fakeAudio('suspended');
  const timers = fakeTimers();
  createWaitingPulse({ getContext: () => ctx, ...timers }).set(true);
  timers.fire();
  assert.equal(notes.length, 0);
  assert.equal(timers.live.size, 1);
});

test('the voice starts after the chime has sounded', () => {
  const { ctx, notes } = fakeAudio();
  const lead = playChime(ctx);
  assert.ok(notes.length > 0);
  assert.ok(Math.max(...notes) - ctx.currentTime < lead);
});

test('a fast voice starts on its first clip', () => {
  assert.equal(secondsToHold({ parts: [{ durationSec: 8.3, renderSec: 3 }], unplayedSec: 8.3, chunkChars: CHUNKS }), 0);
  // The usual speed on a quiet host, 0.5 s per second of speech, with Hub's usual part sizes.
  assert.ok(secondsToHold({ parts: [{ durationSec: 5.3, renderSec: 2.65 }], unplayedSec: 5.3, chunkChars: [85, 165, 285, 285] }) < 0.5);
});

test('a slow voice waits', () => {
  assert.ok(secondsToHold({ parts: [{ durationSec: 7.3, renderSec: 13.4 }], unplayedSec: 7.3, chunkChars: CHUNKS }) > 30);
});

test('a held reply starts when enough has been waited, before the next clip lands', () => {
  let ms = 0;
  const gate = createSpeechGate({ now: () => ms });
  gate.begin('a');
  const queue = [];
  [[7.3, 13.4], [12.3, 28.5], [21.0, 64.4]].forEach(([durationSec, renderSec], index) => {
    ms += renderSec * 1000;
    queue.push(clip(index, durationSec, renderSec));
    gate.received(queue[index]);
  });
  const hold = gate.holdMs(queue);
  assert.ok(hold > 20000 && hold < 50000, `held ${hold} ms; the last clip lands after 63300`);
  assert.equal(gate.take(queue), null);
  ms += hold;
  assert.ok(gate.take(queue), 'the wait is over, with no new clip');
});

test('time spent waiting behind another page counts as slow', () => {
  let ms = 0;
  const gate = createSpeechGate({ now: () => ms });
  gate.begin('a');
  const queue = [clip(0, 7, 2), clip(1, 7, 2)];
  gate.received(queue[0]);
  assert.equal(gate.holdMs(queue.slice(0, 1)), 0);
  ms += 30000; // 2 s to make, 28 s in line
  gate.received(queue[1]);
  assert.ok(gate.holdMs(queue) > 0);
});

test('hushing one turn again leaves a later reply alone', () => {
  const gate = createSpeechGate();
  gate.hushAll(['a']); // she turned the voice off, then on, and asked something else
  gate.begin('b');
  gate.hush(['a']); // every step of the first turn names it again
  assert.equal(gate.isHushed('b'), false);
  assert.equal(gate.isPending(), true);
});

test('a hushed reply takes no more clips and is no longer waited for', () => {
  const gate = createSpeechGate();
  gate.begin('a');
  gate.begin('b');
  gate.hushAll(['c', null]);
  assert.equal(gate.isPending(), false);
  gate.begin('c');
  assert.equal(gate.isPending(), false, 'named before Hub began to speak it');
  assert.deepEqual(['a', 'b', 'c', null].map(gate.isHushed), [true, true, true, false]);
  gate.begin('d');
  assert.equal(gate.isPending(), true, 'the next reply is not affected');
});

// Play the reply as the page would: clips land when they are rendered, the gate says when to start.
function longestSilence(rendered) {
  let clock = 0;
  const gate = createSpeechGate({ now: () => clock * 1000 });
  const queue = [];
  gate.begin('a');
  let landed = 0;
  let playingUntil = null;
  let quietSince = null;
  let longest = 0;
  let arrive = rendered[0][1];
  while (landed < rendered.length || queue.length || playingUntil !== null) {
    clock += 0.1;
    if (landed < rendered.length && clock >= arrive) {
      const c = clip(landed, ...rendered[landed]);
      gate.received(c);
      queue.push(c);
      landed += 1;
      if (landed === rendered.length) gate.finish('a');
      else arrive += rendered[landed][1];
    }
    if (playingUntil !== null && clock >= playingUntil) {
      playingUntil = null;
      quietSince = clock;
      gate.ended(queue);
    }
    if (playingUntil === null) {
      const next = gate.take(queue);
      if (next) {
        if (quietSince !== null) longest = Math.max(longest, clock - quietSince);
        playingUntil = clock + next.clip.durationSec;
      }
    }
  }
  return longest;
}

test('the real slow reply of 2026-12-23 is spoken without a long stop', () => {
  // [seconds of speech, seconds to make it], from the Hub and speech logs.
  // Played as it arrived, this reply had stops of about 21, 52 and 42 seconds.
  const silence = longestSilence([[7.3, 13.4], [12.3, 28.5], [21.0, 64.4], [23.8, 63.3]]);
  assert.ok(silence < 1, `longest stop was ${silence.toFixed(1)}s`);
});

test('the chime comes before a reply and after a long silence, not between clips', () => {
  let ms = 0;
  const gate = createSpeechGate({ now: () => ms });
  const queue = [clip(0, 5, 1), clip(1, 5, 1)];
  assert.equal(gate.take(queue).chime, true);
  gate.ended(queue);
  assert.equal(gate.take(queue).chime, false);
  gate.ended(queue);
  ms += 10000;
  queue.push(clip(2, 5, 1));
  assert.equal(gate.take(queue).chime, true);
});

test('a reply that failed part way still plays what arrived', () => {
  const gate = createSpeechGate();
  gate.begin('a');
  const first = clip(0, 7.3, 13.4);
  gate.received(first);
  const queue = [first];
  assert.equal(gate.take(queue), null);
  gate.finish('a');
  assert.equal(gate.isPending(), false);
  assert.equal(gate.take(queue).clip, first);
});

test('a clip from a Hub that sends no plan plays at once', () => {
  const gate = createSpeechGate();
  assert.ok(gate.take([{ corr: null, chunkChars: null, durationSec: 0, renderSec: 0 }]));
});
