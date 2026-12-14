const test = require('node:test');
const assert = require('node:assert/strict');

let JSDOM;
try {
  ({ JSDOM } = require('jsdom'));
} catch (err) {
  JSDOM = null;
}

const describe = JSDOM ? test : test.skip;

// Deterministic clock: the modal's arming watcher runs on setInterval, so the tests
// drive it by hand instead of sleeping.
function fakeClock(win) {
  let now = 0;
  let nextId = 1;
  const timers = new Map();
  win.setInterval = (fn, ms) => {
    const id = nextId++;
    timers.set(id, {fn, ms, at: now + ms});
    return id;
  };
  win.clearInterval = (id) => timers.delete(id);
  return {
    advance(ms) {
      const target = now + ms;
      for (;;) {
        const due = [...timers.entries()]
          .filter(([, t]) => t.at <= target)
          .sort((a, b) => a[1].at - b[1].at);
        if (!due.length) break;
        const [id, t] = due[0];
        now = t.at;
        if (!timers.has(id)) continue;
        t.fn();
        if (!timers.has(id)) continue;
        t.at = now + t.ms;
      }
      now = target;
    },
    pending: () => timers.size,
  };
}

function fresh({payload = null, payloadCanRefresh = false, sectionHidden = true, mode = 'live', playing = false} = {}) {
  const dom = new JSDOM(`<!doctype html><html><body>
    <section id="cabinet" class="${sectionHidden ? 'hidden' : ''}">
      <div id="cabinetSonification"><button id="cabinetSoundListen"></button><button id="cabinetSoundStop"></button><select id="cabinetSoundMode"></select></div>
    </section>
    <button id="sonificationOpenModal">Sonification</button>
    <div id="sonificationModalRoot" class="hidden" aria-hidden="true">
      <div id="sonificationModalBackdrop"></div>
      <div id="sonificationModalDialog"><button id="sonificationModalClose">Close</button></div>
      <div id="sonificationModalNotice" role="status" hidden></div>
      <div id="sonificationModalBody"></div>
    </div>
  </body></html>`, { url: 'http://localhost/' });
  global.window = dom.window;
  global.document = dom.window.document;
  const clock = fakeClock(dom.window);

  const calls = [];
  let lastReceived = null, armedPayload = null;
  let currentPayload = payload;
  const instrument = {
    mode,
    armed: playing,
    starting: false,
    // Mirrors the real Instrument: a mode change disarms (cabinet-sonification.js
    // setMode -> stop('Mode changed — press Listen')).
    setMode(next) { calls.push(['setMode', next]); this.armed = false; this.mode = next; },
    receive(payload) { calls.push(['receive', payload]); lastReceived = payload; },
    listen() {
      calls.push(['listen']);
      armedPayload = lastReceived;
      // A real Listen arms only if audio allows it; the tests decide per case.
      if (!instrument.audioFails) instrument.armed = true;
    },
    stop(reason) { calls.push(['stop', reason]); this.armed = false; },
    fail() { calls.push(['fail']); },
    audioFails: false,
  };
  dom.window.OrionCabinetSonification = instrument;
  dom.window.OrionCabinetSensors = {
    getLatest: () => currentPayload,
    activate() { calls.push(['activate']); },
    activateLatest() { calls.push(['activateLatest']); if (payloadCanRefresh) currentPayload = freshPayload; },
    deactivate() { calls.push(['deactivate']); },
  };
  dom.window.syncDebugModalScrollLock = () => calls.push(['scrollLock']);

  delete require.cache[require.resolve('./cabinet-sonification-modal.js')];
  const mod = require('./cabinet-sonification-modal.js');
  // jsdom never fires DOMContentLoaded without runScripts, so mount explicitly.
  const api = mod.mount();
  const notice = () => {
    const el = dom.window.document.getElementById('sonificationModalNotice');
    return el.hidden ? '' : el.textContent;
  };
  return {dom, doc: dom.window.document, win: dom.window, calls, api, clock, instrument, notice,
    armed: () => armedPayload, setPayload: (p) => { currentPayload = p; }};
}

const freshPayload = {ok: true, age_sec: 1, snapshot: {status: 'ok'}};

describe('the Sonification button borrows the one instrument panel into the modal', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.api.isOpen(), true);
  assert.equal(t.doc.getElementById('cabinetSonification').parentElement.id, 'sonificationModalBody');
  // One panel only -- the Cabinet section keeps its home marker, never a second copy.
  assert.equal(t.doc.querySelectorAll('#cabinetSonification').length, 1);
  assert.ok(t.doc.getElementById('sonificationPanelHome'));
  assert.equal(t.doc.getElementById('sonificationModalRoot').getAttribute('aria-hidden'), 'false');
  assert.deepEqual(t.calls.find((c) => c[0] === 'setMode'), ['setMode', 'live']);
  // A fresh last payload arms playback immediately, at defaults.
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.equal(t.armed(), freshPayload);
  assert.equal(t.notice(), '');
});

describe('opening the modal polls latest only, never the three history fetches', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.ok(t.calls.some((c) => c[0] === 'activateLatest'));
  assert.equal(t.calls.filter((c) => c[0] === 'activate').length, 0);
});

describe('closing gives the panel back and stops playback', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.api.holdsPanel(), false);
  // Restored inside the Cabinet section, at its marked home slot.
  const panel = t.doc.getElementById('cabinetSonification');
  assert.equal(panel.parentElement.id, 'cabinet');
  assert.equal(t.doc.getElementById('sonificationPanelHome'), null);
  assert.ok(t.calls.some((c) => c[0] === 'stop' && c[1] === 'Modal closed'));
  // The Cabinet section is hidden, so the poller stands down too.
  assert.ok(t.calls.some((c) => c[0] === 'deactivate'));
});

describe('closing keeps the poller when the Cabinet section is on screen', async () => {
  const t = fresh({payload: freshPayload, sectionHidden: false});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalBackdrop').click();
  assert.ok(t.calls.some((c) => c[0] === 'stop'));
  assert.equal(t.calls.filter((c) => c[0] === 'deactivate').length, 0);
});

describe('closing puts the instrument back in the mode it was in', async () => {
  const t = fresh({payload: freshPayload, mode: 'history'});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.mode, 'live');
  t.doc.getElementById('sonificationModalClose').click();
  assert.deepEqual(t.calls.filter((c) => c[0] === 'setMode'), [['setMode', 'live'], ['setMode', 'history']]);
  // The Cabinet section is hidden, so history playback is not resumed into a panel
  // its own visibility observer would stop a beat later.
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 1);
});

describe('closing resumes playback she had running when the section is on screen', async () => {
  const t = fresh({payload: freshPayload, mode: 'history', playing: true, sectionHidden: false});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.instrument.mode, 'history');
  // Stop on close, then a resumed Listen -- she hears what she had before.
  assert.ok(t.calls.some((c) => c[0] === 'stop' && c[1] === 'Modal closed'));
  assert.equal(t.instrument.armed, true);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 2);
});

describe('a hidden ancestor (closed biometrics modal) means no resume, poller stands down', async () => {
  // #cabinet lives inside #biometricsModalRoot; closing that modal leaves the section's
  // own class untouched, so on-screen must be judged up the ancestor chain.
  const t = fresh({payload: freshPayload, mode: 'history', playing: true, sectionHidden: false});
  const rootEl = t.doc.createElement('div');
  rootEl.id = 'biometricsModalRoot';
  rootEl.className = 'hidden';
  // Re-parent #cabinet under the hidden modal root, as the real page has it.
  const cabinet = t.doc.getElementById('cabinet');
  t.doc.body.appendChild(rootEl);
  rootEl.appendChild(cabinet);
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.instrument.armed, false); // no resume into an off-screen panel
  assert.ok(t.calls.some((c) => c[0] === 'deactivate')); // poller stands down too
});

describe('a stale payload keeps retrying while the modal stays open', async () => {
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  assert.ok(t.calls.some((c) => c[0] === 'activateLatest'));
  assert.equal(t.api.isOpen(), true);
  assert.match(t.notice(), /not reporting fresh data/);
  // The poller lands a fresh payload; the watcher arms without another click.
  t.clock.advance(500);
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  t.setPayload(freshPayload);
  t.clock.advance(500);
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.equal(t.notice(), '');
});

describe('a sensor dropout mid-playback re-arms on its own', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // Poll failure path: the instrument disarms itself and says why.
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 2);
});

describe('her own Stop sticks: touching the panel ends auto-arming', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // She presses Stop in the borrowed panel (the click is what the modal watches), and
  // the instrument disarms.
  t.instrument.stop('Stopped');
  t.doc.getElementById('cabinetSoundStop').click();
  t.clock.advance(4000);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 1); // only the open-time arm
  assert.equal(t.instrument.armed, false);
});

describe('the Listen budget counts consecutive failures, not every arm in a session', async () => {
  // Seven transient dropouts, each of which re-arms successfully. A cumulative budget
  // would run out after five and blame audio ("could not start") on the sixth; a
  // confirmed arm resets it, so recovery stays alive for the whole session.
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  for (let dropout = 0; dropout < 7; dropout++) {
    t.instrument.stop('Fresh poll timed out'); // the instrument disarms itself
    t.clock.advance(1000); // one tick re-arms, the next sees it and clears the budget
    assert.equal(t.instrument.armed, true, `dropout ${dropout + 1} re-armed`);
  }
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 8); // open + 7 recoveries
  assert.equal(t.notice(), ''); // never fell through to the audio notice
  assert.ok(t.clock.pending() > 0); // still watching
});

describe('a stray click on panel text does not end auto-arming for the session', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // A click that lands on the panel itself (its prose, status line, debug summary) is
  // not her deciding anything -- only a real control (button/select/input) stands down.
  t.doc.getElementById('cabinetSonification').click();
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true, 'recovery survived a non-control click');
});

describe('pressing Listen hands auto-recovery back after her own Stop', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // She presses Stop (a real control): auto-arming stands down and stays down.
  t.instrument.stop('Stopped');
  t.doc.getElementById('cabinetSoundStop').click();
  t.clock.advance(4000);
  assert.equal(t.instrument.armed, false);
  const stops = t.calls.filter((c) => c[0] === 'listen').length;
  // Then she presses Listen: she wants sound again, so the watcher re-arms on its own.
  t.doc.getElementById('cabinetSoundListen').click();
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true, 'Listen restored auto-recovery');
  assert.ok(t.calls.filter((c) => c[0] === 'listen').length > stops);
});

describe('audio that will not start gives up with a reason, not silently', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.audioFails = true;
  t.doc.getElementById('sonificationOpenModal').click();
  for (let i = 0; i < 8; i++) t.clock.advance(500);
  assert.match(t.notice(), /could not start/);
  assert.equal(t.clock.pending(), 0); // watcher stood down
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 5);
});

describe('a payload that looks fresh but has aged-out readings spends no Listen attempts', async () => {
  const t = fresh({payload: null});
  // The real instrument's own mapping decides playability; wire the pure functions in.
  const sound = require('./cabinet-sonification.js');
  t.win.OrionCabinetSound = sound;
  const aged = {ok: true, age_sec: 0, snapshot: {status: 'ok'}, sources: {a: {snapshot: {
    status: 'ok', received_at: new Date(Date.now() - 60000).toISOString(), frame: {
      magnetic: {magnitude_ut: 40}, lidar: {distance_mm: 0, status: 0}, imu: {accel_x: 0, accel_y: 0, accel_z: 9.80665}}}}}};
  t.setPayload(aged);
  t.doc.getElementById('sonificationOpenModal').click();
  for (let i = 0; i < 8; i++) t.clock.advance(500);
  // Sensors dark, not audio broken: the stale notice stays and no attempts are spent.
  assert.match(t.notice(), /not reporting fresh data/);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  assert.ok(t.clock.pending() > 0); // still watching, ready for recovery
});

describe('a mode she chose inside the modal survives close', async () => {
  const t = fresh({payload: freshPayload, mode: 'live'});
  t.doc.getElementById('sonificationOpenModal').click();
  // She switches to history in the borrowed panel: the change event marks her touch
  // (the select's own binding lives in cabinet-sonification.js mount(), which this
  // harness doesn't run), and setMode mirrors what that handler would do.
  t.instrument.setMode('history');
  t.doc.getElementById('cabinetSoundMode').dispatchEvent(new t.win.Event('change', {bubbles: true}));
  assert.equal(t.instrument.mode, 'history');
  t.doc.getElementById('sonificationModalClose').click();
  // Only the modal's own switch to live was recorded; nothing switched it back.
  assert.deepEqual(t.calls.filter((c) => c[0] === 'setMode'), [['setMode', 'live'], ['setMode', 'history']]);
  assert.equal(t.instrument.mode, 'history');
});

describe('Escape closes the modal', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.dispatchEvent(new t.win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.doc.getElementById('cabinetSonification').parentElement.id, 'cabinet');
});

describe('closing clears the watcher so nothing re-arms behind a closed modal', async () => {
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  t.setPayload(freshPayload);
  t.clock.advance(5000);
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  assert.equal(t.clock.pending(), 0);
});
