const test = require('node:test');
const assert = require('node:assert/strict');

let JSDOM;
try {
  ({ JSDOM } = require('jsdom'));
} catch (err) {
  JSDOM = null;
}

const describe = JSDOM ? test : test.skip;

// Deterministic clock: the pill's arming watcher runs on setInterval, so the tests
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
  win.performance.now = () => now;
  return {
    // A throttled hidden tab: time passes and each timer fires once, not once per period.
    throttled(ms) {
      now += ms;
      for (const [id, t] of [...timers.entries()]) {
        if (!timers.has(id)) continue;
        t.fn();
        t.at = now + t.ms;
      }
    },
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
      <div id="cabinetSonification"><button id="cabinetSoundListen"></button><button id="cabinetSoundStop"></button><button id="cabinetSoundPause"></button><button id="cabinetSoundReplay"></button><input id="cabinetSoundSeek" type="range"><select id="cabinetSoundMode"></select></div>
    </section>
    <div id="sonificationPill">
      <button id="sonificationPlay" aria-pressed="false"><svg id="sonificationIconPlay"></svg><svg id="sonificationIconStop" class="hidden"></svg><span id="sonificationPlayLabel">Play</span></button>
      <button id="sonificationOpenModal">Options</button>
    </div>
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
      // A real Listen arms only if audio allows it; the tests decide per case. In
      // history mode the real Instrument refuses until its buffer is loaded
      // ('No calibrated history available') -- mirror that gate.
      if (instrument.mode === 'history' && !instrument.history) return;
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
    ensureSensorHistory() { calls.push(['ensureSensorHistory']); },
  };
  dom.window.syncDebugModalScrollLock = () => calls.push(['scrollLock']);

  delete require.cache[require.resolve('./cabinet-sonification-pill.js')];
  const mod = require('./cabinet-sonification-pill.js');
  // jsdom never fires DOMContentLoaded without runScripts, so mount explicitly.
  const api = mod.mount();
  const notice = () => {
    const el = dom.window.document.getElementById('sonificationModalNotice');
    return el.hidden ? '' : el.textContent;
  };
  const playLabel = () => dom.window.document.getElementById('sonificationPlayLabel').textContent;
  const ariaPressed = () => dom.window.document.getElementById('sonificationPlay').getAttribute('aria-pressed');
  const playClass = () => dom.window.document.getElementById('sonificationPlay').className;
  return {dom, doc: dom.window.document, win: dom.window, calls, api, clock, instrument, notice,
    playLabel, ariaPressed, playClass,
    armed: () => armedPayload, setPayload: (p) => { currentPayload = p; }};
}

const freshPayload = {ok: true, age_sec: 1, snapshot: {status: 'ok'}};

describe('Play arms live at the instrument\'s settings without opening anything', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.api.isWanted(), true);
  // Latest-only polling, no history fetches; a fresh payload arms immediately.
  assert.ok(t.calls.some((c) => c[0] === 'activateLatest'));
  assert.equal(t.calls.filter((c) => c[0] === 'activate').length, 0);
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.equal(t.armed(), freshPayload);
  assert.equal(t.notice(), '');
  // The button reads as playing: pressed, Stop label, emerald.
  assert.equal(t.ariaPressed(), 'true');
  assert.equal(t.playLabel(), 'Stop');
  assert.match(t.playClass(), /text-emerald-200/);
  // The icon swap rides the .hidden utility class, not the hidden attribute: SVG
  // elements do not implement `hidden`, so an attribute/expando there never paints.
  const iconPlay = t.doc.getElementById('sonificationIconPlay');
  const iconStop = t.doc.getElementById('sonificationIconStop');
  assert.equal(iconPlay.classList.contains('hidden'), true);
  assert.equal(iconStop.classList.contains('hidden'), false);
});

describe('the play icon returns when stopped, and the swap never uses the hidden attribute', async () => {
  const t = fresh({payload: freshPayload});
  const play = t.doc.getElementById('sonificationPlay');
  const iconPlay = t.doc.getElementById('sonificationIconPlay');
  const iconStop = t.doc.getElementById('sonificationIconStop');
  assert.equal(iconPlay.classList.contains('hidden'), false);
  assert.equal(iconStop.classList.contains('hidden'), true);
  play.click();
  assert.equal(iconPlay.classList.contains('hidden'), true);
  assert.equal(iconStop.classList.contains('hidden'), false);
  // Nothing wrote a hidden attribute/property onto the SVGs themselves.
  assert.equal(iconPlay.hasAttribute('hidden'), false);
  assert.equal(iconStop.hasAttribute('hidden'), false);
  play.click();
  assert.equal(iconPlay.classList.contains('hidden'), false);
  assert.equal(iconStop.classList.contains('hidden'), true);
});

describe('the modal is a view: opening neither starts nor stops playback', async () => {
  const t = fresh({payload: freshPayload});
  // Open with nothing playing: no Listen, but the poller keeps the panel live.
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.api.isOpen(), true);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  assert.ok(t.calls.some((c) => c[0] === 'activateLatest'));
  // And with sound already running, opening keeps it running.
  const t2 = fresh({payload: freshPayload});
  t2.doc.getElementById('sonificationPlay').click();
  const listensBefore = t2.calls.filter((c) => c[0] === 'listen').length;
  t2.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t2.instrument.armed, true);
  assert.equal(t2.calls.filter((c) => c[0] === 'stop').length, 0);
  assert.equal(t2.calls.filter((c) => c[0] === 'listen').length, listensBefore);
});

describe('closing gives the panel back without touching playback', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.api.holdsPanel(), false);
  // Restored inside the Cabinet section, at its marked home slot.
  const panel = t.doc.getElementById('cabinetSonification');
  assert.equal(panel.parentElement.id, 'cabinet');
  assert.equal(t.doc.getElementById('sonificationPanelHome'), null);
  // Sound keeps playing with the modal closed -- that is the whole point of the split.
  assert.equal(t.instrument.armed, true);
  assert.equal(t.calls.filter((c) => c[0] === 'stop').length, 0);
  // And the poller stays up: live playback dies without its 1 Hz feed.
  assert.equal(t.calls.filter((c) => c[0] === 'deactivate').length, 0);
});

describe('closing with nothing playing stands the poller down', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalBackdrop').click();
  assert.equal(t.instrument.armed, false);
  // The Cabinet section is hidden and nothing wants sound: poller stands down.
  assert.ok(t.calls.some((c) => c[0] === 'deactivate'));
});

describe('the pill toggles: a second press stops and stands the poller down', async () => {
  const t = fresh({payload: freshPayload});
  const play = t.doc.getElementById('sonificationPlay');
  play.click();
  assert.equal(t.instrument.armed, true);
  play.click();
  assert.equal(t.api.isWanted(), false);
  assert.ok(t.calls.some((c) => c[0] === 'stop' && c[1] === 'Stopped from pill'));
  assert.equal(t.instrument.armed, false);
  assert.ok(t.calls.some((c) => c[0] === 'deactivate'));
  assert.equal(t.ariaPressed(), 'false');
  assert.equal(t.playLabel(), 'Play');
  assert.match(t.playClass(), /text-gray-300/);
});

describe('the play button shows waiting, not playing, while audio has not armed', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.audioFails = true;
  t.doc.getElementById('sonificationPlay').click();
  // Wanted but never armed: amber Stop, pressed -- the button says "I'm trying".
  assert.equal(t.ariaPressed(), 'true');
  assert.equal(t.playLabel(), 'Stop');
  assert.match(t.playClass(), /text-amber-200/);
});

describe('the watcher belongs to wanted, not the modal: dropouts re-arm with it closed', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.instrument.armed, true);
  // A sensor dropout stops the instrument; with the modal closed the watcher is still
  // running (it belongs to playback intent) and re-arms on its own.
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 2);
});

describe('a stale payload retries without any modal open', async () => {
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}});
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  assert.ok(t.calls.some((c) => c[0] === 'activateLatest'));
  // The reason lives in the button's tooltip when nothing is open.
  assert.match(t.doc.getElementById('sonificationPlay').title, /sensors are not reporting fresh data/);
  t.clock.advance(500);
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  t.setPayload(freshPayload);
  t.clock.advance(500);
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.match(t.doc.getElementById('sonificationPlay').title, /is playing/);
});

describe('audio that will not start gives up with a reason, not silently', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.audioFails = true;
  t.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 8; i++) t.clock.advance(500);
  assert.match(t.doc.getElementById('sonificationPlay').title, /audio would not start/);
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
  t.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 8; i++) t.clock.advance(500);
  // Sensors dark, not audio broken: the waiting reason stays and no attempts are spent.
  assert.match(t.doc.getElementById('sonificationPlay').title, /sensors are not reporting fresh data/);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  assert.ok(t.clock.pending() > 0); // still watching, ready for recovery
});

describe('her own Stop in the panel ends auto-arming everywhere', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // She presses Stop in the borrowed panel: wanted clears, so nothing re-arms --
  // and the pill flips back to Play to show it.
  t.instrument.stop('Stopped');
  t.doc.getElementById('cabinetSoundStop').click();
  assert.equal(t.api.isWanted(), false);
  assert.equal(t.playLabel(), 'Play');
  t.clock.advance(4000);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 1); // only the pill's arm
  assert.equal(t.instrument.armed, false);
});

describe('Listen in the panel turns the pill to Stop and restores recovery', async () => {
  const t = fresh({payload: freshPayload});
  // She never touched the pill; she opens the modal and presses Listen there.
  t.doc.getElementById('sonificationOpenModal').click();
  t.instrument.listen();
  t.doc.getElementById('cabinetSoundListen').click();
  assert.equal(t.api.isWanted(), true);
  assert.equal(t.playLabel(), 'Stop');
  // A dropout now re-arms even though the pill was never pressed.
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true);
});

describe('the Listen budget counts consecutive failures, not every arm in a session', async () => {
  // Seven transient dropouts, each of which re-arms successfully. A cumulative budget
  // would run out after five and blame audio ("could not start") on the sixth; a
  // confirmed arm resets it, so recovery stays alive for the whole session.
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.instrument.armed, true);
  for (let dropout = 0; dropout < 7; dropout++) {
    t.instrument.stop('Fresh poll timed out'); // the instrument disarms itself
    t.clock.advance(1000); // one tick re-arms, the next sees it and clears the budget
    assert.equal(t.instrument.armed, true, `dropout ${dropout + 1} re-armed`);
  }
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 8); // play + 7 recoveries
  assert.ok(!/audio would not start/.test(t.doc.getElementById('sonificationPlay').title));
  assert.ok(t.clock.pending() > 0); // still watching
});

describe('a stray click on panel text changes nothing', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.instrument.armed, true);
  // A click that lands on the panel itself (its prose, status line, debug summary) is
  // not her deciding anything -- only a real control counts.
  t.doc.getElementById('cabinetSonification').click();
  t.instrument.stop('Fresh poll timed out');
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true, 'recovery survived a non-control click');
});

describe('changing options in the modal never touches playback intent', async () => {
  const t = fresh({payload: freshPayload, mode: 'live'});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  // She switches to history in the borrowed panel (the select's own binding lives in
  // cabinet-sonification.js mount(), which this harness doesn't run; setMode mirrors
  // what that handler would do).
  t.instrument.setMode('history');
  t.doc.getElementById('cabinetSoundMode').dispatchEvent(new t.win.Event('change', {bubbles: true}));
  assert.equal(t.api.isWanted(), true);
  assert.equal(t.playLabel(), 'Stop');
  t.doc.getElementById('sonificationModalClose').click();
  assert.equal(t.instrument.mode, 'history');
  assert.equal(t.api.isWanted(), true);
});

describe('history playback arms from its buffer, not from sensor freshness', async () => {
  // The pill armed latest-only, so history mode has no buffer yet. The watcher asks
  // for it once and judges the arm by the buffer: a stale live payload must not make
  // it blame the sensors while a history session is waiting to load.
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}, mode: 'history'});
  t.doc.getElementById('sonificationPlay').click();
  // play() arms the buffer and the watcher asks again if it is still missing; both hit
  // ensureSensorHistory, whose own contract is a cheap no-op when already loaded.
  assert.ok(t.calls.some((c) => c[0] === 'ensureSensorHistory'));
  assert.ok(t.calls.filter((c) => c[0] === 'ensureSensorHistory').length <= 2);
  assert.ok(!/sensors are not reporting/.test(t.doc.getElementById('sonificationPlay').title));
  // The buffer lands; the next tick arms from it.
  t.instrument.history = {window: '24h'};
  t.clock.advance(500);
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.equal(t.instrument.armed, true);
});

describe('Escape closes the modal and keeps sound playing', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationPlay').click();
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.dispatchEvent(new t.win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.doc.getElementById('cabinetSonification').parentElement.id, 'cabinet');
  assert.equal(t.instrument.armed, true);
});

describe('closing clears the watcher only when nothing wants sound', async () => {
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}});
  t.doc.getElementById('sonificationPlay').click(); // wanted, waiting on sensors
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('sonificationModalClose').click();
  // Still wanted: the watcher outlives the modal so a landing payload arms.
  assert.ok(t.clock.pending() > 0);
  t.setPayload(freshPayload);
  t.clock.advance(500);
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  // Now she stops: watcher and timers gone, nothing re-arms.
  t.doc.getElementById('sonificationPlay').click();
  const listens = t.calls.filter((c) => c[0] === 'listen').length;
  t.clock.advance(5000);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, listens);
  assert.equal(t.clock.pending(), 0);
});

describe('the pill exposes what the poller guard needs', async () => {
  const t = fresh({payload: freshPayload});
  assert.equal(typeof t.api.wantsPlayback, 'function');
  assert.equal(t.api.wantsPlayback(), false);
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.api.wantsPlayback(), true);
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.api.wantsPlayback(), false);
});

describe('sensors dark for two minutes gives up loudly and stands everything down', async () => {
  // Review Q4: a sensor lane that goes dark must not poll forever with no consumer,
  // and the give-up must be visible -- tooltip keeps the reason even though `wanted`
  // is cleared (the modal may never have been open).
  const t = fresh({payload: null});
  t.doc.getElementById('sonificationPlay').click(); // the click itself runs tick #1
  assert.equal(t.api.isWanted(), true);
  // 119.5 s in: still wanted, still watching, reason shown.
  for (let i = 0; i < 239; i++) t.clock.advance(500);
  assert.equal(t.api.isWanted(), true);
  assert.match(t.doc.getElementById('sonificationPlay').title, /sensors are not reporting fresh data/);
  // At 120 s (GIVE_UP_MS) it gives up.
  t.clock.advance(500);
  assert.equal(t.api.isWanted(), false);
  assert.equal(t.clock.pending(), 0); // watcher stood down
  assert.ok(t.calls.some((c) => c[0] === 'deactivate')); // poller stood down too
  assert.equal(t.playLabel(), 'Play');
  assert.match(t.doc.getElementById('sonificationPlay').title, /Playback gave up \(sensors dark\)/);
  // Recovery still works: a payload landing after give-up does nothing until she presses Play.
  t.setPayload(freshPayload);
  t.clock.advance(5000);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  t.doc.getElementById('sonificationPlay').click();
  assert.ok(t.calls.some((c) => c[0] === 'listen'));
  assert.doesNotMatch(t.doc.getElementById('sonificationPlay').title, /gave up/);
});

describe('sound that starts without the pill repaints it, and pressing it stops', async () => {
  // Review Q2: Listen in the Cabinet subtab (or any external start) must not leave a
  // gray "Play" next to audible sound. cabinet-sonification.js calls pill.render()
  // from onChange; here we drive render() directly, then check the click path.
  const t = fresh({payload: freshPayload});
  assert.equal(t.playLabel(), 'Play');
  t.instrument.armed = true; // started somewhere else entirely
  t.api.render();
  assert.equal(t.playLabel(), 'Stop');
  assert.equal(t.ariaPressed(), 'true');
  assert.match(t.playClass(), /text-emerald-200/);
  // Pressing it now stops rather than re-playing: no new listen, a stop is issued.
  t.doc.getElementById('sonificationPlay').click();
  assert.ok(t.calls.some((c) => c[0] === 'stop'));
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  assert.equal(t.playLabel(), 'Play');
});

describe('a finished history buffer stands the watcher down instead of replaying forever', async () => {
  // The instrument marks a natural finish (Instrument.finished); re-arming there would
  // reset positionSec and loop the 60 s buffer under a still-wanted pill.
  const t = fresh({payload: freshPayload, mode: 'history'});
  t.instrument.history = {window: '24h'};
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.instrument.armed, true);
  // It finishes: stop + finished flag, as the real tick() does at DURATION_SEC.
  t.instrument.finished = true;
  t.instrument.stop('History complete — Replay to restart');
  t.clock.advance(500);
  assert.equal(t.api.isWanted(), false); // the want ends with the window
  assert.equal(t.playLabel(), 'Play');
  assert.equal(t.clock.pending(), 0); // watcher stood down
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 1); // no replay attempts
  assert.match(t.notice(), /historical playback finished/i);
});

describe('the live-feed exemption is mode-aware', async () => {
  // Review Q5: a wanted history session plays from its buffer and must not keep the
  // 1 Hz latest/ambient/cooling poll alive; wantsPlayback still guards "don't silence".
  const t = fresh({payload: freshPayload});
  assert.equal(t.api.needsLiveFeed(), false);
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.api.needsLiveFeed(), true); // live want needs the feed
  t.instrument.mode = 'history';
  assert.equal(t.api.needsLiveFeed(), false); // history want does not
  assert.equal(t.api.wantsPlayback(), true);  // but its sound is still wanted
});

describe('a wanted session switching back to live re-arms the stood-down poller', async () => {
  // The feed stands down during history (Q5); switching back must bring it back --
  // guarded by isActive() so it fires once, not every 500 ms.
  const t = fresh({payload: freshPayload});
  let active = true;
  const sensorsStub = t.win.OrionCabinetSensors;
  const baseActivateLatest = sensorsStub.activateLatest;
  sensorsStub.isActive = () => active;
  // The real activateLatest() sets state.active; mirror that so the guard is tested
  // against a feed that actually comes back up, not one stuck down.
  sensorsStub.activateLatest = function () { active = true; return baseActivateLatest.apply(this, arguments); };
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.calls.filter((c) => c[0] === 'activateLatest').length, 1);
  t.instrument.mode = 'history';
  active = false; // the poller stood down as unused
  t.instrument.armed = false;
  t.instrument.history = {window: '24h'};
  t.clock.advance(500);
  assert.equal(t.calls.filter((c) => c[0] === 'activateLatest').length, 1); // history: no re-arm
  t.instrument.mode = 'live';
  t.instrument.finished = false;
  t.clock.advance(500);
  assert.equal(t.calls.filter((c) => c[0] === 'activateLatest').length, 2); // back live: once
  t.clock.advance(500);
  assert.equal(t.calls.filter((c) => c[0] === 'activateLatest').length, 2); // not every tick
});

describe('Stop or Pause in the Cabinet section sticks while the pill is playing', async () => {
  // The panel is at home in the section here, never borrowed. A modal-only listener
  // missed these clicks and the watcher re-armed the sound she had just stopped.
  for (const id of ['cabinetSoundStop', 'cabinetSoundPause']) {
    const t = fresh({payload: freshPayload, sectionHidden: false});
    t.doc.getElementById('sonificationPlay').click();
    t.doc.getElementById(id).click();
    t.instrument.stop('Stopped');
    t.clock.advance(4000);
    assert.equal(t.api.isWanted(), false, id);
    assert.equal(t.instrument.armed, false, id);
  }
});

describe('a slow history load spends no Listen attempts, and a failed one gives up', async () => {
  const t = fresh({payload: freshPayload, mode: 'history'});
  t.doc.getElementById('sonificationPlay').click();
  t.clock.advance(10000);
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  assert.match(t.doc.getElementById('sonificationPlay').title, /history is still loading/);
  t.instrument.historyNote = 'History unavailable';
  t.clock.advance(500);
  assert.equal(t.api.isWanted(), false);
  assert.match(t.doc.getElementById('sonificationPlay').title, /history did not load/);
});

describe('audio that fails slowly still runs out of attempts', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.listen = function () { t.calls.push(['listen']); this.starting = true; };
  t.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 8; i++) {
    t.clock.advance(500); // still starting at this tick
    t.instrument.starting = false; // then the resume fails
    t.clock.advance(500);
  }
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 5);
  assert.equal(t.api.isWanted(), false);
});

describe('a window already playing when the pill takes over still plays once', async () => {
  const t = fresh({payload: freshPayload, mode: 'history', playing: true});
  t.instrument.history = {window: '24h'};
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.getElementById('cabinetSoundListen').click();
  t.instrument.finished = true;
  t.instrument.stop('History complete — Replay to restart');
  t.clock.advance(1000);
  assert.equal(t.instrument.armed, false);
  assert.equal(t.api.isWanted(), false);
});

describe('real poller: history is refetched whenever the instrument lacks it', async () => {
  const dom = new JSDOM('<section id="cabinet" class="hidden"></section>', {url: 'http://localhost/'});
  global.window = dom.window;
  global.document = dom.window.document;
  const realFetch = global.fetch;
  let historyCalls = 0, fail = false;
  global.fetch = async (url) => {
    const history = String(url).includes('/sensors/history');
    if (history) historyCalls++;
    if (history && fail) return {ok: false, status: 503, json: async () => ({})};
    return {ok: true, status: 200, json: async () => ({ok: true, window: '24h', series: {}, points: [], stats: {}})};
  };
  const sound = {mode: 'history', history: null, receive() {}, fail() {}, stop() {},
    historyLoading() { this.history = null; }, historyFailed() { this.history = null; },
    receiveHistory(p) { this.history = p; }};
  dom.window.OrionCabinetSonification = sound;
  const settle = () => new Promise((r) => setTimeout(r, 20));
  try {
    delete require.cache[require.resolve('./cabinet-sensors.js')];
    require('./cabinet-sensors.js');
    const sensors = dom.window.OrionCabinetSensors;
    // The load lands while the poller is stood down: charts have it, instrument does not.
    sensors.ensureSensorHistory();
    sensors.ensureSensorHistory(); // already on its way: not fetched twice
    await settle();
    assert.equal(sound.history, null);
    sensors.activateLatest();
    sensors.ensureSensorHistory();
    await settle();
    assert.equal(historyCalls, 2);
    assert.ok(sound.history);
    sensors.ensureSensorHistory(); // both have it: no fetch
    assert.equal(historyCalls, 2);
    // A failed reload clears the instrument; the next ask really retries.
    fail = true;
    sensors.refresh();
    await settle();
    assert.equal(sound.history, null);
    fail = false;
    sensors.ensureSensorHistory();
    await settle();
    assert.equal(historyCalls, 4);
    assert.ok(sound.history);
    // Opening the Cabinet section must not restart history the pill is playing.
    dom.window.OrionCabinetSonificationPill = {wantsPlayback: () => true, holdsPanel: () => false};
    sensors.activate();
    assert.equal(historyCalls, 4);
    dom.window.OrionCabinetSonificationPill = null;
    sensors.deactivate();
  } finally { global.fetch = realFetch; }
});

describe('opening Options after a give-up keeps the reason on screen', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.audioFails = true;
  t.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 8; i++) t.clock.advance(500);
  t.doc.getElementById('sonificationOpenModal').click();
  assert.match(t.notice(), /press Play again/);
});

describe('an armed but muted instrument reads amber Stop with the reason', async () => {
  const t = fresh({payload: freshPayload});
  t.instrument.armed = true;
  t.instrument.audible = false;
  t.api.render();
  assert.equal(t.playLabel(), 'Stop');
  assert.match(t.playClass(), /text-amber-200/);
  assert.match(t.doc.getElementById('sonificationPlay').title, /every voice is muted or silent/);
  t.doc.getElementById('sonificationPlay').click();
  assert.equal(t.instrument.armed, false);
});

describe('dragging the seek slider does not spend the audio budget', async () => {
  const t = fresh({payload: freshPayload, mode: 'history'});
  t.instrument.history = {window: '24h'};
  t.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 12; i++) {
    t.instrument.stop('Seek paused — Listen resumes');
    t.doc.getElementById('cabinetSoundSeek').dispatchEvent(new t.win.Event('input', {bubbles: true}));
    t.clock.advance(500);
    t.instrument.stop('Seek paused — Listen resumes');
  }
  assert.equal(t.api.isWanted(), true);
  t.clock.advance(500);
  assert.equal(t.instrument.armed, true);
});

describe('a new Listen is not the last window\'s finish while audio is still starting', async () => {
  const {Instrument} = require('./cabinet-sonification.js');
  const i = new Instrument({contextFactory: () => ({currentTime: 0, state: 'suspended', resume: () => new Promise(() => {}), close: async () => {}})});
  i.finished = true;
  i.listen();
  assert.equal(i.starting, true);
  assert.equal(i.finished, false);
});

describe('the two-minute give-up is real time, not a count of throttled ticks', async () => {
  // A silent hidden tab gets one timer a minute. Counting 240 ticks there took hours.
  const t = fresh({payload: null});
  t.doc.getElementById('sonificationPlay').click();
  t.clock.throttled(60000);
  assert.equal(t.api.isWanted(), true);
  t.clock.throttled(60000);
  // Late tick at the deadline: this wake's poll has not answered yet, so it decides.
  assert.equal(t.api.isWanted(), true);
  t.api.pollSettled();
  assert.equal(t.api.isWanted(), false);
  assert.match(t.doc.getElementById('sonificationPlay').title, /sensors dark/);
  // Same deadline, but that poll brings the sensors back: play, do not give up.
  const t3 = fresh({payload: null});
  t3.doc.getElementById('sonificationPlay').click();
  t3.clock.throttled(60000);
  t3.clock.throttled(60000);
  t3.setPayload(freshPayload);
  t3.api.pollSettled();
  assert.equal(t3.instrument.armed, true);
  // And if no poll ever answers, the next late tick ends it.
  const t4 = fresh({payload: null});
  t4.doc.getElementById('sonificationPlay').click();
  for (let i = 0; i < 3; i++) t4.clock.throttled(60000);
  assert.equal(t4.api.isWanted(), false);
  // Fresh data starts the clock again: two separate dark minutes are not two minutes.
  const t2 = fresh({payload: null});
  t2.doc.getElementById('sonificationPlay').click();
  t2.clock.throttled(60000);
  t2.setPayload(freshPayload);
  t2.clock.throttled(60000);
  t2.setPayload(null);
  t2.clock.throttled(60000);
  t2.clock.throttled(60000);
  assert.equal(t2.api.isWanted(), true);
});

describe('a payload that lands while waiting on sensors is played at once', async () => {
  // In a throttled tab the next watcher tick is a minute away and the readings stale by then.
  const t = fresh({payload: null});
  t.api.pollSettled(); // nothing wanted: no effect
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 0);
  t.doc.getElementById('sonificationPlay').click();
  t.setPayload(freshPayload);
  t.api.pollSettled();
  assert.equal(t.instrument.armed, true);
  // Not waiting on sensors any more: a later payload spends no audio attempts.
  t.instrument.armed = false;
  t.api.pollSettled();
  assert.equal(t.calls.filter((c) => c[0] === 'listen').length, 1);
});

describe('history that never lands gives up, and so does history nobody can fetch', async () => {
  const t = fresh({payload: freshPayload, mode: 'history'});
  t.doc.getElementById('sonificationPlay').click();
  t.clock.advance(119500);
  assert.equal(t.api.isWanted(), true);
  t.clock.advance(500);
  assert.equal(t.api.isWanted(), false);
  assert.match(t.doc.getElementById('sonificationPlay').title, /history did not load/);
  const t2 = fresh({payload: freshPayload, mode: 'history'});
  delete t2.win.OrionCabinetSensors;
  t2.doc.getElementById('sonificationPlay').click();
  assert.equal(t2.api.isWanted(), false);
});

describe('real poller: a request that never answers times out and can be asked again', async () => {
  const dom = new JSDOM('<section id="cabinet" class="hidden"></section>', {url: 'http://localhost/'});
  global.window = dom.window;
  global.document = dom.window.document;
  const realFetch = global.fetch, realSetTimeout = global.setTimeout;
  const asked = {history: 0, latest: 0};
  let failed = 0;
  // Accepts and never answers; only the caller's own abort ends it.
  global.fetch = (url, opts) => {
    if (String(url).includes('/sensors/history')) asked.history++;
    if (String(url).includes('/sensors/latest')) asked.latest++;
    return new Promise((_, reject) => {
      if (opts.signal) opts.signal.addEventListener('abort', () => reject(new Error('aborted')));
    });
  };
  global.setTimeout = (fn, ms) => realSetTimeout(fn, ms / 1000);
  dom.window.OrionCabinetSonification = {mode: 'history', history: null, receive() {}, fail() {}, stop() {},
    historyLoading() {}, historyFailed() { failed++; }, receiveHistory() {}};
  const settle = () => new Promise((r) => realSetTimeout(r, 80));
  try {
    delete require.cache[require.resolve('./cabinet-sensors.js')];
    require('./cabinet-sensors.js');
    const sensors = dom.window.OrionCabinetSensors;
    sensors.activateLatest();
    sensors.ensureSensorHistory();
    sensors.ensureSensorHistory(); // still on its way
    assert.deepEqual(asked, {history: 1, latest: 1});
    await settle();
    assert.equal(failed, 1);
    sensors.ensureSensorHistory();
    sensors.activateLatest();
    assert.deepEqual(asked, {history: 2, latest: 2});
    sensors.deactivate();
    await settle();
  } finally { global.fetch = realFetch; global.setTimeout = realSetTimeout; }
});
