const test = require('node:test');
const assert = require('node:assert/strict');

let JSDOM;
try {
  ({ JSDOM } = require('jsdom'));
} catch (err) {
  JSDOM = null;
}

const describe = JSDOM ? test : test.skip;

function fresh({payload = null, sectionHidden = true} = {}) {
  const dom = new JSDOM(`<!doctype html><html><body>
    <section id="cabinet" class="${sectionHidden ? 'hidden' : ''}">
      <div id="cabinetSonification"><button id="cabinetSoundListen"></button></div>
    </section>
    <button id="sonificationOpenModal">Sonification</button>
    <div id="sonificationModalRoot" class="hidden" aria-hidden="true">
      <div id="sonificationModalBackdrop"></div>
      <div id="sonificationModalDialog"><button id="sonificationModalClose">Close</button></div>
      <div id="sonificationModalBody"></div>
    </div>
  </body></html>`, { url: 'http://localhost/' });
  global.window = dom.window;
  global.document = dom.window.document;

  const calls = [];
  let lastReceived = null, armedPayload = null;
  dom.window.OrionCabinetSonification = {
    mode: 'history',
    setMode(mode) { calls.push(['setMode', mode]); },
    receive(payload) { calls.push(['receive', payload]); lastReceived = payload; },
    listen() { calls.push(['listen']); armedPayload = lastReceived; },
    stop(reason) { calls.push(['stop', reason]); },
    fail() { calls.push(['fail']); },
  };
  dom.window.OrionCabinetSensors = {
    getLatest: () => payload,
    activate() { calls.push(['activate']); },
    deactivate() { calls.push(['deactivate']); },
  };
  dom.window.syncDebugModalScrollLock = () => calls.push(['scrollLock']);

  delete require.cache[require.resolve('./cabinet-sonification-modal.js')];
  const mod = require('./cabinet-sonification-modal.js');
  // jsdom never fires DOMContentLoaded without runScripts, so mount explicitly.
  const api = mod.mount();
  return {dom, doc: dom.window.document, win: dom.window, calls, api, armed: () => armedPayload};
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

describe('Escape closes the modal', async () => {
  const t = fresh({payload: freshPayload});
  t.doc.getElementById('sonificationOpenModal').click();
  t.doc.dispatchEvent(new t.win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  assert.equal(t.api.isOpen(), false);
  assert.equal(t.doc.getElementById('cabinetSonification').parentElement.id, 'cabinet');
});

describe('a stale or missing payload does not arm playback', async () => {
  const t = fresh({payload: {ok: true, age_sec: 30, snapshot: {status: 'ok'}}});
  t.doc.getElementById('sonificationOpenModal').click();
  assert.equal(t.calls.some((c) => c[0] === 'listen'), false);
  assert.ok(t.calls.some((c) => c[0] === 'activate'));
  assert.equal(t.api.isOpen(), true);
});
