const test = require('node:test');
const assert = require('node:assert/strict');

let JSDOM;
try {
  ({ JSDOM } = require('jsdom'));
} catch (err) {
  JSDOM = null;
}
const describe = JSDOM ? test : test.skip;
const PEAR = 'Pears rot from the inside.';

function fresh({ own = 'What do you make of this?', mode = true } = {}) {
  const dom = new JSDOM('<!doctype html><body><button id="b" class="hidden"></button><div id="p" class="hidden"></div></body>');
  global.window = dom.window;
  global.document = dom.window.document;
  delete require.cache[require.resolve('./carried-words.js')];
  const api = require('./carried-words.js');
  const button = document.getElementById('b');
  const panel = document.getElementById('p');
  const ctl = api.createController({ button, panel, ownWords: () => own, orionMode: () => mode });
  ctl.setSupported(true);
  const rows = () => Array.from(panel.querySelectorAll('.cw-row'));
  const fill = (row, values) => Object.entries(values).forEach(([k, v]) => { row.querySelector(`[data-cw="${k}"]`).value = v; });
  const press = (text) => Array.from(panel.querySelectorAll('button')).find((x) => x.textContent === text).click();
  return { api, ctl, button, panel, rows, fill, press, status: () => panel.querySelector('.cw-status').textContent };
}

describe('an ordinary message is untouched: nothing brought, nothing in the way', () => {
  const { ctl, button } = fresh({ own: '', mode: false });
  assert.equal(ctl.ready(''), true);
  assert.equal(ctl.take(), null);
  button.click();                       // opened and left empty
  assert.equal(ctl.ready(''), true);
  assert.equal(ctl.take(), null);
});

describe('what she did not say stays unsaid', () => {
  const { ctl, button, rows, fill } = fresh();
  button.click();
  fill(rows()[0], { text: `reddit user bob: ${PEAR}` });
  assert.deepEqual(ctl.take(), { parts: [{ platform: 'other', handle: '', words: 'not_said', text: `reddit user bob: ${PEAR}` }] });
});

describe('several people, one box each, and the panel is empty after sending', () => {
  const { ctl, button, panel, rows, fill, press } = fresh();
  button.click();
  fill(rows()[0], { name: ' pear_fan ', place: 'reddit', how: 'own', text: PEAR });
  press('Add another person');
  assert.equal(rows()[1].querySelector('[data-cw="place"]').value, 'reddit', 'the same thread, and she sees it');
  fill(rows()[1], { name: 'fig_tree', how: 'summary', text: 'Likes figs.' });
  press('Add another person');          // left empty: not a person
  assert.equal(ctl.ready(), true);
  assert.deepEqual(ctl.take().parts.map((p) => [p.platform, p.handle, p.words]), [['reddit', 'pear_fan', 'own'], ['reddit', 'fig_tree', 'summary']]);
  assert.equal(panel.classList.contains('hidden') && ctl.pending() === 0, true);
});

describe('a message that cannot go stays, and the panel says why', () => {
  const alone = fresh({ own: ' ' });
  alone.button.click();
  alone.fill(alone.rows()[0], { text: PEAR });
  assert.equal(alone.ctl.ready(), false);
  assert.match(alone.status(), /line of your own/);
  assert.equal(alone.ctl.ready('from the large box'), true);
  alone.ctl.setSupported(false);
  assert.equal(alone.button.classList.contains('hidden'), false, 'her words are still there');
  assert.equal(alone.ctl.ready('x'), false);
  const brain = fresh({ mode: false });
  brain.button.click();
  brain.fill(brain.rows()[0], { text: PEAR });
  assert.equal(brain.ctl.ready(), false);
  assert.match(brain.status(), /Orion or Agent mode/);
  assert.equal(brain.ctl.pending(), 1);
});

describe('closing never hides words that would still be sent', () => {
  const { button, panel, rows, fill, press, status } = fresh();
  button.click();
  fill(rows()[0], { text: PEAR });
  press('Close');
  assert.equal(panel.classList.contains('hidden'), false);
  assert.match(status(), /go with your next message/);
  press('Take out');
  assert.equal(panel.classList.contains('hidden'), true);
});

describe('a Hub that cannot keep them shows no button', () => {
  const { ctl, button } = fresh();
  assert.equal(button.classList.contains('hidden'), false);
  ctl.setSupported(false);
  assert.equal(button.classList.contains('hidden'), true);
});

test('the limits speak plainly', () => {
  const { problemWith, LIMITS } = require('./carried-words.js');
  const part = { handle: 'a', text: 'x' };
  assert.equal(problemWith([part], 'hi'), '');
  assert.match(problemWith(Array(LIMITS.parts + 1).fill(part), 'hi'), /more than 20 people/);
  assert.match(problemWith([part, { handle: 'a', text: '' }], 'hi'), /Person 2 has a name but no words/);
  assert.match(problemWith([{ handle: '', text: 'x'.repeat(LIMITS.textChars + 1) }], 'hi'), /20,000 characters/);
  assert.match(problemWith([{ handle: 'a'.repeat(LIMITS.handleChars + 1), text: 'x' }], 'hi'), /too long/);
});

describe('her message shows who said what, from the page and from Hub, and never as markup', () => {
  const { api } = fresh();
  const sent = api.buildStrip({ parts: [{ platform: 'reddit', handle: 'pear_fan', words: 'own', text: '<img src=x onerror=alert(1)>' }] });
  assert.equal(sent.querySelector('.cw-who').textContent, 'You brought words from reddit:pear_fan (their exact words)');
  assert.equal(sent.querySelector('img'), null);
  const stored = api.buildStrip({ carrier: 'juniper', parts: [{ n: 1, speaker: 'unknown', words: 'not_said', text: PEAR }] });
  assert.equal(stored.querySelector('.cw-who').textContent, 'You brought words from someone, not known who (not sure if exact)');
  assert.equal(api.buildStrip(null), null);
});
