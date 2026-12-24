const test = require('node:test');
const assert = require('node:assert/strict');
const {describe} = require('./camera-switch.js');

test('it says off only for a confirmed off, and then offers on', () => {
  const off = describe({state: 'off', note: 'stored'});
  assert.equal(off.action, 'on');
  assert.match(off.text, /^Laptop camera: off\. Orion has a note/);
  for (const state of ['on', 'closing', 'unknown', undefined]) {
    const d = describe({state});
    assert.equal(d.action, 'off');
    assert.doesNotMatch(d.text, /camera: off/);
  }
});

test('a closed shutter is still on', () => {
  assert.equal(describe({state: 'on', eye_state: 'covered'}).text, 'Laptop camera: on, but its shutter is closed.');
});

test('a note that did not save is said, and the button repeats the same action', () => {
  for (const state of ['off', 'on']) {
    const d = describe({state, note: 'failed', error: 'not saved'});
    assert.deepEqual([d.action, d.button, d.text, d.warn], [state, 'Save the note again', 'not saved', true]);
  }
});
