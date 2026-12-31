'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {describe, confirmText, mount} = require('./prime-presence.js');

const state = (over) => ({presence: 'present', activation: 'low_activity', reason: 'first_start', switched_off: false, ...over});

test('the button says what Prime is doing and what a click does', () => {
  assert.deepEqual([describe(state()).label, describe(state()).off], ['Prime: resting', true]);
  assert.equal(describe(state({activation: 'wake'})).label, 'Prime: thinking');
  const off = describe(state({presence: 'off', switched_off: true}));
  assert.deepEqual([off.label, off.off], ['Prime: off', false]);
  assert.equal(describe(state({switched_off: true, activation: 'wake'})).label, 'Prime: turning off');
  const gone = describe(state({presence: 'off', reason: 'stale'}));
  assert.equal(gone.label, 'Prime: no word');
  for (const reason of ['stale', 'not_stored']) {
    const asked = describe(state({presence: 'off', reason, switched_off: true}));
    assert.deepEqual([asked.label, asked.off], ['Prime: off, not confirmed', false]);  // it may still be thinking
  }
});

test('the confirm says what stops and what does not', () => {
  assert.match(confirmText(true), /no new thought[\s\S]*Nothing is lost[\s\S]*still talks with you/);
  assert.match(confirmText(false), /where it stopped/);
});

test('click, confirm, post, draw; a failed read never looks like on', async () => {
  const listeners = {};
  const button = {textContent: '', title: '', disabled: false, addEventListener: (n, fn) => { listeners[n] = fn; }};
  const calls = [];
  let reply = {ok: true, body: state()};
  let said = null;
  Object.assign(globalThis, {
    document: {hidden: false, getElementById: () => button, addEventListener: () => {}},
    confirm: () => true, prompt: () => said, alert: () => {}, setInterval: () => 0,
    fetch: async (url, options) => { calls.push([url, options]); return {ok: reply.ok, status: 503, json: async () => reply.body}; },
  });
  const ui = mount();
  await new Promise((r) => setImmediate(r));
  assert.equal(button.textContent, 'Prime: resting');
  reply = {ok: true, body: state({presence: 'off', switched_off: true})};
  await listeners.click();
  assert.equal(calls.length, 1);  // Cancel sends nothing
  said = ' a quiet evening ';
  await listeners.click();
  const [url, options] = calls.at(-1);
  assert.equal(url, '/api/prime-presence/switch');
  assert.deepEqual([options.headers['X-Requested-With'], options.body], ['orion-hub', '{"off":true,"why":"a quiet evening"}']);
  assert.equal(button.textContent, 'Prime: off');
  reply = {ok: false, body: {detail: 'bus_unavailable'}};
  await ui.refresh();
  assert.deepEqual([button.textContent, button.disabled], ['Prime: ?', true]);
});
