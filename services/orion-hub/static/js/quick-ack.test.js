'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
let JSDOM = null;
try { ({ JSDOM } = require('jsdom')); } catch (_) { /* the drawing tests are skipped */ }
const skip = JSDOM ? false : 'jsdom not installed';
const Q = require('./quick-ack.js');

function thread() {
  const { document } = new JSDOM('<div id="c"></div>').window;
  const container = document.getElementById('c');
  const add = (sender, text) => {
    const div = document.createElement('div');
    div.dataset.sender = sender;
    div.dataset.mdSource = text;
    const body = document.createElement('p');
    body.dataset.messageBody = '1';
    body.textContent = text;
    div.appendChild(body);
    container.appendChild(div);
    return div;
  };
  const show = (kind, corr, text, after) => Q.show(container, { kind, correlation_id: corr, text }, { after, document });
  return { document, container, add, show, order: () => Array.from(container.children).map((el) => el.dataset.quickAck || el.dataset.mdSource) };
}

test('the line stands right under the message it belongs to, once, marked as autopilot', { skip }, () => {
  const t = thread();
  const one = t.add('You', 'one');
  t.add('You', 'two');
  const row = t.show('quick_ack', 'm-1', 'Mm, <b>one sec</b>.', one);
  t.show('quick_ack', 'm-1', 'Mm, again.', one);
  assert.deepEqual(t.order(), ['one', 'm-1', 'two']);
  assert.equal(row.querySelector('.om-quick-line').textContent, 'Mm, <b>one sec</b>.');
  assert.equal(row.querySelector('b'), null);
  assert.match(row.textContent, /on autopilot/);
  assert.equal(row.dataset.turnId, undefined); // no message for the memory graph
});

test('mutters collect under the line, only the last ones, and one without a line still shows', { skip }, () => {
  const t = thread();
  t.show('quick_ack', 'm-1', 'On it.');
  ['a', 'b', 'c', 'd'].forEach((x) => t.show('quick_mutter', 'm-1', x));
  assert.equal(Q.rowFor(t.container, 'm-1').dataset.mdSource, 'On it.\nb\nc\nd');
  t.show('quick_mutter', 'm-2', 'Still reading.');
  assert.deepEqual(t.order().length, 2);
  assert.equal(t.show('quick_mutter', 'm-2', '  '), null);
  t.show('quick_ack', 'm-2', 'Late.');
  assert.equal(Q.rowFor(t.container, 'm-2').dataset.mdSource, 'Late.\nStill reading.');
});

test('a reply with nothing to add folds into a note that opens to all of it', { skip }, () => {
  const t = thread();
  t.show('quick_ack', 'm-1', 'Any time.');
  const reply = t.add('Orion', 'You are welcome.');
  Q.foldReply(t.container, reply, 'm-1', { document: t.document });
  const details = reply.querySelector('details');
  assert.equal(details.open, false);
  assert.match(details.querySelector('summary').textContent, /nothing to add/);
  assert.equal(details.querySelector('[data-message-body]').textContent, 'You are welcome.');
  Q.foldReply(t.container, reply, 'm-1', { document: t.document });
  assert.equal(reply.querySelectorAll('details').length, 1);
});

test('without the quick line on the page the folded reply starts open', { skip }, () => {
  const t = thread();
  const reply = t.add('Orion', 'You are welcome.');
  Q.foldReply(t.container, reply, 'm-1', { document: t.document });
  assert.equal(reply.querySelector('details').open, true);
});

test('a turn without a reply says so under its own line, once, and only where there is a line', { skip }, () => {
  const t = thread();
  t.show('quick_ack', 'm-1', 'I will look.');
  t.show('quick_ack', 'm-2', 'On it.');
  t.show('quick_mutter', 'm-1', 'Reading.');
  const none = (corr, how) => Q.noAnswer(t.container, corr, how, { document: t.document });
  assert.match(none('m-1', 'stopped').textContent, /You stopped this turn, so no real answer came/);
  assert.equal(none('m-1', 'stopped'), null);
  assert.match(none('m-2', 'failed').textContent, /This turn failed, so no real answer came/);
  assert.equal(none('m-3', 'failed'), null);
  const row = Q.rowFor(t.container, 'm-1');
  assert.equal(row.lastElementChild.className, 'om-quick-none');
  assert.match(row.dataset.mdSource, /^I will look\.\nReading\.\nYou stopped/); // the car panel mirrors it
});

test('a lost turn and one that was put off have their own words, and a note goes when the answer may still come', { skip }, () => {
  const t = thread();
  ['m-1', 'm-2'].forEach((corr) => t.show('quick_ack', corr, 'On it.'));
  const none = (corr, how) => Q.noAnswer(t.container, corr, how, { document: t.document }).textContent;
  assert.match(none('m-1', 'lost'), /connection dropped.*may not be settled/);
  assert.match(none('m-2', 'deferred'), /^Orion put this turn off/);
  Q.mayStillCome(t.container, 'm-1');
  Q.mayStillCome(t.container, 'm-9');
  const row = Q.rowFor(t.container, 'm-1');
  assert.equal(row.querySelector('.om-quick-none'), null);
  assert.equal(row.dataset.mdSource, 'On it.');
});

function voice() {
  const v = { blocked: null, at: 0, played: [] };
  v.asides = Q.createAsides({ blockedBy: () => v.blocked, play: (clip) => { v.played.push(clip.corr); v.blocked = 'voice_busy'; }, now: () => v.at });
  v.get = (aside, corr) => v.asides.receive({ aside, audio_response: 'x', correlation_id: corr });
  return v;
}

test('a mutter plays now or never; an ack waits for the voice that is speaking', () => {
  const v = voice();
  v.get('mutter', 'q-1');
  v.get('mutter', 'q-2');
  v.get('ack', 'q-3');
  assert.deepEqual(v.played, ['q-1']);
  assert.equal(v.asides.next(), false); // still speaking
  v.blocked = null;
  assert.equal(v.asides.next(), true);
  assert.deepEqual(v.played, ['q-1', 'q-3']);
});

test('an ack that waited too long, an open mic and the voice off: it is only read', () => {
  const v = voice();
  v.blocked = 'voice_busy';
  v.get('ack', 'q-1');
  v.at = Q.ACK_WAITS_MS + 1;
  v.blocked = null;
  assert.equal(v.asides.next(), false);
  for (const why of ['mic_open', 'voice_off']) {
    v.blocked = why;
    v.get('ack', why);
    v.blocked = null;
    assert.equal(v.asides.next(), false);
  }
  assert.deepEqual(v.played, []);
});
