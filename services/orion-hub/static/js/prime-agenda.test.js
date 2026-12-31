'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {ACTIONS, summary, answerText, endText, findingNotes, answerBody, missing, mount} = require('./prime-agenda.js');

// The reply of the real route: tests/test_prime_agenda_routes.py keeps this file equal to it.
const STATE = JSON.parse(fs.readFileSync(path.join(__dirname, '../../tests/fixtures/prime_agenda_state.json'), 'utf8'));
const NOW = Date.parse('2026-12-16T18:00:00Z');
const EMPTY = {reason: '', join: '', items: [], prefer: [], avoid: [], domains: []};
const [READY, CHANGED] = STATE.threads;

test('the thoughts used, a switched-off wake and stale findings each have their line', () => {
  assert.match(summary(STATE, NOW).lines.join(' '), /started 3 of at most 8 thoughts.*last read 60 min ago/);
  assert.deepEqual(summary(STATE, NOW).warnings, []);
  assert.match(summary({...STATE, wakes_used: 8}, NOW).lines.join(' '), /All of them are used/);
  assert.match(summary({...STATE, wakes: false}, NOW).lines.join(' '), /switched off/);
  const stale = summary({...STATE, findings_error: 'no answer', words_error: 'TimeoutError'}, NOW);
  assert.match(stale.warnings.join(' '), /could not be read \(no answer\)\. What you see here is from 60 min ago.*names of some records/);
  assert.match(summary({...STATE, regions_read: false}, NOW).warnings[0], /could not be read whether the changes/);
  assert.match(summary({...STATE, findings_error: 'no answer', findings_read_at: null}, NOW).warnings[0], /None has been read since/);
});

test('a finding says whether it counts, and what was answered', () => {
  const notes = Object.fromEntries(STATE.threads.flatMap((t) => t.findings).map((f) => [f.finding_id, findingNotes(f).join(' ')]));
  assert.match(notes.f1, /Counts once together with another finding here.*No answer yet/);
  assert.match(notes.f2, /Counts: a source of its own/);
  assert.match(notes.f3, /Does not count toward ready: it comes from a look Prime asked for/);
  assert.match(notes.f5, /Prime said: keep it, because “the runs stopped after the update”/);
  const [over] = STATE.over;
  assert.match(answerText(over.answer), /Juniper said: set it aside, because “the car is sold”/);
  assert.equal(endText(over), '', 'the answer says it already');
  assert.match(endText({...over, answer: null, ended: {outcome: 'expired', how: 'ran out of time', reason: 'nobody answered'}}), /ran out of time \(nobody answered\)/);
});

test('an answer names the findings that were on the page', () => {
  assert.deepEqual(answerBody('keep', READY, EMPTY), {action: 'keep', item_ids: READY.findings.map((f) => f.item_id)});
  const one = {...EMPTY, items: [READY.findings[0].item_id], reason: ' no '};
  assert.deepEqual(answerBody('set_aside', READY, one), {action: 'set_aside', item_ids: one.items, reason: 'no'});
  assert.deepEqual(answerBody('accept', {findings: [{...READY.findings[0]}, CHANGED.findings[0]]}, EMPTY).item_ids, [CHANGED.findings[0].item_id], 'only a change');
  assert.deepEqual(answerBody('join', READY, {...EMPTY, join: 't2'}), {action: 'join', with_thread_id: 't2'});
  assert.deepEqual(answerBody('narrow', READY, {...EMPTY, avoid: ['a:1'], domains: ['memory']}), {action: 'narrow', avoid_refs: ['a:1'], domains: ['memory']});
});

test('what is missing is said before anything is sent', () => {
  for (const [action, wanted] of [['set_aside', /why/], ['stop', /why/], ['join', /other thread/], ['split', /Tick/], ['narrow', /leave out/]]) {
    assert.match(missing(action, EMPTY), wanted);
  }
  for (const action of ['keep', 'accept', 'widen']) assert.equal(missing(action, EMPTY), '');
});

test('every action the route offers has a button', () => {
  const offered = new Set([...STATE.threads, ...STATE.looks].flatMap((x) => x.can));
  assert.ok(offered.size >= 7);
  for (const action of offered) assert.ok(ACTIONS[action], action);
});

let JSDOM = null;
try { ({JSDOM} = require('jsdom')); } catch (_) { /* CI installs it */ }

test('read, answer, refusal, unreadable', {skip: !JSDOM && 'jsdom not installed'}, async () => {
  const dom = new JSDOM(`<button id="primeAgendaOpenBtn">Prime's findings <span id="primeAgendaPill" hidden></span></button>
    <div id="primeAgendaModalRoot" class="hidden"><div id="primeAgendaModalBackdrop"></div><button id="primeAgendaModalClose"></button>
    <div><div id="primeAgendaNotice"></div><div id="primeAgendaBody"></div></div></div>`, {pretendToBeVisual: true});
  const calls = [];
  const tick = () => new Promise((r) => setImmediate(r));
  const settle = async () => { for (let i = 0; i < 6; i += 1) await tick(); };
  const labelled = {...STATE, threads: [{...READY, findings: [{...READY.findings[0], label: '<img src=x onerror=alert(1)>'}, ...READY.findings.slice(1)]}, CHANGED]};
  let read = {ok: true, body: labelled};
  let posted = {ok: true, body: {answered: true, saved: true}};
  let timers = [];
  Object.assign(globalThis, {
    document: dom.window.document, Option: dom.window.Option,
    setInterval: (fn) => { timers.push(fn); return timers.length; }, clearInterval: (id) => { timers[id - 1] = null; },
    fetch: async (url, options = {}) => {
      calls.push({url, options});
      const reply = options.method === 'POST' ? posted : read;
      return {ok: reply.ok, status: reply.status || 200, json: async () => reply.body};
    },
  });
  const el = (id) => dom.window.document.getElementById(id);
  const body = () => el('primeAgendaBody').textContent;
  const click = (node) => node.dispatchEvent(new dom.window.Event('click'));
  const action = (name) => el('primeAgendaBody').querySelector(`[data-thread="${READY.thread_id}"] [data-action="${name}"]`);
  const panel = mount();
  await settle();
  assert.equal(el('primeAgendaPill').textContent, '1 ready');
  click(el('primeAgendaOpenBtn'));
  await settle();
  assert.equal(el('primeAgendaModalRoot').classList.contains('hidden'), false);
  assert.match(body(), /<img src=x/, 'a label is text');
  assert.equal(el('primeAgendaBody').querySelector('img'), null);
  assert.match(body(), /Looks Prime asked for[\s\S]*no explorer has taken it yet[\s\S]*refused \(nothing can be opened from there\)/);
  assert.match(body(), /Refused: the thread to join it with is not open[\s\S]*7 open findings/);

  // No reason: nothing is sent. The list does not change under the form.
  click(action('set_aside'));
  const form = () => el('primeAgendaBody').querySelector('[data-form]');
  click(form().querySelector('button'));
  await settle();
  assert.match(form().textContent, /Say why first/);
  const before = calls.length;
  await panel.refresh();
  assert.equal(calls.length, before, 'no read while she answers');

  // A refusal shows its reason, and keeps what she wrote.
  form().querySelector('textarea').value = 'old news';
  posted = {ok: false, status: 409, body: {detail: 'it was answered a moment ago'}};
  click(form().querySelector('button'));
  await settle();
  assert.match(form().textContent, /Not taken: it was answered a moment ago/);
  assert.match(el('primeAgendaNotice').textContent, /"Set aside" was not taken: it was answered/);
  assert.equal(form().querySelector('textarea').value, 'old news');

  // Taken but not saved is said.
  // While it is on its way nothing else can be pressed, and a read that began before it does not draw the old list.
  posted = {ok: true, body: {answered: true, saved: false}};
  let arrive = null;
  const direct = globalThis.fetch;
  globalThis.fetch = (url, options = {}) => (options.method === 'POST' ? new Promise((ok) => { arrive = () => ok(direct(url, options)); }) : direct(url, options));
  click(form().querySelector('button'));
  await settle();
  assert.equal(action('keep').disabled, true);
  assert.ok([...form().querySelectorAll('button')].every((b) => b.disabled), 'Cancel too');
  arrive();
  await settle();
  globalThis.fetch = direct;
  const sent = calls.filter((c) => c.options.method === 'POST').pop();
  assert.equal(sent.url, `/api/prime-agenda/${READY.thread_id}/answer`);
  assert.equal(sent.options.headers['X-Requested-With'], 'orion-hub');
  assert.deepEqual(JSON.parse(sent.options.body), {action: 'set_aside', item_ids: READY.findings.map((f) => f.item_id), reason: 'old news'});
  assert.match(el('primeAgendaNotice').textContent, /not saved yet/);
  assert.equal(form(), null);

  // Nobody knows whether it was taken: the form goes, and the list is read again.
  click(action('keep'));
  posted = {ok: false, status: 504, body: {detail: 'No reply came back.'}};
  const reads = calls.length;
  click(form().querySelector('button'));
  await settle();
  assert.equal(form(), null);
  assert.equal(calls.length, reads + 2, 'the answer, then the list');
  assert.match(el('primeAgendaNotice').textContent, /No reply came back/);

  // Of two reads that overlap, only the newest is drawn.
  const replies = [];
  globalThis.fetch = () => new Promise((ok) => replies.push((b) => ok({ok: true, status: 200, json: async () => b})));
  const both = [panel.refresh(), panel.refresh()];
  replies[0]({on: false});
  await settle();
  assert.doesNotMatch(body(), /switched off/);
  replies[1](labelled);
  await Promise.all(both);
  assert.match(body(), /Open threads \(2\)/);
  globalThis.fetch = direct;

  // Unreadable, switched off and empty are three different pages.
  read = {ok: false, status: 503, body: {detail: 'agenda_unread'}};
  await panel.refresh();
  assert.match(body(), /could not be read\. agenda_unread[\s\S]*does not mean that there is nothing/);
  assert.doesNotMatch(body(), /No thread is open/);
  assert.equal(el('primeAgendaPill').textContent, '?');
  read = {ok: true, body: {on: false}};
  await panel.refresh();
  assert.match(body(), /switched off/);
  read = {ok: true, body: {...STATE, threads: [], looks: [], over: [], refused: [], dropped: []}};
  await panel.refresh();
  assert.match(body(), /No thread is open\. Nothing waits/);
  assert.equal(el('primeAgendaPill').hidden, true);

  // What Prime asked about a thread has a section only when there is any.
  assert.doesNotMatch(body(), /Investigations and reviews/);
  const row = {request_id: 'w1', kind: 'investigation', question: 'Are the two one thing?', state: 'done', became: 'answered', waits_for: '', reason: '', says: '<b>No.</b>',
    rests_on: [], against: ['the walk in March'], still_open: ['who was there'], false_if: 'the record is newer', asked_at: '2026-12-16T17:00:00Z'};
  read = {ok: true, body: {...STATE, work: [row, {...row, request_id: 'w2', kind: 'review', state: 'admitted', became: 'under way', waits_for: 'a lane is full', says: '', against: [], still_open: [], false_if: ''}]}};
  await panel.refresh();
  assert.match(body(), /Investigations and reviews Prime asked for[\s\S]*Are the two one thing\?[\s\S]*It says: <b>No\.<\/b>[\s\S]*Speaks against it: the walk in March[\s\S]*A replicant's review[\s\S]*\(a lane is full\)/);
  assert.doesNotMatch(body(), /Rests on/);
  assert.equal(el('primeAgendaBody').querySelector('b'), null, 'text, not markup');
  panel.close();
});
