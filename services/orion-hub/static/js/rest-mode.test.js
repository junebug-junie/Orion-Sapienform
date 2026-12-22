'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {describeHost, pillText, confirmText, mount} = require('./rest-mode.js');

const NOW = Date.parse('2026-12-15T04:00:00Z');
const host = (over) => ({host: 'circe', status: 'awake', alarms_held: false, since: null, by: null, reason: '', heartbeats_stopped: false, ...over});

test('each status has its own words and at most one button', () => {
  assert.equal(describeHost(host(), NOW).action, 'rest');
  const resting = describeHost(host({status: 'resting', since: '2026-12-15T03:00:00Z', heartbeats_stopped: true}), NOW);
  assert.deepEqual([resting.action, resting.button], ['wake', 'wake-circe']);
  assert.match(resting.text, /Resting for 60 min/);
  assert.match(describeHost(host({status: 'resting', since: '2026-12-15T03:59:00Z'}), NOW).text, /not shut down yet/);
  assert.equal(describeHost(host({status: 'waking', since: '2026-12-15T03:59:00Z'}), NOW).action, null);
  assert.match(describeHost(host({by: 'timeout', reason: 'no heartbeat', since: '2026-12-15T03:59:00Z'}), NOW).text, /did not answer/);
});

test('the pill counts hosts at rest and says nothing while all are awake', () => {
  const awake = host();
  const [resting, waking, starting] = ['resting', 'waking', 'awake'].map((status) => host({status, alarms_held: true}));
  assert.equal(pillText([awake, awake]), '');
  assert.equal(pillText([awake, resting]), '1 at rest');
  assert.equal(pillText([resting, resting]), '2 at rest');
  assert.equal(pillText([resting, waking]), '1 at rest · 1 waking');
  assert.equal(pillText([awake, starting]), '1 starting', 'back, but its alarms are still held');
  assert.equal(pillText([host({status: 'waking'})]), '', 'an overdue wake holds no alarms');
  assert.equal(pillText(undefined), '');
});

test('the confirm says what is lost and that nothing is powered', () => {
  assert.match(confirmText('circe', 'rest', false), /no model for ordinary chat[\s\S]*sends Orion a chat message[\s\S]*does not power it off/);
  assert.match(confirmText('circe', 'wake', false), /does not power it on/);
  assert.doesNotMatch(confirmText('circe', 'rest', true), /does not power/);
});

let JSDOM = null;
try { ({JSDOM} = require('jsdom')); } catch (_) { /* CI installs it */ }

test('click, confirm, post, render', {skip: !JSDOM && 'jsdom not installed'}, async () => {
  const dom = new JSDOM(`<button id="restModeOpenBtn">Rest mode <span id="restModePill" hidden></span></button><div id="restModeModalRoot" class="hidden">
    <div id="restModeModalBackdrop"></div><button id="restModeModalClose"></button>
    <div id="restModeHosts"></div><div id="restModeNotice"></div></div>`, {pretendToBeVisual: true}); // else document.hidden, and the pill does not poll
  const calls = [];
  const polls = [];
  const tick = () => new Promise((r) => setImmediate(r));
  let reply = {ok: true, body: {hosts: [host()], power_control: false}};
  Object.assign(globalThis, {
    document: dom.window.document,
    confirm: () => true,
    setInterval: (fn) => polls.push(fn),
    clearInterval: () => {},
    fetch: async (url, options) => { calls.push([url, options]); return {ok: reply.ok, status: 503, json: async () => reply.body}; },
  });
  const modal = mount();
  const pill = document.getElementById('restModePill');
  await tick();
  assert.equal(pill.hidden, true, 'every host awake: no pill');
  reply = {ok: true, body: {hosts: [host(), host({host: 'hecate', status: 'resting', alarms_held: true})], power_control: false}};
  polls[0]();
  await tick();
  assert.deepEqual([pill.hidden, pill.textContent, pill.title], [false, '1 at rest', 'hecate: resting, still running'],
    'the pill updates with the modal closed, and says the host has not shut down yet');
  reply = {ok: true, body: {hosts: [host({host: 'hecate', status: 'resting', alarms_held: true, heartbeats_stopped: true})], power_control: false}};
  polls[0]();
  await tick();
  assert.equal(pill.title, 'hecate: resting');
  reply = {ok: true, body: {hosts: [host()], power_control: false}};
  await modal.open();
  assert.equal(pill.hidden, true);
  const reads = calls.length;
  polls[0]();
  assert.equal(calls.length, reads, 'the open window does the reading');
  modal.close();
  polls[0]();
  await tick();
  assert.equal(calls.length, reads + 1, 'the pill polls again after the window was opened and closed');
  document.dispatchEvent(new dom.window.Event('visibilitychange'));
  await tick();
  assert.equal(calls.length, reads + 2, 'a tab that comes back reads at once');
  await modal.open();
  calls.length = 0;
  const list = document.getElementById('restModeHosts');
  reply = {ok: true, body: {hosts: [host({status: 'resting', alarms_held: true, since: new Date().toISOString()})], power_control: false}};
  list.querySelector('button').click();
  await tick();
  const [url, options] = calls[0];
  assert.equal(url, '/api/rest-mode/mark');
  assert.deepEqual(JSON.parse(options.body), {host: 'circe', action: 'rest'});
  assert.equal(options.headers['X-Requested-With'], 'orion-hub');
  assert.equal(list.firstChild.dataset.tone, 'resting');
  assert.equal(pill.textContent, '1 at rest');
  reply = {ok: false, body: {detail: 'bus_unavailable'}};
  await modal.refresh();
  assert.equal(list.children.length, 0, 'an unknown state never keeps the last known one');
  assert.deepEqual([pill.hidden, pill.textContent], [false, 'rest ?'], 'unreadable never looks like all awake');
  assert.match(pill.title, /Cannot read the rest record \(bus_unavailable\)/);
  assert.match(document.getElementById('restModeNotice').textContent, /bus_unavailable/);
  // Orion is owed a message: one claim, then one send through the chat. A running turn or a lost claim sends nothing.
  const said = [];
  let inTurn = true;
  let sendFails = true;
  globalThis.OrionHubChat = {ready: () => !inTurn, say: async (text, source, id) => {
    if (sendFails) throw new Error('chat_not_ready');
    said.push([text, source, id]);
  }};
  calls.length = 0;
  const owed = {hosts: [host()], power_control: false, note: {id: 'circe:resting:t', host: 'circe'}, text: 'I am putting circe to rest.', source: 'hub_rest_note'};
  const warnings = [];
  const realWarn = console.warn;
  console.warn = (words) => warnings.push(words);
  reply = {ok: true, body: owed};
  await modal.refresh();
  await tick();
  assert.deepEqual(calls.map(([u]) => u), ['/api/rest-mode/state'], 'not claimed while a turn is running');
  inTurn = false;
  await modal.refresh();
  await tick();
  assert.deepEqual(JSON.parse(calls.at(-1)[1].body), {id: 'circe:resting:t'}, 'a failed send is never reported as sent');
  assert.match(warnings.at(-1), /message to Orion failed \(chat_not_ready\)/);
  sendFails = false;
  await modal.refresh();
  await tick();
  assert.deepEqual(said, [['I am putting circe to rest.', 'hub_rest_note', 'circe:resting:t']]);
  assert.deepEqual(JSON.parse(calls.at(-1)[1].body), {id: 'circe:resting:t', sent: true});
  globalThis.fetch = async (url) => (url.endsWith('/note') ? {ok: false, status: 409, json: async () => ({detail: 'rest_note_not_owed'})}
    : {ok: true, json: async () => owed});
  await modal.refresh();
  await tick();
  assert.equal(said.length, 1, 'another tab claimed it');
  console.warn = realWarn;
  // Two reads overlap (slow Redis): each still draws, unless something newer already has.
  const waiting = [];
  globalThis.fetch = () => new Promise((r) => waiting.push((status) => r({ok: true, json: async () => ({hosts: [host({status, alarms_held: status === 'resting'})]})})));
  const [first, second, third] = [modal.refresh(), modal.refresh(), modal.refresh()];
  waiting[0]('resting');
  await first;
  assert.equal(pill.textContent, '1 at rest', 'an older reply draws while the newer one is still out');
  waiting[2]('awake');
  await third;
  waiting[1]('resting');
  await second;
  assert.equal(pill.hidden, true, 'a late older reply never replaces a newer one');
  modal.close();
  assert.ok(document.getElementById('restModeModalRoot').classList.contains('hidden'));
});

// Between a pull (static files change at once) and the Hub restart, the new page reads a state with no `note` field.
test('a new page on an old Hub warns once, sends nothing, and the mark still lands', {skip: !JSDOM && 'jsdom not installed'}, async () => {
  const dom = new JSDOM(`<button id="restModeOpenBtn"></button><div id="restModeModalRoot" class="hidden">
    <div id="restModeModalBackdrop"></div><button id="restModeModalClose"></button>
    <div id="restModeHosts"></div><div id="restModeNotice"></div></div>`);
  const tick = () => new Promise((r) => setImmediate(r));
  const urls = [];
  const said = [];
  const warnings = [];
  const realWarn = console.warn;
  console.warn = (words) => warnings.push(words);
  try {
    Object.assign(globalThis, {
      document: dom.window.document, confirm: () => true, setInterval: () => 1, clearInterval: () => {},
      OrionHubChat: {ready: () => true, say: async (text) => { said.push(text); }},
      fetch: async (url) => {
        urls.push(url);
        const resting = urls.includes('/api/rest-mode/mark');
        return {ok: true, json: async () => ({hosts: [host(resting ? {status: 'resting', alarms_held: true} : {})], power_control: false})};
      },
    });
    const modal = mount();
    await tick();
    await modal.refresh();
    await modal.mark('circe', 'rest', false);
    await modal.refresh();
    await tick();
    assert.equal(document.getElementById('restModeHosts').firstChild.dataset.tone, 'resting', 'the mark landed');
    assert.ok(!urls.includes('/api/rest-mode/note'), 'an old Hub has no such route');
    assert.deepEqual(said, []);
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /this page and the Hub are different versions/);
  } finally {
    console.warn = realWarn;
  }
});
