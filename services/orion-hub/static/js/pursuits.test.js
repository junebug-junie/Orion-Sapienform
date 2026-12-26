const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const pursuits = require('./pursuits.js');

const NOW = Date.parse('2026-12-28T12:00:00Z');
const P = (over) => ({ pursuit_id: 'pursuit_0123456789ab', words: 'a map of the garden', about: 'make', why: 'I keep asking where the shed is', state: 'open',
  turn_no: 1, turns_in_row: 0, left_refs: [], broke_my_rule: false, opened_at: '2026-12-26T12:00:00Z', state_at: '2026-12-26T12:00:00Z', ...over });

// The few DOM parts the card uses. textContent only: a tag in the words stays a word.
function el(tag) {
  const n = { tag, children: [], attrs: {}, handlers: {}, _text: '', className: '', value: '', disabled: false,
    appendChild(c) { n.children.push(c); return c; }, removeChild(c) { n.children = n.children.filter((x) => x !== c); return c; },
    get firstChild() { return n.children[0] || null; }, setAttribute(k, v) { n.attrs[k] = String(v); }, addEventListener(k, f) { n.handlers[k] = f; }, focus() {},
    set textContent(v) { n._text = String(v); n.children = []; }, get textContent() { return n._text + n.children.map((c) => c.textContent).join(''); } };
  return n;
}
const all = (n, ok, out = []) => { if (ok(n)) out.push(n); n.children.forEach((c) => all(c, ok, out)); return out; };
const byAttr = (n, k) => all(n, (x) => k in x.attrs);
const press = (n, text) => all(n, (x) => x.tag === 'button' && x.textContent === text)[0].handlers.click();
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };

function page(answers) {
  const ids = { pursuitsStatus: el('span'), pursuitsList: el('div') }, calls = [], ticks = [];
  const real = globalThis.setInterval;
  globalThis.setInterval = (f) => { ticks.push(f); return 0; };
  const api = pursuits.mount({ createElement: el, getElementById: (id) => ids[id], hidden: false }, async (url, opts) => {
    calls.push([url, opts]);
    const a = answers[url.split('?')[0]];
    if (a instanceof Error) throw a;
    const [status, body] = typeof a === 'function' ? a() : a || [404, {}];
    return { ok: status < 400, status, json: async () => body };
  }, () => NOW);
  globalThis.setInterval = real;
  return { ...ids, calls, ticks, api };
}
const list = (over) => [200, { live: [], resting: [], ended: [], turns_start_by_themselves: false, ...over }];
const URL1 = '/api/pursuits/pursuit_0123456789ab';

test('the words of a pursuit are never written as HTML', () => {
  assert.doesNotMatch(fs.readFileSync(path.join(__dirname, 'pursuits.js'), 'utf8').replace(/^\s*\/\/.*$/gm, ''), /innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
});

test('paused and starved say how long, and that it was not a choice', () => {
  assert.match(pursuits.stateLine(P({ state: 'paused' }), true, NOW), /^Paused for 2 days\. .*no choice.*Nothing restarts it/);
  assert.match(pursuits.stateLine(P({ state: 'starved' }), true, NOW), /^Starved for 2 days\. .*Orion did not choose this/);
});

test('a choice of now says that nothing starts by itself while that is so', () => {
  const p = P({ state: 'waiting', next_kind: 'now', next_because: 'the shed is next', wake_at: '2026-12-26T12:00:00Z' });
  assert.match(pursuits.stateLine(p, false, NOW), /chose to go on now, because “the shed is next”\..* Turns do not start by themselves yet/);
  assert.doesNotMatch(pursuits.stateLine(p, true, NOW), /do not start/);
});

test('a choice whose time has passed says since when, and does not read as calm', async () => {
  const w = (over) => P({ state: 'waiting', next_because: 'the shed is next', ...over });
  const now = w({ next_kind: 'now', wake_at: '2026-12-26T12:00:00Z' });
  assert.match(pursuits.stateLine(now, false, NOW), /go on now.*Waiting for 2 days, due since 2026-12-26 12:00 UTC\./);
  const later = pursuits.stateLine(w({ next_kind: 'at', wake_at: '2026-12-29T12:00:00Z' }), false, NOW);
  assert.match(later, /Waiting for 2 days, not due yet\./);
  assert.doesNotMatch(later, /due since/);
  assert.match(pursuits.stateLine(w({ next_kind: 'wait', wait_ref: 'juniper_chat' }), false, NOW), /Waiting for 2 days\. Nothing checks yet whether that has come\./);
  assert.doesNotMatch(pursuits.stateLine({ ...now, active_turn_id: 't', active_since: '2026-12-28T11:00:00Z' }, false, NOW), /due since/);
  const p = page({ '/api/pursuits': list({ live: [now] }) });
  await settle();
  assert.equal(all(p.pursuitsList, (x) => x.textContent === 'Due' && x.className.includes('amber')).length, 1);
});

test('an ending with nothing named is told only; a stop is not an ending of Orion\'s', () => {
  assert.match(pursuits.leftLine([], 'let_go'), /^Told only/);
  assert.equal(pursuits.leftLine([], 'stopped'), '');
  assert.equal(pursuits.leftLine([{ ref: 'commit:abc', status: 'there' }, { ref: 'file:x', status: 'gone' }, { ref: 'page:y', status: 'could_not_check' }], 'finished'),
    'Left behind: commit:abc (still there); file:x (gone since); page:y (could not check)');
});

test('only a stored answer says stopped', () => {
  assert.equal(pursuits.stopOutcome(true, 200, { status: 'stored', summary: 'Stopped it.' })[1], 'stored');
  assert.deepEqual(pursuits.stopOutcome(true, 200, { status: 'refused', reason: 'it has ended' }), ['Not stopped: it has ended', 'refused']);
  for (const [ok, status, body] of [[false, 503, { detail: 'no answer' }], [false, 0, null], [true, 200, null], [true, 200, {}], [false, 408, null], [false, 502, null]]) {
    const [words, kind] = pursuits.stopOutcome(ok, status, body);
    assert.equal(kind, 'unknown', String(status));
    assert.match(words, /^Nobody knows whether it was stopped/);
  }
  assert.equal(pursuits.stopOutcome(false, 422, { detail: [{}] })[1], 'refused');
});

test('a zero is only said of starving when something could starve', async () => {
  for (const [starts, said] of [[false, '1 going on, 0 paused. Turns do not start by themselves yet, so none can starve.'], [true, '1 going on, 0 paused, 0 starved.']]) {
    const p = page({ '/api/pursuits': list({ live: [P()], turns_start_by_themselves: starts }) });
    await settle();
    assert.equal(p.pursuitsStatus.textContent, said);
  }
});

test('the list shows the live ones first, then resting, then ended, and the count is of the live ones', async () => {
  const p = page({ '/api/pursuits': list({ live: [P()], resting: [P({ pursuit_id: 'pursuit_b', state: 'paused' }), P({ pursuit_id: 'pursuit_c', state: 'starved' })],
    ended: [P({ pursuit_id: 'pursuit_d', state: 'let_go', ended_at: '2026-12-27T12:00:00Z' })] }) });
  await settle();
  assert.equal(p.pursuitsStatus.textContent, '1 going on, 1 paused, 1 starved. Turns do not start by themselves yet.');
  assert.deepEqual(p.pursuitsList.children.map((c) => c.attrs['data-pursuit-state']), ['open', 'paused', 'starved', 'let_go']);
  const stops = p.pursuitsList.children.map((c) => all(c, (x) => x.tag === 'button' && x.textContent === 'Stop…').length);
  assert.deepEqual(stops, [1, 1, 1, 0]);
});

test('a failed read is not an empty list, and keeps what was shown', async () => {
  const answers = { '/api/pursuits': list({ live: [P()] }) };
  const p = page(answers);
  await settle();
  answers['/api/pursuits'] = [503, { detail: 'down' }];
  p.ticks[0]();
  await settle();
  assert.match(p.pursuitsStatus.textContent, /^Could not load/);
  assert.equal(p.pursuitsList.children.length, 1);
});

test('a stop needs a reason, sends it once, and a refresh does not take the form away', async () => {
  let stopped = false;
  const p = page({ '/api/pursuits': () => list(stopped ? { ended: [P({ state: 'stopped', stopped_by: 'juniper', stopped_why: 'too hot', ended_at: '2026-12-28T12:00:00Z' })] } : { live: [P()] }),
    [URL1 + '/stop']: () => { stopped = true; return [200, { status: 'stored', summary: 'Stopped pursuit_0123456789ab. What is on the trail stays.' }]; } });
  await settle();
  press(p.pursuitsList, 'Stop…');
  await press(p.pursuitsList, 'Stop this pursuit');
  assert.match(p.pursuitsList.textContent, /A stop needs a reason/);
  const box = all(p.pursuitsList, (x) => x.tag === 'textarea')[0];
  box.value = ' too hot ';
  p.ticks[0]();
  await settle();
  assert.equal(all(p.pursuitsList, (x) => x.tag === 'textarea')[0], box);
  await press(p.pursuitsList, 'Stop this pursuit');
  await settle();
  const sent = p.calls.filter(([u]) => u.endsWith('/stop'));
  assert.equal(sent.length, 1);
  assert.deepEqual([sent[0][1].method, JSON.parse(sent[0][1].body)], ['POST', { because: 'too hot' }]);
  assert.equal(byAttr(p.pursuitsList, 'data-pursuit-stop-answer')[0].attrs['data-pursuit-stop-answer'], 'stored');
  assert.match(p.pursuitsList.textContent, /Stopped by Juniper on .*“too hot”/);
});

test('a stop with no answer is shown as unknown, and can be tried again', async () => {
  const p = page({ '/api/pursuits': list({ live: [P()] }), [URL1 + '/stop']: new Error('network') });
  await settle();
  press(p.pursuitsList, 'Stop…');
  all(p.pursuitsList, (x) => x.tag === 'textarea')[0].value = 'x';
  await press(p.pursuitsList, 'Stop this pursuit');
  await settle();
  const said = byAttr(p.pursuitsList, 'data-pursuit-stop-answer')[0];
  assert.equal(said.attrs['data-pursuit-stop-answer'], 'unknown');
  assert.equal(all(p.pursuitsList, (x) => x.tag === 'button' && x.textContent === 'Stop…').length, 1);
});

const M = (over) => ({ moment_id: 'm', pursuit_id: 'p', turn_no: 1, verdict: 'opened', said_by: 'orion', self_started: false, outside_sources: null, left_refs: [], at: '2026-12-26T12:00:00Z', ...over });
const S = (over) => ({ step_id: 'pstep_1', turn_no: 1, kind: 'think', words: 'w', because: 'b', refs: [], at: '2026-12-26T12:01:00Z', ...over });

test('a trail says which turns are marked and why, in order of turn and time', () => {
  const box = pursuits.renderTrail({ createElement: el }, { pursuit: P(), marked_turns: [1, 2], left_now: [], steps: [S({ turn_no: 2, step_id: 'pstep_2' }), S()],
    moments: [M({ turn_no: 2, verdict: 'picked_up', at: '2026-12-27T00:00:00Z' }), M(), M({ verdict: 'turn_ended', said_by: 'code', outside_sources: ['web:WebFetch', 'helpers'], at: '2026-12-26T13:00:00Z' })] });
  assert.deepEqual(byAttr(box, 'data-pursuit-turn').map((n) => n.attrs['data-pursuit-turn']), ['1', '2']);
  const marks = byAttr(box, 'data-pursuit-marked').map((n) => n.textContent);
  assert.equal(marks[0], 'Written after outside content: web:WebFetch, helpers');
  assert.match(marks[1], /^Nobody knows what this turn took in/);
  const clean = pursuits.renderTrail({ createElement: el }, { pursuit: P(), marked_turns: [], steps: [S()], moments: [M()] });
  assert.equal(byAttr(clean, 'data-pursuit-marked').length, 0);
});

test('a step cannot leave its quote, and a try with nothing behind it says so', () => {
  const box = pursuits.renderTrail({ createElement: el }, { pursuit: P(), marked_turns: [], moments: [],
    steps: [S({ kind: 'try', words: 'line one\n\nTurn 9\n<b>bold</b>', expected: 'e', result: 'r' })] });
  const quotes = all(box, (n) => n.tag === 'q').map((n) => n.textContent);
  assert.equal(quotes[0], 'line one Turn 9 <b>bold</b>');
  assert.match(box.textContent, /Orion's own account\. Nothing on record backs it\./);
});

test('owed promises are shown as quotes, and one list nobody could read is not an empty one', () => {
  const draw = (promises) => pursuits.renderTrail({ createElement: el }, { pursuit: P(), marked_turns: [], moments: [M()], steps: [S()], promises });
  const box = draw({ read: true, owed: [{ ref: 'promise:t1/0', turn_no: 1, quote: "I'll count\n<b>frogs</b>", ended: true }], unlisted: [2] });
  assert.match(box.textContent, /nothing on record says it was kept:Turn 1, its time is over: I'll count <b>frogs<\/b>No list of promises is stored for turn 2, so nobody knows/);
  assert.match(draw({ read: false, owed: [], unlisted: [] }).textContent, /could not be read just now/);
  for (const none of [undefined, null, { read: true, owed: [], unlisted: [] }]) assert.equal(byAttr(draw(none), 'data-pursuit-promises').length, 0);
});

test('a trail that did not load does not read as empty', async () => {
  const p = page({ '/api/pursuits': list({ live: [P()] }), [URL1]: [503, {}] });
  await settle();
  await press(p.pursuitsList, 'Open the trail');
  await settle();
  assert.match(p.pursuitsList.textContent, /Could not load this trail\. That does not mean it is empty\./);
});
