'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
require('./embodiment-map.js'); // the page loads it before the panel
const P = require('./embodiment-panel.js');

const NOW = Date.parse('2026-12-25T12:00:00Z');
const iso = (secAgo) => new Date(NOW - secAgo * 1000).toISOString();

test('an age is said in words, and a missing one is never zero', () => {
  assert.equal(P.ageWords(null), 'age missing');
  assert.equal(P.ageWords(undefined), 'age missing');
  assert.equal(P.ageWords(NaN), 'age missing');
  assert.equal(P.ageWords(0.4), 'just now');
  assert.equal(P.ageWords(42), '42 s ago');
  assert.equal(P.ageWords(600), '10 min ago');
  assert.equal(P.ageWords(7200), '2 h ago');
  assert.equal(P.ageWords(3 * 86400), '3 days ago');
  assert.equal(P.spanWords(725), '12 min 05 s');
  assert.equal(P.spanWords(7800), '2 h 10 min');
  assert.equal(P.spanWords(null), 'not known');
});

test('the car link is said in words for each state', () => {
  assert.match(P.linkWords({status: 'live', age_s: 2}).text, /^Car connected/);
  assert.deepEqual(P.linkWords({status: 'stale', age_s: 30}), {tone: 'warn', text: 'Car quiet: last heard 30 s ago'});
  assert.equal(P.linkWords({status: 'unreachable', age_s: 600}).tone, 'bad');
  assert.match(P.linkWords({status: 'never_published'}).text, /not heard from/);
  assert.equal(P.ownerWords({status: 'live', state: {command_owner: 'physical_rc'}}), 'The remote');
  assert.equal(P.ownerWords({status: 'stale', state: {command_owner: 'orion_cortex'}}), 'Orion (as last heard)');
  assert.equal(P.ownerWords({status: 'never_published', state: null}), 'not known');
});

test('a leaf that is not fitted says so, and a working one carries its age', () => {
  assert.deepEqual(P.leafWords({availability: 'not_fitted'}, NOW), {tone: 'off', text: 'not fitted'});
  assert.deepEqual(P.leafWords({availability: 'observed', observed_at: iso(3)}, NOW), {tone: 'good', text: 'working · 3 s ago'});
  assert.equal(P.leafWords({availability: 'unreachable', observed_at: iso(120), reason: 'reader: last body state 120s old'}, NOW).text,
    'not reachable · 2 min ago · reader: last body state 120s old');
  assert.equal(P.leafWords({availability: 'unknown', reason: 'never observed'}, NOW).text, 'not known · age missing · never observed');
  assert.equal(P.leafWords(undefined, NOW).text, 'not reported');
  assert.equal(P.leafWords({availability: 'not_fitted', reason: 'not_fitted'}, NOW).text, 'not fitted', 'a reason that only repeats the state is not said twice');
});

test('the window fact and the pill follow the lease and the roam', () => {
  const windowLease = {state: 'ok', kind: 'window', status: 'live', seconds_left: 1500, speed_ceiling: 180};
  assert.equal(P.leaseWords(windowLease).text, 'Window open: 25 min 00 s left, top speed 180');
  assert.equal(P.leaseWords({state: 'none'}).text, 'No window open');
  assert.match(P.leaseWords({state: 'old', kind: 'session', status: 'live', seconds_left: 60}).text, /as last heard/);
  assert.match(P.leaseWords({state: 'ok', kind: 'session', status: 'ended', ended_reason: 'expired'}).text, /ended \(expired\)/);
  const cruising = {state: 'live', age_s: 1, status: {roam_id: 'r', phase: 'cruising', started_by: 'orion', started_at: iso(65)}};
  assert.equal(P.pillText({lease: windowLease, roam: cruising}), 'roaming');
  assert.equal(P.pillText({lease: windowLease, roam: {state: 'never_heard'}}), 'window 25 min');
  assert.equal(P.pillText({lease: {state: 'ok', kind: 'session', status: 'live'}, roam: null}), 'session');
  assert.equal(P.pillText({lease: {state: 'old', kind: 'window', status: 'live', seconds_left: 99}}), '', 'an old lease word is not shown as open');
  assert.equal(P.pillText({lease: {state: 'none'}, roam: {state: 'quiet', status: {roam_id: 'r', phase: 'cruising'}}}), '', 'a roam status that stopped coming is not "roaming"');
  assert.equal(P.pillText(null), '');
  assert.equal(P.roamWords(cruising, NOW).text, 'Driving where the floor is free for 65 s, started by Orion');
  assert.equal(P.roamWords({state: 'quiet', age_s: 40, status: {roam_id: 'r', phase: 'ended', ended_reason: 'stopped_by_orion'}}, NOW).text,
    'Roam ended: Orion stopped it (last heard 40 s ago)');
  assert.equal(P.roamWords({state: 'never_heard'}, NOW).text, 'Roam: nothing heard yet');
});

test('free-floor bars scale 0..1 to a height, and a missing reading draws nothing', () => {
  const bars = P.freeBars([0, 0.2, 0.25, 0.49, 0.5, 0.75, 1, 1.4, -1]);
  assert.deepEqual(bars.map((b) => b.pct), [0, 20, 25, 49, 50, 75, 100, 100, 0]);
  assert.deepEqual(bars.map((b) => b.tone), ['bad', 'bad', 'warn', 'warn', 'good', 'good', 'good', 'good', 'bad']);
  assert.equal(P.freeBars(null), null);
  assert.equal(P.freeBars([0.5, 0.5]), null, 'not nine slices');
  assert.equal(P.freeBars([1, 1, 1, 1, null, 1, 1, 1, 1]), null);
  assert.deepEqual([P.leanPct(-1), P.leanPct(0), P.leanPct(0.5), P.leanPct(3), P.leanPct(null)], [0, 50, 75, 100, null]);
  assert.deepEqual([P.leanWords(-0.8), P.leanWords(0.3), P.leanWords(0.05), P.leanWords(undefined)], ['hard left', 'a little right', 'straight on', 'no steer']);
});

test('wheel bars scale to the top speed and name the direction', () => {
  assert.deepEqual(P.wheelBar(90, 180), {pct: 50, dir: 'forward'});
  assert.deepEqual(P.wheelBar(-255, 255), {pct: 100, dir: 'back'});
  assert.deepEqual(P.wheelBar(0, 180), {pct: 0, dir: 'stopped'});
  assert.deepEqual(P.wheelBar(300, 180), {pct: 100, dir: 'forward'});
  assert.equal(P.wheelBar(undefined, 180), null);
});

test('each kind of jog tells the two wheels the right thing', () => {
  assert.deepEqual(P.jogWheels('forward', 120), {left: 120, right: 120});
  assert.deepEqual(P.jogWheels('back', 120), {left: -120, right: -120});
  assert.deepEqual(P.jogWheels('spin_left', 100), {left: -100, right: 100});
  assert.deepEqual(P.jogWheels('spin_right', 100), {left: 100, right: -100});
  assert.deepEqual(P.jogWheels('arc_left', 100), {left: 50, right: 100});
  assert.deepEqual(P.jogWheels('arc_right', 100), {left: 100, right: 50});
  assert.deepEqual(P.jogWheels('forward', 999), {left: 255, right: 255}, 'never above the hard top');
  assert.equal(P.jogWheels('moonwalk', 100), null);
  assert.deepEqual(P.jogBody({kind: 'spin_left', speed: 90, duration_ms: 9000}), {op: 'jog', left: -90, right: 90, duration_ms: 5000});
});

test('the ready-made list is forward at 60 to 210 for 0.7 s each', () => {
  const list = P.stallList();
  assert.deepEqual(list.map((s) => s.speed), [60, 90, 120, 150, 180, 210]);
  assert.ok(list.every((s) => s.kind === 'forward' && s.duration_ms === 700));
  assert.equal(P.jogWords(list[0]), 'Forward at 60 for 0.7 s');
});

test('no answer from the car is not a failure, and a refusal keeps its reason', () => {
  assert.deepEqual(P.resultWords({answered: false, message: 'No answer from the car. It may or may not have done it.'}),
    {tone: 'warn', text: 'No answer from the car. It may or may not have done it.'});
  assert.deepEqual(P.resultWords({answered: true, ok: false, reason: 'no_window'}), {tone: 'bad', text: 'The car said no: no_window'});
  assert.deepEqual(P.resultWords({answered: true, accepted: false, refuse_reason: 'camera_blind'}), {tone: 'bad', text: 'The car said no: camera_blind'});
  assert.equal(P.resultWords({answered: true, ok: true}).tone, 'good');
  assert.equal(P.resultWords({error: 'Not sent: HTTP 503'}).tone, 'bad');
});

test('the list runs one by one, waits out each move plus the gap, and stops when told', async () => {
  const log = [];
  let clock = 0;
  const steps = [{kind: 'forward', speed: 60, duration_ms: 700}, {kind: 'forward', speed: 90, duration_ms: 700}, {kind: 'forward', speed: 120, duration_ms: 700}];
  const results = await P.runSequence(steps, {
    gapMs: 2000, now: () => clock,
    sleep: async (ms) => { log.push('sleep ' + ms); clock += ms; },
    send: async (step) => { log.push('send ' + step.speed); clock += 100; return {answered: true, ok: true, action_id: 'a' + step.speed}; },
    onStart: (i) => log.push('start ' + i),
    onResult: (i, step, res) => log.push('result ' + i + ' ' + res.action_id),
  });
  assert.deepEqual(log, ['start 0', 'send 60', 'result 0 a60', 'sleep 2600', 'start 1', 'send 90', 'result 1 a90', 'sleep 2600',
    'start 2', 'send 120', 'result 2 a120'], 'an answer that came at once still waits 0.7 s + 2 s before the next jog');
  assert.equal(results.length, 3);

  clock = 0;
  const slow = [];
  await P.runSequence(steps.slice(0, 2), {
    gapMs: 2000, now: () => clock, sleep: async (ms) => { slow.push(ms); clock += ms; },
    send: async () => { clock += 3700; return {answered: false}; },
  });
  assert.deepEqual(slow, [2000], 'the Hub already waited out the move: only the gap is left');

  let sent = 0;
  const stopped = await P.runSequence(steps, {gapMs: 1, now: () => 0, sleep: async () => {}, stopped: () => sent >= 1,
    send: async () => { sent += 1; return {answered: true, ok: true}; }});
  assert.equal(stopped.length, 1, 'stop ends the list before the next jog');

  const broken = await P.runSequence(steps, {gapMs: 1, now: () => 0, sleep: async () => {},
    send: async () => { throw new Error('HTTP 503'); }});
  assert.deepEqual(broken, [{error: 'Not sent: HTTP 503'}], 'if the Hub cannot send, the rest is not fired blind');
});

test('past moves filter by who chose, and say what the camera saw', () => {
  const rows = [
    {kind: 'move', id: 'a', chooser: 'orion', camera_saw_motion: null, witness_reason: 'uncalibrated', asked_left: 40, asked_right: 40},
    {kind: 'move', id: 'b', chooser: 'juniper', camera_saw_motion: true, left: 120, right: -120},
    {kind: 'move', id: 'c', chooser: 'remote', camera_saw_motion: false},
    {kind: 'roam', id: 'd', chooser: 'orion', camera_saw_motion: true, speed_peak: 150},
  ];
  assert.deepEqual(P.filterMoves(rows, 'all').map((r) => r.id), ['a', 'b', 'c', 'd']);
  assert.deepEqual(P.filterMoves(rows, 'orion').map((r) => r.id), ['a', 'd']);
  assert.deepEqual(P.filterMoves(rows, 'juniper').map((r) => r.id), ['b']);
  assert.deepEqual(P.filterMoves(rows, 'remote').map((r) => r.id), ['c']);
  assert.deepEqual(P.filterMoves(rows, 'roam').map((r) => r.id), ['d']);
  assert.equal(P.sawWords(rows[0]), 'no verdict (uncalibrated)', 'no verdict is not "no"');
  assert.deepEqual([P.sawWords(rows[1]), P.sawWords(rows[2])], ['yes', 'no']);
  assert.deepEqual(rows.map(P.speedWords), ['L 40 / R 40 (asked)', 'L 120 / R -120', 'not recorded', 'up to 150']);
  assert.equal(P.chooserWords({chooser: null}), 'not recorded');
});

test('the time strip places marks by time and drops what is outside the hour', () => {
  const hour = 3600 * 1000;
  const marks = P.timelineMarks([
    {at: iso(1800), end: iso(1800 - 36), kind: 'roam', title: 'a'},
    {at: iso(900), end: iso(900), kind: 'decision', title: 'b'},
    {at: iso(7200), end: iso(7100), kind: 'move', title: 'too old'},
    {at: iso(3700), end: iso(3500), kind: 'move', title: 'starts before the strip'},
    {at: 'not a time', kind: 'move', title: 'bad'},
  ], NOW, hour);
  assert.deepEqual(marks.map((m) => m.title), ['starts before the strip', 'a', 'b']);
  assert.deepEqual([marks[1].leftPct, marks[1].widthPct], [50, 1]);
  assert.deepEqual([marks[2].leftPct, marks[2].widthPct], [75, 0]);
  assert.deepEqual([marks[0].leftPct, marks[0].widthPct], [0, 2.78], 'clipped to the strip');
  const items = P.timelineItems(
    [{kind: 'roam', at: iso(10), started_at: iso(40), ended_at: iso(10), chooser: 'orion', intent: 'find the door', roam_ended_reason: 'stopped_by_juniper'},
      {kind: 'move', at: iso(100), started_at: iso(101), ended_at: iso(100), chooser: 'juniper', status: 'completed'}],
    [{decided_at: iso(20), chosen_by: 'kev', chosen: 'left'}, {decided_at: iso(15), chosen_by: 'reflex_only', outcome: 'kev_down'}]);
  assert.deepEqual(items.map((i) => i.kind), ['roam', 'stop', 'move', 'decision', 'decision']);
  assert.equal(items[1].title, 'Roam ended: Juniper stopped it');
  assert.equal(items[4].title, 'Reflex only: Kev did not answer');
});

test('room readings show whatever the route returned, with units', () => {
  assert.deepEqual(P.roomRows({ok: true, age_sec: 4, sample: {temp_c: 21.46, humidity_pct: 40, sensor_online: true, sample_age_sec: 3}}),
    [{name: 'temp', value: '21.5 °C'}, {name: 'humidity', value: '40 %'}]);
  assert.deepEqual(P.roomRows({measurements: {cabinet_temp_c: 30, cabinet_pressure_hpa: 870.12}}),
    [{name: 'temp', value: '30 °C'}, {name: 'pressure', value: '870 hPa'}]);
  assert.deepEqual(P.roomRows({rms: 0.0123, activity: 0.3, n: 40}), [{name: 'rms', value: '0.012'}, {name: 'activity', value: '0.3'}], 'a small number is not rounded to 0');
  assert.deepEqual(P.roomRows(null), []);
  assert.deepEqual(P.roomState({state: 'unreachable', reason: 'could not read it (TimeoutError)', reading: null}),
    {tone: 'bad', text: 'not reachable: could not read it (TimeoutError)'});
  assert.deepEqual(P.roomState({state: 'ok', reading: {ok: true, age_sec: 4, sample: {}}}), {tone: 'good', text: '4 s ago'});
  assert.deepEqual(P.roomState({state: 'ok', reading: {ok: false, age_sec: 900, sample: {}}}), {tone: 'warn', text: 'old reading, 15 min ago'});
  assert.deepEqual(P.roomState({state: 'ok', reading: {ok: false, age_sec: null, sample: null, error: 'office_env_latest_unavailable'}}),
    {tone: 'off', text: 'no reading (office_env_latest_unavailable)'});
});

test("Kev's choice and a reflex-only step read differently", () => {
  const kev = {decided_at: iso(5), chosen_by: 'kev', chosen: 'left', probabilities: {left: 0.7, ahead: 0.3}, bias: -0.5, pace: 'cruise'};
  assert.equal(P.decisionWords(kev, NOW).head, '5 s ago: Kev chose left (70% sure). Steer sent: a little left, pace cruise.');
  const reflex = {decided_at: iso(5), chosen_by: 'reflex_only', outcome: 'vision_down'};
  assert.deepEqual(P.decisionWords(reflex, NOW), {tone: 'warn', head: '5 s ago: reflex only, because the vision models did not answer. No steer was sent.'});
  assert.match(P.decisionWords({...reflex, outcome: 'intent_changed'}, NOW).head, /because the intent changed while it was looking\. No steer/);
  assert.match(P.decisionWords({...reflex, outcome: 'frame_too_old'}, NOW).head, /because the camera frame was too old to steer by\. No steer/);
  assert.deepEqual(P.decisionWords({...kev, bias: null, pace: null, outcome: 'steer_unconfirmed'}, NOW),
    {tone: 'warn', head: '5 s ago: Kev chose left (70% sure). The bus did not confirm the steer, so it may not have reached the car.'});
  assert.equal(P.optionWords({option_id: 'ahead', summary: 'the hall', free: 0.4, novelty: null, things: ['chair'], holds_target: true}, kev),
    'ahead: the hall · free floor 40% · new-ness not scored · sees chair · has the thing the roam is looking for · chance 30%');
});

test('the start dialog says the stops and the stairs, and leads with Orion having stopped', () => {
  const plain = P.confirmStartText('explore', false);
  assert.match(plain, /^Start a roam\?/);
  assert.match(plain, /No stop button is fitted on the car\. The remote and the red STOP here are the stops\./);
  assert.match(plain, /Block the stairs/);
  assert.match(P.confirmStartText('explore', true), /^Orion stopped the last roam\./);
  assert.match(P.confirmStartText('explore', false, true), /^The Hub could not read how the last roam ended/);
  assert.match(P.confirmStartText('explore', true, true), /^Orion stopped the last roam\./);
});

// ---------------------------------------------------------------- with a page

let JSDOM = null;
try { ({JSDOM} = require('jsdom')); } catch (_) { /* CI installs it */ }
const skip = !JSDOM && 'jsdom not installed';

const PAGE = '<div id="conversation"></div><input type="checkbox" id="textToSpeechToggle">'
  + '<button id="embodimentOpenBtn">Embodiment <span id="embodimentPill" hidden></span></button>'
  + '<div id="embodimentModalRoot" class="hidden"><div id="embodimentModalBackdrop"></div>'
  + '<div id="embodimentModalDialog"><button id="embodimentModalClose"></button><div id="embodimentPanelBody"></div></div></div>';

function leaf(availability) { return {availability, observed_at: availability === 'observed' ? new Date().toISOString() : null, source: 't'}; }

function overview(over) {
  return {
    now: new Date().toISOString(),
    car: {status: 'live', age_s: 1, recent_outcomes: [], state: {
      control_mode: 'SAFE_IDLE', command_owner: 'none', pi: leaf('observed'), uno: leaf('observed'), serial: leaf('observed'),
      motor_driver: leaf('observed'), battery: leaf('not_fitted'), e_stop: leaf('not_fitted'), camera: leaf('observed'), audio: leaf('unknown'),
    }},
    lease: {state: 'none', reason: 'no window is open and no session is armed'},
    roam: {state: 'never_heard', age_s: null, status: null},
    last_roam_end: {state: 'not_known', end: null}, orion_stopped_last_roam: false,
    decision: {state: 'never_heard', decision: null}, last_car_answer: {state: 'never_heard', reply: null},
    last_move: {parts: {single_moves: {state: 'ok'}, roam_segments: {state: 'not_there_yet'}}, move: {id: 'a1', chooser: 'orion'}, age_s: 240},
    counts: {}, rooms: {office: {state: 'ok', reading: {ok: true, age_sec: 5, sample: {temp_c: 21.5}}}, closet: {state: 'unreachable', reason: 'could not read it (TimeoutError)', reading: null}},
    pace_speeds: {state: 'single_move_only', marks: [{word: 'low', speed: 40}, {word: 'medium', speed: 60}]},
    ...over,
  };
}

function harness(t) {
  const dom = new JSDOM(PAGE, {pretendToBeVisual: true});
  const calls = [];
  const replies = {
    '/api/embodiment/overview': () => overview(),
    '/api/embodiment/moves': () => ({moves: [], parts: {single_moves: {state: 'ok'}, roam_segments: {state: 'not_there_yet'}}, next_before: null}),
    '/api/embodiment/decisions': () => ({decisions: [], parts: {stored: {state: 'not_there_yet'}, live: {state: 'ok', count: 0}}}),
    '/api/embodiment/places': () => ({state: 'not_there_yet', count: null, places: []}),
    '/api/embodiment/nav': () => ({state: 'unreachable', reason: 'camera not reachable (ConnectTimeout)'}),
    '/api/embodiment/camera.jpg': () => ({__status: 503, state: 'unreachable', reason: 'camera not reachable (ConnectTimeout)'}),
    '/api/embodiment/operator': (body) => ({sent: true, answered: true, op: body.op, ok: true, action_id: body.op === 'jog' ? 'hub-' + body.left : null}),
    '/api/embodiment/roam': (body) => ({sent: true, answered: true, op: body.op, accepted: true, roam_id: 'roam-1'}),
  };
  const intervals = [];
  const env = {
    document: dom.window.document, Event: dom.window.Event, confirmAnswers: [], confirmAsked: [],
    confirm: (text) => { env.confirmAsked.push(text); return env.confirmAnswers.length ? env.confirmAnswers.shift() : true; },
    setInterval: (fn, ms) => { intervals.push({fn, ms}); return intervals.length; },
    clearInterval: (id) => { if (intervals[id - 1]) intervals[id - 1].fn = () => {}; },
    setTimeout: (fn) => { fn(); return 0; }, // the gap between jogs passes at once in tests
    fetch: async (url, options) => {
      const path = url.split('?')[0];
      const body = options && options.body ? JSON.parse(options.body) : null;
      calls.push({url, path, body, headers: (options && options.headers) || {}});
      const data = replies[path] ? replies[path](body) : {__status: 404};
      const status = data.__status || 200;
      return {ok: status < 400, status, json: async () => data, headers: {get: () => null}, blob: async () => ({})};
    },
  };
  const saved = {};
  Object.keys(env).forEach((key) => { saved[key] = Object.getOwnPropertyDescriptor(globalThis, key); globalThis[key] = env[key]; });
  t.after(() => Object.keys(env).forEach((key) => { if (saved[key]) Object.defineProperty(globalThis, key, saved[key]); else delete globalThis[key]; }));
  const q = (name) => dom.window.document.querySelector('[data-emb="' + name + '"]');
  return {dom, doc: dom.window.document, calls, replies, intervals, env, q, tick: () => new Promise((r) => setImmediate(r))};
}

test('the panel is useful with only the car state: every part says what it is or that it is missing', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await page.tick();
  assert.equal(page.doc.getElementById('embodimentPill').hidden, true, 'nothing open, nothing running: no pill');
  await panel.open();
  await page.tick();
  assert.equal(page.doc.getElementById('embodimentModalRoot').classList.contains('hidden'), false);
  assert.equal(page.doc.getElementById('embodimentModalRoot').parentElement, page.doc.body);
  const text = page.doc.getElementById('embodimentPanelBody').textContent;
  for (const words of ['Car connected', 'Nobody. The motors are idle.', 'No window open', 'Roam: nothing heard yet', '4 min ago (Orion)',
    'Battery', 'not fitted', 'Stop button', 'Mic and speaker', 'not known · age missing',
    'Office', '21.5 °C', 'Closet', 'not reachable: could not read it (TimeoutError)', 'Cabinet', 'not read yet',
    'missing: the car sends them only while a window is open', 'not measured', 'missing: the car says them when a window opens',
    'Roam stretches are not stored yet', 'No choices yet', 'Not there yet: place memory comes with the planner build.',
    'the two single-move speeds', 'No stop button is fitted on the car']) {
    assert.ok(text.includes(words), 'the panel says: ' + words);
  }
  assert.doesNotMatch(page.q('motors').textContent, /\b0 \(stopped\)/, 'unknown wheel commands are not drawn as zero');
});

test('the pill shows an open window, then a running roam', {skip}, async (t) => {
  const page = harness(t);
  const lease = {state: 'ok', kind: 'window', status: 'live', seconds_left: 1500, speed_ceiling: 180};
  page.replies['/api/embodiment/overview'] = () => overview({lease});
  const panel = P.mount();
  await page.tick();
  const pill = page.doc.getElementById('embodimentPill');
  assert.deepEqual([pill.hidden, pill.textContent], [false, 'window 25 min']);
  page.replies['/api/embodiment/overview'] = () => overview({lease, roam: {state: 'live', age_s: 0.5, status: {
    roam_id: 'r1', phase: 'cruising', started_by: 'orion', intent: 'find the door', left: 90, right: 180, stuck_count: 2, escapes: 1,
    segments_stored: 3, shift_px: 3.25, free: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    steer: {bias: -0.5, pace: 'cruise', received_at: new Date().toISOString(), expires_at: new Date(Date.now() + 5000).toISOString()}}}});
  await panel.open();
  await page.tick();
  assert.equal(pill.textContent, 'roaming');
  const motors = page.q('motors');
  assert.deepEqual(Array.from(motors.querySelectorAll('.emb-fill')).map((f) => [f.style.width, f.dataset.dir]), [['50%', 'forward'], ['100%', 'forward']]);
  assert.match(motors.textContent, /3\.3 px between frames \(not calibrated/);
  assert.match(motors.textContent, /Times stuck2/);
  const camera = page.q('camera');
  assert.deepEqual(Array.from(camera.querySelectorAll('.emb-bar')).map((b) => b.style.height), ['10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%']);
  assert.equal(camera.querySelector('.emb-lean').style.left, '25%');
  assert.match(camera.textContent, /Kev says go a little left, pace cruise/);
  assert.match(page.q('roam-line').textContent, /Running now: "find the door"/);
});

test('STOP is one tap with no confirm, and says what the car answered', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  page.calls.length = 0;
  page.q('stop').click();
  await page.tick();
  const stop = page.calls.find((c) => c.path === '/api/embodiment/operator');
  assert.deepEqual(stop.body, {op: 'stop'});
  assert.equal(stop.headers['X-Requested-With'], 'orion-hub');
  assert.deepEqual(page.env.confirmAsked, [], 'STOP never asks');
  assert.equal(page.q('notice').textContent, 'STOP: The car took it.');
  page.replies['/api/embodiment/operator'] = () => ({sent: true, answered: false, message: 'No answer from the car. It may or may not have done it.'});
  page.q('kick-stop').click();
  await page.tick();
  assert.equal(page.q('notice').textContent, 'Stop: No answer from the car. It may or may not have done it.');
  assert.equal(page.q('notice').dataset.tone, 'warn');
});

test('STOP still goes out while the overview answers 500', {skip}, async (t) => {
  const page = harness(t);
  page.replies['/api/embodiment/overview'] = () => ({__status: 500});
  const panel = P.mount();
  await panel.open();
  await page.tick();
  page.calls.length = 0;
  page.q('stop').click();
  await page.tick();
  assert.deepEqual(page.calls.find((c) => c.path === '/api/embodiment/operator').body, {op: 'stop'});
  assert.equal(page.q('notice').textContent, 'STOP: The car took it.');
});

test('after STOP a line stays up until the car says its motors are off', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  await page.tick();
  const hold = page.q('stop-hold');
  assert.equal(hold.hidden, true, 'no STOP yet: no line');
  let answer;
  page.replies['/api/embodiment/operator'] = () => ({sent: true, answered: false, message: 'No answer'});
  const realFetch = page.env.fetch;
  globalThis.fetch = (url, options) => (url.includes('/operator') ? new Promise((r) => { answer = () => r(realFetch(url, options)); }) : realFetch(url, options));
  page.q('stop').click();
  assert.equal(hold.hidden, false);
  assert.match(hold.textContent, /The car may still be moving/);
  answer();
  await page.tick(); await page.tick();
  assert.match(hold.textContent, /has not answered STOP\. It may still be moving/);
  assert.match(P.stopHoldWords({state: 'taken', taken_age_s: 1, power_after: true}, null).text, /still reports motor power/);
  assert.match(P.stopHoldWords({state: 'unanswered', restored: true}, null).text, /before the Hub restarted.*Press STOP again/);
  assert.match(P.stopHoldWords({state: 'could_not_read'}, null).text, /cannot read whether an earlier STOP/);
  assert.match(P.stopHoldWords({state: 'could_not_read'}, 'unanswered').text, /has not answered STOP/);
  assert.equal(P.stopHoldWords({state: 'taken', taken_age_s: 2}, null).tone, 'warn');
  assert.equal(P.stopHoldWords({state: 'stopped'}, null), null);
  assert.match(P.stopHoldWords({state: 'stopped'}, 'not_sent').text, /was not sent/);
  page.replies['/api/embodiment/overview'] = () => overview({stop: {state: 'stopped'}});
  globalThis.fetch = page.env.fetch;
  await panel.open();
  await page.tick(); await page.tick();
  assert.equal(hold.hidden, true, 'the car said zero: the line goes');
});

test('open window sends the minutes and the top speed; start asks first and can be declined', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  page.calls.length = 0;
  page.q('minutes').value = '45';
  page.q('ceiling').value = '170';
  page.q('kick-open').click();
  await page.tick();
  assert.deepEqual(page.calls.find((c) => c.path === '/api/embodiment/operator').body, {op: 'open_window', minutes: 45, speed_ceiling: 170});
  page.calls.length = 0;
  page.env.confirmAnswers.push(false);
  page.q('kick-start').click();
  await page.tick();
  assert.equal(page.calls.filter((c) => c.path === '/api/embodiment/roam').length, 0, 'declined: nothing sent');
  assert.match(page.env.confirmAsked[0], /^Start a roam\?[\s\S]*No stop button is fitted/);
  page.q('intent').value = 'find the door';
  page.q('start').click();
  await page.tick();
  assert.deepEqual(page.calls.find((c) => c.path === '/api/embodiment/roam').body, {op: 'start', intent: 'find the door', confirm_orion_stopped: false});
});

test('after Orion stopped the last roam the panel says so first, and only her yes sends the confirm', {skip}, async (t) => {
  const page = harness(t);
  page.replies['/api/embodiment/overview'] = () => overview({orion_stopped_last_roam: true,
    last_roam_end: {state: 'ok', end: {reason: 'stopped_by_orion', at: new Date().toISOString()}}});
  const panel = P.mount();
  await panel.open();
  await page.tick();
  assert.match(page.q('roam-line').textContent, /^Orion stopped the last roam\./);
  page.calls.length = 0;
  page.env.confirmAnswers.push(false, true);
  page.q('start').click();
  await page.tick();
  assert.match(page.env.confirmAsked[0], /^Orion stopped the last roam\. Start a new one anyway\?/);
  assert.equal(page.calls.filter((c) => c.path === '/api/embodiment/roam').length, 0);
  page.q('start').click();
  await page.tick();
  assert.equal(page.calls.find((c) => c.path === '/api/embodiment/roam').body.confirm_orion_stopped, true);
});

test('the ready-made list runs jog by jog, shows each result, and a label posts for that move', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  page.q('load-stall').click();
  assert.equal(page.q('plan').querySelectorAll('li').length, 6);
  page.calls.length = 0;
  await panel.runPlan();
  const jogs = page.calls.filter((c) => c.path === '/api/embodiment/operator').map((c) => c.body);
  assert.deepEqual(jogs.map((b) => [b.op, b.left, b.right, b.duration_ms]), [60, 90, 120, 150, 180, 210].map((s) => ['jog', s, s, 700]));
  const rows = page.q('results').querySelectorAll('[data-result]');
  assert.equal(rows.length, 6);
  assert.match(rows[2].textContent, /Forward at 120 for 0\.7 s: The car took it\.Did it move\?MovedDid not moveWheels were up/);
  page.calls.length = 0;
  Array.from(rows[2].querySelectorAll('button')).find((b) => b.textContent === 'Did not move').click();
  await page.tick();
  await page.tick();
  assert.deepEqual(page.calls.find((c) => c.path === '/api/embodiment/operator').body, {op: 'label', action_id: 'hub-120', label: 'not_moved'});
  const after = page.q('results').querySelectorAll('[data-result]')[2];
  assert.match(after.textContent, /You said: did not move\. Stored\./);
  assert.equal(after.querySelectorAll('button').length, 0, 'a labeled move does not ask again');
  assert.equal(page.q('results').querySelectorAll('[data-result]')[3].querySelectorAll('button').length, 3, 'the others still ask');
});

test('a label the car refused shows the buttons again', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  page.q('add').click();
  await panel.runPlan();
  page.replies['/api/embodiment/operator'] = () => ({sent: true, answered: true, ok: false, reason: 'unknown_action'});
  page.q('results').querySelector('button').click();
  await page.tick();
  await page.tick();
  assert.equal(page.q('results').querySelectorAll('button').length, 3);
  assert.match(page.q('notice').textContent, /The car said no: unknown_action/);
});

test('past moves list, filter, and the strip marks them', {skip}, async (t) => {
  const page = harness(t);
  const ago = (s) => new Date(Date.now() - s * 1000).toISOString();
  page.replies['/api/embodiment/moves'] = () => ({next_before: null, parts: {single_moves: {state: 'ok'}, roam_segments: {state: 'ok'}}, moves: [
    {kind: 'roam', id: 's1', at: ago(60), started_at: ago(90), ended_at: ago(60), chooser: 'juniper', intent: 'explore', speed_peak: 150, duration_ms: 30000, camera_saw_motion: true, roam_ended_reason: 'stuck'},
    {kind: 'move', id: 'a1', at: ago(300), started_at: ago(301), ended_at: ago(300), chooser: 'orion', status: 'completed', reason: 'ttl', why: 'to see the door', asked_left: 40, asked_right: 40, duration_ms: 700, camera_saw_motion: null, witness_reason: 'uncalibrated', label: null},
  ]});
  page.replies['/api/embodiment/decisions'] = () => ({parts: {stored: {state: 'ok'}, live: {state: 'ok', count: 0}}, decisions: [
    {decision_id: 'd1', decided_at: ago(70), intent: 'explore', caption: 'a hallway', chosen_by: 'reflex_only', outcome: 'kev_down', options: [{option_id: 'hold', summary: 'wait'}], probabilities: {}, timings_ms: {fetch: 40}},
    {decision_id: 'd0', decided_at: ago(75), intent: 'explore', caption: null, place_refused: true, chosen_by: 'kev', chosen: 'left', outcome: 'chose', options: [], probabilities: {}, timings_ms: {}}]});
  const panel = P.mount();
  await panel.open();
  await page.tick();
  const rows = () => Array.from(page.q('moves').querySelectorAll('tbody tr'));
  assert.equal(rows().length, 2);
  assert.match(rows()[1].textContent, /5 min agoOrionMove: completed \(ttl\)L 40 \/ R 40 \(asked\)1 sno verdict \(uncalibrated\)none yetto see the door/);
  assert.match(rows()[0].textContent, /JuniperRoam: explore \(ended: it got stuck too many times\)up to 15030 syesnot asked/);
  page.q('filter-orion').click();
  assert.deepEqual(rows().map((r) => r.dataset.kind), ['move']);
  page.q('filter-roam').click();
  assert.deepEqual(rows().map((r) => r.dataset.kind), ['roam']);
  page.q('filter-remote').click();
  assert.equal(rows().length, 0);
  assert.match(page.q('moves').textContent, /No moves match this filter\./);
  assert.deepEqual(Array.from(page.q('strip').querySelectorAll('.emb-mark')).map((m) => m.dataset.kind).sort(), ['decision', 'decision', 'move', 'roam', 'stop']);
  assert.match(page.q('mind-line').textContent, /reflex only, because Kev did not answer/);
  assert.match(page.q('decisions').textContent, /Saw: a hallway/);
  assert.match(page.q('decisions').textContent, /Orion refused this place\. Nothing of the look is kept\./);
});

test('the talk column mirrors the Hub chat, sends through the same chat, and binds mic and speech', {skip}, async (t) => {
  const page = harness(t);
  const conversation = page.doc.getElementById('conversation');
  const bubble = (sender, text) => {
    const div = page.doc.createElement('div');
    div.dataset.sender = sender;
    const body = page.doc.createElement('p');
    body.dataset.messageBody = '1';
    body.textContent = text;
    div.append(body);
    conversation.append(div);
    page.doc.dispatchEvent(new page.dom.window.CustomEvent(P.CHAT_EVENT, {detail: {sender}}));
  };
  bubble('You', 'earlier message');
  const said = [];
  const mic = [];
  let ready = true;
  globalThis.OrionHubChat = {ready: () => ready, say: async (...args) => { said.push(args); bubble('You', args[0]); },
    startTalking: (surface) => mic.push('start ' + surface), stopTalking: () => mic.push('stop')};
  t.after(() => { delete globalThis.OrionHubChat; });
  const panel = P.mount();
  await panel.open();
  const chat = page.q('chat');
  assert.match(chat.textContent, /You: earlier message/, 'backfilled on open');
  bubble('Orion', 'I can see the hallway.');
  assert.match(chat.textContent, /Orion: I can see the hallway\./, 'a new bubble shows without a reload');
  page.q('chat-input').value = 'go find the door';
  page.q('send').click();
  await page.tick();
  assert.deepEqual(said, [['go find the door', undefined, undefined, 'hub_embodiment']], 'her own words, no history source, sent from this panel');
  assert.equal(page.q('chat-input').value, '');
  assert.match(chat.textContent, /You: go find the door/);
  ready = false;
  page.q('chat-input').value = 'again';
  page.q('send').click();
  await page.tick();
  assert.equal(said.length, 1);
  assert.equal(page.q('chat-input').value, 'again', 'an unsent message stays in the box');
  assert.match(page.q('chat-note').textContent, /Not sent: Orion is still answering/);
  const button = page.q('mic');
  button.dispatchEvent(new page.dom.window.Event('pointerdown', {cancelable: true}));
  button.dispatchEvent(new page.dom.window.Event('pointerup'));
  button.dispatchEvent(new page.dom.window.Event('pointerup'));
  assert.deepEqual(mic, ['start hub_embodiment', 'stop'], 'hold starts, letting go stops, once');
  const heard = (surface) => page.doc.dispatchEvent(new page.dom.window.CustomEvent('orion-hub-heard', {detail: {surface}}));
  const atOnce = globalThis.setTimeout; // the harness runs timers at once, and this one takes the note away
  globalThis.setTimeout = () => 0;
  heard('hub_embodiment');
  assert.equal(page.q('chat-note').textContent, 'Hub got your words.');
  heard('car');
  assert.equal(page.q('chat-note').textContent, 'Hub got your words from the car.');
  globalThis.setTimeout = atOnce;
  const main = page.doc.getElementById('textToSpeechToggle');
  let changed = 0;
  main.addEventListener('change', () => { changed += 1; });
  const speak = page.q('speak');
  speak.checked = true;
  speak.dispatchEvent(new page.dom.window.Event('change'));
  assert.deepEqual([main.checked, changed], [true, 1], 'the Hub toggle is the one that is set');
  page.calls.length = 0;
  page.q('car-mic').click();
  await page.tick();
  assert.deepEqual(page.calls.find((c) => c.path === '/api/embodiment/operator').body, {op: 'talk', talk_seconds: 5});
});

test('the camera says it is not reachable, and stops asking when the view is off or the panel is closed', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  await page.tick();
  await page.tick();
  assert.match(page.q('camera').textContent, /Camera not reachable\. Trying again every 2 s\./);
  assert.match(page.doc.getElementById('embodimentPanelBody').textContent, /Last camera frameCamera not reachable/);
  const cameraTimer = page.intervals.find((i) => i.ms === 333);
  const camCalls = () => page.calls.filter((c) => c.path === '/api/embodiment/camera.jpg').length;
  const before = camCalls();
  await cameraTimer.fn();
  assert.equal(camCalls(), before, 'while it is down it is asked every 2 s, not 3 times a second');
  page.q('cam-toggle').click();
  panel.state.camNextAt = 0;
  await cameraTimer.fn();
  assert.equal(camCalls(), before, 'view off: nothing fetched');
  assert.match(page.q('camera').textContent, /The camera view is off/);
  page.q('cam-toggle').click();
  await cameraTimer.fn();
  assert.equal(camCalls(), before + 1, 'view back on: fetched again');
  panel.close();
  panel.state.camNextAt = 0;
  await cameraTimer.fn();
  assert.equal(camCalls(), before + 1, 'closed: the timers are gone');
  assert.equal(page.doc.getElementById('embodimentModalRoot').classList.contains('hidden'), true);
});

test('a frame that arrives replaces the waiting words, and its age shows in the top bar', {skip}, async (t) => {
  const page = harness(t);
  const made = [];
  globalThis.URL.createObjectURL = (blob) => { made.push(blob); return 'blob:frame-' + made.length; };
  globalThis.URL.revokeObjectURL = () => {};
  t.after(() => { delete globalThis.URL.createObjectURL; delete globalThis.URL.revokeObjectURL; });
  const real = page.env.fetch;
  globalThis.fetch = async (url, options) => {
    if (url.split('?')[0] !== '/api/embodiment/camera.jpg') return real(url, options);
    return {ok: true, status: 200, json: async () => ({}), blob: async () => ({jpeg: true}),
      headers: {get: (name) => (name === 'X-Frame-Ts' ? String(Date.now() / 1000 - 0.3) : null)}};
  };
  const panel = P.mount();
  await panel.open();
  await page.tick();
  await page.tick();
  const camera = page.q('camera');
  assert.equal(camera.querySelector('img').getAttribute('src'), 'blob:frame-1');
  assert.equal(camera.querySelector('.emb-cam-msg').hidden, true, 'the waiting words are gone');
  assert.match(page.doc.getElementById('embodimentPanelStyle').textContent, /#embodimentModalDialog \[hidden\]\{display:none !important\}/,
    'hidden wins over the display the overlay class sets (seen in a real browser 2026-12-25)');
  await panel.refresh();
  assert.match(page.doc.getElementById('embodimentPanelBody').textContent, /Last camera framejust now/);
});

test('when the Hub does not answer, the facts say so and nothing old stays on screen', {skip}, async (t) => {
  const page = harness(t);
  const panel = P.mount();
  await panel.open();
  page.replies['/api/embodiment/overview'] = () => ({__status: 500});
  await panel.refresh();
  const text = page.doc.getElementById('embodimentPanelBody').textContent;
  assert.match(text, /LinkThe Hub did not answer \(HTTP 500\)/);
  assert.doesNotMatch(text, /Car connected/);
  assert.deepEqual([page.doc.getElementById('embodimentPill').hidden, page.doc.getElementById('embodimentPill').textContent], [false, 'body ?']);
});

test('reads never pile up behind a slow Hub, and STOP still goes out while they wait', {skip}, async (t) => {
  const page = harness(t);
  const real = page.env.fetch;
  const slow = new Set(['/api/embodiment/overview', '/api/embodiment/moves']);
  const signals = [];
  globalThis.fetch = (url, options) => {
    const path = url.split('?')[0];
    if (!slow.has(path)) return real(url, options);
    page.calls.push({url, path, body: null, headers: {}});
    signals.push(options && options.signal);
    return new Promise(() => {}); // the Hub never answers
  };
  const panel = P.mount();
  panel.open(); // not awaited: it waits for the overview, which never comes
  await page.tick();
  const count = (path) => page.calls.filter((c) => c.path === path).length;
  for (const timer of page.intervals.filter((i) => i.ms === 2000 || i.ms === 10000 || i.ms === 30000)) {
    for (let n = 0; n < 5; n += 1) timer.fn();
  }
  panel.refresh();
  await page.tick();
  assert.equal(count('/api/embodiment/overview'), 1, 'one overview read is out, however often the timer fires');
  assert.equal(count('/api/embodiment/moves'), 1, 'one history read is out');
  assert.ok(signals.every((s) => s && typeof s.aborted === 'boolean'), 'every read carries a deadline it can be cut off by');
  page.q('stop').click();
  await page.tick();
  const stop = page.calls.find((c) => c.path === '/api/embodiment/operator');
  assert.deepEqual(stop.body, {op: 'stop'}, 'STOP was sent while the reads were still waiting');
  assert.equal(page.q('notice').textContent, 'STOP: The car took it.');
});

test('a read the Hub never answers is given up and said so', {skip}, async (t) => {
  const page = harness(t);
  const real = page.env.fetch;
  globalThis.fetch = (url, options) => {
    if (url.split('?')[0] !== '/api/embodiment/overview') return real(url, options);
    // The test clock fires the deadline at once, so the signal is already cut.
    return new Promise((resolve, reject) => { if (options.signal.aborted) reject(new Error('aborted')); });
  };
  const panel = P.mount();
  await panel.open();
  assert.match(page.doc.getElementById('embodimentPanelBody').textContent, /LinkThe Hub did not answer \(no answer in 8 s\)/);
  assert.equal(page.doc.getElementById('embodimentPill').textContent, 'body ?');
});

test('when the last roam end could not be read, the start dialog says so and only her yes sends the confirm', {skip}, async (t) => {
  const page = harness(t);
  page.replies['/api/embodiment/overview'] = () => overview({last_roam_end_unreadable: true});
  const panel = P.mount();
  await panel.open();
  assert.match(page.q('roam-line').textContent, /could not be read/);
  page.env.confirmAnswers.push(false);
  page.calls.length = 0;
  page.q('start').click();
  await page.tick();
  assert.match(page.env.confirmAsked[0], /^The Hub could not read how the last roam ended/);
  assert.equal(page.calls.filter((c) => c.path === '/api/embodiment/roam').length, 0, 'she said no: nothing sent');
  page.q('start').click();
  await page.tick();
  assert.equal(page.calls.find((c) => c.path === '/api/embodiment/roam').body.confirm_orion_stopped, true);
});

test('the house map is read when the panel opens, and a Hub that does not answer is said', {skip}, async (t) => {
  const page = harness(t);
  const part = {state: 'ok'};
  page.replies['/api/embodiment/map'] = () => ({places: {...part, count: 1, places: [{place_id: 'p', visits: 2, caption: 'a corner', first_seen_at: '2026-12-25T00:00:00Z', last_seen_at: '2026-12-25T00:00:00Z'}]},
    routes: {...part, routes: []}, refused: {...part, n: 2}, where: {...part, running: false, look: null, map_state: 'ended'}, minutes: {state: 'unknown', reason: 'the planner did not answer'}});
  const panel = P.mount();
  await page.tick();
  assert.ok(!page.calls.some((c) => c.path === '/api/embodiment/map'), 'closed: nothing is read');
  await panel.open();
  await page.tick();
  assert.match(page.q('map-card').textContent, /stopped learning.*No route has been learned yet.*Orion refused 2 places/);
  assert.equal(page.q('map-card').querySelectorAll('button').length, 0, 'the map has no buttons that act');
  page.replies['/api/embodiment/map'] = () => ({__status: 500});
  await page.intervals.find((i) => i.ms === 5000).fn();
  await page.tick(); await page.tick();
  assert.match(page.q('map-card').textContent, /did not answer \(HTTP 500\)/);
});

// ---------------------------------------------------------------- who is at the car

function atTheDoor(over) { return {on: true, live: true, drive: 'lease-1', who: 'unknown', name: null, said_out_loud: false, keep: true, lines: [], unsaid: [], ...over}; }

test('who is at the car is said in plain words, and a spoken Juniper is not taken for her', () => {
  assert.match(P.doorWords(atTheDoor({live: false})), /No drive is running/);
  assert.match(P.doorWords(atTheDoor()), /does not know who is there.*nothing that is private to you/);
  assert.match(P.doorWords(atTheDoor({who: 'just_me'})), /when you two are alone/);
  assert.equal(P.doorWords(atTheDoor({who: 'name', name: 'Sam'})), 'You said Sam is there. Orion answers with nothing that is private to you.');
  assert.match(P.doorWords(atTheDoor({who: 'name', name: 'Sam', said_out_loud: true})), /^Somebody said out loud that they are Sam\./);
  assert.match(P.doorWords(atTheDoor({name: 'Juniper', said_out_loud: true})), /That opens nothing.*Choose Just me if you are there alone/);
  assert.match(P.doorWords(atTheDoor({keep: false})), /from now on is not stored\. What was sent .* before you chose this stays .* about a day\. If Orion is working on an answer right now, the records written before you chose this stay/);
  assert.equal(P.doorWho({role: 'assistant', who: 'orion'}), 'Orion');
  assert.equal(P.doorWho({role: 'user', who: 'car:sam', name: 'Sam'}), 'Sam');
  assert.equal(P.doorWho({role: 'user', who: 'unknown', name: 'Juniper'}), 'Somebody who said they are Juniper');
});

test('the Talk panel says who is at the car, and shows what was said there', {skip}, async (t) => {
  const page = harness(t);
  let door = atTheDoor({lines: [{role: 'user', who: 'unknown', name: null, content: 'hello <b>', ts: ''}, {role: 'assistant', who: 'orion', name: null, content: 'Hi.', ts: ''}]});
  const pressed = [];
  page.replies['/api/embodiment/car-door'] = (body) => {
    if (!body) return door;
    pressed.push(body);
    door = {...door, ...(body.who ? {who: body.who, name: body.name || null} : {}), ...('keep' in body ? {keep: body.keep} : {})};
    return {...door, saved: true, told: body.keep === undefined ? true : toldOfKeep};
  };
  let toldOfKeep = true;
  await P.mount().open();
  await page.tick();
  assert.equal(page.q('door').hidden, false);
  assert.equal(page.q('door-unknown').checked, true);
  assert.match(page.q('door-lines').textContent, /hello <b>.*Orion: Hi\./, 'words are text, never markup');
  assert.equal(page.q('door-unsaid').hidden, true);
  const change = (name) => { page.q(name).checked = true; page.q(name).dispatchEvent(new page.dom.window.Event('change')); };
  change('door-just_me');
  await page.tick();
  change('door-name');
  await page.tick();
  assert.deepEqual(pressed, [{drive: 'lease-1', who: 'just_me'}], 'a name is sent when it is typed and set, not before');
  page.q('door-name-text').value = ' Sam ';
  page.q('door-set').click();
  await page.tick();
  change('door-dont-keep');
  await page.tick();
  assert.deepEqual(pressed.slice(1), [{drive: 'lease-1', who: 'name', name: 'Sam'}, {drive: 'lease-1', keep: false}]);
  assert.match(page.q('door-note').textContent, /You said Sam is there.*not stored/);
  assert.doesNotMatch(page.q('door-note').textContent, /did not confirm/);
  toldOfKeep = false;
  change('door-dont-keep');
  await page.tick();
  assert.match(page.q('door-note').textContent, /may still be stored: the service that runs it did not confirm/);
  assert.equal(page.calls.find((c) => c.body && c.path === '/api/embodiment/car-door').headers['X-Requested-With'], 'orion-hub');
});

test('an answer for her that was not said at the car is on the page', {skip}, async (t) => {
  const page = harness(t);
  page.replies['/api/embodiment/car-door'] = () => atTheDoor({unsaid: [{content: 'the <i>private</i> answer', ts: ''}]});
  await P.mount().open();
  await page.tick();
  assert.equal(page.q('door-unsaid').hidden, false);
  assert.match(page.q('door-unsaid').textContent, /For you, not said aloud: the <i>private<\/i> answer.*after 10 minutes/);
});

test('a press Hub refused says so and shows what still holds; the box is not there while the switch is off', {skip}, async (t) => {
  const page = harness(t);
  page.replies['/api/embodiment/car-door'] = (body) => (body
    ? {__status: 409, detail: {code: 'no_drive', message: 'Nothing was changed: no drive is running.'}} : atTheDoor());
  await P.mount().open();
  await page.tick();
  page.q('door-just_me').checked = true;
  page.q('door-just_me').dispatchEvent(new page.dom.window.Event('change'));
  await page.tick();
  await page.tick();
  assert.match(page.q('door-note').textContent, /Nothing was changed/);
  assert.equal(page.q('door-just_me').checked, false);
  page.replies['/api/embodiment/car-door'] = () => ({on: false});
  page.intervals.forEach((i) => i.fn());
  await page.tick();
  assert.equal(page.q('door').hidden, true);
});
