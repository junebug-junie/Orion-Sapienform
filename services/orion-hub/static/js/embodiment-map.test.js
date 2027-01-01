'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const M = require('./embodiment-map.js');
let JSDOM = null;
try { ({JSDOM} = require('jsdom')); } catch (_) { /* the drawing tests are skipped */ }
const skip = JSDOM ? false : 'jsdom not installed';

const age = (s) => (s === null ? 'age missing' : Math.round(s) + ' s ago');
const place = (id, visits, day) => ({place_id: id, visits, caption: 'a corner', first_seen_at: '2026-12-0' + day + 'T00:00:00Z', last_seen_at: '2026-12-10T00:00:00Z'});
const route = (from, to, tries, over) => Object.assign({from_place: from, to_place: to, did: 'left', did_from: 'motors', tries, troubles: 0, seconds_p50: 3.2}, over);
const good = (over) => Object.assign({
  places: {state: 'ok', count: 3, places: [place('pz', 9, 1), place('pa', 2, 2), place('pm', 1, 3)]},
  routes: {state: 'ok', routes: [route('pz', 'pa', 5, {troubles: 2}), route('pa', 'pz', 1), route('pz', 'pz', 4)]},
  refused: {state: 'ok', n: 0},
  where: {state: 'ok', roam_id: 'r', running: true, map_state: 'writing', last_look_refused: false, look: {age_s: 2, place_id: 'pz', place_sure: true, belief: {pz: 0.8, pa: 0.2}}},
  minutes: {state: 'writing', used: 12.5, allowed: 30, left: 17.5, ends_at: null, reason: null},
}, over);

test('the same map always gives the same picture, inside the frame, with no two dots on each other', () => {
  const ids = Array.from({length: 17}, (_, i) => 'place-' + i);
  const lines = M.linesOf(ids.slice(1).map((id, i) => route(ids[Math.floor(i / 2)], id, 1)), Object.fromEntries(ids.map((id) => [id, 1])));
  const a = M.layout(ids, lines), b = M.layout(ids.slice().reverse(), lines);
  assert.deepEqual(a, b);
  ids.forEach((id, i) => {
    assert.ok(a[id].x >= 0 && a[id].x <= M.WIDTH && a[id].y >= 0 && a[id].y <= M.HEIGHT, id);
    ids.slice(i + 1).forEach((other) => assert.ok(Math.hypot(a[id].x - a[other].x, a[id].y - a[other].y) > 30, id + ' and ' + other));
  });
  assert.deepEqual(M.layout([], []), {});
  assert.deepEqual(M.layout(['x'], []), {x: {x: M.WIDTH / 2, y: M.HEIGHT / 2}});
});

test('there and back are two lines, motor and gyro labels are never added up, and staying is no line', () => {
  const known = {a: 1, b: 2};
  const lines = M.linesOf([route('a', 'b', 2), route('a', 'b', 3, {did: 'right', troubles: 1}), route('a', 'b', 7, {did_from: 'gyro'}),
    route('b', 'a', 1), route('a', 'a', 9), route('a', 'gone', 9)], known);
  assert.deepEqual(lines.map((l) => [l.from, l.to, l.didFrom, l.tries, l.troubles]), [['a', 'b', 'gyro', 7, 0], ['a', 'b', 'motors', 5, 1], ['b', 'a', 'motors', 1, 0]]);
  assert.ok(M.lineWidth(1) < M.lineWidth(2) && M.lineWidth(2) < M.lineWidth(9));
  assert.ok(M.dotSize(1, 80) < M.dotSize(80, 80));
});

test('minutes are said, the end is said, and unknown is not zero', () => {
  assert.equal(M.minutesWords(good()).text, 'Map driving: 12.5 of 30 minutes of driving used, 17.5 left.');
  const ended = good({minutes: {state: 'ended', used: 30.2, allowed: 30, left: 0}});
  assert.match(M.minutesWords(ended).text, /^The map stopped learning: 30\.2 of 30 minutes/);
  const unknown = M.minutesWords(good({minutes: {state: 'unknown', used: null, left: null, reason: 'the planner did not answer'}}));
  assert.equal(unknown.text, 'Minutes of map driving: not known (the planner did not answer).');
  const where = Object.assign(good().where, {map_state: 'ended'});
  assert.match(M.minutesWords(good({where, minutes: {state: 'unknown'}})).text, /stopped learning/);
  assert.doesNotMatch(M.minutesWords(good({where})).text, /ended/, 'the planner says it writes again: an old row does not win');
});

test('unsure is said as unsure, and a refused place is not named', () => {
  const n = {pz: 1, pa: 2};
  assert.match(M.whereWords(good().where, n, age).text, /^The car knows where it is: place 1 80%, place 2 20% \(2 s ago\)/);
  const unsure = {state: 'ok', running: true, look: {age_s: 1, place_sure: false, belief: {pz: 0.4, pa: 0.35, gone: 0.1}}};
  assert.deepEqual(M.whereWords(unsure, n, age), {tone: 'warn', text: 'The car is NOT sure where it is. Likeliest: place 1 40%, place 2 35%, a place not drawn here 10% (1 s ago).'});
  assert.match(M.whereWords(Object.assign({}, unsure, {running: false}), n, age).text, /^At the end of the last roam the car was NOT sure/);
  assert.match(M.whereWords(Object.assign({}, unsure, {last_look_refused: true}), n, age).text, /^The newest look was at a place Orion refused\. Nothing of it is kept/);
  assert.match(M.whereWords({state: 'ok', running: true, look: null}, n, age).text, /No belief yet/);
});

function page() {
  const dom = new JSDOM('<!doctype html><body></body>');
  const view = M.create(dom.window.document, age);
  dom.window.document.body.append(view.node);
  const q = (name) => view.node.querySelector('[data-emb="' + name + '"]');
  return {dom, view, q, all: (css) => Array.from(view.node.querySelectorAll(css))};
}

test('dots, lines, trouble and the glow are drawn, and a tap tells the ways out', {skip}, () => {
  const p = page();
  p.view.show(good(), Date.parse('2026-12-10T00:01:00Z'));
  assert.deepEqual(p.all('.m-num').map((t) => t.textContent), ['1', '2', '3'], 'numbered by first seen');
  const lines = p.all('.m-line');
  assert.deepEqual(lines.map((l) => [l.dataset.once, l.dataset.trouble]).sort(), [['0', '1'], ['1', '0']]);
  assert.equal(p.all('.m-mark').length, 1, 'trouble is marked, not only coloured');
  assert.deepEqual(p.all('.m-glow').map((g) => g.dataset.sure), ['1', '1']);
  assert.equal(p.all('.m-ring').length, 0);
  assert.match(p.q('map-notes').textContent, /Not to scale/);
  assert.match(p.q('map-notes').textContent, /The count Orion is told has it, so that one can be higher/);
  p.all('.m-place')[0].dispatchEvent(new p.dom.window.Event('click'));
  const told = p.q('map-about').textContent;
  assert.match(told, /^Place 1: a corner\. Seen 9 times, last 60 s ago/);
  assert.match(told, /turning left → place 2: 5 tries, trouble 2 times, about 3 s/);
  assert.match(told, /turning left → still here: 4 tries, no trouble/);
  const svg = p.all('svg')[0];
  const later = good(); later.where.look.age_s = 7;
  p.view.show(later, Date.now());
  assert.equal(p.all('svg')[0], svg, 'the same map again is not drawn anew');
  assert.match(p.q('map-where').textContent, /7 s ago/);
  const lost = good(); lost.where.look.place_sure = false;
  p.view.show(lost, Date.now());
  assert.equal(p.all('.m-ring').length, 2);
  assert.deepEqual(p.all('.m-glow').map((g) => g.dataset.sure), ['0', '0']);
});

test('empty, no table, database down and no Hub each say their own sentence, and nothing old stays', {skip}, () => {
  const p = page();
  assert.match(p.view.node.textContent, /Not read yet/);
  p.view.show(good(), 0);
  p.view.show(good({places: {state: 'ok', count: 0, places: []}, routes: {state: 'ok', routes: []}}), 0);
  assert.match(p.q('map-notes').textContent, /The map is empty: the car remembers no place yet/);
  assert.equal(p.all('svg').length, 0);
  const not = {state: 'not_there_yet', reason: 'x'};
  p.view.show(good({routes: not, refused: not, where: not}), 0);
  assert.match(p.q('map-notes').textContent, /Routes: not there yet/);
  assert.equal(p.all('.m-dot').length, 3, 'the places are still shown');
  const down = {state: 'unreadable', reason: 'could not read it'};
  p.view.show(good({places: down, routes: down, refused: down, where: down}), 0);
  assert.match(p.q('map-notes').textContent, /Places: missing: the database could not be read/);
  assert.equal(p.all('svg').length, 0);
  p.view.show(good(), 0);
  p.view.show({failed: 'HTTP 502'}, 0);
  assert.match(p.view.node.textContent, /could not be read: the Hub did not answer \(HTTP 502\)/);
  assert.equal(p.all('svg').length, 0);
  assert.doesNotMatch(p.view.node.textContent, /place 1/);
});
