const test = require('node:test');
const assert = require('node:assert/strict');
const D = require('./dev-sessions.js');

const MAP = 'http://100.92.216.81:8790';

test('a running session opens the map server page focused on its row, in its own origin', () => {
  const a = D.hubAction({ id: 'abc', live: { state: 'live', tmux: 'cc-main-1a2b' }, resume: { available: false } }, MAP);
  assert.equal(a.label, 'Open…');
  assert.equal(a.href, MAP + '/sessions?focus=abc');
  assert.ok(!a.href.includes('/term'));
});

test('an ended session offers Resume through the map server, never a Hub route', () => {
  const a = D.hubAction({ id: 'x y', live: { state: 'ended' }, resume: { available: true } }, MAP);
  assert.equal(a.label, 'Resume…');
  assert.equal(a.href, MAP + '/sessions?focus=x%20y');
});

test('a session that cannot be resumed says why', () => {
  const a = D.hubAction({ id: 'z', live: { state: 'ended' }, resume: { available: false, why_not: 'The folder /x no longer exists.' } }, MAP);
  assert.equal(a.label, null);
  assert.match(a.why, /no longer exists/);
});

test('an https Hub does not frame an http map (mixed content), an http Hub does', () => {
  assert.equal(D.canFrame('https:', MAP), false);
  assert.equal(D.canFrame('http:', MAP), true);
  assert.equal(D.canFrame('https:', 'https://athena.example:8791'), true);
  assert.equal(D.canFrame('http:', ''), false);
});

test('times read in Mountain time, and unknown when missing; only GitHub links are links', () => {
  assert.match(D.local('2026-12-08T01:59:00Z'), /Dec 7, 6:59\s?PM MST/);
  assert.equal(D.local(null), 'unknown');
  assert.equal(D.ago('2026-12-08T00:00:00Z', Date.parse('2026-12-08T02:00:00Z')), '2 h ago');
  assert.equal(D.safeGithubUrl('javascript:alert(1)'), null);
  assert.equal(D.safeGithubUrl('https://github.com/a/b/pull/1'), 'https://github.com/a/b/pull/1');
});

test('hubAction links headless rows with the headless filter on and carries the linger note', () => {
  const a = D.hubAction({ id: 'h', headless: true, live: { state: 'live', tmux: 'cc-x-1' }, resume: { available: false } }, MAP);
  assert.equal(a.href, MAP + '/sessions?focus=h&headless=show');
  const b = D.hubAction({ id: 'r', live: { state: 'ended' }, resume: { available: true, note: 'Linger is off' } }, MAP);
  assert.equal(b.note, 'Linger is off');
});
