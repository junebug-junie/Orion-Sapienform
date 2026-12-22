const test = require('node:test');
const assert = require('node:assert/strict');
const S = require('./sessions-core.js');

const ended = { id: 'a', live: { state: 'ended' }, resume: { available: true } };

test('live cc-* sessions open, ended ones resume, and pairing gates both', () => {
  assert.deepEqual(S.action({ live: { state: 'live', tmux: 'cc-main-1a2b' } }, true), { kind: 'open', tmux: 'cc-main-1a2b' });
  assert.deepEqual(S.action({ live: { state: 'tmux', tmux: 'cc-x-0001' } }, true), { kind: 'open', tmux: 'cc-x-0001' });
  assert.equal(S.action(ended, true).kind, 'resume');
  assert.equal(S.action(ended, false).kind, 'none');
  assert.equal(S.action({ live: { state: 'live', tmux: 'cc-main-1a2b' } }, false).kind, 'none');
});

test('a live session outside tmux and an unresumable one say why', () => {
  assert.match(S.action({ live: { state: 'live', why_not_open: 'Started outside tmux' } }, true).why, /outside tmux/);
  assert.match(S.action({ live: { state: 'ended' }, resume: { available: false, why_not: 'The folder /x no longer exists.' } }, true).why, /no longer exists/);
});

test('times are Mountain time and relative times read plainly', () => {
  assert.match(S.local('2026-07-01T18:00:00Z'), /Jul 1, 12:00\s?PM MDT/);
  assert.match(S.local('2026-12-08T01:59:00Z'), /Dec 7, 6:59\s?PM MST/);
  assert.equal(S.local(undefined), 'unknown');
  assert.equal(S.ago('2026-12-08T00:00:00Z', Date.parse('2026-12-08T00:30:00Z')), '30 min ago');
});

test('labels: live words, cost as an estimate, PR state, source names', () => {
  assert.equal(S.liveText({ live: { state: 'live', status: 'busy' } }).text, 'live · busy');
  assert.equal(S.liveText({ live: { state: 'tmux', attached: 0 } }).text, 'waiting in tmux');
  assert.equal(S.liveText({ live: { state: 'ended' } }).text, 'ended');
  assert.equal(S.costText({ cost_estimate_usd: 1.5, cost_includes_parent: true }), 'est. $1.50 (incl. parent)');
  assert.equal(S.costText({ cost_estimate_usd: null }), '');
  assert.equal(S.ghText({ number: 7, state: 'DRAFT' }, 'pr'), 'PR #7 draft');
  assert.equal(S.sourceName('cursor'), 'Cursor');
});

test('safeUrl keeps only https GitHub links', () => {
  assert.equal(S.safeUrl('javascript:alert(1)'), '#');
  assert.equal(S.safeUrl('http://github.com/x'), '#');
  assert.equal(S.safeUrl('https://github.com/a/b/pull/1'), 'https://github.com/a/b/pull/1');
});
