const test = require('node:test');
const assert = require('node:assert/strict');

let resized = null;
globalThis.ResizeObserver = class { constructor(f) { resized = f; } observe() {} };
require('./chat-scroll.js');
const { before, measure } = globalThis.OrionChatScroll;

// A thread 300 px tall holding `content` px. scrollTop clamps, as in a browser.
function thread(content, top) {
  const on = {};
  const el = {
    clientHeight: 300, scrollHeight: content, _top: 0, rows: [], on,
    get scrollTop() { return el._top; },
    set scrollTop(v) { el._top = Math.max(0, Math.min(v, el.scrollHeight - el.clientHeight)); },
    addEventListener(k, f) { on[k] = f; },
    appendChild(row) { el.rows = el.rows.filter((r) => r !== row).concat(row); row.parentNode = el; },
    getBoundingClientRect: () => ({ top: 0, bottom: 300 }),
  };
  el.scrollTop = top;
  return el;
}
function grow(el, px, opts) {
  const place = before(el, opts);
  el.scrollHeight += px;
  place.settle();
  return el.scrollTop;
}
const row = (el, top, bottom) => ({ parentNode: el, getBoundingClientRect: () => ({ top, bottom }) });

test('at the bottom it follows, also for a message taller than the thread', () => {
  assert.equal(grow(thread(1000, 700), 900), 1600);
});

test('within 40 px counts as the bottom, 41 px does not', () => {
  assert.equal(grow(thread(1000, 660), 100), 800);
  assert.equal(grow(thread(1000, 659), 100), 659);
});

test('scrolled up, it holds; her own message still goes to the bottom', () => {
  const el = thread(1000, 200);
  assert.equal(grow(el, 100), 200);
  assert.equal(grow(el, 100, { force: true }), 900);
});

test('scrolled up, a row on screen is not moved, and a row off screen is', () => {
  const el = thread(1000, 200);
  const seen = row(el, 100, 400), above = row(el, -500, -10);
  el.rows = [seen, above, row(el, 900, 950)];
  before(el).toEnd(seen);
  assert.equal(el.rows[0], seen);
  before(el).toEnd(above);
  assert.equal(el.rows.at(-1), above);
});

test('at the bottom, a row on screen moves to the end', () => {
  const el = thread(1000, 700);
  const seen = row(el, 100, 200);
  el.rows = [seen, row(el, 200, 290)];
  before(el).toEnd(seen);
  assert.equal(el.rows.at(-1), seen);
});

test('news that lands while another tab hides the thread is shown on return, only if she was at the bottom', () => {
  for (const [top, want] of [[700, 800], [200, 200]]) {
    const el = thread(1000, 700);
    before(el);
    el.scrollTop = top;
    el.on.scroll();
    el.clientHeight = 0;
    resized();
    grow(el, 100);
    el.clientHeight = 300;
    el._top = top;
    resized();
    assert.equal(el.scrollTop, want);
  }
});

test('a row she may be reading is not moved while another tab hides the thread', () => {
  const el = thread(1000, 200);
  const seen = row(el, 100, 400);
  el.rows = [seen, row(el, 900, 950)];
  before(el);
  el.clientHeight = 0;
  before(el).toEnd(seen);
  assert.equal(el.rows[0], seen);
});

test('text she opened at the bottom does not count as the bottom: no late picture, no return from a tab moves her', async () => {
  for (const how of ['click', 'measure']) {   // measure: the text arrived after the click
    const el = thread(1000, 700);
    before(el);
    if (how === 'click') el.on.click();
    el.scrollHeight += 2000;
    if (how === 'measure') measure(el);
    await new Promise((r) => setTimeout(r, 5));
    el.scrollHeight += 400;
    el.on.load();
    assert.equal(el.scrollTop, 700, how);
    resized();
    assert.equal(el.scrollTop, 700, how);
  }
});

test('a picture still downloading has its height already: news and a click then do not stop chat following', async () => {
  const el = thread(1000, 700);
  before(el);
  el.scrollHeight += 500;
  el.on.click();
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(grow(el, 100), 1300);
  el.on.load();
  assert.equal(el.scrollTop, 1300);
});

test('a scrollbar that opening text brings in resizes the thread, and does not carry her to the end', async () => {
  const el = thread(300, 0);
  before(el);
  el.on.click();
  el.scrollHeight = 5000;
  resized();   // before the click's own look
  assert.equal(el.scrollTop, 0);
  await new Promise((r) => setTimeout(r, 5));
  resized();
  assert.equal(el.scrollTop, 0);
});

test('text she opened and closed again at the bottom leaves chat following', async () => {
  const el = thread(1000, 700);
  before(el);
  for (const px of [2000, -2000]) {
    el.on.click();
    el.scrollHeight += px;
    await new Promise((r) => setTimeout(r, 5));
  }
  el.clientHeight = 200;   // the composer grows
  resized();
  assert.equal(el.scrollTop, 800);
  assert.equal(grow(el, 100), 900);
});

test('news handled before the look at her click or scroll does not carry her down', async () => {
  const el = thread(1000, 700);
  before(el);
  el.on.click();
  el.scrollHeight += 2000;
  assert.equal(grow(el, 100), 700);
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(grow(el, 100), 700);

  const up = thread(1000, 700);
  before(up);
  up.scrollTop = 400;   // no scroll event yet
  assert.equal(grow(up, 100), 400);
});

test('a new width that rewraps the text taller keeps the bottom in view, unless she scrolled up', () => {
  for (const [top, want] of [[700, 950], [200, 200]]) {
    const el = thread(1000, top);
    before(el);
    el.scrollHeight = 1250;
    resized();
    assert.equal(el.scrollTop, want);
  }
});

test('a picture that loads late keeps the bottom in view, unless she scrolled up', () => {
  const el = thread(1000, 700);
  before(el);
  el.scrollHeight += 400;
  el.on.scroll();   // a scroll event after the growth is not her leaving the bottom
  el.on.load();
  assert.equal(el.scrollTop, 1100);
  el.scrollTop = 500;
  el.on.scroll();
  el.scrollHeight += 400;
  el.on.load();
  assert.equal(el.scrollTop, 500);
});

test('the composer taking height keeps the bottom in view, unless she scrolled up', () => {
  for (const [top, want] of [[700, 800], [200, 200]]) {
    const el = thread(1000, top);
    before(el);
    el.clientHeight = 200;
    resized();
    assert.equal(el.scrollTop, want);
  }
});
