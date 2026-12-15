/* Sessions table: browser smoke. Loads /sessions on a running serve.py, checks rows from
 * both Claude and Cursor render with titles, the focus link highlights a row, the source
 * filter works, Copy works over plain http, and pairing turns on Open / Resume buttons.
 * It never clicks Resume (that would start a real session).
 * Usage: node sessions_browser_smoke.cjs http://127.0.0.1:8790 <key> <out-dir>
 * PUPPETEER_MODULE may point to an existing installation (services/orion-hub/node_modules/puppeteer). */
const assert = require('node:assert/strict');
const path = require('node:path');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const [base = 'http://127.0.0.1:8790', key = '', out = '.'] = process.argv.slice(2);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await puppeteer.launch({ headless: 'new', args: ['--no-sandbox'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.setViewport({ width: 1700, height: 1000 });
  const first = await (await fetch(base + '/sessions.json?limit=1000')).json();
  const cursorRow = first.sessions.find((r) => r.source === 'cursor');
  assert.ok(cursorRow, 'snapshot has a Cursor session');
  await page.goto(base + '/sessions?focus=' + cursorRow.id, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => document.querySelectorAll('#rows tr').length > 0, { timeout: 120000 });
  const focused = await page.evaluate(() => { const el = document.querySelector('#rows tr.focus'); return el && el.id; });
  assert.equal(focused, 'row-' + cursorRow.id, 'focus link highlights the row');
  await page.screenshot({ path: path.join(out, 'sessions-focus.png') });

  await page.goto(base + '/sessions', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#rows tr').length > 0, { timeout: 60000 });
  const unpaired = await page.evaluate(() => ({
    rows: document.querySelectorAll('#rows tr').length,
    titled: [...document.querySelectorAll('#rows td.title b')].filter((b) => b.textContent.trim()).length,
    claude: document.querySelectorAll('#rows .badge.claude').length,
    cursor: document.querySelectorAll('#rows .badge.cursor').length,
    resume: document.querySelectorAll('[data-resume]').length,
    note: document.getElementById('note').textContent,
  }));
  assert.ok(unpaired.rows > 0 && unpaired.titled === unpaired.rows, 'every row has a title');
  assert.ok(unpaired.claude > 0 && unpaired.cursor > 0, 'both sources in the newest 100');
  assert.equal(unpaired.resume, 0, 'no Resume without pairing');
  assert.match(unpaired.note, /not paired/);

  await page.select('#source', 'cursor');
  await page.waitForFunction(() => { const b = [...document.querySelectorAll('#rows .badge')]; return b.length && b.every((x) => x.classList.contains('cursor')); }, { timeout: 30000 });
  await page.select('#source', '');
  await page.waitForFunction(() => document.querySelectorAll('#rows .badge.claude').length > 0, { timeout: 30000 });
  await page.click('[data-copy="0"]');
  await wait(300);
  assert.equal(await page.evaluate(() => document.querySelector('[data-copy="0"]').textContent), 'Copied');

  if (key) {
    await page.goto(base + '/pair?key=' + encodeURIComponent(key), { waitUntil: 'domcontentloaded' });
    await page.goto(base + '/sessions', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => document.querySelectorAll('#rows tr').length > 0, { timeout: 60000 });
    await page.waitForFunction(() => document.querySelectorAll('[data-resume]').length > 0, { timeout: 30000 });
    const paired = await page.evaluate(() => ({ resume: document.querySelectorAll('[data-resume]').length, open: document.querySelectorAll('[data-open]').length, note: document.getElementById('note').textContent }));
    assert.ok(paired.resume > 0, 'paired browser gets Resume buttons');
    assert.doesNotMatch(paired.note, /not paired/);
    await page.screenshot({ path: path.join(out, 'sessions-paired.png') });
    unpaired.paired = paired;
  }
  const real = errors.filter((e) => !/favicon/.test(e));
  assert.deepEqual(real, [], 'no page errors');
  console.log(JSON.stringify({ ok: true, ...unpaired, note: undefined }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
