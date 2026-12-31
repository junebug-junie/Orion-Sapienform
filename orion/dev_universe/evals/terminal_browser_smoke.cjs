/* Claude universe: terminal smoke. Pairs a browser, checks the map offers "Open" for a
 * live session running in a cc-* tmux server, opens it, and checks the browser terminal
 * shows that session's screen. Read-only: it types nothing into the session.
 * Usage: node terminal_browser_smoke.cjs <base-url> <pair-key> <session-id> <out-dir>
 * PUPPETEER_MODULE may point to an existing installation. */
const assert = require('node:assert/strict');
const path = require('node:path');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const [base, key, sessionId, out] = process.argv.slice(2);

(async () => {
  const browser = await puppeteer.launch({ headless: 'new', args: ['--no-sandbox', '--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.setViewport({ width: 1600, height: 1000 });
  await page.goto(base + '/pair?key=' + encodeURIComponent(key), { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__universe && window.__universe.model, { timeout: 120000 });
  await page.waitForFunction((sid) => {
    const u = window.__universe; return u.state.live && u.state.live.paired && u.state.liveIdx.has(sid) && u.model.byId.has('session:' + sid);
  }, { timeout: 120000 }, sessionId);
  await page.evaluate((sid) => { window.__universe.state.selected = null; document.dispatchEvent(new Event('noop')); }, sessionId);
  await page.evaluate((sid) => {
    const a = document.createElement('a'); a.setAttribute('data-go', 'session:' + sid); document.body.appendChild(a); a.click();
  }, sessionId);
  await page.waitForSelector('#openBtn', { timeout: 20000 });
  const target = await page.$eval('#openBtn', (b) => b.getAttribute('data-open'));
  assert.match(target, /^cc-/);
  await new Promise((r) => setTimeout(r, 1500));
  await page.screenshot({ path: path.join(out, 'universe-live-session.png') });

  const term = await browser.newPage();
  await term.setViewport({ width: 1400, height: 900 });
  await term.goto(base + '/term?s=' + encodeURIComponent(target), { waitUntil: 'domcontentloaded' });
  await term.waitForFunction(() => window.__term && window.__term.ws.readyState === 1 && window.__term.received > 200, { timeout: 30000 });
  await new Promise((r) => setTimeout(r, 2500));
  const screen = await term.evaluate(() => {
    const t = window.__term.term, lines = [];
    for (let i = 0; i < t.buffer.active.length; i++) lines.push(t.buffer.active.getLine(i).translateToString(true));
    return lines.join('\n');
  });
  await term.screenshot({ path: path.join(out, 'universe-terminal.png') });
  assert.ok(screen.trim().length > 0, 'terminal shows the session screen');
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ ok: true, target, screen_chars: screen.trim().length }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
