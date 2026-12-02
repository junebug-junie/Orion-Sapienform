/* Claude universe: browser smoke. Loads the real page against a running serve.py,
 * checks the scene built nodes from the snapshot, the search lights matches, docking
 * produces a bundle, and the board view flattens the map. Saves screenshots.
 * Usage: node universe_browser_smoke.cjs http://127.0.0.1:8790 <out-dir>
 * PUPPETEER_MODULE may point to an existing installation (e.g. services/orion-hub/node_modules/puppeteer).
 * The page loads three.js from jsdelivr. */
const assert = require('node:assert/strict');
const path = require('node:path');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const base = process.argv[2] || 'http://127.0.0.1:8790';
const out = process.argv[3] || '.';

(async () => {
  const browser = await puppeteer.launch({ headless: 'new', args: ['--no-sandbox', '--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.setViewport({ width: 1600, height: 1000 });
  await page.goto(base + '/', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => window.__universe && window.__universe.model, { timeout: 120000 });
  const counts = await page.evaluate(() => {
    const m = window.__universe.model, s = window.__universe.snap;
    return { nodes: m.nodes.length, galaxies: s.galaxies.length, sessions: s.sessions.length, kinds: m.nodes.reduce((a, n) => ((a[n.kind] = (a[n.kind] || 0) + 1), a), {}) };
  });
  assert.ok(counts.galaxies > 0, 'snapshot has galaxies');
  assert.equal(counts.kinds.galaxy, counts.galaxies, 'every galaxy is drawn');
  assert.equal(counts.kinds.session, counts.sessions, 'every session is drawn');
  await new Promise((r) => setTimeout(r, 1500));
  await page.screenshot({ path: path.join(out, 'universe-sky.png') });

  const query = process.env.UNIVERSE_QUERY || 'inner sky';
  await page.type('#q', query);
  await new Promise((r) => setTimeout(r, 600));
  const search = await page.evaluate(() => ({ matched: window.__universe.state.match.matched.size, shown: document.getElementById('results').style.display }));
  assert.ok(search.matched > 0, 'search for a known workstream lights nodes');
  assert.equal(search.shown, 'block');
  await page.screenshot({ path: path.join(out, 'universe-search.png') });

  // Select the first matched galaxy through the results list, dock it, read the bundle.
  await page.click('#results .row[data-go^="galaxy:"]');
  await new Promise((r) => setTimeout(r, 1500));
  await page.click('#dockBtn');
  const bundle = await page.evaluate(() => window.UniverseCore.contextBundle(window.__universe.model, window.__universe.state.docked));
  assert.match(bundle, /Galaxy /, 'docked galaxy appears in the bundle');
  await page.screenshot({ path: path.join(out, 'universe-docked.png') });

  await page.evaluate(() => { document.getElementById('q').value = ''; document.getElementById('q').dispatchEvent(new Event('input')); });
  await page.click('#viewBoard');
  await new Promise((r) => setTimeout(r, 2500));
  const mode = await page.evaluate(() => window.__universe.state.mode);
  assert.ok(mode > 0.9, 'board view reached');
  await page.screenshot({ path: path.join(out, 'universe-board.png') });

  const real = errors.filter((e) => !/favicon/.test(e));
  assert.deepEqual(real, [], 'no page errors');
  console.log(JSON.stringify({ ok: true, counts, search, bundle_lines: bundle.split('\n').length }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
