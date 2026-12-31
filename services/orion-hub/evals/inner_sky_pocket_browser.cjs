/* Inner Sky pocket: browser smoke for acceptance checks 5 and 6 of
 * docs/superpowers/specs/2026-11-29-inner-sky-ask-orion-design.md.
 * Full two-page flow: the real Hub template with the real sky iframe in its drawer. Every /api/ call is a
 * fixture (no database, no writes). Run evals/inner_sky_pocket_server.py first.
 * PUPPETEER_MODULE may point to an existing installation. The sky loads three.js from jsdelivr. */
const assert = require('node:assert/strict');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const base = process.argv[2] || 'http://127.0.0.1:18099';
const NOW = Date.now() / 1000;
const GPU = 'experience:gpu_wait:006ff733dece4f9186431049a51e0b80';
const RED = 'experience:metacog_observation:9f1:2026-11-29T16:20:00Z';
const OLD = 'experience:dream:old';
const KEPT = 'organ:dream';

const eventsBody = {
  now: NOW, organs: ['reading', 'metacognition', 'dream'], cursor: 3, cite_cursor: 1, more: false,
  events: [
    { id: 'e1', t: NOW - 300, organ: 'reading', kind: 'gpu_wait', label: 'Reading run waited 11 min for a GPU', severity: null, salience: 0.2, ref: GPU, corr: 'c-1' },
    { id: 'e2', t: NOW - 200, organ: 'metacognition', kind: 'metacog_observation', label: 'Turn answered with fallback text', severity: 'red', salience: 0.5, ref: RED, corr: null },
  ],
  cites: [{ id: 'u1', t: NOW - 100, from: 'reading', by: 'dream', label: 'a reading', ref: 'cite:u1' }],
};
const stateBody = { now: NOW, body: { services: [{ id: 'orion-hub', n: 10, last: NOW - 5 }], links: [] }, body_error: null, focus: { attention: 'reading' }, focus_error: null };
const dossiers = {
  [GPU]: {
    ref: GPU, title: 'Reading run waited 11 min for a GPU',
    plain: 'A background reading run waited 11 min 10 s for the agent GPU, then got it.',
    at: NOW - 300, read_at: NOW, status: { severity: 'normal', rule: 'granted', detail: null },
    facts: [{ name: 'wait_s', value: '670', source: 'gpu_pool_events.wait_s' }],
    trail: [
      { ref: RED, relation: 'same correlation', label: 'reading arxiv.org/pdf/2611.12197 (asked by world pulse)', source: 'reading_durable_turn' },
      { ref: null, relation: 'held the card', label: 'card held by http:anthropic 16 min', source: 'gpu_pool_events' },
    ],
    row: { table: 'gpu_pool_events', key: '1', fields: {} }, dig: 'dig sky ' + GPU, gaps: [],
  },
  [RED]: {
    ref: RED, title: 'Turn answered with fallback text', plain: 'A chat turn ended with fallback text.',
    at: NOW - 200, read_at: NOW, status: { severity: 'red', rule: 'fallback_text', detail: 'final_len=0 after 3 retries' },
    facts: [], trail: [], row: null, dig: 'dig sky ' + RED, gaps: ['no correlation id on this row'],
  },
};

(async () => {
  const browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1600, height: 1100 });
    const writes = [], explains = [], wsSent = [], pageErrors = [];
    page.on('pageerror', (e) => pageErrors.push(String(e && e.message)));
    const cdp = await page.target().createCDPSession();
    await cdp.send('Network.enable');
    cdp.on('Network.webSocketFrameSent', (ev) => wsSent.push(ev.response && ev.response.payloadData));
    // Seed once: the drawer wide (so the sky shows its feed), and a pocket with one 25-hour-old item.
    await page.evaluateOnNewDocument((seed) => {
      if (window.top !== window || sessionStorage.getItem('seeded')) return;
      sessionStorage.setItem('seeded', '1');
      localStorage.setItem('orion.hub.ekgDrawerCollapsed', '2');
      localStorage.setItem('orion.sky.pocket.v1', JSON.stringify(seed));
    }, [
      { ref: OLD, title: 'old dream', at: NOW - 90000, severity: 'normal', pinned_at: NOW - 25 * 3600 },
      { ref: KEPT, title: 'dream', at: null, severity: 'unknown', pinned_at: NOW - 3600 },
    ]);
    await page.setRequestInterception(true);
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (req.method() !== 'GET') writes.push({ path: url.pathname, body: req.postData() || '' });
      if (url.origin === base && url.pathname === '/api/inner-sky/events') return req.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(eventsBody) });
      if (url.origin === base && url.pathname === '/api/inner-sky/state') return req.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(stateBody) });
      if (url.origin === base && url.pathname === '/api/inner-sky/explain') {
        const ref = url.searchParams.get('ref'); explains.push(ref);
        const d = dossiers[ref];
        return d ? req.respond({ status: 200, contentType: 'application/json', body: JSON.stringify(d) })
          : req.respond({ status: 404, contentType: 'application/json', body: '{"detail":"unknown"}' });
      }
      if (['cdn.tailwindcss.com', 'cdn.jsdelivr.net', 'fonts.googleapis.com', 'fonts.gstatic.com'].includes(url.hostname)) return req.continue();
      if (url.origin !== base || url.pathname.startsWith('/api/') || url.pathname === '/curiosity') {
        return req.respond({ status: 200, contentType: 'application/json', body: '{}' });
      }
      req.continue();
    });
    await page.goto(base + '/', { waitUntil: 'domcontentloaded' });

    // Check 6 (reload half): the 25-hour-old item was pruned on load; the 1-hour-old one is a chip.
    await page.waitForSelector('#skyPocketTray .sky-chip[data-ref="' + KEPT + '"]');
    assert.equal(await page.$('#skyPocketTray .sky-chip[data-ref="' + OLD + '"]'), null, '25 h item survived a reload');
    const stored = JSON.parse(await page.evaluate(() => localStorage.getItem('orion.sky.pocket.v1')));
    assert.deepEqual(stored.map((x) => x.ref), [KEPT]);

    // Check 5: click a feed line in the sky -> side card shows the dossier.
    let sky = null;
    for (let i = 0; i < 100 && !sky; i++) { sky = page.frames().find((f) => f.url().includes('/static/inner-sky.html')); if (!sky) await new Promise((r) => setTimeout(r, 100)); }
    assert(sky, 'sky frame not found');
    await sky.waitForFunction(() => window.__skyStarted === true, { timeout: 30000 });
    await sky.waitForSelector('#feedList li[data-ref="' + GPU + '"]', { visible: true });
    await sky.click('#feedList li[data-ref="' + GPU + '"]');
    await sky.waitForFunction(() => !document.getElementById('card').hidden && !document.getElementById('cardPocket').disabled);
    const cardText = await sky.$eval('#card', (e) => e.innerText);
    assert.match(cardText, /Reading run waited 11 min for a GPU/);
    assert.match(cardText, /normal · rule: granted/);
    assert.match(cardText, /waited 11 min 10 s for the agent GPU/);
    assert.match(cardText, /wait_s: 670/);
    assert.match(cardText, /held the card: card held by http:anthropic 16 min/);
    assert.equal(explains.filter((r) => r === GPU).length, 1);

    // A trail hop with a ref opens that dossier; red shows the row's own reason first.
    await sky.click('#card button.hop');
    await sky.waitForFunction((t) => document.getElementById('cardTitle').textContent === t, {}, dossiers[RED].title);
    await sky.waitForFunction(() => !document.getElementById('cardPocket').disabled);
    assert.equal(await sky.$eval('#cardBody', (e) => e.firstElementChild.className), 'detail sev-red');
    assert.match(await sky.$eval('#cardBody', (e) => e.firstElementChild.textContent), /final_len=0 after 3 retries/);
    assert.match(await sky.$eval('#cardBody', (e) => e.innerText), /no correlation id on this row/);

    // Back to the GPU line (fetched fresh again), Pocket it -> a chip appears in the Hub tray.
    await sky.click('#feedList li[data-ref="' + GPU + '"]');
    await sky.waitForFunction((t) => document.getElementById('cardTitle').textContent === t && !document.getElementById('cardPocket').disabled, {}, dossiers[GPU].title);
    assert.equal(explains.filter((r) => r === GPU).length, 2, 'dossier was cached, not fetched fresh');
    await sky.click('#cardPocket');
    await page.waitForSelector('#skyPocketTray .sky-chip[data-ref="' + GPU + '"]');
    assert.match(await page.$eval('#skyPocketTray .sky-chip[data-ref="' + GPU + '"]', (e) => e.textContent), /Reading run waited 11 min for a GPU/);

    // Bring the chat back beside the sky, then Ask Orion on the chip -> the block is in the chat box.
    await page.click('#ekgDrawerToggle');
    await page.waitForFunction(() => !document.getElementById('ekgDrawer').classList.contains('is-wide'));
    await page.evaluate(() => { document.getElementById('chatInput').value = 'Look at this:'; });
    await page.click('#skyPocketTray .sky-chip[data-ref="' + GPU + '"] .sky-chip-ask');
    await page.waitForFunction(() => document.getElementById('chatInput').value.includes('> sky:'));
    const box = await page.$eval('#chatInput', (e) => e.value);
    const lines = box.split('\n');
    assert.equal(lines[0], 'Look at this:');
    assert.equal(lines[1], '');
    assert.match(lines[2], new RegExp('^> sky: ' + GPU.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ' · .+ · normal \\(granted\\) · read \\d{4}-\\d{2}-\\d{2}$'));
    assert.equal(lines[3], '> A background reading run waited 11 min 10 s for the agent GPU, then got it.');
    assert.equal(lines[4], '> Trail: reading arxiv.org/pdf/2611.12197 (asked by world pulse) · card held by http:anthropic 16 min');
    assert.equal(lines[5], '> Open further: dig sky ' + GPU);
    assert.equal(await page.evaluate(() => document.activeElement && document.activeElement.id), 'chatInput');
    assert.equal(explains.filter((r) => r === GPU).length, 3, 'Ask Orion did not fetch the dossier fresh');

    // The sky card's own Ask Orion posts to the Hub, which inserts a second block.
    await sky.click('#cardAsk');
    await page.waitForFunction(() => (document.getElementById('chatInput').value.match(/^> sky:/gm) || []).length === 2);

    // Remove x drops the chip and the stored item.
    await page.click('#skyPocketTray .sky-chip[data-ref="' + KEPT + '"] .sky-chip-remove');
    assert.equal(await page.$('#skyPocketTray .sky-chip[data-ref="' + KEPT + '"]'), null);
    assert.deepEqual(JSON.parse(await page.evaluate(() => localStorage.getItem('orion.sky.pocket.v1'))).map((x) => x.ref), [GPU]);

    // A message from another same-origin frame (not the sky) is ignored.
    await page.evaluate(() => window.postMessage({ type: 'inner-sky:pocket', item: { ref: 'organ:spoof', title: 'spoof' } }, location.origin));
    await new Promise((r) => setTimeout(r, 200));
    assert.equal(await page.$('#skyPocketTray .sky-chip[data-ref="organ:spoof"]'), null);

    // Nothing was sent: no write request, no socket frame, no chat bubble carries the block.
    await new Promise((r) => setTimeout(r, 500));
    assert.deepEqual(writes.filter((w) => w.body.includes('sky:')), [], 'a write request carried the block');
    assert.deepEqual(wsSent.filter((p) => String(p).includes('sky:')), [], 'a socket frame carried the block');
    assert(!(await page.$eval('#conversation', (e) => e.textContent)).includes('> sky:'), 'the block reached the conversation');
    const skyErrors = pageErrors.filter((m) => /inner-sky|sky-pocket|OrionInnerSkyCore|OrionSkyPocket/.test(m));
    assert.deepEqual(skyErrors, []);
    if (process.env.SKY_POCKET_EVAL_SCREENSHOT) await page.screenshot({ path: process.env.SKY_POCKET_EVAL_SCREENSHOT, fullPage: false });
    console.log(JSON.stringify({ passed: true, mode: 'two-page (Hub + sky iframe)', checks: ['25 h item pruned on reload', 'feed line opens dossier card', 'facts + trail shown', 'trail hop opens next dossier', 'red shows detail first', 'dossier fetched fresh each open', 'Pocket -> chip in Hub tray', 'chip Ask Orion inserts > sky: block at end', 'card Ask Orion inserts via Hub', 'remove x', 'foreign-frame message ignored', 'nothing sent'], explains: explains.length, writes: writes.length, page_errors_other: pageErrors.length - skyErrors.length }));
  } finally { await browser.close(); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
