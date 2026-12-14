/* Chat-card Sonification modal against real rendered Hub controls, native Web Audio,
 * and the real 1 Hz sensor poller; isolated cabinet_sonification_server.py.
 * PUPPETEER_MODULE=/path/to/puppeteer node this-file http://127.0.0.1:18097
 * Answers the review's live-evidence question: does a chat-card open arm and SUSTAIN
 * playback, does the poller keep feeding it while the Cabinet section is hidden, does
 * arming retry when the first payload is stale, and does close hand the instrument back.
 * No live writes, microphone access or audio uploads. */
const assert = require('node:assert/strict');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const recordings = require('./fixtures/cabinet-sonification-live.json');
const historical = require('./fixtures/cabinet-sonification-history-live.json');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await puppeteer.launch({headless: true, args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required']});
  try {
    const page = await browser.newPage();
    await page.setRequestInterception(true);
    let polls = 0, historyFetches = 0, sensorsDown = false;
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (url.pathname === '/api/cabinet/sensors/history') {
        historyFetches++;
        return req.respond({status: 200, contentType: 'application/json', body: JSON.stringify({...historical, window: url.searchParams.get('window')})});
      }
      if (url.pathname === '/api/cabinet/sensors/latest') {
        polls++;
        if (sensorsDown) return req.respond({status: 503, contentType: 'application/json', body: '{}'});
        const p = JSON.parse(JSON.stringify(recordings[polls % recordings.length]));
        p.age_sec = 0;
        for (const s of Object.values(p.sources)) s.snapshot.received_at = new Date(Date.now() - 100).toISOString();
        return req.respond({status: 200, contentType: 'application/json', body: JSON.stringify(p)});
      }
      if (url.pathname.startsWith('/api/') || url.origin !== new URL(process.argv[2]).origin) {
        return req.respond({status: 200, contentType: 'application/json', body: '{}'});
      }
      req.continue();
    });
    await page.goto(process.argv[2], {waitUntil: 'domcontentloaded'});
    // The chat card and the modal root, with the Cabinet section left hidden -- exactly
    // the state a chat open happens in. No sensors.activate() from us: the modal arms it.
    await page.evaluate(() => {
      const keep = ['visualizerContainer', 'conversation', 'sonificationOpenModal', 'sonificationModalRoot', 'cabinet'];
      for (const node of [...document.body.children]) {
        if (!keep.some((id) => node.id === id || node.querySelector?.('#' + id))) node.remove();
      }
      const cabinet = document.getElementById('cabinet');
      cabinet.classList.add('hidden'); cabinet.style.display = 'none';
    });

    // 1. Opening from the chat card arms and sustains: the poller keeps feeding while
    //    the Cabinet section is hidden, so playback outlives the 5 s HOLD_MS gate.
    const historyBeforeOpen = await page.evaluate(() => historyFetches);
    await page.click('#sonificationOpenModal');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'live');
    assert.equal(await page.$eval('#sonificationModalNotice', (e) => e.hidden), true);
    // Opening must not pay for the three history fetches activate() also fires.
    assert.equal(await page.evaluate(() => historyFetches), historyBeforeOpen, 'chat-card open fetches no history');
    const pollsAtArm = await page.evaluate(() => polls);
    await sleep(7000); // > HOLD_MS: proves the poller kept running underneath the modal.
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback sustains past the freshness timeout');
    assert.ok(await page.evaluate(() => polls > pollsAtArm + 4), 'the 1 Hz poller keeps feeding the instrument');

    // 2. A sensor dropout mid-playback re-arms on its own while the modal stays open.
    sensorsDown = true;
    await page.waitForFunction(() => !window.OrionCabinetSonification.armed, {timeout: 8000});
    assert.match(await page.$eval('#cabinetSoundStatus', (e) => e.textContent), /Poll failed|timed out/);
    sensorsDown = false;
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});

    // 3. Her own Stop sticks -- no auto-rearm behind a deliberate stop.
    await page.click('#cabinetSoundStop');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false);
    await sleep(2500);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'a deliberate Stop is not re-armed');

    // 4. The modal's own notice explains a silent open (sensors dark at open time).
    sensorsDown = true;
    await page.evaluate(() => { window.OrionCabinetSensors.deactivate(); });
    await page.reload({waitUntil: 'domcontentloaded'});
    await page.evaluate(() => {
      const keep = ['visualizerContainer', 'conversation', 'sonificationOpenModal', 'sonificationModalRoot', 'cabinet'];
      for (const node of [...document.body.children]) {
        if (!keep.some((id) => node.id === id || node.querySelector?.('#' + id))) node.remove();
      }
      const cabinet = document.getElementById('cabinet');
      cabinet.classList.add('hidden'); cabinet.style.display = 'none';
    });
    await page.click('#sonificationOpenModal');
    await page.waitForFunction(() => !document.getElementById('sonificationModalNotice').hidden, {timeout: 5000});
    assert.match(await page.$eval('#sonificationModalNotice', (e) => e.textContent), /not reporting fresh data/);
    sensorsDown = false;
    // ...and arms itself once the poller recovers, with no second click.
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    assert.equal(await page.$eval('#sonificationModalNotice', (e) => e.hidden), true);

    // 5. Switching the modal to history mode loads history on demand (the modal armed
    //    without it), and close hands the instrument back in that mode.
    const beforeHistory = await page.evaluate(() => historyFetches);
    await page.select('#cabinetSoundMode', 'history');
    assert.ok(await page.evaluate(() => historyFetches > beforeHistory), 'history mode from the modal fetches history');
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 5000});
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.click('#sonificationModalClose');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'close stops playback');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'history', 'close restores the prior mode');
    assert.equal(await page.$eval('#cabinetSonification', (e) => e.closest('#cabinet') !== null), true, 'panel is back in the Cabinet section');
    assert.equal(await page.evaluate(() => document.querySelectorAll('#cabinetSonification').length), 1, 'still exactly one instrument panel');

    // 6. With the Cabinet section on screen, close resumes the playback she had running.
    await page.evaluate(() => {
      const cabinet = document.getElementById('cabinet');
      cabinet.classList.remove('hidden'); cabinet.style.display = 'block';
      window.OrionCabinetSensors.activate();
    });
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 5000});
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.click('#sonificationOpenModal');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.click('#sonificationModalClose');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'history', 'her history session is back, playing');

    console.log(JSON.stringify({passed: true, polls: await page.evaluate(() => polls), historyFetches: await page.evaluate(() => historyFetches),
      checks: ['chat-card open arms at defaults', 'open fetches no history', 'poller sustains playback past HOLD_MS with the section hidden',
        'dropout re-arms while open', 'deliberate Stop sticks', 'silent open explains itself', 'recovers without a second click',
        'history mode fetches on demand', 'close stops and restores prior mode', 'one panel only', 'close resumes her running playback']}));
  } finally { await browser.close(); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
