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

// The history fixture is a real 2026-10-20 capture; History.prepare bounds by the
// browser's own clock, so shift every point to end now (spacing untouched) instead of
// letting the eval age out. Same idea as the live fixture's received_at rewrite.
function historyNowAnchored(payload, windowParam) {
  const series = {};
  let last = 0;
  for (const points of Object.values(payload.series || {})) {
    for (const p of points) last = Math.max(last, Date.parse(/Z$/i.test(p.t) ? p.t : p.t + 'Z'));
  }
  const endMs = Date.now() - 60_000;
  for (const [key, points] of Object.entries(payload.series || {})) {
    series[key] = points.map((p) => ({...p, t: new Date(endMs - (last - Date.parse(/Z$/i.test(p.t) ? p.t : p.t + 'Z'))).toISOString()}));
  }
  return {...payload, window: windowParam, series};
}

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
        return req.respond({status: 200, contentType: 'application/json', body: JSON.stringify(historyNowAnchored(historical, url.searchParams.get('window')))});
      }
      if (url.pathname === '/api/cabinet/sensors/latest') {
        polls++;
        if (sensorsDown) return req.respond({status: 503, contentType: 'application/json', body: '{}'});
        const p = JSON.parse(JSON.stringify(recordings[polls % recordings.length]));
        p.age_sec = 0;
        for (const s of Object.values(p.sources)) s.snapshot.received_at = new Date(Date.now() - 100).toISOString();
        return req.respond({status: 200, contentType: 'application/json', body: JSON.stringify(p)});
      }
      // The page's Tailwind CDN must load: every modal root hides via the .hidden
      // utility, and stubbing it leaves hidden modals painted over the chat card.
      if (url.origin === 'https://cdn.tailwindcss.com') return req.continue();
      if (url.pathname.startsWith('/api/') || url.origin !== new URL(process.argv[2]).origin) {
        return req.respond({status: 200, contentType: 'application/json', body: '{}'});
      }
      req.continue();
    });
    await page.goto(process.argv[2], {waitUntil: 'domcontentloaded'});
    // Wait for Tailwind to actually apply before hit-testing anything.
    await page.waitForFunction(() => {
      const probe = document.createElement('div');
      probe.className = 'hidden';
      document.body.appendChild(probe);
      const hidden = getComputedStyle(probe).display === 'none';
      probe.remove();
      return hidden;
    }, {timeout: 15000});
    // The chat-card state a real open happens in: the Cabinet section hidden, nothing
    // else touched. No sensors.activate() from us -- the modal arms it itself.
    await page.evaluate(() => {
      document.getElementById('cabinet').classList.add('hidden');
    });

    // 1. Opening from the chat card arms and sustains: the poller keeps feeding while
    //    the Cabinet section is hidden, so playback outlives the 5 s HOLD_MS gate.
    const historyBeforeOpen = historyFetches;
    await page.click('#sonificationOpenModal');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'live');
    assert.equal(await page.$eval('#sonificationModalNotice', (e) => e.hidden), true);
    // Opening must not pay for the three history fetches activate() also fires.
    assert.equal(historyFetches, historyBeforeOpen, 'chat-card open fetches no history');
    const pollsAtArm = polls;
    await sleep(7000); // > HOLD_MS: proves the poller kept running underneath the modal.
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback sustains past the freshness timeout');
    assert.ok(polls > pollsAtArm + 4, 'the 1 Hz poller keeps feeding the instrument');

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
    await page.waitForFunction(() => {
      const probe = document.createElement('div');
      probe.className = 'hidden';
      document.body.appendChild(probe);
      const hidden = getComputedStyle(probe).display === 'none';
      probe.remove();
      return hidden;
    }, {timeout: 15000});
    await page.evaluate(() => {
      document.getElementById('cabinet').classList.add('hidden');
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
    const beforeHistory = historyFetches;
    await page.select('#cabinetSoundMode', 'history');
    // The fetch is async: assert the count once the history itself has landed.
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 5000});
    assert.ok(historyFetches > beforeHistory, 'history mode from the modal fetches history');
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.click('#sonificationModalClose');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'close stops playback');
    // She chose history inside the modal, so close keeps her choice (a mode the modal
    // itself overrode is what gets restored -- step 6 covers that restore-and-resume).
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'history', 'close keeps a mode she chose in the modal');
    assert.equal(await page.$eval('#cabinetSonification', (e) => e.closest('#cabinet') !== null), true, 'panel is back in the Cabinet section');
    assert.equal(await page.evaluate(() => document.querySelectorAll('#cabinetSonification').length), 1, 'still exactly one instrument panel');

    // 6. After close, the Cabinet section still works: open the biometrics modal the
    // way she does (that's where #cabinet lives), pick the Cabinet subtab, and press
    // Listen there. The borrowed panel came back functional, in its home, with the
    // poller feeding it again. (The close-time resume path can't be reached through
    // real UI while the biometrics modal covers the chat card -- jsdom covers it.)
    await page.evaluate(() => window.openBiometricsModal());
    await page.click('#biometricsSubtabCabinet');
    // Opening the biometrics modal renders several chart subviews; on a loaded box the
    // main thread can sit on that for seconds before the history response is handled.
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 20000});
    assert.equal(await page.evaluate(() => document.getElementById('cabinetSonification').closest('#cabinet') !== null), true, 'panel sits in the Cabinet section');
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 10000});
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'history', 'her history session is still there in the Cabinet section');

    // 7. The OTHER page state a real session reaches: she used the Cabinet subtab, so
    //    #cabinet's own class is un-hidden; closing the biometrics modal hides only the
    //    root and calls onModalClose() -> deactivate(), leaving #cabinet un-hidden while
    //    off-screen. In that state the poller guard's own class check passes and
    //    modalHoldsPanel() is never consulted -- a different branch than step 1 forced.
    //    Opening the chat-card modal from here must still sustain playback.
    await page.evaluate(() => window.closeBiometricsModal());
    assert.equal(await page.evaluate(() => document.getElementById('cabinet').classList.contains('hidden')), false, 'the subtab left #cabinet un-hidden');
    assert.equal(await page.evaluate(() => document.getElementById('biometricsModalRoot').classList.contains('hidden')), true, 'the biometrics modal root is what hides it off-screen');
    const pollsBeforeState2 = polls;
    await page.click('#sonificationOpenModal');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await sleep(7000); // > HOLD_MS again, through the un-hidden-class branch of the guard
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback sustains with #cabinet un-hidden but off-screen');
    assert.ok(polls > pollsBeforeState2 + 4, 'the poller keeps feeding through the un-hidden branch');
    // Closing hands it back: mode restored, and since the section is off-screen the
    // poller stands down rather than spinning behind a hidden panel.
    await page.click('#sonificationModalClose');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'close stops playback in state 2');

    console.log(JSON.stringify({passed: true, polls: polls, historyFetches: historyFetches,
      checks: ['chat-card open arms at defaults', 'open fetches no history', 'poller sustains playback past HOLD_MS with the section hidden',
        'dropout re-arms while open', 'deliberate Stop sticks', 'silent open explains itself', 'recovers without a second click',
        'history mode fetches on demand', 'close keeps her chosen mode', 'one panel only', 'Cabinet section still works after close',
        'poller sustains with #cabinet un-hidden but off-screen (both guard branches)']}));
  } finally { await browser.close(); }
})().catch((e) => { console.error(e); process.exitCode = 1; });
