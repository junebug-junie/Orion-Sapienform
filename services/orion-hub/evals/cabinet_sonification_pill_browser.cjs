/* Chat-card Sonification pill against real rendered Hub controls, native Web Audio,
 * and the real 1 Hz sensor poller; isolated cabinet_sonification_server.py.
 * PUPPETEER_MODULE=/path/to/puppeteer node this-file http://127.0.0.1:18097
 * The contract this proves is the SPLIT: Play arms and SUSTAINS playback with nothing
 * open (the poller keeps feeding a hidden Cabinet section because the pill wants
 * sound), the modal borrows the one panel without starting or stopping audio, and
 * close leaves sound running. No live writes, microphone access or audio uploads. */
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
    const waitForTailwind = async () => {
      await page.waitForFunction(() => {
        const probe = document.createElement('div');
        probe.className = 'hidden';
        document.body.appendChild(probe);
        const hidden = getComputedStyle(probe).display === 'none';
        probe.remove();
        return hidden;
      }, {timeout: 15000});
    };
    await page.goto(process.argv[2], {waitUntil: 'domcontentloaded'});
    // Wait for Tailwind to actually apply before hit-testing anything.
    await waitForTailwind();
    // The chat-card state a real open happens in: the Cabinet section hidden, nothing
    // else touched. No sensors.activate() from us -- the pill arms it itself.
    await page.evaluate(() => {
      document.getElementById('cabinet').classList.add('hidden');
    });

    const pillState = () => page.evaluate(() => {
      const b = document.getElementById('sonificationPlay');
      return {pressed: b.getAttribute('aria-pressed'), label: document.getElementById('sonificationPlayLabel').textContent,
        emerald: b.className.includes('text-emerald-200'), title: b.title};
    });

    // 1. Play from the chat card arms WITHOUT opening anything, and sustains: the
    //    poller keeps feeding even though the Cabinet section is hidden, because the
    //    pill wants playback -- so sound outlives the 5 s HOLD_MS gate with no modal.
    const historyBeforePlay = historyFetches;
    await page.click('#sonificationPlay');
    assert.equal(await page.evaluate(() => document.getElementById('sonificationModalRoot').classList.contains('hidden')), true, 'Play opens nothing');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'live');
    // Play must not pay for the three history fetches activate() also fires.
    assert.equal(historyFetches, historyBeforePlay, 'pill play fetches no history');
    let st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label, emerald: st.emerald}, {pressed: 'true', label: 'Stop', emerald: true}, 'the button reads as playing');
    // The icon swap must be visible in painted reality, not just in classes: `hidden`
    // is an HTMLElement property SVG elements do not implement, so the only hiding
    // that works on these icons is the .hidden utility class Tailwind applies.
    const icons = await page.evaluate(() => ({
      playDisplay: getComputedStyle(document.getElementById('sonificationIconPlay')).display,
      stopDisplay: getComputedStyle(document.getElementById('sonificationIconStop')).display}));
    assert.equal(icons.playDisplay, 'none', 'the play triangle is hidden while playing');
    assert.notEqual(icons.stopDisplay, 'none', 'the stop square is painted while playing');
    const pollsAtArm = polls;
    await sleep(7000); // > HOLD_MS: proves the poller kept running with nothing open.
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback sustains past the freshness timeout with the modal closed');
    assert.ok(polls > pollsAtArm + 4, 'the 1 Hz poller keeps feeding the instrument while the pill wants sound');

    // 2. Opening the modal is a view: it borrows the panel without touching sound.
    const listensBeforeOpen = await page.evaluate(() => window.OrionCabinetSonification.reason);
    await page.click('#sonificationOpenModal');
    assert.equal(await page.evaluate(() => document.getElementById('cabinetSonification').parentElement.id), 'sonificationModalBody', 'panel borrowed into the modal');
    assert.equal(await page.evaluate(() => document.querySelectorAll('#cabinetSonification').length), 1, 'still exactly one instrument panel');
    await sleep(1200); // a watcher beat: opening must neither stop nor re-arm
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'opening the modal does not touch playback');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.reason), listensBeforeOpen, 'no restart behind the open');

    // 3. A sensor dropout mid-playback re-arms on its own -- the watcher belongs to
    //    playback intent, and it keeps running whether or not the modal is open.
    sensorsDown = true;
    await page.waitForFunction(() => !window.OrionCabinetSonification.armed, {timeout: 8000});
    assert.match(await page.$eval('#cabinetSoundStatus', (e) => e.textContent), /Poll failed|timed out/);
    sensorsDown = false;
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});

    // 4. Closing the modal leaves sound running -- the whole point of the split.
    await page.click('#sonificationModalClose');
    assert.equal(await page.evaluate(() => document.getElementById('cabinetSonification').closest('#cabinet') !== null), true, 'panel is back in the Cabinet section');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'close keeps playback running');
    st = await pillState();
    assert.equal(st.emerald, true, 'the pill still reads as playing after close');

    // 5. Her own Stop in the panel sticks everywhere: no re-arm with the modal closed,
    //    and the pill flips back to Play.
    await page.click('#sonificationOpenModal');
    await page.click('#cabinetSoundStop');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false);
    await page.click('#sonificationModalClose');
    await sleep(2500);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'a deliberate Stop is not re-armed');
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'}, 'the pill shows stopped');

    // 6. A silent Play explains itself in the button's title (sensors dark at press
    //    time), and arms itself once the poller recovers -- no second click.
    sensorsDown = true;
    await page.reload({waitUntil: 'domcontentloaded'});
    await waitForTailwind();
    await page.evaluate(() => {
      document.getElementById('cabinet').classList.add('hidden');
    });
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => /sensors are not reporting fresh data/.test(document.getElementById('sonificationPlay').title), {timeout: 5000});
    sensorsDown = false;
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    assert.equal(await page.evaluate(() => /sensors are not reporting/.test(document.getElementById('sonificationPlay').title)), false, 'the reason clears when sound starts');

    // 7. deactivate() from another view (biometrics onModalClose) must not starve a
    //    wanted pill: the poller guard keeps deciding from the DOM each tick.
    await page.evaluate(() => window.OrionCabinetSensors.deactivate());
    const pollsBeforeStarve = polls;
    await sleep(2500);
    assert.ok(polls > pollsBeforeStarve, 'the poller survives a deactivate() while the pill wants sound');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback survives a foreign deactivate()');

    // 8. History mode from the modal loads history on demand (the pill armed
    //    latest-only), plays from its buffer, and close keeps her choice with sound
    //    running.
    await page.click('#sonificationOpenModal');
    const beforeHistory = historyFetches;
    await page.select('#cabinetSoundMode', 'history');
    // The fetch is async: assert the count once the history itself has landed.
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 20000});
    assert.ok(historyFetches > beforeHistory, 'history mode from the modal fetches history');
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.click('#sonificationModalClose');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'close keeps history playback running too');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.mode), 'history', 'close keeps a mode she chose in the modal');

    // 9. After close, the Cabinet section still works: open the biometrics modal the
    // way she does (that's where #cabinet lives), pick the Cabinet subtab. The borrowed
    // panel came back functional, in its home, with the poller feeding it again.
    await page.evaluate(() => window.openBiometricsModal());
    await page.click('#biometricsSubtabCabinet');
    // Opening the biometrics modal renders several chart subviews; on a loaded box the
    // main thread can sit on that for seconds before the history response is handled.
    await page.waitForFunction(() => window.OrionCabinetSonification.history, {timeout: 20000});
    assert.equal(await page.evaluate(() => document.getElementById('cabinetSonification').closest('#cabinet') !== null), true, 'panel sits in the Cabinet section');

    // 10. The OTHER page state a real session reaches: she used the Cabinet subtab, so
    //    #cabinet's own class is un-hidden; closing the biometrics modal hides only the
    //    root and calls onModalClose() -> deactivate(), leaving #cabinet un-hidden while
    //    off-screen. In that state the poller guard's own class check passes and
    //    pillWantsPlayback() is never consulted -- a different branch than step 1 forced.
    //    Pill playback from here must still sustain, and survive closing the modal.
    await page.evaluate(() => window.closeBiometricsModal());
    assert.equal(await page.evaluate(() => document.getElementById('cabinet').classList.contains('hidden')), false, 'the subtab left #cabinet un-hidden');
    assert.equal(await page.evaluate(() => document.getElementById('biometricsModalRoot').classList.contains('hidden')), true, 'the biometrics modal root is what hides it off-screen');
    const pollsBeforeState2 = polls;
    await sleep(7000); // > HOLD_MS again, through the un-hidden-class branch of the guard
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'playback sustains with #cabinet un-hidden but off-screen');
    assert.ok(polls > pollsBeforeState2 + 4, 'the poller keeps feeding through the un-hidden branch');

    // 11. The pill's own Stop ends it all: sound stops and the poller stands down.
    await page.click('#sonificationPlay');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'the pill toggles to stop');
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'}, 'back to Play');

    await sleep(1500); // let an in-flight poll finish before counting
    let idle = polls;
    await sleep(3500);
    assert.equal(polls, idle, 'polls stop rising after the pill Stop');

    // 12. Opening Options with nothing playing polls; closing it stands the poller down.
    await page.click('#sonificationOpenModal');
    await sleep(2500);
    assert.ok(polls > idle, 'the open modal shows live readings');
    await page.click('#sonificationModalClose');
    await sleep(1500);
    idle = polls;
    await sleep(3500);
    assert.equal(polls, idle, 'polls stop rising after close with nothing wanting sound');

    // 13. A background browser tab keeps pill playback, without a stop/re-arm gap.
    await page.click('#sonificationOpenModal');
    await page.select('#cabinetSoundMode', 'live');
    await page.click('#sonificationModalClose');
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    await page.evaluate(() => {
      window.__stops = [];
      const real = window.OrionCabinetSonification.stop;
      window.OrionCabinetSonification.stop = function (reason) { window.__stops.push(reason); return real.call(this, reason); };
    });
    const other = await browser.newPage();
    await other.bringToFront();
    // Old headless reports every page visible; say which way the hide was driven.
    let backgroundedBy = 'real tab switch';
    if (!await page.evaluate(() => document.hidden)) {
      backgroundedBy = 'simulated visibilitychange';
      await page.evaluate(() => {
        Object.defineProperty(document, 'hidden', {configurable: true, get: () => true});
        document.dispatchEvent(new Event('visibilitychange'));
      });
    }
    await sleep(7000); // > HOLD_MS
    assert.equal(await page.evaluate(() => document.hidden), true);
    assert.deepEqual(await page.evaluate(() => window.__stops), [], 'nothing stopped the sound while hidden');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'sound sustains in a background tab');
    await other.close();
    await page.bringToFront();
    await page.evaluate(() => { delete document.hidden; });

    // 14. Muting the only approved voice is silence, and the pill says so.
    const mute = (on) => page.evaluate((v) => {
      const box = document.querySelector('[data-sound-mute="magnetic"]');
      box.checked = v; box.dispatchEvent(new Event('change', {bubbles: true}));
    }, on);
    await mute(true);
    st = await pillState();
    assert.equal(st.emerald, false, 'all-muted is not playing');
    assert.match(st.title, /every voice is muted or silent/);
    await mute(false);
    assert.equal((await pillState()).emerald, true);

    // 15. The Cabinet section's own controls: Stop there beats the pill, Listen there
    //     shows on the pill, and one pill press ends it.
    await page.evaluate(() => window.openBiometricsModal());
    await page.click('#biometricsSubtabCabinet');
    await page.click('#cabinetSoundStop');
    await sleep(2000);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'Stop in the Cabinet section is not re-armed by the pill');
    assert.equal((await pillState()).label, 'Play');
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 5000});
    st = await pillState();
    assert.deepEqual({label: st.label, emerald: st.emerald}, {label: 'Stop', emerald: true}, 'Listen in the Cabinet section shows on the pill');
    await page.evaluate(() => document.getElementById('sonificationPlay').click()); // under the modal
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'one pill press stops sound it did not start');
    assert.equal((await pillState()).label, 'Play');

    console.log(JSON.stringify({passed: true, backgroundedBy, polls: polls, historyFetches: historyFetches,
      checks: ['pill play arms with nothing open', 'play fetches no history', 'button reads playing (emerald Stop)',
        'poller sustains playback past HOLD_MS with the modal closed', 'modal open does not touch playback',
        'dropout re-arms while playing', 'close keeps playback running', 'deliberate Stop sticks everywhere',
        'silent play explains itself in the tooltip', 'recovers without a second click',
        'foreign deactivate() does not starve a wanted pill', 'history mode fetches on demand and plays from its buffer',
        'close keeps her chosen mode with sound running', 'Cabinet section still works after close',
        'poller sustains with #cabinet un-hidden but off-screen (both guard branches)', 'pill Stop ends playback', 'poll count flat after pill Stop', 'poll count flat after closing Options with nothing wanted',
        'sound sustains in a background tab', 'all-muted does not read as playing', 'Cabinet-section Stop is not re-armed', 'Cabinet-section Listen shows on the pill']}));
  } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exit(1); });
