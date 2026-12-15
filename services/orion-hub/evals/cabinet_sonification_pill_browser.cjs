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
  const browser = await puppeteer.launch({headless: true, args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required'],
    // Puppeteer turns Chrome's background slowdown off by default; step 13 needs it on.
    ignoreDefaultArgs: ['--disable-background-timer-throttling', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding']});
  try {
    const page = await browser.newPage();
    await page.setRequestInterception(true);
    let polls = 0, historyFetches = 0, sensorsDown = false, historyHangs = false;
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (url.pathname === '/api/cabinet/sensors/history') {
        historyFetches++;
        if (historyHangs) return; // accepted, never answered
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
    //    and the pill flips back to Play. And the poller stands down: with nothing
    //    wanting and the section off screen, polls stop rising (review Q3).
    await page.click('#sonificationOpenModal');
    await page.click('#cabinetSoundStop');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false);
    await page.click('#sonificationModalClose');
    const pollsAfterStop = polls;
    await sleep(2500);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'a deliberate Stop is not re-armed');
    assert.ok(polls <= pollsAfterStop + 1, `polls stop rising after a deliberate Stop (${polls - pollsAfterStop} more)`) ;
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'}, 'the pill shows stopped');

    // 5b. Sound that starts WITHOUT the pill: Listen in the biometrics Cabinet subtab.
    //     The pill must repaint to Stop/emerald on its own (instrument onChange renders
    //     it), and pressing it must stop -- not re-play -- what it did not start
    //     (review Q2: the button can never sit gray "Play" while my cabinet is audible).
    await page.evaluate(() => window.openBiometricsModal());
    await page.click('#biometricsSubtabCabinet');
    await page.waitForFunction(() => window.OrionCabinetSensors.isActive(), {timeout: 5000});
    await page.click('#cabinetSoundListen');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label, emerald: st.emerald}, {pressed: 'true', label: 'Stop', emerald: true}, 'the pill repaints when the subtab starts sound');
    // Dispatch on the button: the biometrics modal covers it, so a mouse click lands on
    // the backdrop, closes that modal and stops the sound without touching the pill.
    await page.evaluate(() => document.getElementById('sonificationPlay').click()); // pressing it stops what it did not start
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.reason), 'Stopped from pill', 'the pill did the stopping');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'the pill stops externally-started sound');
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'}, 'back to Play after stopping external sound');
    // 5c. The reverse: the pill is playing and she presses Stop in the Cabinet section.
    //     A modal-only listener missed this and the watcher re-armed within half a second.
    await page.evaluate(() => document.getElementById('sonificationPlay').click());
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    await page.click('#cabinetSoundStop');
    await sleep(2000);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'Stop in the Cabinet section is not re-armed');
    assert.equal((await pillState()).label, 'Play');
    await page.evaluate(() => window.closeBiometricsModal());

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
    //    running. With the want in history mode and nothing on screen, the 1 Hz feed
    //    stands down -- it has no consumer there (review Q5) -- while playback runs on.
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
    const pollsAfterHistoryClose = polls;
    await sleep(2500); // the guard's tick stands the unused feed down
    assert.ok(polls <= pollsAfterHistoryClose + 1, `a wanted history session stands the live feed down (${polls - pollsAfterHistoryClose} more polls)`);
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'history keeps playing from its buffer with the feed stood down');

    // 9. Switching back to live re-arms the stood-down feed (the watcher's isActive
    //    check), and the Cabinet section still works: open the biometrics modal the way
    //    she does, pick the Cabinet subtab. The borrowed panel came back functional, in
    //    its home, with the poller feeding it again.
    await page.evaluate(() => window.openBiometricsModal());
    await page.click('#biometricsSubtabCabinet');
    await page.waitForFunction(() => window.OrionCabinetSensors.isActive(), {timeout: 5000});
    await page.select('#cabinetSoundMode', 'live');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    assert.equal(await page.evaluate(() => document.getElementById('cabinetSonification').closest('#cabinet') !== null), true, 'panel sits in the Cabinet section');

    // 10. The OTHER page state a real session reaches: she used the Cabinet subtab, so
    //    #cabinet's own class is un-hidden; closing the biometrics modal hides only the
    //    root and calls onModalClose() -> deactivate(), leaving #cabinet un-hidden while
    //    off-screen. In that state the poller guard's own class check passes and
    //    pillNeedsLiveFeed() is never consulted -- a different branch than step 1 forced.
    //    Live playback from here must still sustain, and survive closing the modal.
    await page.evaluate(() => window.closeBiometricsModal());
    assert.equal(await page.evaluate(() => document.getElementById('cabinet').classList.contains('hidden')), false, 'the subtab left #cabinet un-hidden');
    assert.equal(await page.evaluate(() => document.getElementById('biometricsModalRoot').classList.contains('hidden')), true, 'the biometrics modal root is what hides it off-screen');
    const pollsBeforeState2 = polls;
    await sleep(7000); // > HOLD_MS again, through the un-hidden-class branch of the guard
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'live playback sustains with #cabinet un-hidden but off-screen');
    assert.ok(polls > pollsBeforeState2 + 4, 'the poller keeps feeding through the un-hidden branch (live want)');

    // 11. The pill's own Stop ends it all: sound stops and the poller stands down --
    //     polls stop rising, asserted live, not just under faked jsdom timers (Q3).
    const pollsBeforeFinalStop = polls;
    await page.click('#sonificationPlay');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'the pill toggles to stop');
    await sleep(2500);
    assert.ok(polls <= pollsBeforeFinalStop + 1, `polls stop rising after the pill's Stop (${polls - pollsBeforeFinalStop} more)`);
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'}, 'back to Play');

    // 12. The audio-gave-up state, read live (review Q7): the notice says "press Play
    //     again" -- does the button actually agree? Break WebAudio so every Listen
    //     fails with fresh data in hand; after MAX_ARM_ATTEMPTS the watcher gives up:
    //     want cleared, label back to "Play", title naming the reason. Then one press
    //     with audio restored restarts -- one press, not two.
    await page.evaluate(() => {
      window.__realAudioContext = window.AudioContext;
      window.AudioContext = function () { throw new Error('audio device unavailable'); };
      window.webkitAudioContext = window.AudioContext;
    });
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => /Playback gave up/.test(document.getElementById('sonificationPlay').title), {timeout: 15000});
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label}, {pressed: 'false', label: 'Play'},
      'in the gave-up state the button reads Play, so "press Play again" is one press');
    assert.match(st.title, /Playback gave up \(audio would not start\)/, 'the title names why it gave up');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'give-up stopped the instrument');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonificationPill.isWanted()), false, 'give-up cleared the want');
    const pollsAfterGiveUp = polls;
    await sleep(2500);
    assert.ok(polls <= pollsAfterGiveUp + 1, `the give-up stood the poller down (${polls - pollsAfterGiveUp} more)`);
    // One press restarts: audio back, single click, playing again.
    await page.evaluate(() => { window.AudioContext = window.__realAudioContext; delete window.webkitAudioContext; });
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    st = await pillState();
    assert.deepEqual({pressed: st.pressed, label: st.label, emerald: st.emerald}, {pressed: 'true', label: 'Stop', emerald: true}, 'one press after give-up plays');

    // 13. The tab switch (review Q1): pressing Play then switching Hub tabs is the
    //     likeliest way she'd use "sound keeps playing" -- the visibilitychange guard
    //     must not silence a wanted pill. Real page-visibility override where CDP
    //     offers it, synthetic event otherwise; either way document.hidden is true
    //     while the guard decides.
    // Prefer the real thing: CDP's visibility override fires a genuine visibilitychange
    // with document.hidden true in the renderer. Older puppeteer without the API falls
    // back to overriding the properties and dispatching the event by hand.
    let visMethod = 'synthetic';
    const other = await browser.newPage();
    await other.bringToFront();
    await sleep(200);
    if (await page.evaluate(() => document.hidden)) visMethod = 'real tab switch';
    else try {
      const cdp = await page.createCDPSession();
      await cdp.send('Emulation.setPageVisibilityOverride', {visible: false});
      visMethod = 'cdp';
    } catch (e) {
      await page.evaluate(() => {
        Object.defineProperty(document, 'hidden', {configurable: true, get: () => true});
        Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'hidden'});
        document.dispatchEvent(new Event('visibilitychange'));
      });
    }
    assert.equal(await page.evaluate(() => document.hidden), true, 'the page reads hidden');
    const pollsBeforeHidden = polls;
    await sleep(7000); // > HOLD_MS while backgrounded; minutes-long: cabinet_sonification_hidden_soak.cjs
    assert.ok(polls > pollsBeforeHidden + 4, 'the 1 Hz feed keeps rising while hidden');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), true, 'switching tabs does not stop a wanted pill (review Q1)');
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.reason), 'Listening', 'no "Page hidden" stop behind the exemption');
    // Un-want and background again: with nothing wanting, the guard still stops an
    // off-screen panel -- the exemption is for wanted playback only.
    await page.evaluate(() => document.getElementById('sonificationPlay').click()); // her Stop: clears wanted
    assert.equal(await page.evaluate(() => window.OrionCabinetSonification.armed), false, 'Stop works while backgrounded');

    // 14. A history load that is accepted and never answered: it times out (30 s), the
    //     pill gives up by name, and one press asks again instead of waiting on it forever.
    await page.bringToFront();
    await page.click('#sonificationOpenModal');
    await page.select('#cabinetSoundMode', 'history');
    historyHangs = true;
    await page.select('#cabinetSoundWindow', '3d');
    await page.click('#sonificationModalClose');
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => /history is still loading/.test(document.getElementById('sonificationPlay').title), {timeout: 3000});
    await page.waitForFunction(() => /Playback gave up \(history did not load\)/.test(document.getElementById('sonificationPlay').title), {timeout: 40000});
    historyHangs = false;
    const fetchesBeforeRetry = historyFetches;
    await page.click('#sonificationPlay');
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 20000});
    assert.equal(historyFetches, fetchesBeforeRetry + 1, 'one press asked for the window again');

    console.log(JSON.stringify({passed: true, polls: polls, historyFetches: historyFetches, visibilityMethod: visMethod,
      checks: ['pill play arms with nothing open', 'play fetches no history', 'button reads playing (emerald Stop)',
        'poller sustains playback past HOLD_MS with the modal closed', 'modal open does not touch playback',
        'dropout re-arms while playing', 'close keeps playback running', 'deliberate Stop sticks everywhere',
        'polls stop rising after a deliberate Stop (live assertion)',
        'subtab Listen repaints the pill; pressing it stops external sound',
        'subtab Stop ends pill playback and is not re-armed',
        'silent play explains itself in the tooltip', 'recovers without a second click',
        'foreign deactivate() does not starve a wanted pill', 'history mode fetches on demand and plays from its buffer',
        'close keeps her chosen mode with sound running', 'wanted history session stands the live feed down',
        'switching back to live re-arms the stood-down feed', 'Cabinet section still works after close',
        'poller sustains with #cabinet un-hidden but off-screen (both guard branches)',
        "polls stop rising after the pill's Stop (live assertion)",
        'audio give-up: label/title read Play, poller stood down, one press restarts',
        'tab switch does not stop a wanted pill; wanted Stop works backgrounded',
        'a history load that never answers times out, gives up by name, and one press retries']}));
  } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exit(1); });
