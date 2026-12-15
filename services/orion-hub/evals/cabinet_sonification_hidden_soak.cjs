/* How the Sonification pill behaves in a tab nobody is looking at, with Chrome's real
 * background slowdown on. Puppeteer switches that slowdown off by default, so the pill
 * eval's own tab-switch step cannot show it. Manual run, about 14 minutes:
 *   python services/orion-hub/evals/cabinet_sonification_server.py --port 18097
 *   PUPPETEER_MODULE=/path/to/puppeteer node this-file http://127.0.0.1:18097
 * SOAK_SEC (default 420) is the hidden playing time; Chrome's hard slowdown starts
 * after 300 s hidden, and only for a silent tab. Then, still hidden: a 90 s sensor
 * dropout must recover by itself, and dark sensors must end playback in real minutes,
 * not in 240 slowed-down ticks. */
const assert = require('node:assert/strict');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const recordings = require('./fixtures/cabinet-sonification-live.json');
const SOAK_SEC = Number(process.env.SOAK_SEC || 420);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await puppeteer.launch({headless: true,
    args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required'],
    ignoreDefaultArgs: ['--disable-background-timer-throttling', '--disable-backgrounding-occluded-windows',
      '--disable-renderer-backgrounding', '--mute-audio']});
  const report = {chrome: await browser.version(), soakSec: SOAK_SEC};
  try {
    const page = await browser.newPage();
    await page.setRequestInterception(true);
    let polls = 0, sensorsDown = false;
    page.on('request', (req) => {
      const url = new URL(req.url());
      const json = (status, body) => req.respond({status, contentType: 'application/json', body: JSON.stringify(body)});
      if (url.pathname === '/api/cabinet/sensors/latest') {
        polls++;
        if (sensorsDown) return json(503, {});
        const p = JSON.parse(JSON.stringify(recordings[polls % recordings.length]));
        p.age_sec = 0;
        for (const s of Object.values(p.sources)) s.snapshot.received_at = new Date(Date.now() - 100).toISOString();
        return json(200, p);
      }
      if (url.origin === 'https://cdn.tailwindcss.com') return req.continue();
      if (url.pathname.startsWith('/api/') || url.origin !== new URL(process.argv[2]).origin) return json(200, {});
      req.continue();
    });
    await page.goto(process.argv[2], {waitUntil: 'domcontentloaded'});
    await page.evaluate(() => {
      document.getElementById('cabinet').classList.add('hidden');
      // Count the page's own 500 ms timer beats, so the slowdown itself is on record.
      window.__beats = 0;
      setInterval(() => { window.__beats++; }, 500);
      document.getElementById('sonificationPlay').click();
    });
    await page.waitForFunction(() => window.OrionCabinetSonification.armed, {timeout: 8000});
    const read = () => page.evaluate(() => ({hidden: document.hidden, armed: window.OrionCabinetSonification.armed,
      reason: window.OrionCabinetSonification.reason, wanted: window.OrionCabinetSonificationPill.isWanted(),
      title: document.getElementById('sonificationPlay').title, beats: window.__beats}));

    const other = await browser.newPage();
    await other.bringToFront();
    await sleep(500);
    assert.equal((await read()).hidden, true, 'a real tab switch hid the page');

    // Sampled every 30 s: polls must keep rising in every slice, not only on average.
    report.playing = [];
    const start = Date.now();
    let lastPolls = polls, lastBeats = (await read()).beats;
    while (Date.now() - start < SOAK_SEC * 1000) {
      await sleep(30000);
      const st = await read();
      const row = {sec: Math.round((Date.now() - start) / 1000), polls: polls - lastPolls, beats: st.beats - lastBeats, armed: st.armed, reason: st.reason};
      lastPolls = polls; lastBeats = st.beats;
      report.playing.push(row);
      console.error(JSON.stringify(row));
    }

    // A 90 s dropout, still hidden: silence lets the slowdown in, so the watcher and the
    // poll both run about once a minute. Sound must come back by itself when data does.
    sensorsDown = true;
    await sleep(90000);
    sensorsDown = false;
    const back = Date.now();
    let rec;
    do { await sleep(1000); rec = await read(); } while (!rec.armed && rec.wanted && Date.now() - back < 100000);
    report.recovered = {afterSec: Math.round((Date.now() - back) / 1000), armed: rec.armed, title: rec.title};
    if (rec.armed) {
      lastPolls = polls;
      await sleep(30000);
      report.recovered.pollsNext30s = polls - lastPolls;
      report.recovered.stillArmed = (await read()).armed;
    }
    console.error(JSON.stringify(report.recovered));
    assert.equal(report.recovered.stillArmed, true, 'sound came back by itself after a dropout, and stayed');

    // Sensors dark for good, still hidden: nothing holds the slowdown off.
    sensorsDown = true;
    const dark = Date.now();
    report.dark = [];
    lastBeats = (await read()).beats; lastPolls = polls;
    let st, nextRow = 30;
    do {
      await sleep(1000);
      st = await read();
      const sec = (Date.now() - dark) / 1000;
      if (sec >= nextRow || !st.wanted) {
        const row = {sec: Math.round(sec), polls: polls - lastPolls, beats: st.beats - lastBeats, wanted: st.wanted};
        lastPolls = polls; lastBeats = st.beats; nextRow += 30;
        report.dark.push(row);
        console.error(JSON.stringify(row));
      }
    } while (st.wanted && Date.now() - dark < 400000);
    report.gaveUpAfterSec = st.wanted ? null : Math.round((Date.now() - dark) / 1000);
    report.title = st.title;
    console.log(JSON.stringify(report));
    assert.ok(report.playing.every((r) => r.armed && r.polls >= 20), 'hidden playback kept its 1 Hz feed in every slice');
    assert.equal(st.wanted, false, 'dark sensors ended the want');
    assert.ok(report.gaveUpAfterSec >= 119 && report.gaveUpAfterSec <= 190, 'two minutes, plus at most one slowed-down beat');
    assert.match(st.title, /sensors dark/);
    console.log('passed');
  } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exit(1); });
