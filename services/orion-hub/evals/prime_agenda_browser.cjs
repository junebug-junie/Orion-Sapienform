/* Prime's findings panel in a real browser: the real Hub template, script and routes over a made-up orion-mind.
 * Start evals/prime_agenda_server.py first. SHOTS=<folder> keeps a picture of each case. PUPPETEER_MODULE may point to an installation. */
const assert = require('node:assert/strict');
const puppeteer = require(process.env.PUPPETEER_MODULE || 'puppeteer');
const base = process.argv[2] || 'http://127.0.0.1:18103';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await puppeteer.launch({headless: true, args: ['--no-sandbox']});
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => { if (/prime-agenda/.test(e.stack || '')) errors.push(e.message); });
  const text = () => page.$eval('#primeAgendaBody', (n) => n.innerText);

  async function show(name, size = {width: 1200, height: 900}) {
    await page.setViewport(size);
    await page.goto(`${base}/eval/use/${name}`);
    await page.goto(base, {waitUntil: 'domcontentloaded'});
    await page.waitForFunction(() => window.tailwind !== undefined || document.readyState === 'complete', {timeout: 30000});
    await page.evaluate(() => document.getElementById('primeAgendaOpenBtn').click());
    await page.waitForFunction(() => document.getElementById('primeAgendaBody').childElementCount > 0);
    await wait(700);
    if (process.env.SHOTS) await page.screenshot({path: `${process.env.SHOTS}/${name}-${size.width}.png`});
    const wide = await page.$eval('#primeAgendaModalDialog', (n) => [...n.querySelectorAll('*')].filter((x) => x.scrollWidth > x.clientWidth + 1 && getComputedStyle(x).display !== 'inline' && x.clientWidth > 0 && !x.matches('select')).length);
    assert.equal(wide, 0, `${name}: nothing is wider than its box`);
    return text();
  }

  const busy = await show('busy');
  assert.match(busy, /started 3 of at most 8 thoughts/);
  assert.match(busy, /Ready: findings from 2 separate sources/);
  assert.match(busy, /“the dock” and “The car did not charge on Saturday night” are joined through “?the charger”?|referent/);
  assert.match(busy, /Juniper said: set it aside, because “the car is sold”/);
  assert.match(busy, /Refused: the thread to join it with is not open/);
  assert.match(busy, /7 open findings/);
  const empty = await show('empty');
  assert.match(empty, /No thread is open. Nothing waits/);
  const unread = await show('unread');
  assert.match(unread, /could not be read/);
  assert.doesNotMatch(unread, /No thread is open/);
  assert.match(await show('down'), /does not answer/);
  assert.match(await show('old'), /has no agenda yet/);
  assert.match(await show('off'), /switched off/);
  assert.match(await show('stale'), /newest findings could not be read[\s\S]*All|All of them are used/);
  await show('long');
  await show('long', {width: 390, height: 800});
  await show('busy', {width: 390, height: 800});

  // Answer: the form, a missing reason, then the whole way through the rules, and a refusal shown in words.
  await show('busy');
  const ready = '[data-thread]';
  await page.click(`${ready} [data-action="set_aside"]`);
  const send = () => page.$$eval('[data-form] button', (b) => b[0].click());
  await send();
  assert.match(await page.$eval('[data-form] [role=status]', (n) => n.innerText), /Say why first/);
  await page.type('[data-form] textarea', 'this is the dock, not the charger');
  if (process.env.SHOTS) await page.screenshot({path: `${process.env.SHOTS}/form.png`});
  await send();
  await page.waitForFunction(() => /was taken/.test(document.getElementById('primeAgendaNotice').innerText));
  const sent = await (await fetch(`${base}/eval/sent`)).json();
  assert.equal(sent[0].action, 'set_aside');
  assert.equal(sent[0].item_ids.length, 4);
  assert.match(await text(), /this is the dock, not the charger/);
  await page.click(`${ready} [data-action="narrow"]`);
  await page.select('[data-form] select', 'avoid');
  await send();
  await page.waitForFunction(() => /was taken/.test(document.getElementById('primeAgendaNotice').innerText));
  assert.deepEqual(errors, []);
  await browser.close();
  console.log('prime agenda browser eval: ok');
})().catch((err) => { console.error(err); process.exit(1); });
