
/* Consult fold in a real browser (PR #4917, Orion review 2): Chromium + Tailwind CDN + Hub's style.css.
 * Builds the #conversation box from templates/index.html, chat bubbles, a page-load summary
 * line with 40 turns, a live 40-turn consult, then 30 more bubbles. For the live chain and the
 * summary it opens the text, scrolls to its middle, checks the pin, clicks in the text, and
 * checks that the fold waited and that the folded line is still on screen.
 * Run by hand: node evals/consult_fold_browser.mjs <chrome-binary> [screenshot.png]
 * Exits 1 on a failed check. Needs network for cdn.tailwindcss.com. */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
const here = path.dirname(new URL(import.meta.url).pathname);
const hub = path.resolve(here, '..');
const chrome = process.argv[2], shot = process.argv[3] || '', port = String(9300 + Math.floor(Math.random() * 500));
const convClass = /id="conversation"[^>]*class="([^"]*)"/.exec(fs.readFileSync(path.join(hub, 'templates/index.html'), 'utf8'))[1];
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'consult-fold-'));
const page = path.join(dir, 'page.html');
fs.writeFileSync(page, '<!doctype html><html><head><meta charset="utf-8"><script src="https://cdn.tailwindcss.com"></script>' +
  '<link rel="stylesheet" href="file://' + path.join(hub, 'static/css/style.css') + '"></head>' +
  '<body class="bg-gray-950 text-white"><div class="bg-gray-900 p-4 rounded-xl" style="width:700px;height:640px;display:flex;flex-direction:column">' +
  '<div id="conversation" class="' + convClass + '"></div></div>' +
  '<script src="file://' + path.join(hub, 'static/js/consult.js') + '"></script></body></html>');
const proc = spawn(chrome, ['--headless','--remote-debugging-port='+port,'--no-sandbox','--allow-file-access-from-files','--window-size=900,800','about:blank'], {stdio:'ignore'});
// Chromium and the temp page go away on every exit, a failed check included.
process.on('exit', () => { try { proc.kill(); } catch {} fs.rmSync(dir, {recursive: true, force: true}); });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let targets;
for (let i=0;i<50;i++){ try { targets = await (await fetch('http://127.0.0.1:'+port+'/json')).json(); if (targets.length) break; } catch{} await sleep(200); }
const t = targets.find(x => x.type==='page');
const ws = new WebSocket(t.webSocketDebuggerUrl);
await new Promise(r => ws.onopen = r);
let id=0; const waits={};
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && waits[d.id]) { waits[d.id](d); delete waits[d.id]; } };
const send = (method, params={}) => new Promise(r => { const i=++id; waits[i]=r; ws.send(JSON.stringify({id:i, method, params})); });
const ev = async expr => { const r = await send('Runtime.evaluate', {expression: expr, returnByValue: true, awaitPromise: true}); if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails)); return r.result.result.value; };
await send('Page.enable'); await send('Emulation.setDeviceMetricsOverride', {width: 900, height: 800, deviceScaleFactor: 1, mobile: false}); await send('Page.navigate', {url: 'file://' + page}); await sleep(2500); await ev('window.AFTER = 30; 1');
const mouse = (type, x, y, clickCount=1) => send('Input.dispatchMouseEvent', {type, x, y, button:'left', clickCount});
const click = async (x,y,n=1) => { await mouse('mousePressed',x,y,n); await mouse('mouseReleased',x,y,n); };
const out = {};
const long = i => 'Turn ' + i + ' sentence one. ' + 'Words to read and copy in this consult body. '.repeat(6);
await ev(`(async () => {
  const conv = document.getElementById("conversation");
  const bubble = (t) => { const d = document.createElement("div"); d.className = "p-3 rounded-lg bg-gray-800 border border-gray-700 text-sm w-full"; d.textContent = t; conv.appendChild(d); };
  for (let i=0;i<4;i++) bubble("Chat bubble before " + i + ". " + "Plain chat text. ".repeat(8));
  window.fetch = async (url) => ({ok: true, json: async () => url.indexOf("recent_hours") >= 0 ? {consults: [{consult_id: "s1", status: "answered", question: "summary q", created_at: "2026-12-01"}]} :
     {turns: Array.from({length: 40}, (_, i) => ({turn_no: i+1, speaker: i % 2 ? "Claude" : "Orion", text: "" + "Summary turn " + i + ". " + "Words to read and copy. ".repeat(10)}))}});
  await OrionConsult.loadRecentConsults(window.fetch, document);
  for (let i=0;i<4;i++) bubble("Chat bubble middle " + i + ". " + "Plain chat text. ".repeat(8));
  for (let i=1;i<=40;i++) OrionConsult.onFrame({kind:"consult_turn", consult_id:"c1", speaker: i % 2 ? "Orion" : "Claude", turn_no: i, llm_response: "" + "Turn " + i + " sentence one. " + "Words to read and copy in this consult body. ".repeat(6)});
  for (let i=0;i<Number(window.AFTER||4);i++) bubble("Chat bubble after " + i + ". " + "Plain chat text. ".repeat(8));
  return 1; })()`);
const rect = sel => ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return {x:r.x, y:r.y, w:r.width, h:r.height}; })()`);
const conv = await rect('#conversation');
out.conv = conv;
async function scenario(name, lineSel, detailSel) {
  const o = {};
  // open
  await ev(`document.querySelector(${JSON.stringify(lineSel)}).scrollIntoView({block:"start"}); 1`); await sleep(100);
  let l = await rect(lineSel);
  await click(l.x + 40, l.y + l.h/2); await sleep(400);
  o.opened = await ev(`document.querySelector(${JSON.stringify(detailSel)}).style.display`);
  // scroll to middle of the detail
  await ev(`(() => { const c = document.getElementById("conversation"); const d = document.querySelector(${JSON.stringify(detailSel)}); c.scrollTop += d.getBoundingClientRect().top - c.getBoundingClientRect().top + d.offsetHeight/2; return 1; })()`); await sleep(150);
  l = await rect(lineSel);
  o.pinTopMinusThreadTop = Math.round(l.y - conv.y);
  o.pinHeight = Math.round(l.h);
  // what is painted at the pinned row: the 14px left strip, the pin itself, and 2px above the pin
  o.atLeftStrip = await ev(`(() => { const e = document.elementFromPoint(${conv.x + 1 + 6}, ${l.y + l.h/2}); if (!e) return null; return e.tagName + "." + (e.className||"").slice(0,40) + (e.dataset.role ? " role=" + e.dataset.role : ""); })()`);
  o.atPinText = await ev(`(() => { const e = document.elementFromPoint(${l.x + 200}, ${l.y + l.h/2}); if (!e) return null; return (e.dataset.consultPreview || e.tagName) + "." + (e.className||"").slice(0,40); })()`);
  o.scrollTopBeforeFold = await ev('document.getElementById("conversation").scrollTop');
  // click in the text, 200px below the pin
  const target = await ev(`(() => { const e = document.elementFromPoint(${l.x + 150}, ${l.y + 200}); if (!e) return null; return e.tagName + "." + (e.className||"").slice(0,30); })()`);
  o.clickedOn = target;
  await click(l.x + 150, l.y + 200); await sleep(250);
  o.at250ms = await ev(`document.querySelector(${JSON.stringify(detailSel)}).style.display`);
  await sleep(500);
  o.at750ms = await ev(`document.querySelector(${JSON.stringify(detailSel)}).style.display`);
  o.scrollTopAfterFold = await ev('document.getElementById("conversation").scrollTop');
  l = await rect(lineSel);
  o.lineTopMinusThreadTopAfterFold = Math.round(l.y - conv.y);
  o.lineOnScreenAfterFold = l.y >= conv.y && l.y + l.h <= conv.y + conv.h;
  return o;
}
out.live = await scenario('live', '[data-consult-preview="c1"]', '[data-consult-detail="c1"]');
await ev('(() => { const d = document.querySelector("[data-role=consult-summary]"); d.children[1].dataset.sumDetail = "1"; d.children[0].dataset.sumLine = "1"; return 1; })()');
out.summary = await scenario('summary', '[data-sum-line]', '[data-sum-detail]');
// screenshot mid-scroll of the live chain, open
await ev(`(() => { const l = document.querySelector('[data-consult-preview="c1"]'); l.click(); return 1; })()`); await sleep(100);
await ev(`(() => { const c = document.getElementById("conversation"); const d = document.querySelector('[data-consult-detail="c1"]'); c.scrollTop += d.getBoundingClientRect().top - c.getBoundingClientRect().top + d.offsetHeight/2; return 1; })()`); await sleep(200);
if (shot) { const s = await send('Page.captureScreenshot', {format: 'png'}); fs.writeFileSync(shot, Buffer.from(s.result.data, 'base64')); }
console.log(JSON.stringify(out, null, 1));
for (const k of ['live', 'summary']) {
  const o = out[k];
  assert.equal(o.opened, '', k + ': opens');
  assert.equal(o.pinTopMinusThreadTop, 1, k + ': pinned at the thread top (1 px is the border)');
  assert.ok(o.atLeftStrip && o.atLeftStrip.startsWith('DIV.' + convClass.slice(0, 10)), k + ': the left strip is the thread padding, no chat under it');
  assert.ok(o.atPinText && o.atPinText.includes('consult-chain-pin'), k + ': the pin is on top of the text');
  assert.equal(o.at250ms, '', k + ': waits for a double-click');
  assert.equal(o.at750ms, 'none', k + ': folds after the wait');
  assert.ok(o.lineOnScreenAfterFold, k + ': the folded line is on screen');
}
console.log('ok');
process.exit(0);
