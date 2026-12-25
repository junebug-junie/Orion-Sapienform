const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

let JSDOM;
try { ({ JSDOM } = require('jsdom')); } catch (err) { JSDOM = null; }

const SHA = 'ab'.repeat(32);
const REF = { origin: 'daydream', sha256: SHA, caption: 'A brass orrery' };

function load() {
  const dom = new JSDOM('<!doctype html><body></body>', { url: 'http://localhost/' });
  global.document = dom.window.document;
  return { dom, api: require('./orion-picture.js') };
}

test('a daydream record draws from the permanent reverie store, caption as alt text', { skip: !JSDOM }, () => {
  const { api } = load();
  const box = api.buildFigures({ attachments: [REF] });
  const img = box.querySelector('img');
  assert.equal(img.getAttribute('src'), '/api/reverie/visual/image/' + SHA);
  assert.equal(img.alt, 'A brass orrery');
});

test('each origin has its own address', { skip: !JSDOM }, () => {
  const { api } = load();
  const src = (origin) => api.buildFigures({ attachments: [{ origin, sha256: SHA }] }).querySelector('img');
  assert.equal(src('asked').getAttribute('src'), '/api/reverie/visual/image/' + SHA);
  assert.equal(src('dream').getAttribute('src'), '/api/dream/carry/image/' + SHA);
  assert.equal(src('dream').alt, "a picture from Orion's dream");
  assert.equal(src('file').getAttribute('src'), '/api/chat/attachments/' + SHA);
});

test('the origins are the ones Python uses', () => {
  const api = require('./orion-picture.js');
  const schema = fs.readFileSync(path.join(__dirname, '../../../../orion/schemas/introspect.py'), 'utf8');
  const kinds = JSON.parse(schema.match(/^PictureKind = Literal(\[.*\])$/m)[1]);
  assert.deepEqual(api.origins.slice().sort(), kinds.slice().sort());
});

test('an upload is never taken for one of Orion\'s pictures', () => {
  const { isOrions } = require('./orion-picture.js');
  assert.deepEqual([{ sha256: SHA }, { origin: 'toString' }, null].map(isOrions), [false, false, false]);
  const app = fs.readFileSync(path.join(__dirname, 'app.js'), 'utf8');
  assert.match(app, /OrionPicture\?\.isOrions\(ref\)\) return;/);
});

test('a click opens the full picture from the same address', { skip: !JSDOM }, () => {
  const { dom, api } = load();
  const opened = [];
  const box = api.buildFigures({ attachments: [REF] }, (r) => opened.push(r));
  box.querySelector('img').dispatchEvent(new dom.window.Event('click'));
  assert.equal(opened[0].src, '/api/reverie/visual/image/' + SHA);
});

test('with nothing to open, the picture does not look clickable', { skip: !JSDOM }, () => {
  const { api } = load();
  const img = api.buildFigures({ attachments: [REF] }).querySelector('img');
  assert.equal(img.title, '');
  assert.equal(img.className, '');
});

test('a missing file becomes words, never a broken image', { skip: !JSDOM }, () => {
  const { dom, api } = load();
  const box = api.buildFigures({ attachments: [REF] });
  box.querySelector('img').dispatchEvent(new dom.window.Event('error'));
  assert.equal(box.querySelector('img'), null);
  assert.equal(box.textContent, 'A brass orrery (the picture did not load)');
});

test('uploads, bad hashes and empty messages draw nothing', { skip: !JSDOM }, () => {
  const { api } = load();
  for (const meta of [
    null, {}, { attachments: null },
    { attachments: [{ kind: 'image', sha256: SHA }] },
    { attachments: [{ origin: 'daydream', sha256: '../../etc/passwd' }] },
  ]) assert.equal(api.buildFigures(meta), null);
});

test('the tray keeps the pictures of a stored message', () => {
  const tray = require('./orion-message-tray.js');
  const row = { message_id: 'm1', correlation_id: 'c1', session_id: 's', full_text: 'hi',
    tags: ['endogenous_outreach'], created_at: '2026-12-20T22:07:31', status: 'unread', attachments: [REF] };
  const open = tray.mergeOpenMessages([row], [], new Set());
  assert.deepEqual(open[0].attachments, [REF]);
});

test('app.js draws the figure and hands it both the live and the tray record', () => {
  const app = fs.readFileSync(path.join(__dirname, 'app.js'), 'utf8');
  assert.match(app, /OrionPicture\.buildFigures\(meta, openImageLightbox\)/);
  assert.match(app, /attachments: d\.attachments \|\| null/);
  assert.match(app, /attachments: m\.attachments \|\| null/);
  const html = fs.readFileSync(path.join(__dirname, '../../templates/index.html'), 'utf8');
  assert.ok(html.indexOf('js/orion-picture.js') > 0);
  assert.ok(html.indexOf('js/orion-picture.js') < html.indexOf('src="/static/js/app.js'));
});
