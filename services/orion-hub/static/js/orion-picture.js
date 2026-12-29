// A picture Orion put under a message: one they painted, or an image file from their own folder.
//
// The URL is built here from the origin and a content hash, and nothing else. chat-markdown.js keeps refusing
// images named by reply text; this path does not go through it.
//
// window.OrionPicture in the browser, CommonJS under node:test. Must load before app.js.
(function () {
  'use strict';

  // One entry for each of PICTURE_ORIGINS in orion/schemas/introspect.py. A test compares the two.
  const KINDS = new Map([
    ['daydream', { route: '/api/reverie/visual/image/', name: "Orion's daydream" }],
    ['asked', { route: '/api/reverie/visual/image/', name: 'a picture Orion asked for' }],
    ['dream', { route: '/api/dream/carry/image/', name: "a picture from Orion's dream" }],
    ['file', { route: '/api/chat/attachments/', name: "an image from Orion's folder" }],
  ]);
  const SHA_RE = /^[0-9a-f]{64}$/;
  // An image error carries no status: it can be a missing file, a database error or wrong bytes.
  const FAILED = 'the picture did not load';

  // Juniper's own uploads carry no origin.
  function isOrions(ref) {
    return Boolean(ref) && KINDS.has(ref.origin);
  }

  function orionPictures(meta) {
    const refs = meta && Array.isArray(meta.attachments) ? meta.attachments : [];
    return refs.filter((r) => isOrions(r) && SHA_RE.test(String(r.sha256 || '')));
  }

  function buildFigure(ref, onOpen) {
    const caption = String(ref.caption || '').trim();
    const kind = KINDS.get(ref.origin);
    const src = kind.route + ref.sha256;
    const figure = document.createElement('figure');
    figure.className = 'om-orion-picture';
    const img = document.createElement('img');
    img.alt = caption || kind.name;
    if (onOpen) {
      img.className = 'om-orion-picture-zoom';
      img.title = 'Click to view full size';
      img.addEventListener('click', () =>
        onOpen({ src, sha256: ref.sha256, filename: caption || kind.name }));
    }
    // Never a broken-image icon: say what is missing, in words.
    img.addEventListener('error', () => {
      const gone = document.createElement('figcaption');
      gone.className = 'om-orion-picture-gone';
      gone.textContent = caption ? `${caption} (${FAILED})` : FAILED;
      figure.replaceChildren(gone);
    });
    img.src = src;
    figure.appendChild(img);
    return figure;
  }

  function buildFigures(meta, onOpen) {
    const refs = orionPictures(meta);
    if (!refs.length) return null;
    const box = document.createElement('div');
    refs.forEach((ref) => box.appendChild(buildFigure(ref, onOpen)));
    return box;
  }

  const api = { isOrions, origins: [...KINDS.keys()], buildFigure, buildFigures };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof window !== 'undefined') window.OrionPicture = api;
})();
