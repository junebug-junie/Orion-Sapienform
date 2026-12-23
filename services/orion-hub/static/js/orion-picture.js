// The picture under a message where Orion talks about a daydream.
//
// The URL is built here from a content hash and nothing else. chat-markdown.js keeps refusing
// images named by reply text; this path does not go through it.
//
// window.OrionPicture in the browser, CommonJS under node:test. Must load before app.js.
(function () {
  'use strict';

  const ROUTE = '/api/reverie/visual/image/';
  const SHA_RE = /^[0-9a-f]{64}$/;
  // An image error carries no status: it can be a missing file, a database error or wrong bytes.
  const FAILED = 'the picture did not load';

  function daydreamPictures(meta) {
    const refs = meta && Array.isArray(meta.attachments) ? meta.attachments : [];
    return refs.filter((r) => r && r.origin === 'daydream' && SHA_RE.test(String(r.sha256 || '')));
  }

  function buildFigure(ref, onOpen) {
    const caption = String(ref.caption || '').trim();
    const src = ROUTE + ref.sha256;
    const figure = document.createElement('figure');
    figure.className = 'om-orion-picture';
    const img = document.createElement('img');
    img.alt = caption || "A picture from Orion's daydream";
    if (onOpen) {
      img.className = 'om-orion-picture-zoom';
      img.title = 'Click to view full size';
      img.addEventListener('click', () =>
        onOpen({ src, sha256: ref.sha256, filename: caption || "Orion's daydream" }));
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
    const refs = daydreamPictures(meta);
    if (!refs.length) return null;
    const box = document.createElement('div');
    refs.forEach((ref) => box.appendChild(buildFigure(ref, onOpen)));
    return box;
  }

  const api = { daydreamPictures, buildFigure, buildFigures };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof window !== 'undefined') window.OrionPicture = api;
})();
