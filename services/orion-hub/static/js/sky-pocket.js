(function (global) {
  // Inner Sky pocket: a small tray of things Juniper clicked on the sky, shown as chips above the chat box.
  // The sky (same-origin iframe, static/inner-sky.html) posts {type: 'inner-sky:pocket', item} and
  // {type: 'inner-sky:ask', ref}. The tray lives in localStorage (OrionInnerSkyCore.POCKET_KEY): at most 12
  // items, each gone after 24 h, refs and titles only. "Ask Orion" fetches the dossier fresh from
  // GET /api/inner-sky/explain and INSERTS a "> sky:" block into the chat box. It never sends.
  var POCKET_MESSAGE = 'inner-sky:pocket';
  var ASK_MESSAGE = 'inner-sky:ask';
  var ASK_BODY_MESSAGE = 'inner-sky:ask-body';
  var SEV_LABEL = { red: 'broken', amber: 'went wrong', normal: 'normal', unknown: 'unknown' };

  function insertAt(value, caret, text, win) {
    var abilities = win && win.OrionAbilities;
    if (abilities && typeof abilities.insertAtCaret === 'function') return abilities.insertAtCaret(value, caret, text);
    var v = String(value || ''), lead = v.trim() ? (/\n\n$/.test(v) ? '' : /\n$/.test(v) ? '\n' : '\n\n') : '';
    var base = v.trim() ? v : '';
    return { value: base + lead + text, start: base.length + lead.length, caret: base.length + lead.length + text.length };
  }

  function mount(doc, win, storage) {
    var core = win && win.OrionInnerSkyCore;
    var tray = doc.getElementById('skyPocketTray');
    var input = doc.getElementById('chatInput');
    if (!core || !tray || !input) return null;
    var status = doc.getElementById('skyPocketStatus');
    var now = function () { return Date.now() / 1000; };
    var items = [];
    // A textarea nobody has touched reports caret 0; only trust the caret once Juniper has put it somewhere.
    var caret = null;
    ['keyup', 'mouseup', 'select', 'input'].forEach(function (ev) {
      input.addEventListener(ev, function () { if (typeof input.selectionEnd === 'number') caret = input.selectionEnd; });
    });

    function load() {
      var text = null;
      try { text = storage ? storage.getItem(core.POCKET_KEY) : null; } catch (_e) { text = null; }
      return core.pocketParse(text, now());
    }
    function save() {
      try { if (storage) storage.setItem(core.POCKET_KEY, core.pocketSerialize(items)); } catch (_e) { /* private mode: this page only */ }
    }
    function say(msg) { if (status) status.textContent = msg || ''; }

    function render() {
      tray.textContent = '';
      // newest first, so the thing just pocketed sits next to the chat box's left edge
      items.slice().reverse().forEach(function (it) {
        var chip = doc.createElement('span');
        chip.className = 'sky-chip sky-sev-' + it.severity;
        chip.setAttribute('data-ref', it.ref);
        var dot = doc.createElement('span');
        dot.className = 'sky-chip-dot';
        dot.title = SEV_LABEL[it.severity] || it.severity;
        var title = doc.createElement('span');
        title.className = 'sky-chip-title';
        title.textContent = it.title;
        title.title = it.ref;
        var ask = doc.createElement('button');
        ask.type = 'button';
        ask.className = 'sky-chip-ask';
        ask.textContent = 'Ask Orion';
        ask.setAttribute('aria-label', 'Put a quote of "' + it.title + '" into the chat box');
        ask.addEventListener('click', function () { askOrion(it.ref); });
        var rm = doc.createElement('button');
        rm.type = 'button';
        rm.className = 'sky-chip-remove';
        rm.textContent = '×';
        rm.setAttribute('aria-label', 'Remove "' + it.title + '" from the pocket');
        rm.addEventListener('click', function () { remove(it.ref); });
        chip.appendChild(dot); chip.appendChild(title); chip.appendChild(ask); chip.appendChild(rm);
        tray.appendChild(chip);
      });
      tray.hidden = items.length === 0;
    }
    function refresh() { items = load(); save(); render(); }
    function add(item) { items = core.pocketAdd(load(), item, now()); save(); render(); say(''); }
    function remove(ref) { items = core.pocketRemove(load(), ref); save(); render(); }

    function insertBlock(block) {
      var at = caret == null ? input.value.length : caret;
      var res = insertAt(input.value, at, block, win);
      input.value = res.value;
      // Same event typing makes: keeps the expanded editor and any listeners in step.
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.focus();
      try { input.setSelectionRange(res.caret, res.caret); } catch (_e) { /* not a text control */ }
      caret = res.caret;
    }
    function askOrion(ref) {
      say('Reading ' + ref + '…');
      // Fresh on every ask: the block carries the date it was read.
      return win.fetch('/api/inner-sky/explain?ref=' + encodeURIComponent(ref))
        .then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status + (r.status === 503 ? ', no database' : r.status === 404 ? ', unknown id' : ''));
          return r.json();
        })
        .then(function (d) { insertBlock(core.formatSkyBlock(d)); say('In the chat box. Nothing was sent.'); })
        .catch(function (err) { say('Could not read ' + ref + ' (' + err.message + '). Nothing was added.'); });
    }

    function skyFrame() { return doc.querySelector('#ekgDrawer iframe'); }
    win.addEventListener('message', function (ev) {
      if (!win.location || ev.origin !== win.location.origin || !ev.data) return;
      var f = skyFrame();
      if (!f || !f.contentWindow || ev.source !== f.contentWindow) return; // only the sky frame, not another same-origin frame
      if (ev.data.type === POCKET_MESSAGE && ev.data.item) add(ev.data.item);
      else if (ev.data.type === ASK_MESSAGE && typeof ev.data.ref === 'string' && ev.data.ref) askOrion(ev.data.ref);
      else if (ev.data.type === ASK_BODY_MESSAGE && typeof ev.data.text === 'string' && ev.data.text.trim()) {
        insertBlock(ev.data.text.trim());
        say('In the chat box. Nothing was sent.');
      }
    });
    // The sky opened in its own tab writes the same key; another tab's change arrives here.
    win.addEventListener('storage', function (ev) { if (ev.key === core.POCKET_KEY) { items = load(); render(); } });
    refresh(); // prune on load
    win.setInterval(function () { var before = items.length; items = load(); if (items.length !== before) { save(); render(); } }, 5 * 60 * 1000);
    return { add: add, remove: remove, askOrion: askOrion, items: function () { return items.slice(); } };
  }

  var api = { POCKET_MESSAGE: POCKET_MESSAGE, ASK_MESSAGE: ASK_MESSAGE, ASK_BODY_MESSAGE: ASK_BODY_MESSAGE, mount: mount, insertAt: insertAt };
  global.OrionSkyPocket = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof document !== 'undefined' && typeof window !== 'undefined') {
    var storage = null;
    try { storage = window.localStorage; } catch (_e) { storage = null; }
    var go = function () { api.tray = mount(document, window, storage); };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', go); else go();
  }
})(typeof window !== 'undefined' ? window : globalThis);
