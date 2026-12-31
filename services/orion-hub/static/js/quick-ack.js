(function (global) {
  // Orion on autopilot (docs/superpowers/specs/2026-12-29-quick-ack-design.md): one short line right under her message, now
  // and then a mutter under that line while the real turn runs, and a small note in place of a second bubble when the real
  // turn has nothing to add. This file holds the page part of it and decides when such a line may be heard. It makes no
  // sound itself and needs no other file, so it is unit-testable. app.js owns the audio queue.

  const MUTTERS_SHOWN = 3; // every one is kept (table chat_autopilot_line)
  // An ack that would sound later than this after it came is only read.
  const ACK_WAITS_MS = 12000;

  function rowFor(container, corr) {
    const id = String(corr || '');
    return (id && Array.from(container.children).find((el) => el.dataset && el.dataset.quickAck === id)) || null;
  }

  function buildRow(doc, corr) {
    const row = doc.createElement('div');
    row.className = 'om-quick mb-2 pb-2';
    row.dataset.quickAck = String(corr);
    row.dataset.role = 'assistant';
    row.dataset.sender = 'Orion';
    const header = doc.createElement('p');
    header.className = 'om-quick-who';
    header.textContent = 'Orion';
    const badge = doc.createElement('span');
    badge.className = 'om-quick-badge';
    badge.textContent = 'on autopilot';
    badge.title = 'Said at once, before Orion read your message properly. It can be wrong. The full turn is running.';
    header.appendChild(badge);
    row.appendChild(header);
    return row;
  }

  // What the car panel mirrors (embodiment-panel.js::mirrorRows).
  function noteSource(row) {
    row.dataset.mdSource = Array.from(row.querySelectorAll('.om-quick-line, .om-quick-mutter, .om-quick-none')).map((el) => el.textContent).join('\n');
  }

  // frame: quick_ack or quick_mutter. `after` is her message, when it is on this page. Returns the row, or null.
  function show(container, frame, { after = null, document: doc = global.document } = {}) {
    const text = String((frame && frame.text) || '').trim();
    const corr = frame && frame.correlation_id;
    if (!container || !text || !corr) return null;
    let row = rowFor(container, corr);
    if (!row) {
      row = buildRow(doc, corr);
      container.insertBefore(row, after && after.parentNode === container ? after.nextSibling : null);
    }
    if (frame.kind === 'quick_ack') {
      if (row.querySelector('.om-quick-line')) return row; // the same ack again
      const line = doc.createElement('p');
      line.className = 'om-quick-line';
      line.textContent = text;
      row.insertBefore(line, row.children[1] || null);
    } else {
      const line = doc.createElement('p');
      line.className = 'om-quick-mutter';
      line.textContent = text;
      row.appendChild(line);
      const all = row.querySelectorAll('.om-quick-mutter');
      if (all.length > MUTTERS_SHOWN) all[0].remove();
    }
    noteSource(row);
    return row;
  }

  const NO_ANSWER = {
    stopped: 'You stopped this turn, so no real answer came.',
    failed: 'This turn failed, so no real answer came.',
    deferred: 'Orion put this turn off, so no real answer came.',
    lost: 'The connection dropped, so no real answer will show up here.',
  };

  // Hub closed the turn and no reply came: say so right under what was said on autopilot, or the line stands there like an answer.
  // how: a key of NO_ANSWER ("lost": this page gave the turn up, and Hub may still finish it). Returns the note, or null when this page shows no such line.
  function noAnswer(container, corr, how, { document: doc = global.document } = {}) {
    const row = container && rowFor(container, corr);
    if (!row || row.querySelector('.om-quick-none')) return null;
    const note = doc.createElement('p');
    note.className = 'om-quick-none';
    note.setAttribute('role', 'status');
    note.textContent = `${NO_ANSWER[how] || NO_ANSWER.failed} What Orion said on autopilot ${how === 'lost' ? 'may not be' : 'is not'} settled.`;
    row.appendChild(note);
    noteSource(row);
    return note;
  }

  // A lost message after all: a running turn may still answer it on this page, or just did.
  function mayStillCome(container, corr) {
    const row = container && rowFor(container, corr);
    const note = row && row.querySelector('.om-quick-none');
    if (!note) return;
    note.remove();
    noteSource(row);
  }

  // The full turn's reply says nothing that the quick line did not: fold it into one small note, with everything the bubble
  // carries (the words, Inspect, Mind, the trace) behind it. Without the quick line on this page she would see no answer at
  // all, so then it starts open.
  function foldReply(container, node, corr, { document: doc = global.document } = {}) {
    if (!node || node.dataset.nothingToAdd) return;
    const row = rowFor(container, corr);
    const details = doc.createElement('details');
    details.className = 'om-nothing-to-add';
    details.open = !(row && row.querySelector('.om-quick-line'));
    const summary = doc.createElement('summary');
    summary.textContent = 'Orion thought it through and has nothing to add. Reasons and evidence';
    details.appendChild(summary);
    while (node.firstChild) details.appendChild(node.firstChild);
    node.appendChild(details);
    node.dataset.nothingToAdd = '1';
  }

  // When a quick line may sound. It never gets between the parts of a reply. An ack waits a moment for the voice that is
  // speaking; a mutter is about right now, so it plays now or never.
  //   blockedBy()  'voice_off', 'mic_open' or 'voice_busy', or null
  //   play(clip)   start it. app.js calls next() whenever a clip has ended
  function createAsides({ blockedBy, play, now = () => Date.now() }) {
    let waiting = [];

    function next() {
      waiting = waiting.filter((clip) => now() <= clip.until);
      if (!waiting.length) return false;
      const blocked = blockedBy();
      if (blocked === 'voice_busy') return false;
      if (blocked) { waiting = []; return false; }
      play(waiting.shift());
      return true;
    }

    function receive(frame) {
      if (!frame.audio_response) return;
      const blocked = blockedBy();
      if (blocked && (blocked !== 'voice_busy' || frame.aside !== 'ack')) return;
      waiting.push({
        audio_b64: frame.audio_response, meta: frame.tts_meta || null, corr: frame.correlation_id || null,
        aside: frame.aside, until: now() + ACK_WAITS_MS,
      });
      next();
    }

    return { receive, next, drop: () => { waiting = []; } };
  }

  const api = { show, noAnswer, mayStillCome, foldReply, rowFor, createAsides, ACK_WAITS_MS, MUTTERS_SHOWN };
  global.OrionQuickAck = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
