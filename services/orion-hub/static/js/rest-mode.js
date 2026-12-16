// Rest mode modal (Operator tools): which of Orion's hosts are powered down on purpose.
// Reads GET /api/rest-mode/state. POST /api/rest-mode/mark asks cortex to change the record (scripts/rest_mode_routes.py).
// When the state says Orion is owed a message about a rest, this page claims it and sends it through unified chat.
(function (root) {
  'use strict';
  const REFRESH_MS = 5000;
  const JSON_HEADERS = {'Content-Type': 'application/json', 'X-Requested-With': 'orion-hub'};
  const PILL_POLL_MS = 60000; // same pace as the GPU leases pill; the open modal refreshes it faster
  // What Orion loses while the host rests. Shown before she confirms.
  const LOSES = {
    circe: 'Orion has no model for ordinary chat while circe rests. A deep thinker turn can still run if hecate is awake.',
    hecate: 'Deep thinking (agent-deep) is unavailable while hecate rests.',
  };

  function ago(iso, nowMs) {
    const sec = Math.max(0, Math.round((nowMs - Date.parse(iso)) / 1000));
    if (!Number.isFinite(sec)) return '';
    if (sec < 90) return `${sec} s`;
    if (sec < 5400) return `${Math.round(sec / 60)} min`;
    if (sec < 172800) return `${Math.round(sec / 3600)} h`;
    return `${Math.round(sec / 86400)} days`;
  }

  // One host row: the words under its name and the one button it can have now.
  function describeHost(h, nowMs) {
    const since = h.since ? ago(h.since, nowMs) : '';
    if (h.status === 'resting') {
      return {
        tone: 'resting',
        text: `Resting for ${since}. ${h.heartbeats_stopped
          ? 'Its services are quiet, and nothing counts that as a failure.'
          : 'Its services are still running: it has not shut down yet.'}`,
        action: 'wake',
        button: `wake-${h.host}`,
      };
    }
    if (h.status === 'waking') {
      return {tone: 'waking', text: `Waking for ${since}. Waiting for its first heartbeat.`, action: null, button: null};
    }
    const settling = h.alarms_held ? ' Its services are still starting.' : '';
    const why = h.by === 'timeout' ? ` It did not answer the last wake (${h.reason}).` : '';
    return {
      tone: 'awake', text: `Awake${since ? ` for ${since}` : ''}.${settling}${why}`,
      action: 'rest', button: `Mark ${h.host} as resting`,
    };
  }

  // The pill on the Rest mode button. It counts hosts whose alarms are held right now, so it shows exactly while
  // they are: "1 at rest", "1 waking", "1 starting" (back, its services still coming up), or nothing.
  function pillText(hosts) {
    const count = (status) => (hosts || []).filter((h) => h.alarms_held && h.status === status).length;
    return [[count('resting'), 'at rest'], [count('waking'), 'waking'], [count('awake'), 'starting']]
      .filter(([n]) => n).map(([n, word]) => `${n} ${word}`).join(' · ');
  }

  function confirmText(host, action, powerControl) {
    const power = powerControl ? '' : action === 'rest'
      ? `\n\nThis does not power it off. Shut ${host} down yourself within 30 minutes, or the mark lapses.`
      : `\n\nThis does not power it on. Run wake-${host} on the laptop as well.`;
    const tell = '\n\nThe button sends Orion a chat message about it. Wait for their answer before you shut it down.';
    return action === 'rest'
      ? `Mark ${host} as resting?\n\n${LOSES[host] || ''}${tell}${power}`
      : `Mark ${host} as waking?${power}`;
  }

  function mount() {
    const doc = root.document;
    const el = (id) => doc.getElementById(id);
    const openButton = el('restModeOpenBtn');
    const modal = el('restModeModalRoot');
    const list = el('restModeHosts');
    const notice = el('restModeNotice');
    const pill = el('restModePill');
    if (!openButton || !modal || !list || !notice) return null;
    let timer = null;
    let busy = false;
    let telling = false;
    let readSeq = 0;
    let drawnSeq = 0; // a read older than what is drawn is dropped, so a slow one cannot undo a fresh mark

    function setPill(text, title) {
      if (!pill) return;
      pill.textContent = text;
      pill.hidden = !text;
      pill.title = title;
    }

    function render(state) {
      setPill(pillText(state.hosts), (state.hosts || []).filter((h) => h.alarms_held)
        .map((h) => `${h.host}: ${h.status === 'awake' ? 'starting' : h.status}${
          h.status === 'resting' && !h.heartbeats_stopped ? ', still running' : ''}`).join(', '));
      list.textContent = '';
      (state.hosts || []).forEach((h) => {
        const d = describeHost(h, Date.now());
        const row = doc.createElement('div');
        row.className = 'flex items-center justify-between gap-3 rounded-lg border border-gray-700 bg-gray-900/60 px-3 py-2';
        row.dataset.host = h.host;
        row.dataset.tone = d.tone;
        const words = doc.createElement('div');
        const name = doc.createElement('div');
        name.className = 'text-sm font-semibold text-gray-100';
        name.textContent = h.host;
        const text = doc.createElement('div');
        text.className = 'text-[11px] text-gray-400';
        text.textContent = d.text;
        words.append(name, text);
        row.append(words);
        if (d.action) {
          const button = doc.createElement('button');
          button.type = 'button';
          button.className = 'shrink-0 rounded-lg border border-indigo-500/50 bg-indigo-600/80 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500';
          button.textContent = d.button;
          button.addEventListener('click', () => mark(h.host, d.action, state.power_control));
          row.append(button);
        }
        list.append(row);
      });
    }

    async function call(url, options) {
      const resp = await root.fetch(url, options);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      return data;
    }

    // Sends the message Orion is owed, if there is one, then reports it sent. While a turn is running, or the
    // chat is not connected, it waits for the next read. A claim that was never reported lapses after 2 minutes.
    async function tellOrion(note) {
      const chat = root.OrionHubChat;
      if (note === undefined || (note && !chat)) {
        warnOnce('Rest mode: this page and the Hub are different versions, so Orion gets no chat message about a rest. Reload the page.');
      }
      if (!note || telling || !chat || !chat.ready()) return;
      telling = true;
      try {
        const claimed = await call('/api/rest-mode/note', {
          method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({id: note.id}),
        });
        await chat.say(claimed.text, claimed.source, note.id);
        await call('/api/rest-mode/note', {
          method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({id: note.id, sent: true}),
        });
      } catch (err) { // another tab claimed it (normal), or the send failed: the next read offers it again if it is owed
        if (err.message !== 'rest_note_not_owed') root.console.warn(`Rest mode: the message to Orion failed (${err.message}).`);
      } finally {
        telling = false;
      }
    }

    let warned = false;
    function warnOnce(words) {
      if (!warned) root.console.warn(words);
      warned = true;
    }

    async function refresh() {
      if (busy) return;
      const seq = ++readSeq;
      try {
        const state = await call('/api/rest-mode/state', {cache: 'no-store'});
        if (busy || seq < drawnSeq) return;
        drawnSeq = seq;
        render(state);
        notice.textContent = '';
        tellOrion(state.note);
      } catch (err) {
        if (busy || seq < drawnSeq) return;
        drawnSeq = seq;
        // An unknown state must not keep showing the last known one, nor look like "all awake".
        list.textContent = '';
        notice.textContent = `Cannot read the rest record (${err.message}). While it is unreadable every host counts as awake.`;
        setPill('rest ?', notice.textContent);
      }
    }

    async function mark(host, action, powerControl) {
      if (busy || !root.confirm(confirmText(host, action, powerControl))) return;
      busy = true;
      drawnSeq = ++readSeq; // a read already in flight is older than this mark
      try {
        const state = await call('/api/rest-mode/mark', {
          method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({host, action}),
        });
        render(state);
        notice.textContent = '';
        tellOrion(state.note);
      } catch (err) {
        notice.textContent = err.message;
      } finally {
        busy = false;
      }
    }

    function open() {
      if (modal.parentElement !== doc.body) doc.body.appendChild(modal);
      modal.classList.remove('hidden');
      modal.setAttribute('aria-hidden', 'false');
      if (timer === null) timer = root.setInterval(refresh, REFRESH_MS);
      return refresh();
    }

    function close() {
      modal.classList.add('hidden');
      modal.setAttribute('aria-hidden', 'true');
      if (timer !== null) { root.clearInterval(timer); timer = null; }
    }

    openButton.addEventListener('click', open);
    el('restModeModalClose').addEventListener('click', close);
    el('restModeModalBackdrop').addEventListener('click', close);
    doc.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !modal.classList.contains('hidden')) close();
    });
    refresh();
    const poll = () => { if (!doc.hidden && timer === null) refresh(); };
    root.setInterval(poll, PILL_POLL_MS);
    doc.addEventListener('visibilitychange', poll); // a background tab does not poll, so catch up when she is back
    return {open, close, refresh, mark};
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
    else mount();
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {describeHost, pillText, confirmText, ago, mount};
})(typeof window === 'undefined' ? globalThis : window);
