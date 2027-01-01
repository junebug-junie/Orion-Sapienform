// The sessions table page. Data: /sessions.json. Actions: Open (/term), Resume (POST /resume), Copy.
(function () {
  'use strict';
  const S = window.SessionsCore;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const params = new URLSearchParams(location.search);
  const state = { rows: [], paired: false, token: null, focus: params.get('focus') || '', busy: new Set() };
  if (params.get('q')) $('q').value = params.get('q');
  if (['show', 'only'].includes(params.get('headless'))) $('headless').value = params.get('headless');

  async function loadToken() {
    try {
      const r = await fetch('/sessions/token', { credentials: 'same-origin' });
      state.token = r.ok ? (await r.json()).token : null;
    } catch (err) { state.token = null; }
  }

  function query() {
    const p = new URLSearchParams({ q: $('q').value, source: $('source').value, live: $('live').value, headless: $('headless').value, limit: $('limit').value });
    if (state.focus && !$('q').value) p.set('q', state.focus);
    return '/sessions.json?' + p.toString();
  }

  async function load() {
    try {
      const r = await fetch(query(), { credentials: 'same-origin' });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
      state.rows = data.sessions; state.paired = data.paired;
      if (state.paired && !state.token) await loadToken();
      const c = data.counts || {};
      $('status').textContent = c.shown + ' shown of ' + c.total + ' (' + c.claude + ' Claude, ' + c.cursor + ' Cursor, ' + c.running + ' running; ' + (c.headless || 0) + ' headless runs, ' + (data.headless_filter === 'hide' ? 'hidden' : 'shown') + ') · snapshot ' + S.ago(data.snapshot_built_at, Date.now()) + ' · last ' + data.window_days + ' d';
      const typedUnread = data.typed_ledger === 'UNREAD';
      const noSave = $('live').value === 'on-screen' && data.on_screen_saved === false;
      $('note').innerHTML = (data.paired ? '' : 'This browser is not paired, so Open and Resume are off. Pair once with <code>/pair?key=…</code> (the key is in <code>~/.orion/dev-universe/key</code>). Copy still works. ') +
        (data.live_status !== 'ok' ? '<span class="err">Live state unavailable: ' + esc(data.live_error) + '</span> ' : '') +
        (typedUnread ? '<span class="err">The prompt ledger could not be read, so last typed is unread, not never typed.</span> ' : '') +
        (noSave ? '<span class="err">No on-screen set is saved.</span> ' : '') +
        'Times are in ' + esc(S.ZONE) + '. ' + esc(data.cost_note);
      state.typedUnread = typedUnread;
      render();
    } catch (err) { $('status').innerHTML = '<span class="err">' + esc(err.message) + '</span>'; }
  }

  function render() {
    const now = Date.now();
    $('rows').innerHTML = state.rows.map((r, i) => {
      const lv = S.liveText(r), act = S.action(r, state.paired);
      const gh = r.prs.map((p) => '<a href="' + esc(S.safeUrl(p.url)) + '" target="_blank" rel="noopener">' + esc(S.ghText(p, 'pr')) + '</a>')
        .concat(r.issues.map((x) => '<a href="' + esc(S.safeUrl(x.url)) + '" target="_blank" rel="noopener">' + esc(S.ghText(x, 'issue')) + '</a>')).join('<br>');
      let btn = '';
      if (act.kind === 'open') btn = '<button data-open="' + esc(act.tmux) + '">Open</button>';
      else if (act.kind === 'resume') btn = '<button data-resume="' + i + '"' + (state.busy.has(r.id) ? ' disabled' : '') + '>Resume</button>' + (r.resume.note ? '<br><span class="k">' + esc(r.resume.note) + '</span>' : '');
      else btn = '<span class="k">' + esc(act.why) + '</span>';
      return '<tr id="row-' + esc(r.id) + '"' + (state.focus && r.id === state.focus ? ' class="focus"' : '') + '>' +
        '<td class="title"><b>' + esc(r.title) + '</b><span class="k">' + esc(r.id.slice(0, 8)) + ' · title from ' + esc(String(r.title_source).replace('_', ' ')) + '</span></td>' +
        '<td><span class="badge ' + esc(r.source) + '">' + esc(S.sourceName(r.source)) + '</span>' + (r.headless ? '<br><span class="badge headless" title="' + esc(r.kind_label || '') + '">headless · Orion run?</span>' : '') + '</td>' +
        '<td class="' + lv.cls + '">' + esc(lv.text) + (r.live.tmux ? '<br><code>' + esc(r.live.tmux) + '</code>' : '') + '</td>' +
        '<td>' + esc(r.last_typed_at ? S.ago(r.last_typed_at, now) : (state.typedUnread && r.source !== 'cursor' ? 'unread' : 'never typed')) + '<br><span class="k">' + esc(r.last_typed_at ? S.local(r.last_typed_at) : '') + '</span></td>' +
        '<td><span class="k">' + esc(S.local(r.first_at)) + '</span></td>' +
        '<td>' + esc(r.workstream || '') + (r.branch ? '<br><span class="k">' + esc(r.branch) + '</span>' : '') + '</td>' +
        '<td class="k">' + esc(r.model || 'unknown') + '</td>' +
        '<td>' + esc(r.prompts ?? '') + '</td>' +
        '<td>' + gh + '</td>' +
        '<td class="k">' + esc(S.costText(r)) + '</td>' +
        '<td class="prompt">' + esc(r.last_prompt || '') + '</td>' +
        '<td>' + btn + '<br><button data-copy="' + i + '" title="' + esc(r.resume.shell) + '">Copy command</button></td>' +
        '</tr>';
    }).join('');
    if (state.focus && !state.scrolled) {
      const el = document.getElementById('row-' + state.focus);
      if (el) { el.scrollIntoView({ block: 'center' }); state.scrolled = true; }
    }
  }

  function copy(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    // Plain http on the tailnet is not a secure context: fall back to a selected textarea.
    const ta = document.createElement('textarea');
    ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); } finally { ta.remove(); }
    return Promise.resolve();
  }

  async function resume(row, btn) {
    state.busy.add(row.id); btn.disabled = true; btn.textContent = 'Starting…';
    // Open the tab now, inside the click, so a popup blocker does not eat it after the await.
    const tab = window.open('about:blank', '_blank');
    try {
      if (!state.token) await loadToken();
      const r = await fetch('/resume', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: row.id, token: state.token }) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
      if (tab) tab.location = data.term; else location.href = data.term;
    } catch (err) {
      if (tab) tab.close();
      alert('Resume refused: ' + err.message);
    } finally { state.busy.delete(row.id); load(); }
  }

  document.addEventListener('click', (ev) => {
    const t = ev.target;
    if (t.dataset.open) window.open('/term?s=' + encodeURIComponent(t.dataset.open), '_blank', 'noopener');
    else if (t.dataset.resume) resume(state.rows[+t.dataset.resume], t);
    else if (t.dataset.copy) {
      copy(state.rows[+t.dataset.copy].resume.shell).then(() => { t.textContent = 'Copied'; setTimeout(() => { t.textContent = 'Copy command'; }, 1500); });
    }
  });
  let timer = null;
  $('q').addEventListener('input', () => { clearTimeout(timer); state.focus = ''; timer = setTimeout(load, 250); });
  for (const id of ['source', 'live', 'headless', 'limit']) $(id).addEventListener('change', load);
  load();
  setInterval(() => { if (!document.hidden) load(); }, 5000);
})();
