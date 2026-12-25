// Prime's findings (Operator tools, issue #5158): what Orion's explorers and sentinels found, the threads it forms, and Juniper's answers.
// /api/prime-agenda/* in scripts/prime_agenda_routes.py. The words about threads come from orion/prime/agenda_view.py.
(function (root) {
  'use strict';

  const REFRESH_MS = 15000;
  const PILL_POLL_MS = 60000;
  const FINDINGS_SHOWN = 5;
  const ROWS_SHOWN = 10;
  const JSON_HEADERS = {'Content-Type': 'application/json', 'X-Requested-With': 'orion-hub'};
  const DOMAINS = {memory: 'memories', graph: 'links between things', body: 'machines and sensors', organ: 'what each organ wrote',
    intention: 'promises, wants and projects'};
  const ACTIONS = {
    keep: {label: 'Keep', help: 'Worth holding on to. The thread stays open for new findings.', pick: true},
    set_aside: {label: 'Set aside', help: 'Not worth following. These findings stop counting. It needs a reason.', pick: true, where: true, reason: true},
    accept: {label: 'Accept as normal', help: 'This change is the new normal. It is measured against itself from now on.', pick: true},
    join: {label: 'Join', help: 'These two threads are about the same thing. They become one.', join: true},
    split: {label: 'Split', help: 'Tick the findings that are about something else. They get their own thread.', pick: true},
    narrow: {label: 'Look at less', help: 'Keep looking, but leave something out, or look only at some kinds of records.', where: true, domains: true},
    widen: {label: 'Look wider', help: 'Take in more. What was left out before stays out, until you choose "look here first" for it.', where: true, domains: true},
    stop: {label: 'Stop looking', help: 'Ends the looks that are still running on this. If none is running, it is refused. It needs a reason.', reason: true},
  };

  function ago(iso, nowMs) {
    const sec = Math.max(0, Math.round((nowMs - Date.parse(iso)) / 1000));
    if (!Number.isFinite(sec)) return 'at an unknown time';
    if (sec < 90) return 'just now';
    if (sec < 5400) return `${Math.round(sec / 60)} min ago`;
    if (sec < 172800) return `${Math.round(sec / 3600)} h ago`;
    return `${Math.round(sec / 86400)} days ago`;
  }

  // The lines above the threads: the thoughts used, and whether the findings are fresh.
  function summary(s, nowMs) {
    const lines = [`Findings started ${s.wakes_used} of at most ${s.wakes_budget} thoughts in the last 24 hours.`];
    const ready = s.threads.filter((t) => t.ready).length;
    if (!s.wakes) lines.push('A ready thread starts no thought at the moment: that is switched off. Prime sees it in their next thought.');
    else if (ready && s.wakes_used >= s.wakes_budget) lines.push('All of them are used, so a ready thread waits for Prime\'s next thought.');
    const warnings = [];
    if (s.findings_error) {
      warnings.push(`The newest findings could not be read (${s.findings_error}). ${s.findings_read_at
        ? `What you see here is from ${ago(s.findings_read_at, nowMs)}.` : 'None has been read since Prime\'s service started.'}`);
    } else {
      if (s.findings_read_at) lines.push(`Findings were last read ${ago(s.findings_read_at, nowMs)}.`);
      if (!s.regions_read) warnings.push('It could not be read whether the changes the sentinels found are still there. Those findings wait until it can.');
    }
    if (s.words_error) warnings.push(`The names of some records could not be read (${s.words_error}), so you see what kind they are and the start of their id.`);
    return {lines, warnings};
  }

  function answerText(a) {
    if (!a) return '';
    const parts = [`${a.by} said: ${a.said}${a.reason ? `, because “${a.reason}”` : ''}`];
    if (a.look_first.length) parts.push(`look first at ${a.look_first.join(', ')}`);
    if (a.leave_out.length) parts.push(`leave out ${a.leave_out.join(', ')}`);
    if (a.only.length) parts.push(`only ${a.only.map((d) => DOMAINS[d] || d).join(', ')}`);
    return `${parts.join('; ')}.`;
  }

  // How it ended, when that says more than the answer.
  function endText(f) {
    if (!f.ended || (f.answer && ['kept', 'set_aside', 'accepted'].includes(f.ended.outcome))) return '';
    return `Ended: ${f.ended.how}${f.ended.reason ? ` (${f.ended.reason})` : ''}.`;
  }

  // What is true of one finding, in the order she needs it.
  function findingNotes(f) {
    const notes = [];
    if (f.not_counted) notes.push(`Does not count toward ready: ${f.not_counted}.`);
    else if (f.same_source_as.length) notes.push(`Counts once together with ${f.same_source_as.length === 1 ? 'another finding' : `${f.same_source_as.length} other findings`} here: they come from the same source.`);
    else if (f.source) notes.push('Counts: a source of its own.');
    notes.push(...[answerText(f.answer), endText(f)].filter(Boolean));
    if (!f.answer && !f.ended) notes.push('No answer yet.');
    if (f.closed_unanswered) notes.push('The work that found it ended before Prime answered.');
    return notes;
  }

  // The body of the POST. `target` is a thread or a look. What closes or moves findings names them, so one that joined after she looked is
  // not answered by it. The other answers are about the whole thread, with the looks Prime asked for on it, so they name none.
  function answerBody(action, target, form) {
    const body = {action};
    const open = (target.findings || []).filter((f) => f.can_answer);
    if (ACTIONS[action].pick) {
      const all = action === 'split' ? [] : open.filter((f) => action !== 'accept' || f.changed_region);
      body.item_ids = form.items.length ? form.items : all.map((f) => f.item_id);
    }
    if (form.reason.trim()) body.reason = form.reason.trim().slice(0, 300);
    if (form.join) body.with_thread_id = form.join;
    if (form.prefer.length) body.prefer_refs = form.prefer;
    if (form.avoid.length) body.avoid_refs = form.avoid;
    if (form.domains.length) body.domains = form.domains;
    return body;
  }

  // What is still missing, in words, or ''. orion-mind has the last word.
  function missing(action, form) {
    if (ACTIONS[action].reason && !form.reason.trim()) return 'Say why first.';
    if (action === 'join' && !form.join) return 'Choose the other thread first.';
    if (action === 'split' && !form.items.length) return 'Tick at least one finding first.';
    if (action === 'narrow' && !form.avoid.length && !form.prefer.length && !form.domains.length) return 'Choose something to leave out, to look at first, or a kind of record.';
    return '';
  }

  function mount() {
    const doc = root.document;
    const el = (id) => doc.getElementById(id);
    const openButton = el('primeAgendaOpenBtn');
    const modal = el('primeAgendaModalRoot');
    const body = el('primeAgendaBody');
    const notice = el('primeAgendaNotice');
    const pill = el('primeAgendaPill');
    if (!openButton || !modal || !body || !notice || !pill) return null;
    let timer = null;
    let sending = false;
    let readSeq = 0;
    let answering = null;  // the open answer form: {key, action}. The list is not redrawn under it.
    let state = null;

    function make(tag, className, text) {
      const node = doc.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    }
    const say = (text) => { notice.textContent = `${new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}: ${text}`; };
    const small = (text, tone) => make('div', `text-[11px] ${tone || 'text-gray-400'}`, text);

    function section(title, about) {
      const box = make('section', 'space-y-2');
      box.append(make('h3', 'text-xs font-semibold text-gray-200', title));
      if (about) box.append(small(about, 'text-gray-500'));
      return box;
    }

    // Everything is reachable: the rest of a long list is one click away.
    function list(box, rows, shown, draw, key) {
      rows.slice(0, shown).forEach((row) => box.append(draw(row)));
      if (rows.length <= shown) return;
      const more = make('details', 'text-[11px]');
      more.dataset.more = key;
      more.append(make('summary', 'cursor-pointer text-indigo-300', `Show ${rows.length - shown} more`));
      const inner = make('div', 'mt-2 space-y-2');
      rows.slice(shown).forEach((row) => inner.append(draw(row)));
      more.append(inner);
      box.append(more);
    }

    function button(text, onClick, main) {
      const b = make('button', `rounded-lg border px-2 py-1 text-[11px] font-semibold ${main
        ? 'border-indigo-500/50 bg-indigo-600/80 text-white hover:bg-indigo-500' : 'border-gray-600 bg-gray-800 text-gray-200 hover:bg-gray-700'}`, text);
      b.type = 'button';
      b.addEventListener('click', onClick);
      return b;
    }

    function tick(text, box) {
      const label = make('label', 'flex items-start gap-2 text-[11px] text-gray-300');
      const input = make('input', 'mt-0.5 shrink-0');
      input.type = 'checkbox';
      label.append(input, make('span', 'min-w-0', text));
      box.append(label);
      return input;
    }

    function form(action, target, key, close) {
      const a = ACTIONS[action];
      const box = make('div', 'mt-2 space-y-2 rounded-lg border border-indigo-500/40 bg-gray-950 p-3');
      box.dataset.form = action;
      box.append(small(a.help, 'text-gray-300'));
      const items = [];
      const refs = [];
      const domains = [];
      let other = null;
      if (a.pick) {
        const open = target.findings.filter((f) => f.can_answer && (action !== 'accept' || f.changed_region));
        if (open.length > 1) {
          if (action !== 'split') box.append(small('Tick some to answer only those. None ticked means all of them.', 'text-gray-500'));
          open.forEach((f) => items.push([f.item_id, tick(f.label, box)]));
        }
      }
      if (a.join) {
        other = make('select', 'w-full rounded border border-gray-700 bg-gray-900 px-2 py-1 text-[11px] text-gray-200');
        other.setAttribute('aria-label', 'The other thread');
        other.append(new root.Option('Choose the other thread', ''));
        state.threads.filter((t) => t.thread_id !== target.thread_id)
          .forEach((t) => other.append(new root.Option((t.findings[0] ? t.findings[0].label : t.about.map((x) => x.words).join(', ')).slice(0, 140), t.thread_id)));
        box.append(other);
      }
      const about = target.about || [{ref: target.start_ref, words: target.start}];
      if (a.where && about.length) {
        box.append(small('Where should the next looks go?', 'text-gray-500'));
        about.slice(0, 20).forEach((thing) => {
          const row = make('label', 'flex items-center justify-between gap-2 text-[11px] text-gray-300');
          const choice = make('select', 'shrink-0 rounded border border-gray-700 bg-gray-900 px-1 py-0.5 text-[11px] text-gray-200');
          [['', 'no change'], ['prefer', 'look here first'], ['avoid', 'leave this out']].forEach(([v, t]) => choice.append(new root.Option(t, v)));
          row.append(make('span', 'min-w-0', thing.words), choice);
          refs.push([thing.ref, choice]);
          box.append(row);
        });
        if (about.length > 20) box.append(small(`${about.length - 20} more things are not listed here.`, 'text-gray-500'));
      }
      if (a.domains) {
        box.append(small(`Only these kinds of records (none ticked: an earlier limit ${action === 'widen' ? 'is lifted' : 'stays'}):`, 'text-gray-500'));
        Object.entries(DOMAINS).forEach(([name, words]) => domains.push([name, tick(words, box)]));
      }
      const reason = make('textarea', 'w-full rounded border border-gray-700 bg-gray-900 px-2 py-1 text-[11px] text-gray-200');
      reason.rows = 2;
      reason.maxLength = 300;
      reason.placeholder = a.reason ? 'Why? Orion reads this.' : 'Why? You can leave this empty. Orion reads it.';
      reason.setAttribute('aria-label', 'Why');
      const said = small('', 'text-amber-200');
      said.setAttribute('role', 'status');
      const row = make('div', 'flex gap-2');
      const send = button(a.label, async () => {
        const filled = {
          reason: reason.value, join: other ? other.value : '', items: items.filter(([, n]) => n.checked).map(([id]) => id),
          prefer: refs.filter(([, n]) => n.value === 'prefer').map(([r]) => r), avoid: refs.filter(([, n]) => n.value === 'avoid').map(([r]) => r),
          domains: domains.filter(([, n]) => n.checked).map(([d]) => d),
        };
        said.textContent = missing(action, filled);
        if (said.textContent || sending) return;
        sending = true;
        readSeq += 1;  // a read that is under way shows the list from before this answer
        const held = [...body.querySelectorAll('button, textarea, input, select')].filter((n) => !n.disabled);
        held.forEach((n) => { n.disabled = true; });
        said.textContent = 'Sending...';
        let done = null;
        let failed = null;
        try {
          done = await call(`/api/prime-agenda/${encodeURIComponent(key)}/answer`, {
            method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(answerBody(action, target, filled)),
          });
        } catch (err) {
          failed = err;
        }
        sending = false;
        held.forEach((n) => { n.disabled = false; });
        // The window can be closed by now, so the outcome is also said above the list.
        if (!failed) {
          say(done.saved === false
            ? `"${a.label}" was taken, but it is not saved yet. Prime's service tries again by itself. If it restarts first, the answer is lost.`
            : `"${a.label}" was taken.`);
        } else if (failed.status && failed.status !== 504) {
          said.textContent = `Not taken: ${failed.message} Cancel shows the list as it is now.`;
          say(`"${a.label}" was not taken: ${failed.message}`);
          return;
        } else {  // nobody knows, so she needs the list as it is now
          say(failed.status ? failed.message : 'Hub gave no reply, so it is not known whether your answer was taken. Look at the list before you try again.');
        }
        close();
        await refresh();
      }, true);
      row.append(send, button('Cancel', () => { close(); refresh(); }));
      box.append(reason, said, row);
      return box;
    }

    function buttons(target, key) {
      const box = make('div');
      const row = make('div', 'flex flex-wrap gap-1.5');
      let opened = null;
      const close = () => { if (opened) opened.remove(); opened = null; answering = null; };
      Object.keys(ACTIONS).filter((a) => target.can.includes(a)).forEach((action) => {
        const b = button(ACTIONS[action].label, () => {
          const again = answering && answering.key === key && answering.action === action;
          body.querySelectorAll('[data-form]').forEach((n) => n.remove());
          answering = null;
          if (again) return;
          answering = {key, action};
          opened = form(action, target, key, close);
          box.append(opened);
          notice.textContent = 'The list does not update while you answer.';
        });
        b.dataset.action = action;
        row.append(b);
      });
      box.append(row);
      return box;
    }

    function finding(f) {
      const row = make('li', 'border-l-2 border-gray-700 pl-2');
      row.append(make('div', 'text-xs text-gray-200', f.label), small(`Came in ${ago(f.at, Date.now())}. ${findingNotes(f).join(' ')}`));
      return row;
    }

    function thread(t) {
      const card = make('article', `space-y-2 rounded-lg border bg-gray-900/60 px-3 py-2 ${t.ready ? 'border-emerald-600/60' : 'border-gray-700'}`);
      card.dataset.thread = t.thread_id;
      const seen = t.seen_by_prime_at ? ` Prime last saw it ${ago(t.seen_by_prime_at, Date.now())}.` : ' Prime has not seen it yet.';
      card.append(make('div', `text-[11px] font-semibold ${t.ready ? 'text-emerald-300' : 'text-gray-300'}`, t.why), small(`Started ${ago(t.opened_at, Date.now())}.${seen}`));
      const ul = make('ul', 'space-y-2');
      list(ul, t.findings, FINDINGS_SHOWN, finding, t.thread_id);
      card.append(ul);
      if (t.can.length) card.append(buttons(t, t.thread_id));
      return card;
    }

    function look(k) {
      const card = make('article', 'space-y-1 rounded-lg border border-gray-700 bg-gray-900/60 px-3 py-2');
      card.append(make('div', 'text-xs text-gray-200', k.why), small(`From ${k.start}. Asked ${ago(k.asked_at, Date.now())}. Now: ${k.became}${k.reason ? ` (${k.reason})` : ''}.`));
      if (k.findings.length) k.findings.forEach((label) => card.append(small(`Found: ${label}`, 'text-gray-300')));
      else if (k.state === 'done') card.append(small('No finding of it is on this list.'));
      if (k.answer) card.append(small(answerText(k.answer)));
      if (k.can.length) card.append(buttons({...k, findings: []}, k.request_id));
      return card;
    }

    // An investigation of a thread, or a replicant's review of a finding. None is ever on the list while both are switched off.
    function work(w) {
      const card = make('article', 'space-y-1 rounded-lg border border-gray-700 bg-gray-900/60 px-3 py-2');
      const why = w.reason || w.waits_for;
      card.append(make('div', 'text-xs text-gray-200', w.question),
        small(`${w.kind === 'review' ? "A replicant's review" : 'Investigation'}. Asked ${ago(w.asked_at, Date.now())}. Now: ${w.became}${why ? ` (${why})` : ''}.`));
      if (w.says) card.append(small(`It says: ${w.says}`, 'text-gray-300'));
      [['Rests on', w.rests_on], ['Speaks against it', w.against], ['Still open', w.still_open]].forEach(([what, rows]) => {
        if (rows.length) card.append(small(`${what}: ${rows.join('; ')}`));
      });
      if (w.false_if) card.append(small(`It looked for what would make it false: ${w.false_if}`));
      return card;
    }

    function setPill(text, title) {
      pill.textContent = text;
      pill.hidden = !text;
      pill.title = title || '';
    }

    function render(s) {
      state = s;
      const unfolded = new Set([...body.querySelectorAll('details[open]')].map((d) => d.dataset.more));
      const scrolled = body.parentElement.scrollTop;
      body.textContent = '';
      if (!s.on) {
        setPill('');
        body.append(small('This is switched off: Prime\'s service has no address for the explorers, so it reads no findings.', 'text-gray-300'));
        return;
      }
      const ready = s.threads.filter((t) => t.ready).length;
      setPill(ready ? `${ready} ready` : '', ready ? 'Threads that are ready for Prime' : '');
      const top = summary(s, Date.now());
      const head = make('div', 'space-y-1');
      top.lines.forEach((line) => head.append(small(line, 'text-gray-300')));
      top.warnings.forEach((line) => head.append(small(line, 'text-amber-200')));
      body.append(head);

      const threads = section(`Open threads (${s.threads.length})`);
      if (!s.threads.length) threads.append(small(s.findings_error ? 'No thread is open in what was read before.' : 'No thread is open. Nothing waits for an answer.'));
      list(threads, s.threads, ROWS_SHOWN, thread, 'threads');
      const looks = section('Looks Prime asked for', 'Prime can send an explorer to look at something.');
      if (!s.looks.length) looks.append(small('Prime has not asked for any.'));
      list(looks, s.looks, ROWS_SHOWN, look, 'looks');
      const asked = s.work && s.work.length ? section('Investigations and reviews Prime asked for') : null;
      if (asked) list(asked, s.work, ROWS_SHOWN, work, 'work');
      const over = section('Closed in the last 48 hours');
      if (!s.over.length) over.append(small('None.'));
      list(over, s.over, FINDINGS_SHOWN, (f) => {
        const row = make('div');
        row.append(make('div', 'text-xs text-gray-300', f.label), small(`${[`Closed ${ago(f.ended.at, Date.now())}.`, answerText(f.answer), endText(f),
          f.closed_unanswered ? 'The work that found it ended before Prime answered.' : ''].filter(Boolean).join(' ')}`));
        return row;
      }, 'over');
      const refused = section('Answers that were refused');
      if (!s.refused.length) refused.append(small('None.'));
      list(refused, s.refused, FINDINGS_SHOWN, (r) => small(`${r.by}, ${ago(r.at, Date.now())}: ${r.said}${r.about ? ` (the thread with ${r.about})` : ''}. Refused: ${r.why}.`, 'text-gray-300'), 'refused');
      const dropped = section('Dropped because the list was full');
      dropped.append(small(s.dropped.length ? `${s.dropped.map((d) => `${d.n} ${d.what}`).join(', ')}, since this list began.` : 'Nothing, since this list began.'));
      body.append(threads, looks, ...(asked ? [asked] : []), over, refused, dropped);
      body.querySelectorAll('details').forEach((d) => { d.open = unfolded.has(d.dataset.more); });
      body.parentElement.scrollTop = scrolled;
    }

    async function call(url, options) {
      const resp = await root.fetch(url, options);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const err = new Error(typeof data.detail === 'string' ? data.detail : `Hub answered ${resp.status}`);
        err.status = resp.status;
        throw err;
      }
      return data;
    }

    async function refresh() {
      if (answering || sending) return;
      const seq = ++readSeq;
      let next = null;
      let failed = null;
      try {
        next = await call('/api/prime-agenda/state', {cache: 'no-store'});
      } catch (err) {
        failed = err;
      }
      if (answering || sending || seq !== readSeq) return;
      if (next) { render(next); return; }
      // What could not be read must not look like an empty list, nor keep showing an old one.
      state = null;
      body.textContent = '';
      const box = small(`The list could not be read. ${failed.message} This does not mean that there is nothing on it.`, 'text-amber-200');
      box.setAttribute('role', 'alert');
      body.append(box);
      setPill('?', failed.message);
    }

    function open() {
      if (modal.parentElement !== doc.body) doc.body.appendChild(modal);
      modal.classList.remove('hidden');
      modal.setAttribute('aria-hidden', 'false');
      if (timer === null) timer = root.setInterval(refresh, REFRESH_MS);
      return refresh();
    }

    function close() {
      answering = null;
      modal.classList.add('hidden');
      modal.setAttribute('aria-hidden', 'true');
      if (timer !== null) { root.clearInterval(timer); timer = null; }
    }

    openButton.addEventListener('click', open);
    el('primeAgendaModalClose').addEventListener('click', close);
    el('primeAgendaModalBackdrop').addEventListener('click', close);
    doc.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !modal.classList.contains('hidden')) close();
    });
    refresh();
    const poll = () => { if (!doc.hidden && timer === null) refresh(); };
    root.setInterval(poll, PILL_POLL_MS);
    doc.addEventListener('visibilitychange', poll);
    return {open, close, refresh};
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
    else mount();
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {ACTIONS, DOMAINS, summary, answerText, endText, findingNotes, answerBody, missing, mount};
})(typeof window === 'undefined' ? globalThis : window);
