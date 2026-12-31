// Prime's OFF switch (issue #5156). One button in Operator Tools: it says what Prime is doing, and a click turns Prime off or on.
// /api/prime-presence/* in scripts/prime_presence_routes.py.
(function (root) {
  'use strict';

  const POLL_MS = 15000;
  const ACTIVITY = {low_activity: 'resting', gathering: 'has a reason to look', wake: 'thinking'};

  function describe(s) {
    const silent = s.reason === 'stale' || s.reason === 'not_stored';  // no word from Prime: it may not be running, or not saving
    if (s.switched_off && silent) {
      return {label: 'Prime: off, not confirmed', title: 'You turned Prime off, but Hub has no word from Prime, so it may not have stopped. Click to turn Prime back on.', off: false};
    }
    if (s.switched_off) {
      return s.presence === 'off'
        ? {label: 'Prime: off', title: 'You turned Prime off. Click to turn Prime back on.', off: false}
        : {label: 'Prime: turning off', title: 'Prime finishes the thought under way, then stops. Click to turn Prime back on.', off: false};
    }
    if (s.presence === 'off') {
      const why = silent ? 'Hub has had no word from Prime for 45 seconds, or never had any.' : 'Prime is coming back on.';
      return {label: silent ? 'Prime: no word' : 'Prime: coming back', title: `${why} Click to turn Prime off as well.`, off: true};
    }
    return {label: `Prime: ${ACTIVITY[s.activation] || s.activation}`, title: 'Prime is here. Click to turn Prime off.', off: true};
  }

  function confirmText(off) {
    return off
      ? 'Turn Prime off?\n\nPrime starts no new thought until you turn it back on. A thought under way finishes. '
        + 'Nothing is lost: concerns and unread episodes wait, and their time limits stop. Orion still talks with you.\n\n'
        + 'Why? You can leave this empty. Orion can read it.'
      : 'Turn Prime back on?\n\nPrime carries on from where it stopped.';
  }

  function mount() {
    const button = root.document.getElementById('primePresenceBtn');
    if (!button) return null;
    let state = null;
    let busy = false;

    function draw(next) {
      state = next;
      const d = describe(next);
      button.textContent = d.label;
      button.title = d.title;
      button.disabled = false;
    }

    function unknown(why) {
      state = null;
      button.textContent = 'Prime: ?';
      button.title = `Cannot read whether Prime is on (${why}).`;
      button.disabled = true;
    }

    async function call(url, options) {
      const resp = await root.fetch(url, options);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      return data;
    }

    async function refresh() {
      if (busy) return;
      try {
        const next = await call('/api/prime-presence/state', {cache: 'no-store'});
        if (!busy) draw(next);
      } catch (err) {
        if (!busy) unknown(err.message);
      }
    }

    async function click() {
      if (busy || !state) return;
      const off = describe(state).off;
      let why = null;
      if (off) {
        why = root.prompt(confirmText(true), '');
        if (why === null) return;  // Cancel
      } else if (!root.confirm(confirmText(false))) return;
      busy = true;
      let failed = false;
      try {
        draw(await call('/api/prime-presence/switch', {
          method: 'POST',
          headers: {'Content-Type': 'application/json', 'X-Requested-With': 'orion-hub'},
          body: JSON.stringify(why && why.trim() ? {off, why: why.trim().slice(0, 300)} : {off}),
        }));
      } catch (err) {
        failed = true;
        root.alert(`Hub cannot say whether that was saved: ${err.message}. The button shows what the switch says now.`);
      } finally {
        busy = false;
      }
      if (failed) await refresh();
    }

    button.addEventListener('click', click);
    refresh();
    const poll = () => { if (!root.document.hidden) refresh(); };
    root.setInterval(poll, POLL_MS);
    root.document.addEventListener('visibilitychange', poll);
    return {refresh, click};
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
    else mount();
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {describe, confirmText, mount};
})(typeof window === 'undefined' ? globalThis : window);
