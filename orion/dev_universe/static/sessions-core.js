// Pure helpers for the sessions table (sessions.html). No DOM, so node --test can run them.
(function (root) {
  'use strict';
  const ZONE = 'America/Denver'; // Juniper's zone; the host runs UTC.

  function ago(iso, nowMs) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return 'unknown';
    const m = Math.max(0, Math.round((nowMs - t) / 60000));
    if (m < 1) return 'just now';
    if (m < 60) return m + ' min ago';
    if (m < 48 * 60) return Math.round(m / 60) + ' h ago';
    return Math.round(m / 1440) + ' d ago';
  }

  // "Dec 7, 6:59 PM MST" in Juniper's zone (MDT or MST, whichever is in force that day).
  function local(iso) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return 'unknown';
    return new Intl.DateTimeFormat('en-US', { timeZone: ZONE, month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short' }).format(new Date(t));
  }

  function liveText(row) {
    const l = row.live || {};
    if (l.state === 'live') return { text: 'live · ' + (l.status || '?'), cls: 'live' };
    if (l.state === 'tmux') return { text: (l.attached ? 'open in tmux' : 'waiting in tmux'), cls: 'live' };
    if (l.state === 'unknown') return { text: 'unknown', cls: 'dim' };
    return { text: 'ended', cls: 'dim' };
  }

  // The fastest way back in. open: a cc-* tmux server is running it. resume: start it again.
  // none: say why not. The copy command is always offered next to this.
  function action(row, paired) {
    const l = row.live || {};
    if ((l.state === 'live' || l.state === 'tmux') && l.tmux) {
      return paired ? { kind: 'open', tmux: l.tmux } : { kind: 'none', why: 'Pair this browser to open it.' };
    }
    if (l.state === 'live') return { kind: 'none', why: l.why_not_open || 'Running outside tmux; it cannot be opened here.' };
    const r = row.resume || {};
    if (!r.available) return { kind: 'none', why: r.why_not || 'Cannot resume.' };
    return paired ? { kind: 'resume' } : { kind: 'none', why: 'Pair this browser to resume it.' };
  }

  function costText(row) {
    if (row.cost_estimate_usd == null) return '';
    return 'est. $' + Number(row.cost_estimate_usd).toFixed(2) + (row.cost_includes_parent ? ' (incl. parent)' : '');
  }

  function ghText(item, kind) {
    const state = item.state ? ' ' + String(item.state).toLowerCase() : '';
    return (kind === 'pr' ? 'PR #' : 'issue #') + item.number + state;
  }

  function sourceName(s) { return s === 'cursor' ? 'Cursor' : 'Claude'; }

  // Only https GitHub links become hrefs.
  function safeUrl(u) { return typeof u === 'string' && /^https:\/\/github\.com\//.test(u) ? u : '#'; }

  const api = { ago, local, liveText, action, costText, ghText, sourceName, safeUrl, ZONE };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.SessionsCore = api;
})(typeof self !== 'undefined' ? self : this);
