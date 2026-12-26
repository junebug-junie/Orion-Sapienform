// Inner Sky Body tab: eight lenses over GET /api/inner-sky/body-voyage.
// Ids come from the live atlas payload. This file invents no organ, host, or part.
(function () {
  const pane = document.getElementById('voyagePane');
  if (!pane) return;

  let loaded = false;
  let data = null;
  let frame = 1;

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function statusClass(status) {
    if (status === 'live') return 'is-live';
    if (status === 'dormant' || status === 'declared_only' || status === 'transient') return 'is-dim';
    return '';
  }

  function layout(nodes) {
    const hosts = nodes.filter((n) => n.kind === 'host');
    const organs = nodes.filter((n) => n.kind === 'organ' || n.kind === 'organ_past');
    const caps = nodes.filter((n) => n.kind === 'capacity' || n.kind === 'whole');
    const rest = nodes.filter((n) => !hosts.includes(n) && !organs.includes(n) && !caps.includes(n));
    const placed = [];
    const put = (list, y0, cols) => {
      list.forEach((n, i) => {
        const col = i % cols;
        const row = Math.floor(i / cols);
        placed.push({
          node: n,
          left: 6 + col * (88 / Math.max(cols, 1)),
          top: y0 + row * 22,
        });
      });
    };
    put(caps, 6, Math.min(6, Math.max(caps.length, 1)));
    put(organs, caps.length ? 28 : 8, Math.min(4, Math.max(organs.length, 1)));
    put(rest, organs.length || caps.length ? 48 : 12, Math.min(4, Math.max(rest.length, 1)));
    put(hosts, 74, Math.min(4, Math.max(hosts.length, 1)));
    return placed;
  }

  function drawFrame(voyage, n) {
    const article = pane.querySelector('.bav-frame');
    article.replaceChildren();
    const item = voyage.frames.find((f) => f.n === n);
    if (!item) {
      article.append(el('p', 'bav-warn', 'UNREAD this frame is missing from the live voyage.'));
      return;
    }
    const chips = el('div', 'bav-lens');
    chips.append(el('span', 'bav-chip', 'rung ' + item.rung));
    chips.append(el('span', 'bav-chip', 'projection ' + item.projection));
    if (item.focus_id) chips.append(el('span', 'bav-chip', 'focus ' + item.focus_id));
    chips.append(el('span', 'bav-chip', 'at now'));
    article.append(chips);

    const unread = (item.unread && item.unread.length) ? item.unread : (voyage.unread || []);
    if (unread.length) {
      const line = unread.map((u) => 'UNREAD ' + u.source + (u.detail ? ' · ' + u.detail : '')).join(' · ');
      article.append(el('p', 'bav-ids bav-warn', line));
    }

    if (item.projection === 'time') {
      const split = el('div', 'bav-split');
      const now = (item.nodes || []).find((x) => x.kind === 'organ');
      const left = el('section');
      left.append(el('strong', '', item.join_at || 'then'));
      left.append(el('p', '', item.snapshot_unread ? 'UNREAD no earlier snapshot' : ((now && now.id) || 'organ') + ' then'));
      if (item.gone && item.gone.length) left.append(el('p', 'bav-dim', 'gone: ' + item.gone.join(' · ')));
      const right = el('section');
      right.append(el('strong', '', 'now ' + (voyage.atlas_as_of || '')));
      right.append(el('p', '', now ? (now.id + ' · ' + ((now.facts && now.facts.now_members) || '?') + ' members') : 'UNREAD no live organ'));
      if (item.born && item.born.length) right.append(el('p', 'bav-live', 'born: ' + item.born.join(' · ')));
      split.append(left, right);
      article.append(split);
    } else {
      const stage = el('div', 'bav-stage');
      stage.setAttribute('aria-label', item.title);
      const world = el('div', 'bav-world');
      layout(item.nodes || []).forEach(({ node, left, top }) => {
        const cls = ['bav-node'];
        if (node.kind === 'host') cls.push('bav-room');
        if (node.kind === 'organ') cls.push('bav-organ');
        if (node.kind === 'capacity' || node.kind === 'whole') cls.push('bav-cap');
        const sc = statusClass(node.status);
        if (sc) cls.push(sc);
        const box = el('div', cls.join(' '));
        box.style.left = left + '%';
        box.style.top = top + '%';
        box.append(document.createTextNode(node.id));
        if (node.status) {
          box.append(el('br'));
          box.append(document.createTextNode(node.status));
        }
        if (node.facts && node.facts.member_count) {
          box.append(el('br'));
          box.append(document.createTextNode(node.facts.member_count + ' members'));
        }
        world.append(box);
      });
      stage.append(world);
      article.append(stage);
    }

    if (item.note) article.append(el('p', 'bav-note', item.note));
    const ids = (item.nodes || []).map((x) => x.id).join(' · ');
    article.append(el('p', 'bav-ids', 'ids: ' + ids));
    const flows = (item.edges || []).filter((e) => String(e.id).startsWith('flow:'));
    if (flows.length) {
      article.append(el('p', 'bav-ids', flows.slice(0, 8).map((e) => e.id).join(' · ')));
    }
  }

  function show(n) {
    frame = n;
    pane.querySelectorAll('.bav-nav button').forEach((b) => {
      b.setAttribute('aria-current', b.getAttribute('data-frame') === String(n) ? 'true' : 'false');
    });
    if (data) drawFrame(data, n);
  }

  async function load() {
    const meta = pane.querySelector('.bav-meta');
    meta.textContent = 'Reading live atlas…';
    try {
      const res = await fetch('/api/inner-sky/body-voyage', { cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      data = await res.json();
      loaded = true;
      if (data.source === 'unread' || !(data.frames && data.frames.length)) {
        const detail = (data.unread && data.unread[0] && data.unread[0].detail) || 'live atlas';
        meta.textContent = 'UNREAD ' + detail;
        pane.querySelector('.bav-frame').replaceChildren(el('p', 'bav-warn', 'UNREAD ' + detail));
        return;
      }
      const holder = (data.focus && data.focus.holder) || data.holder_part || 'none';
      const organ = (data.focus && data.focus.organ) || data.holder_organ;
      meta.textContent = 'Live atlas ' + data.atlas_as_of + ' · holder ' + holder + (organ ? ' · ' + organ : '');
      show(frame);
    } catch (err) {
      meta.textContent = 'UNREAD ' + (err && err.message ? err.message : err);
      pane.querySelector('.bav-frame').replaceChildren(
        el('p', 'bav-warn', 'UNREAD live voyage: ' + (err && err.message ? err.message : err)),
      );
    }
  }

  pane.querySelectorAll('.bav-nav button').forEach((b) => {
    b.addEventListener('click', () => show(Number(b.getAttribute('data-frame'))));
  });

  window.OrionBodyVoyage = {
    showPane(on) {
      document.body.classList.toggle('voyage-on', on);
      pane.hidden = !on;
      document.getElementById('viewBody').setAttribute('aria-pressed', String(on));
      if (on && !loaded) load();
    },
  };
})();
