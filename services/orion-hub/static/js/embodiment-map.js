// The car's house map, for the embodiment panel: places as dots, routes as lines, the belief as a glow.
// Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md (parts 2, 3, 7 and 9).
// Reads GET /api/embodiment/map (scripts/body_map_routes.py). It only shows; nothing here acts.
// The car measures no distances, so where a dot is drawn means nothing. Only the lines do.
(function (root) {
  'use strict';
  const SVG = 'http://www.w3.org/2000/svg';
  const WIDTH = 640, HEIGHT = 420, MARGIN = 34;
  const TURNS = 160; // passes of the layout
  const WAY_WORDS = {left: 'turning left', right: 'turning right', straight: 'straight on', back: 'backing out'};

  function num(v) { return typeof v === 'number' && Number.isFinite(v); }
  function times(n, one, many) { return n + ' ' + (n === 1 ? one : many); }
  function pct(v) { return Math.round(v * 100) + '%'; }

  // A number from 0 to 1 that is always the same for the same words.
  function seedOf(text) {
    let h = 2166136261;
    const s = String(text);
    for (let i = 0; i < s.length; i += 1) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    h ^= h >>> 13; h = Math.imul(h, 1540483477); h ^= h >>> 15;
    return (h >>> 0) / 4294967296;
  }

  // The short number a place goes by on the map: by when it was first seen, so a new place gets the next one.
  function numberPlaces(places) {
    const out = {};
    places.slice().sort((a, b) => {
      const d = (Date.parse(a.first_seen_at) || 0) - (Date.parse(b.first_seen_at) || 0);
      return d || (a.place_id < b.place_id ? -1 : 1);
    }).forEach((p, i) => { out[p.place_id] = i + 1; });
    return out;
  }

  // One line for each pair of places and direction. A way worked out from the motors and one from the gyro are never
  // added up, so each kind has its own line. A step that ended where it began is no line: it is told in the words.
  function linesOf(routes, known) {
    const lines = {};
    (routes || []).forEach((r) => {
      if (r.from_place === r.to_place || !known[r.from_place] || !known[r.to_place]) return;
      const key = JSON.stringify([r.from_place, r.to_place, r.did_from]);
      const line = lines[key] || (lines[key] = {key, from: r.from_place, to: r.to_place, didFrom: r.did_from, tries: 0, troubles: 0});
      line.tries += r.tries || 0;
      line.troubles += r.troubles || 0;
    });
    return Object.keys(lines).sort().map((k) => lines[k]);
  }

  function lineWidth(tries) { return tries <= 1 ? 1.2 : Math.min(8, 1.5 + Math.log(tries) / Math.LN2 * 1.2); }
  function dotSize(visits, most) { return 6 + 14 * Math.sqrt(Math.max(0, visits || 0) / Math.max(1, most || 1)); }

  // Where to draw each dot. The same places and lines always give the same picture; dots already drawn start from where
  // they were, so a new place does not throw the others around.
  function layout(ids, lines, before) {
    const sorted = ids.slice().sort();
    const n = sorted.length;
    const at = {};
    sorted.forEach((id) => {
      const old = before && before[id];
      const angle = seedOf(id) * Math.PI * 2, far = 0.35 + 0.6 * seedOf(id + '~');
      at[id] = old ? {x: old.x, y: old.y}
        : {x: WIDTH / 2 + Math.cos(angle) * far * (WIDTH / 2 - MARGIN), y: HEIGHT / 2 + Math.sin(angle) * far * (HEIGHT / 2 - MARGIN)};
    });
    if (n === 1) { at[sorted[0]] = {x: WIDTH / 2, y: HEIGHT / 2}; return at; }
    const want = Math.sqrt((WIDTH - 2 * MARGIN) * (HEIGHT - 2 * MARGIN) / Math.max(1, n)) * 0.8;
    for (let turn = 0; turn < TURNS; turn += 1) {
      const heat = 24 * (1 - turn / TURNS) + 0.5;
      const push = {};
      sorted.forEach((id) => { push[id] = {x: (WIDTH / 2 - at[id].x) * 0.02, y: (HEIGHT / 2 - at[id].y) * 0.03}; });
      for (let i = 0; i < n; i += 1) {
        for (let j = i + 1; j < n; j += 1) {
          const a = sorted[i], b = sorted[j];
          let dx = at[a].x - at[b].x, dy = at[a].y - at[b].y;
          if (!dx && !dy) { dx = 0.5 + seedOf(a); dy = 0.5; }
          const d2 = Math.max(1, dx * dx + dy * dy), f = want * want / d2;
          push[a].x += dx * f; push[a].y += dy * f;
          push[b].x -= dx * f; push[b].y -= dy * f;
        }
      }
      lines.forEach((l) => {
        const dx = at[l.to].x - at[l.from].x, dy = at[l.to].y - at[l.from].y;
        const f = Math.sqrt(dx * dx + dy * dy) / want * 0.5;
        push[l.from].x += dx * f; push[l.from].y += dy * f;
        push[l.to].x -= dx * f; push[l.to].y -= dy * f;
      });
      sorted.forEach((id) => {
        const p = push[id], size = Math.sqrt(p.x * p.x + p.y * p.y) || 1, step = Math.min(size, heat) / size;
        at[id].x = Math.min(WIDTH - MARGIN, Math.max(MARGIN, at[id].x + p.x * step));
        at[id].y = Math.min(HEIGHT - MARGIN, Math.max(MARGIN, at[id].y + p.y * step));
      });
    }
    return at;
  }

  // What is said when the map or a part of it can not be drawn. null: nothing is wrong.
  function missingWords(part, what) {
    if (!part) return what + ' not read yet.';
    if (part.state === 'ok') return null;
    if (part.state === 'not_there_yet') return what + ' not there yet: the database does not have the table yet.';
    if (part.state === 'no_database') return what + ' missing: the Hub has no database.';
    return what + ' missing: the database could not be read' + (part.reason ? ' (' + part.reason + ')' : '') + '.';
  }

  function mapEnded(map) {
    const m = map && map.minutes;
    if (m && m.state === 'ended') return true;
    if (m && m.state === 'writing') return false;
    const said = map && map.where && map.where.map_state;
    return said === 'ended';
  }

  // How much driving the map may still write for.
  function minutesWords(map) {
    const m = (map && map.minutes) || {state: 'unknown'};
    const one = (v) => String(Math.round(v * 10) / 10);
    const used = num(m.used) ? one(m.used) + (num(m.allowed) ? ' of ' + one(m.allowed) : '') + ' minutes of driving used' : null;
    if (mapEnded(map)) {
      return {tone: 'warn', text: 'The map stopped learning' + (used ? ': ' + used : '') + '. It writes nothing more. What is stored is still shown, and Orion can still forget or refuse a place.'};
    }
    if (m.state !== 'writing') return {tone: 'off', text: 'Minutes of map driving: not known' + (m.reason ? ' (' + m.reason + ')' : '') + '.'};
    const end = Date.parse(m.ends_at);
    return {tone: 'good', text: 'Map driving: ' + (used || 'minutes used not known') + (num(m.left) ? ', ' + one(m.left) + ' left' : ', minutes left not known')
      + '.' + (Number.isFinite(end) ? ' It ends by ' + new Date(end).toLocaleDateString() + ' in any case.' : '')};
  }

  function placeName(id, numbers) { return numbers[id] ? 'place ' + numbers[id] : 'a place not drawn here'; }

  // Where the car thinks it is, in words.
  function whereWords(where, numbers, ageWords) {
    const gone = missingWords(where, 'Where the car thinks it is:');
    if (gone) return {tone: 'off', text: gone};
    const refused = where.last_look_refused ? 'The newest look was at a place Orion refused. Nothing of it is kept. ' : '';
    if (!where.look) return {tone: 'off', text: refused + (where.running ? 'No belief yet in this roam.' : 'The last roam stored no belief about where the car was.')};
    const look = where.look;
    const top = Object.keys(look.belief).sort((a, b) => look.belief[b] - look.belief[a]).slice(0, 3)
      .map((id) => placeName(id, numbers) + ' ' + pct(look.belief[id])).join(', ');
    const lead = where.running ? 'The car' : 'At the end of the last roam the car';
    const said = look.place_sure === true ? lead + (where.running ? ' knows' : ' knew') + ' where it is: ' + top
      : look.place_sure === false ? lead + (where.running ? ' is' : ' was') + ' NOT sure where it is. Likeliest: ' + top
      : lead + ' did not say if it was sure. Likeliest: ' + top;
    return {tone: look.place_sure === true && !refused ? 'good' : 'warn', text: refused + said + ' (' + ageWords(look.age_s) + ').'};
  }

  // Everything about one place that the lines do not show.
  function placeWords(place, routes, numbers, ageWords, nowMs) {
    const last = Date.parse(place.last_seen_at);
    const out = ['Place ' + numbers[place.place_id] + ': ' + (place.caption || 'no caption') + '. Seen ' + times(place.visits, 'time', 'times')
      + ', last ' + ageWords(Number.isFinite(last) ? Math.max(0, (nowMs - last) / 1000) : null) + '.'];
    (routes || []).filter((r) => r.from_place === place.place_id).forEach((r) => {
      out.push((WAY_WORDS[r.did] || r.did) + ' → ' + (r.to_place === place.place_id ? 'still here' : placeName(r.to_place, numbers))
        + ': ' + (r.tries === 1 ? 'seen once' : r.tries + ' tries') + (r.troubles ? ', trouble ' + times(r.troubles, 'time', 'times') : ', no trouble')
        + (num(r.seconds_p50) ? ', about ' + Math.round(r.seconds_p50) + ' s' : '')
        + (r.did_from === 'motors' ? '' : ' (way read from: ' + r.did_from + ')'));
    });
    if (out.length === 1) out.push('No way out of here has been learned yet.');
    return out;
  }

  const CSS = [
    '.emb-map svg{display:block;width:100%;height:auto;background:#030712;border:1px solid #1f2937;border-radius:8px}',
    '.emb-map .m-line{fill:none;stroke:#64748b;stroke-linecap:round}',
    '.emb-map .m-line[data-once="1"]{stroke-dasharray:3 5}',
    '.emb-map .m-line[data-trouble="1"]{stroke:#f87171}',
    '.emb-map .m-mark{fill:#fecaca;font-size:15px;font-weight:700;text-anchor:middle;stroke:#7f1d1d;stroke-width:3px;paint-order:stroke}',
    '.emb-map .m-dot{fill:#1d4ed8;stroke:#93c5fd;stroke-width:1.5}',
    '.emb-map .m-place[data-on="1"] .m-dot{stroke:#fff;stroke-width:3}',
    '.emb-map .m-hit{fill:transparent}',
    '.emb-map .m-place{cursor:pointer;touch-action:manipulation;-webkit-tap-highlight-color:transparent;outline:none}',
    '.emb-map .m-place:focus .m-dot{stroke:#fde68a;stroke-width:3}',
    '.emb-map .m-num{fill:#f8fafc;font-size:13px;font-weight:700;text-anchor:middle;pointer-events:none}',
    '.emb-map .m-ring{fill:none;stroke:#fbbf24;stroke-width:2;stroke-dasharray:4 4}',
    '.emb-map ul{margin:4px 0 0 16px;padding:0;list-style:disc;font-size:11px;color:#d1d5db}',
  ].join('\n');

  // The map inside one card. show(map, nowMs) draws an answer of GET /map, or {failed: why}.
  function create(doc, ageWords) {
    if (!doc.getElementById('embodimentMapStyle')) {
      const style = doc.createElement('style');
      style.id = 'embodimentMapStyle';
      style.textContent = CSS;
      doc.head.appendChild(style);
    }
    const s = (tag, attrs, text) => {
      const node = doc.createElementNS(SVG, tag);
      Object.keys(attrs || {}).forEach((k) => node.setAttribute(k, attrs[k]));
      if (text != null) node.textContent = text;
      return node;
    };
    const div = (cls, name) => {
      const node = doc.createElement('div');
      if (cls) node.className = cls;
      if (name) node.dataset.emb = name;
      return node;
    };
    const line = (name) => {
      const row = div('emb-fact', name), dot = doc.createElement('span'), words = doc.createElement('span');
      dot.className = 'emb-dot';
      row.append(dot, words);
      return {row, set: (w) => { row.dataset.tone = w.tone; words.textContent = w.text; }};
    };
    const box = div('emb-map', 'map');
    const minutes = line('map-minutes'), where = line('map-where');
    const picture = div('', 'map-picture'), notes = div('emb-muted', 'map-notes'), about = div('', 'map-about');
    box.append(minutes.row, where.row, picture, notes, about);
    let at = {}, drawnFor = null, picked = null, last = null, lastNow = 0;

    function drawPicture(map, numbers) {
      const places = map.places.places, known = numbers;
      const lines = linesOf(map.routes && map.routes.routes, known);
      const ids = places.map((p) => p.place_id);
      const shape = JSON.stringify([ids.slice().sort(), lines.map((l) => l.key)]);
      if (shape !== drawnFor) { at = layout(ids, lines, at); drawnFor = shape; }
      const most = Math.max.apply(null, places.map((p) => p.visits));
      const look = map.where && map.where.look;
      const svg = s('svg', {viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, role: 'group', 'aria-label': 'Map of ' + times(places.length, 'place', 'places') + ', not to scale'});
      const defs = s('defs');
      [['sure', '#34d399'], ['unsure', '#fbbf24']].forEach(([name, colour]) => {
        const glow = s('radialGradient', {id: 'embMapGlow-' + name});
        glow.append(s('stop', {offset: '0.25', 'stop-color': colour, 'stop-opacity': '0.95'}), s('stop', {offset: '1', 'stop-color': colour, 'stop-opacity': '0'}));
        defs.append(glow);
      });
      svg.append(defs);
      if (look) {
        const sure = look.place_sure === true;
        Object.keys(look.belief).filter((id) => at[id] && known[id]).forEach((id) => {
          const chance = look.belief[id];
          svg.append(s('circle', {class: 'm-glow', 'data-place': id, 'data-sure': sure ? '1' : '0', cx: at[id].x.toFixed(1), cy: at[id].y.toFixed(1),
            r: (22 + 34 * chance).toFixed(1), fill: 'url(#embMapGlow-' + (sure ? 'sure' : 'unsure') + ')',
            opacity: ((0.15 + 0.85 * chance) * (map.where.running ? 1 : 0.55)).toFixed(2)}));
          if (!sure) svg.append(s('circle', {class: 'm-ring', cx: at[id].x.toFixed(1), cy: at[id].y.toFixed(1), r: (22 + 20 * chance).toFixed(1), opacity: (0.3 + 0.7 * chance).toFixed(2)}));
        });
      }
      lines.forEach((l) => {
        // Bent to one side, so there and back are two lines. Gyro lines bend further than motor lines.
        const a = at[l.from], b = at[l.to], dx = b.x - a.x, dy = b.y - a.y, bend = l.didFrom === 'motors' ? 0.14 : 0.3;
        const cx = (a.x + b.x) / 2 - dy * bend, cy = (a.y + b.y) / 2 + dx * bend;
        const path = s('path', {class: 'm-line', d: 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) + 'Q' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ' ' + b.x.toFixed(1) + ' ' + b.y.toFixed(1),
          'stroke-width': lineWidth(l.tries).toFixed(1), 'data-once': l.tries <= 1 ? '1' : '0', 'data-trouble': l.troubles ? '1' : '0'});
        path.append(s('title', {}, 'From place ' + known[l.from] + ' to place ' + known[l.to] + ': ' + (l.tries === 1 ? 'seen once' : l.tries + ' tries') + (l.troubles ? ', trouble ' + times(l.troubles, 'time', 'times') : '')));
        svg.append(path);
        // Not by colour alone.
        if (l.troubles) svg.append(s('text', {class: 'm-mark', x: ((a.x + b.x) / 4 + cx / 2).toFixed(1), y: ((a.y + b.y) / 4 + cy / 2 + 5).toFixed(1)}, '!'));
      });
      places.forEach((p) => {
        const size = dotSize(p.visits, most), x = at[p.place_id].x.toFixed(1), y = at[p.place_id].y.toFixed(1);
        const g = s('g', {class: 'm-place', role: 'button', tabindex: '0', 'data-place': p.place_id, 'data-on': picked === p.place_id ? '1' : '0',
          'aria-label': 'Place ' + known[p.place_id] + ', seen ' + times(p.visits, 'time', 'times')});
        g.append(s('circle', {class: 'm-hit', cx: x, cy: y, r: Math.max(24, size)}), s('circle', {class: 'm-dot', cx: x, cy: y, r: size.toFixed(1)}),
          s('text', {class: 'm-num', x, y: (at[p.place_id].y + 4.5).toFixed(1)}, String(known[p.place_id])));
        const pick = () => { picked = picked === p.place_id ? null : p.place_id; draw(true); };
        g.addEventListener('click', pick);
        g.addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); pick(); } });
        svg.append(g);
      });
      // A redraw must not take the keyboard's place away.
      const held = doc.activeElement && picture.contains(doc.activeElement) ? doc.activeElement.getAttribute('data-place') : null;
      picture.textContent = '';
      picture.append(svg);
      if (held) Array.from(svg.querySelectorAll('.m-place')).forEach((g) => { if (g.getAttribute('data-place') === held && g.focus) g.focus(); });
    }

    let shown = null;
    function draw(force) {
      const map = last;
      if (!map) { minutes.set({tone: 'off', text: 'Not read yet.'}); where.row.hidden = true; return; }
      if (map.failed) {
        // An old map must not look like the present one.
        shown = null;
        minutes.set({tone: 'bad', text: 'The map could not be read: the Hub did not answer (' + map.failed + ').'});
        where.set({tone: 'off', text: ''});
        where.row.hidden = true;
        picture.textContent = notes.textContent = about.textContent = '';
        return;
      }
      const places = (map.places && map.places.places) || [];
      const numbers = numberPlaces(places);
      minutes.set(minutesWords(map));
      where.row.hidden = false;
      where.set(whereWords(map.where, numbers, ageWords));
      const say = [];
      const noPlaces = missingWords(map.places, 'Places:');
      if (noPlaces) say.push(noPlaces);
      else if (!places.length) say.push('The map is empty: the car remembers no place yet.');
      const noRoutes = missingWords(map.routes, 'Routes:');
      if (noRoutes) say.push(noRoutes);
      else if (places.length && !map.routes.routes.length) say.push('No route has been learned yet.');
      if (places.length) {
        say.push('Not to scale: the car measures no distances. A dot is a place, bigger when seen more. A line is a route, thicker when driven more; dotted: seen once; red with "!": trouble on the way. The glow is where the car thinks it is, yellow with a dotted ring when it is not sure. Tap a dot for its ways out. A try that ended with something at the car\'s nose led to no place, so it is not counted here. The count Orion is told has it, so that one can be higher.');
        if (num(map.places.count) && map.places.count > places.length) say.push('Only the ' + places.length + ' most seen of ' + map.places.count + ' places are drawn.');
      }
      const refused = map.refused;
      if (refused && refused.state === 'ok') { if (refused.n) say.push('Orion refused ' + times(refused.n, 'place', 'places') + '. The car keeps nothing of them.'); }
      else if (!noRoutes) say.push(missingWords(refused, 'Refused places:'));
      notes.textContent = say.join(' ');
      // The same map again: leave the picture alone, so a tap is never lost to a redraw.
      const same = JSON.stringify([map.places, map.routes, map.where && Object.assign({}, map.where, {look: map.where.look && Object.assign({}, map.where.look, {age_s: 0})})]);
      if (force || same !== shown) {
        shown = same;
        if (places.length) drawPicture(map, numbers); else picture.textContent = '';
      }
      about.textContent = '';
      const place = places.find((p) => p.place_id === picked);
      if (place) {
        const words = placeWords(place, map.routes && map.routes.routes, numbers, ageWords, lastNow);
        const head = div(), list = doc.createElement('ul');
        head.textContent = words[0];
        words.slice(1).forEach((w) => { const li = doc.createElement('li'); li.textContent = w; list.append(li); });
        about.append(head, list);
      } else picked = null;
    }
    draw();
    return {node: box, show: (map, nowMs) => { last = map; lastNow = nowMs; draw(); }};
  }

  const api = {create, layout, linesOf, lineWidth, dotSize, numberPlaces, seedOf, missingWords, minutesWords, whereWords, placeWords, mapEnded, WIDTH, HEIGHT};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.OrionHouseMap = api;
})(typeof window === 'undefined' ? globalThis : window);
