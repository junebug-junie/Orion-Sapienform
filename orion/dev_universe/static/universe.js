import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

const U = window.UniverseCore;
// Cursor galaxies and sessions get their own teal, so Cursor work is told apart from Claude work.
const CURSOR_COLORS = { galaxy: 0x2fc7b4, session: 0x7fe8da };
// Tangents (ideas a session parked instead of building) are amber, and so are their threads.
const COLORS = { prime: 0xffd27a, galaxy: 0x9fb4ff, session: 0xbfe0ff, worktree: 0x6fd6a8, pr: 0xc89bff, spec: 0x7fd3ff, issue: 0xff8f70, tangent: 0xffa53a };
const SIZES = { prime: 9, galaxy: 5.5, session: 1.6, worktree: 1.1, pr: 1.0, spec: 1.0, issue: 0.8, tangent: 1.1 };
// A sub-idea is small; a tangent three or more sessions parked is drawn this much larger.
const SUB_SIZE = 0.5, BIG_TANGENT_SCALE = 1.8;
const EDGE_COLORS = { prime: 0x2a3566, orbit: 0x3b4a80, shared: 0xffd27a, lineage: 0xbfe0ff, overlap: 0xff6b6b, tangent: 0xffa53a, subidea: 0x9a6420 };
const LAYERS = [
  ['worktree', 'Worktrees'], ['pr', 'PRs'], ['spec', 'Specs'], ['issue', 'Issues filed'], ['tangent', 'Tangents'], ['overlap', 'Overlap threads'], ['prime', 'Prime links'],
];

const state = { live: null, liveIdx: new Map(), lastAutoRefresh: 0, snap: null, model: null, mode: 0, modeTarget: 0, t: 0, layers: new Set(['worktree', 'pr', 'spec', 'issue', 'tangent', 'overlap']),
  match: null, selected: null, docked: [], fly: null };

// ---------- scene ----------
const stage = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.setSize(window.innerWidth, window.innerHeight);
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x04060d, 0.0016);
const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 5000);
camera.position.set(0, 160, 420);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

function glowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, 'rgba(255,255,255,1)'); grd.addColorStop(0.2, 'rgba(255,255,255,.8)');
  grd.addColorStop(0.5, 'rgba(255,255,255,.18)'); grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
const GLOW = glowTexture();

function textSprite(text, color) {
  const c = document.createElement('canvas'); const g = c.getContext('2d');
  const font = '500 30px system-ui, sans-serif'; g.font = font;
  const w = Math.min(900, Math.ceil(g.measureText(text).width) + 20); c.width = w; c.height = 44;
  g.font = font; g.fillStyle = color; g.textBaseline = 'middle'; g.fillText(text, 10, 22);
  const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.85 }));
  s.userData.w = w / 9; s.userData.h = 44 / 9;
  s.scale.set(s.userData.w, s.userData.h, 1);
  return s;
}

// Background stars: decoration only, fixed seed so it never flickers between loads.
(function stars() {
  const n = 2500, pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const a = U.hash32('star' + i) / 4294967296, b = U.hash32('star-b' + i) / 4294967296, r = 1200 + 800 * (U.hash32('star-r' + i) / 4294967296);
    const phi = Math.acos(2 * b - 1);
    pos.set([r * Math.sin(phi) * Math.cos(2 * Math.PI * a), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(2 * Math.PI * a)], i * 3);
  }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({ color: 0x55608a, size: 1.4, sizeAttenuation: false })));
})();

const world = new THREE.Group(); scene.add(world);
let objects = new Map();   // node id -> { node, sprite, core, label }
let edgeLines = null, edgeList = [];
const pickables = [];

function disposeWorld() {
  world.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) { if (o.material.map && o.material.map !== GLOW) o.material.map.dispose(); o.material.dispose(); }
  });
  world.clear();
}

function build() {
  disposeWorld(); objects = new Map(); pickables.length = 0;
  const model = state.model;
  for (const n of model.nodes) {
    const isCursor = n.data && n.data.source === 'cursor' && CURSOR_COLORS[n.kind];
    const color = new THREE.Color(isCursor ? CURSOR_COLORS[n.kind] : (COLORS[n.kind] || 0xffffff));
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    const size = n.kind === 'tangent' ? (n.sub ? SUB_SIZE : SIZES.tangent * (n.big ? BIG_TANGENT_SCALE : 1)) : (SIZES[n.kind] || 1);
    sprite.scale.setScalar(size * 4);
    const core = new THREE.Mesh(new THREE.SphereGeometry(size * 0.45, 12, 10), new THREE.MeshBasicMaterial({ color }));
    core.userData.id = n.id; pickables.push(core);
    world.add(sprite); world.add(core);
    let label = null;
    if (n.kind === 'galaxy' || n.kind === 'prime') {
      const cursorGalaxy = n.kind === 'galaxy' && n.data.source === 'cursor';
      label = textSprite(n.kind === 'prime' ? 'Claude Prime (not running yet)' : (cursorGalaxy ? 'Cursor · ' : '') + n.label, n.kind === 'prime' ? '#ffd27a' : cursorGalaxy ? '#7fe8da' : '#c9d4ff');
      world.add(label);
    }
    objects.set(n.id, { node: n, sprite, core, label, size });
  }
  edgeList = model.edges.filter((e) => objects.has(e.a) && objects.has(e.b));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(edgeList.length * 6), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(edgeList.length * 6), 3));
  edgeLines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
  world.add(edgeLines);
  buildLayerButtons();
}

function visible(n) {
  if (['worktree', 'pr', 'spec', 'issue', 'tangent'].includes(n.kind)) return state.layers.has(n.kind);
  return true;
}
function edgeVisible(e) {
  if (e.kind === 'overlap') return state.layers.has('overlap');
  if (e.kind === 'prime') return state.layers.has('prime');
  const a = objects.get(e.a).node, b = objects.get(e.b).node;
  return visible(a) && visible(b);
}

const tmp = new THREE.Vector3();
function frame(dt) {
  state.t += dt;
  state.mode += (state.modeTarget - state.mode) * Math.min(1, dt * 3);
  const m = state.mode;
  const match = state.match && state.match.tokens.length ? state.match.matched : null;
  for (const o of objects.values()) {
    const p = U.positionAt(o.node, state.t, m, state.model.byId);
    o.sprite.position.set(p[0], p[1], p[2]); o.core.position.copy(o.sprite.position);
    const vis = visible(o.node);
    o.sprite.visible = o.core.visible = vis;
    let glow = 1, dim = 1;
    if (match) { if (match.has(o.node.id)) glow = 2.2; else dim = 0.18; }
    if (state.selected === o.node.id) glow = Math.max(glow, o.node.kind === 'galaxy' ? 1.5 : 2.6);
    if (state.docked.includes(o.node.id)) glow = Math.max(glow, 1.8);
    if (o.node.kind === 'session' && state.liveIdx.has(o.node.data.id)) glow *= 1.35 + 0.35 * Math.sin(state.t * 3);
    o.sprite.scale.setScalar(o.size * 4 * glow);
    o.sprite.material.opacity = dim; o.core.material.opacity = dim; o.core.material.transparent = dim < 1;
    if (o.label) {
      o.label.position.set(p[0], p[1] + o.size * 2.4, p[2]);
      const dist = camera.position.distanceTo(o.sprite.position);
      // Keep labels near a constant screen size: shrink when close, grow a little when far.
      const k = Math.min(1.4, Math.max(0.12, dist / 220));
      o.label.scale.set(o.label.userData.w * k, o.label.userData.h * k, 1);
      o.label.visible = vis && (o.node.kind === 'prime' || dist < 320 || (match && match.has(o.node.id)));
      o.label.material.opacity = dim * 0.85;
    }
  }
  if (edgeLines) {
    const pos = edgeLines.geometry.attributes.position.array, col = edgeLines.geometry.attributes.color.array;
    edgeList.forEach((e, i) => {
      const a = objects.get(e.a).sprite.position, b = objects.get(e.b).sprite.position;
      pos.set([a.x, a.y, a.z, b.x, b.y, b.z], i * 6);
      let c = new THREE.Color(EDGE_COLORS[e.kind] || 0x334466);
      let k = edgeVisible(e) ? 1 : 0;
      if (match && k) k = match.has(e.a) || match.has(e.b) ? 1.4 : 0.12;
      if (e.kind === 'overlap' && k) k *= 0.5 + (e.score || 0) * 3;
      c.multiplyScalar(k);
      col.set([c.r, c.g, c.b, c.r, c.g, c.b], i * 6);
    });
    edgeLines.geometry.attributes.position.needsUpdate = true; edgeLines.geometry.attributes.color.needsUpdate = true;
  }
  flyStep(dt); keyStep(dt);
  controls.enableRotate = m < 0.5;
  controls.update();
  renderer.render(scene, camera);
}

// ---------- flying ----------
function flyTo(id) {
  const o = objects.get(id); if (!o) return;
  const target = o.sprite.position.clone();
  const dist = o.node.kind === 'galaxy' ? 70 : o.node.kind === 'prime' ? 160 : 30;
  const dir = camera.position.clone().sub(controls.target).normalize();
  if (state.modeTarget === 1) dir.set(0, 1, 0.001).normalize();
  state.fly = { from: camera.position.clone(), fromT: controls.target.clone(), to: target.clone().add(dir.multiplyScalar(dist)), toT: target, k: 0, id };
}
function flyStep(dt) {
  if (!state.fly) return;
  const f = state.fly; f.k = Math.min(1, f.k + dt * 1.2);
  const e = f.k < 0.5 ? 2 * f.k * f.k : 1 - Math.pow(-2 * f.k + 2, 2) / 2;
  // Follow a moving body: re-read its current position every frame.
  const o = objects.get(f.id); if (o) { const off = f.to.clone().sub(f.toT); f.toT = o.sprite.position.clone(); f.to = f.toT.clone().add(off); }
  camera.position.lerpVectors(f.from, f.to, e); controls.target.lerpVectors(f.fromT, f.toT, e);
  if (f.k >= 1) state.fly = null;
}
const keys = new Set();
window.addEventListener('keydown', (ev) => { if (ev.target.tagName !== 'INPUT') keys.add(ev.key.toLowerCase()); if (ev.key === 'Escape') select(null); });
window.addEventListener('keyup', (ev) => keys.delete(ev.key.toLowerCase()));
window.addEventListener('blur', () => keys.clear());
function keyStep(dt) {
  if (!keys.size) return;
  const speed = (keys.has('shift') ? 260 : 90) * dt;
  const fwd = new THREE.Vector3(); camera.getWorldDirection(fwd);
  const right = new THREE.Vector3().crossVectors(fwd, camera.up).normalize();
  const mv = new THREE.Vector3();
  if (keys.has('w')) mv.add(fwd); if (keys.has('s')) mv.sub(fwd);
  if (keys.has('d')) mv.add(right); if (keys.has('a')) mv.sub(right);
  if (keys.has('e')) mv.y += 1; if (keys.has('q')) mv.y -= 1;
  if (!mv.lengthSq()) return;
  mv.normalize().multiplyScalar(speed);
  camera.position.add(mv); controls.target.add(mv);
}

// ---------- picking ----------
const ray = new THREE.Raycaster(); const mouse = new THREE.Vector2();
const tip = document.getElementById('tip');
function pick(ev) {
  mouse.set((ev.clientX / window.innerWidth) * 2 - 1, -(ev.clientY / window.innerHeight) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  ray.params.Points = { threshold: 2 };
  const hits = ray.intersectObjects(pickables.filter((p) => p.visible), false);
  return hits.length ? hits[0].object.userData.id : null;
}
renderer.domElement.addEventListener('pointermove', (ev) => {
  const id = pick(ev);
  if (!id) { tip.style.display = 'none'; renderer.domElement.style.cursor = ''; return; }
  const n = objects.get(id).node;
  tip.textContent = kindName(n.kind) + ': ' + (n.kind === 'pr' || n.kind === 'issue' ? '#' + n.data.number + ' ' : '') + (n.label || '');
  tip.style.left = ev.clientX + 14 + 'px'; tip.style.top = ev.clientY + 10 + 'px'; tip.style.display = 'block';
  renderer.domElement.style.cursor = 'pointer';
});
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; });
renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 5) return;
  const id = pick(ev); if (id) { select(id); flyTo(id); }
});

// ---------- panels ----------
// POSIX shell quoting, as sessions_table.shell_command does.
const shq = (v) => (/^[\w@%+=:,.\/-]+$/.test(v) ? v : "'" + String(v).replace(/'/g, "'\"'\"'") + "'");
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function kindName(k) { return { prime: 'Prime', galaxy: 'Galaxy', session: 'Session', worktree: 'Worktree', pr: 'PR', spec: 'Spec', issue: 'Issue', tangent: 'Tangent' }[k] || k; }
function linkList(ids) {
  return '<ul>' + ids.map((id) => { const o = objects.get(id); if (!o) return ''; const n = o.node;
    return '<li><a href="#" data-go="' + esc(id) + '">' + esc(kindName(n.kind) + (n.data.number ? ' #' + n.data.number : '') + ': ' + (n.label || id)) + '</a>' + (n.data.state ? ' <span class="k">' + esc(n.data.state) + '</span>' : '') + '</li>'; }).join('') + '</ul>';
}
function liveBlock(sessionId) {
  const s = state.liveIdx.get(sessionId);
  if (!state.live) return '<p class="k">Live state unknown (not loaded yet).</p>';
  if (state.live.status !== 'ok') return '<p class="k">Live state unavailable: ' + esc(state.live.error) + '</p>';
  if (!s) return '<p class="k">Not running now.</p>';
  let h = '<p><span style="color:#6fd6a8">● Live</span> · ' + esc(s.status || '?') + ' · ' + esc(s.name || '') + (s.open ? ' · <code>' + esc(s.open.tmux) + '</code>' : '') + '</p>';
  if (s.open) {
    if (state.live.paired) h += '<p><button id="openBtn" data-open="' + esc(s.open.tmux) + '">Open this session</button>' + (s.open.attached ? ' <span class="k">also open in ' + s.open.attached + ' other window(s)</span>' : '') + '</p>';
    else h += '<p class="k">This browser is not paired yet, so it cannot open sessions. Open the pairing link once.</p>';
  } else if (s.why_not) {
    h += '<p class="k">' + esc(s.why_not) + '</p>';
  }
  return h;
}

function select(id) {
  state.selected = id;
  const panel = document.getElementById('panel');
  if (!id) { panel.style.display = 'none'; return; }
  const n = objects.get(id).node, d = n.data || {}, now = Date.now();
  const touching = state.model.edges.filter((e) => e.a === id || e.b === id).map((e) => (e.a === id ? e.b : e.a));
  let h = '<h2>' + esc(kindName(n.kind)) + ': ' + esc(n.kind === 'pr' || n.kind === 'issue' ? '#' + d.number + ' ' + (d.title || '(title not fetched)') : n.label) + '</h2>';
  if (n.kind === 'prime') {
    const r = d.repo || {};
    h += '<p>' + esc(d.note) + '</p><p class="k">Repo state the map fetched from GitHub ' + esc(r.fetched_at ? U.ago(r.fetched_at, now) : '(time unknown)') + '. It is not Prime\'s work.</p><p><span class="k">Open issues</span> ' + esc(r.open_issues ?? 'unknown') + ' · <span class="k">need Juniper</span> ' + esc(r.needs_juniper ?? 'unknown') + ' · <span class="k">open PRs</span> ' + esc(r.open_prs ?? 'unknown') + '</p>';
  } else if (n.kind === 'galaxy') {
    h += '<p><span class="k">Last active</span> ' + esc(U.ago(d.last_at, now)) + ' · <span class="k">sessions</span> ' + d.sessions.length + '</p>';
    h += '<p class="k">Sessions in this lineage (oldest first)</p>' + linkList(d.sessions.map((s) => 'session:' + s));
    const orbiting = state.model.nodes.filter((b) => b.galaxy === id && b.kind !== 'session');
    for (const kind of U.KINDS) {
      const list = orbiting.filter((b) => b.kind === kind);
      if (list.length) h += '<p class="k">' + esc(kindName(kind)) + 's (' + list.length + ')</p>' + linkList(list.map((b) => b.id));
    }
  } else if (n.kind === 'session') {
    h += '<p><span class="k">Source</span> ' + (d.source === 'cursor' ? '<span style="color:#7fe8da">Cursor</span>' : 'Claude Code') + (d.title_source ? ' · <span class="k">title from ' + esc(String(d.title_source).replace('_', ' ')) + '</span>' : '') + ' · <a href="/sessions?focus=' + encodeURIComponent(d.id) + '">in the sessions table</a></p>';
    h += d.source === 'cursor' ? '<p class="k">Cursor sessions are not in Claude Code\'s live list. The sessions table shows them running when they were resumed into tmux.</p>' : liveBlock(d.id);
    if (d.transcript_missing) h += '<p class="k">Just started: no transcript yet (Claude writes it at the first message).</p>';
    else h += '<p><span class="k">First prompt</span><br>' + esc(d.title) + '</p>';
    if (d.last_prompt && d.last_prompt !== d.title) h += '<p><span class="k">Last prompt</span><br>' + esc(d.last_prompt) + '</p>';
    h += '<p><span class="k">Active</span> ' + esc(U.ago(d.first_at, now)) + ' → ' + esc(U.ago(d.last_at, now)) + ' · ' + d.human_turns + ' prompts · ' + esc(d.model || '?') + (d.cost_estimate_usd != null ? ' · <span title="Claude Code\'s own list-price estimate for this session\'s tokens. Not a bill.">est. $' + esc(String(d.cost_estimate_usd)) + ((d.derived_from || []).length ? ', includes the session it continues' : '') + ' (not a bill)</span>' : '') + '</p>';
    if (d.handoff_refused) h += '<p><span class="k">Handoff refused</span><br>' + esc(d.handoff_refused) + '</p><p><span class="k">Stop the stuck successor</span> (this also turns the handoff note back on)<br><code>scripts/universe handoff stop --session ' + esc(d.id) + '</code></p>';
    if (d.files_total > (d.files || []).length) h += '<p class="k">Showing ' + d.files.length + ' of ' + d.files_total + ' edited files</p>';
    h += '<p><span class="k">Main workstream</span> ' + esc(d.workstream) + '<br><span class="k">Resume</span> <code>' + (d.cwd ? 'cd ' + esc(shq(d.cwd)) + ' && ' : '') + (d.source === 'cursor' ? 'cursor-agent' : 'claude') + ' --resume ' + esc(d.id) + '</code>' + (d.transcript_path ? '<br><span class="k">Transcript</span> <code>' + esc(d.transcript_path) + '</code>' : '') + '</p>';
    if (Object.keys(d.peers_in || {}).length) h += '<p><span class="k">Messages from other sessions</span> ' + esc(Object.entries(d.peers_in).map(([k, v]) => k + ' ×' + v).join(', ')) + '</p>';
    if (d.files && d.files.length) h += '<details><summary class="k">Files edited (' + d.files.length + ')</summary><ul>' + d.files.map((f) => '<li><code>' + esc(f) + '</code></li>').join('') + '</ul></details>';
  } else if (n.kind === 'tangent') {
    const info = U.tangentInfo(state.model, id);
    h += '<p class="k">An idea a session had and parked instead of building. It stays on the map until someone resolves it.</p>';
    if (info.parent) h += '<p><span class="k">Sub-idea of</span></p>' + linkList([info.parent]);
    h += '<p><span class="k">Parked by ' + info.parkedBy.length + ' session' + (info.parkedBy.length === 1 ? '' : 's') + (info.parkedBy.length > 1 ? ' (they agree)' : '') + '</span></p><ul>' +
      info.parkedBy.map((p) => '<li>' + (p.label ? '<a href="#" data-go="' + esc('session:' + p.session) + '">' + esc(p.label) + '</a>' : '<code>' + esc(p.session) + '</code> <span class="k">(outside the window)</span>') + '</li>').join('') + '</ul>';
    if (info.subs.length) h += '<p><span class="k">Sub-ideas (' + info.subs.length + ')</span></p>' + linkList(info.subs);
    if (info.sources.length) h += '<p><span class="k">Where it came up</span></p><ul>' + info.sources.map((s) => '<li><code>transcript:' + esc(s) + '</code></li>').join('') + '</ul>';
    h += '<p><span class="k">How it leaves the map</span><br>Only by a resolve, from a worktree root: the PR that built it, the issue that now holds it, or a reason to drop it.</p><p><code>' + esc(info.resolve) + '</code></p>' +
      '<p class="k">Prime can resolve with --built or --filed. --killed needs a session or Juniper. Sub-ideas still open stay on the map when their parent is resolved.</p>';
  } else {
    const url = U.safeUrl(d.url);
    if (url) h += '<p><a href="' + esc(url) + '" target="_blank" rel="noopener">Open on GitHub</a></p>';
    if (d.path) h += '<p><code>' + esc(d.path) + '</code></p>';
    if (d.branch) h += '<p><span class="k">Branch</span> ' + esc(d.branch) + '</p>';
    if (d.labels && d.labels.length) h += '<p><span class="k">Labels</span> ' + esc(d.labels.join(', ')) + '</p>';
    if (n.kind === 'issue') h += '<p class="k">Filed by the session(s) below: a parked finding.</p>';
  }
  const overl = state.model.edges.filter((e) => e.kind === 'overlap' && (e.a === id || e.b === id));
  if (overl.length) h += '<p class="k">Overlaps with other galaxies (same files edited). ' + esc(U.baselineText(state.snap && state.snap.overlap_baseline)) + '</p><ul>' + overl.map((e) => { const other = e.a === id ? e.b : e.a; return '<li><a href="#" data-go="' + esc(other) + '">' + esc(objects.get(other).node.label) + '</a> <span class="k">' + esc(U.overlapLabel(e)) + ' · ' + esc((e.files || []).slice(0, 4).join(', ')) + '</span></li>'; }).join('') + '</ul>';
  if (touching.length && n.kind !== 'galaxy') h += '<p class="k">Linked</p>' + linkList([...new Set(touching)].filter((t) => t !== 'prime').slice(0, 60));
  h += '<p><button id="dockBtn">' + (state.docked.includes(id) ? 'Undock' : 'Dock') + '</button></p>';
  panel.innerHTML = h; panel.style.display = 'block';
  const ob = document.getElementById('openBtn');
  if (ob) ob.onclick = () => window.open('/term?s=' + encodeURIComponent(ob.getAttribute('data-open')), '_blank', 'noopener');
  document.getElementById('dockBtn').onclick = () => { toggleDock(id); select(id); };
}
document.addEventListener('click', (ev) => {
  const a = ev.target.closest('[data-go]'); if (!a) return;
  ev.preventDefault(); const id = a.getAttribute('data-go'); select(id); flyTo(id);
});

function toggleDock(id) {
  const i = state.docked.indexOf(id);
  if (i >= 0) state.docked.splice(i, 1); else state.docked.push(id);
  renderDock();
}
function renderDock() {
  const dock = document.getElementById('dock');
  if (!state.docked.length) { dock.innerHTML = '<span class="hint">Docked context: click a node, then "Dock". Nothing docked yet.</span>'; return; }
  dock.innerHTML = '<span class="hint">Docked:</span>' + state.docked.map((id) => '<span class="chip"><a href="#" data-go="' + esc(id) + '">' + esc(kindName(objects.get(id).node.kind) + ': ' + (objects.get(id).node.label || id).slice(0, 40)) + '</a><b data-undock="' + esc(id) + '">×</b></span>').join('') +
    '<button id="copyBundle">Copy context for Claude</button><button id="clearDock">Clear</button>';
  dock.querySelectorAll('[data-undock]').forEach((b) => (b.onclick = () => toggleDock(b.getAttribute('data-undock'))));
  document.getElementById('clearDock').onclick = () => { state.docked = []; renderDock(); };
  document.getElementById('copyBundle').onclick = async (ev) => {
    const text = U.contextBundle(state.model, state.docked);
    try { await navigator.clipboard.writeText(text); ev.target.textContent = 'Copied'; }
    catch { window.prompt('Copy this:', text); }
  };
}

// ---------- search ----------
const q = document.getElementById('q'), results = document.getElementById('results');
q.addEventListener('input', () => runSearch(q.value));
function runSearch(text) {
  state.match = U.search(state.model, text, state.live);
  if (!state.match.tokens.length) { results.style.display = 'none'; return; }
  const gal = [...state.match.perGalaxy.entries()].sort((a, b) => b[1] - a[1]);
  let h = '<div class="k">' + state.match.matched.size + ' matches in ' + gal.length + ' galaxies</div>';
  if (state.match.overlaps.length) h += '<div style="color:var(--accent);margin:6px 0 2px">Shared between galaxies (overlap):</div>' + state.match.overlaps.slice(0, 12).map((o) => '<div class="row" data-go="' + esc(o.id) + '">' + esc(kindName(objects.get(o.id).node.kind) + ': ' + objects.get(o.id).node.label) + ' <span class="k">· ' + o.galaxies.length + ' galaxies</span></div>').join('');
  h += '<div class="k" style="margin-top:6px">Galaxies</div>' + gal.slice(0, 30).map(([g, c]) => '<div class="row" data-go="' + esc(g) + '">' + esc(objects.get(g).node.label) + ' <span class="k">· ' + c + '</span></div>').join('');
  results.innerHTML = h; results.style.display = 'block';
}

// ---------- chrome ----------
function buildLayerButtons() {
  const el = document.getElementById('layers'); el.innerHTML = '';
  for (const [k, name] of LAYERS) {
    const b = document.createElement('button'); b.textContent = name; b.className = state.layers.has(k) ? 'on' : '';
    const sw = k === 'overlap' ? EDGE_COLORS.overlap : k === 'prime' ? EDGE_COLORS.prime : COLORS[k];
    b.innerHTML = '<span class="sw" style="background:#' + sw.toString(16).padStart(6, '0') + '"></span>' + name;
    b.onclick = () => { state.layers.has(k) ? state.layers.delete(k) : state.layers.add(k); buildLayerButtons(); };
    el.appendChild(b);
  }
}
function setMode(m) {
  state.modeTarget = m;
  document.getElementById('viewSky').className = m === 0 ? 'on' : '';
  document.getElementById('viewBoard').className = m === 1 ? 'on' : '';
  state.fly = { from: camera.position.clone(), fromT: controls.target.clone(), to: m === 1 ? new THREE.Vector3(0, 540, 1) : new THREE.Vector3(0, 160, 420), toT: new THREE.Vector3(0, 0, 0), k: 0, id: null };
}
document.getElementById('viewSky').onclick = () => setMode(0);
document.getElementById('viewBoard').onclick = () => setMode(1);
document.getElementById('refresh').onclick = () => load(true);

async function load(refresh) {
  const status = document.getElementById('status');
  status.textContent = refresh ? 'rebuilding…' : 'loading…';
  let snap;
  try {
    const r = await fetch('/snapshot.json' + (refresh ? '?refresh=1' : ''));
    if (!r.ok) throw new Error('HTTP ' + r.status + ': ' + (await r.text()).slice(0, 200));
    snap = await r.json();
  } catch (err) { status.textContent = 'No snapshot: ' + err.message; return; }
  state.snap = snap; state.model = U.layout(snap, Date.now());
  window.__universe = { snap, model: state.model, state };
  state.docked = U.pruneDocked(state.model, state.docked);
  const keep = state.selected && state.model.byId.has(state.selected) ? state.selected : null;
  build(); if (q.value) runSearch(q.value); select(keep); renderDock();
  const src = snap.sources || {}, tr = src.transcripts || {}, gh = src.github || {}, cl = src.coordination_log || {};
  status.innerHTML = '<span id="liveCount" style="color:#6fd6a8"></span> · ' + esc(snap.sessions.length + ' sessions · ' + snap.galaxies.length + ' galaxies · built ' + U.ago(snap.built_at, Date.now()) + ' · last ' + snap.window_days + ' d') +
    '<br>' + esc('transcripts ' + (tr.files ?? '?') + ' (' + (tr.bad_lines ?? 0) + ' bad lines) · GitHub ' + gh.status + (gh.error ? ': ' + gh.error : '') +
      ' · coordination log ' + (cl.status || 'not read') + (cl.status === 'ok' ? ' (' + cl.events + ' events, ' + cl.bad_lines + ' bad lines)' : ''));
}

async function pollLive() {
  try {
    const r = await fetch('/live.json');
    state.live = await r.json();
  } catch (err) { state.live = { status: 'unavailable', error: String(err), sessions: [] }; }
  state.liveIdx = new Map((state.live.sessions || []).map((s) => [s.session_id, s]));
  // The server rebuilt the snapshot (a session started or ended): load it, without forcing another rebuild.
  const built = state.live.snapshot_built_at;
  if (built && state.snapBuiltAt && built !== state.snapBuiltAt && state.model) { state.snapBuiltAt = built; load(false); }
  else if (built) state.snapBuiltAt = built;
  // Search also reads live names (cc-main-9f40): redo it when they change.
  const sig = (state.live.sessions || []).map((s) => s.session_id + (s.open ? s.open.tmux : '') + (s.name || '')).sort().join('|');
  if (sig !== state.liveSig) { state.liveSig = sig; if (state.model && q.value) runSearch(q.value); }
  if (state.model) {
    const m = U.mergeLive(state.model, state.live);
    // A session the map has never seen just started: rebuild once, at most every 30 s.
    if (m.unknown.length && Date.now() - state.lastAutoRefresh > 30000) { state.lastAutoRefresh = Date.now(); load(true); }
    else if (state.selected && state.selected.startsWith('session:') && !document.getElementById('panel').matches(':hover')) select(state.selected);
  }
  const n = (state.live.sessions || []).filter((s) => s.kind === 'interactive').length;
  const el = document.getElementById('liveCount'); if (el) el.textContent = n + ' live';
}
setInterval(pollLive, 5000); pollLive();

let last = performance.now();
function loop(now) { const dt = Math.min(0.1, (now - last) / 1000); last = now; if (state.model) frame(dt); else renderer.render(scene, camera); requestAnimationFrame(loop); }
window.addEventListener('resize', () => { camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); renderer.setSize(window.innerWidth, window.innerHeight); });
load(false); requestAnimationFrame(loop);
