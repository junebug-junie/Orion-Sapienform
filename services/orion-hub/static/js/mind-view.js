// Mind view renderer (static/mind.html). Data: /api/mind-view/* (scripts/mind_view_routes.py), read-only.
// The boxes, arrows and words are drawn from the map the server sends. One light is one stored row. A box flashes only
// when a row arrives, and a comet moves only along the stored steps of one real exchange. Logic: mind-core.js.
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/+esm';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js/+esm';
import { EffectComposer } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/EffectComposer.js/+esm';
import { RenderPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/RenderPass.js/+esm';
import { UnrealBloomPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/UnrealBloomPass.js/+esm';
import { OutputPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/OutputPass.js/+esm';

const core = window.OrionMindCore, COLORS = window.OrionInnerSkyCore.ORGAN_COLORS;
const $ = (id) => document.getElementById(id);
const el = (tag, cls, ...kids) => { const n = document.createElement(tag); if (cls) n.className = cls; for (const k of kids) if (k != null) n.append(k); return n; };
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const isPhone = () => innerWidth < 900;
const framed = window.parent !== window;
const nice = (s) => String(s).replace(/_/g, ' ');
const hhmm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const when = (t) => (Date.now() / 1000 - t > 72000 ? new Date(t * 1000).toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' ' : '') + hhmm(t);
const STATE_MS = 15000, LIVE_MS = 20000;
const BLUE = '#5f9dff', AMBER = '#ffa62b', CORAL = '#ff7f6e', SEV = { red: '#ff3b4e', amber: '#ffa62b' };
const LANE = { chat: '#7cf0ff', background: '#ffe9a8' };
// Turn steps in the scrubber: one hue, so the turn reads as one thing. Parts get the colours below by their order in the map.
const PART_HUES = ['#7cf0ff', '#ffe9a8', '#ffa62b', '#ff7f6e', '#ff9ee5', '#9be564', '#c9d3ff', '#fff1c4', '#6f80c8', '#ff8a5c', '#a0ffea', '#7a8cff', '#ffd166', '#b48cff', '#5cf2c4', '#d9c49a', '#f2a65a', '#ff7ac6', '#3fa9ff'];

async function get(path) {
  const res = await fetch('/api/mind-view/' + path);
  if (res.ok) return res.json();
  let why = ''; try { const j = await res.json(); why = typeof j.detail === 'string' ? j.detail : ''; } catch (_e) { /* no body */ }
  const err = new Error(why || 'HTTP ' + res.status); err.status = res.status; throw err;
}
const problems = new Map();
function problem(key, msg) { if (msg) problems.set(key, msg); else problems.delete(key); $('problems').hidden = !problems.size; $('problems').textContent = [...problems.values()].join(' · '); }

// ---------------------------------------------------------------- scene
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x05060d);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 400);
const TARGET = new THREE.Vector3(0, 2.0, 0.4), WIDE = 21, TALL = 18.4; // what must fit: every box and its label
camera.position.set(4, 5, 34);
const controls = new OrbitControls(camera, canvas);
controls.target.copy(TARGET); controls.enableDamping = !REDUCED; controls.enablePan = false;
controls.minPolarAngle = 0.75; controls.maxPolarAngle = 1.95; controls.minAzimuthAngle = -1.1; controls.maxAzimuthAngle = 1.1;
controls.minDistance = 9; controls.maxDistance = 120;
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.34, 0.4, 0.12); composer.addPass(bloom); composer.addPass(new OutputPass());
const uScale = { value: 1 };
let awakeUntil = 0; // the scene is drawn only while something changes
const wake = (sec = 0.6) => { awakeUntil = Math.max(awakeUntil, performance.now() / 1000 + sec); };
controls.addEventListener('change', () => wake());

class Points { // additive round lights: position, colour, size, alpha
  constructor(n) {
    const g = new THREE.BufferGeometry(); this.n = n; this.g = g;
    for (const [k, w] of [['position', 3], ['aColor', 3], ['size', 1], ['alpha', 1]]) g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(n * w), w));
    this.uDim = { value: 1 };
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({
      uniforms: { uScale, uDim: this.uDim }, transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
      vertexShader: 'attribute float size; attribute float alpha; attribute vec3 aColor; uniform float uScale; varying vec3 vC; varying float vA; void main(){ vC=aColor; vA=alpha; vec4 mv=modelViewMatrix*vec4(position,1.0); gl_PointSize=max(1.5,size*uScale/-mv.z); gl_Position=projectionMatrix*mv; }',
      fragmentShader: 'uniform float uDim; varying vec3 vC; varying float vA; void main(){ float d=length(gl_PointCoord-0.5); float a=smoothstep(0.5,0.0,d); a*=a*vA*uDim; gl_FragColor=vec4(vC*a,a); }',
    }));
    this.points.frustumCulled = false;
  }
  set(i, x, y, z, c, size, alpha) { const a = this.g.attributes; a.position.setXYZ(i, x, y, z); a.aColor.setXYZ(i, c.r, c.g, c.b); a.size.setX(i, size); a.alpha.setX(i, alpha); }
  flush() { for (const k of ['position', 'aColor', 'size', 'alpha']) this.g.attributes[k].needsUpdate = true; }
  drop() { this.points.removeFromParent(); this.g.dispose(); this.points.material.dispose(); }
}

// ---------------------------------------------------------------- the map: boxes and arrows
let map = null, state = null, stateHours = 12;
const boxes = new Map(); // part or step id -> box
const partOf = new Map(), hue = new Map();
const joinLines = [];
function addBox(id, spec) {
  const [w, h, d] = spec.size, group = new THREE.Group(); group.position.set(...spec.pos);
  const color = new THREE.Color(spec.color), geo = new THREE.BoxGeometry(w, h, d);
  const fill = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.09, depthWrite: false }));
  fill.userData.id = id;
  const mat = spec.dashed ? new THREE.LineDashedMaterial({ color, transparent: true, dashSize: 0.22, gapSize: 0.16 }) : new THREE.LineBasicMaterial({ color, transparent: true });
  const edge = new THREE.LineSegments(new THREE.EdgesGeometry(geo), mat); if (spec.dashed) edge.computeLineDistances();
  group.add(fill, edge); scene.add(group);
  const label = el('div', 'label' + (spec.step ? ' step' : '')); document.body.append(label);
  const b = { id, ...spec, group, fill, edge, label, at: new THREE.Vector3(...spec.pos), lights: null, placed: [], flash: 0, pulse: 0, dim: 1, want: 1 };
  boxes.set(id, b); return b;
}
function anchor(a, b) { // the two facing sides
  const dx = b.at.x - a.at.x, dy = b.at.y - a.at.y, flat = Math.abs(dx) - (a.size[0] + b.size[0]) / 2 > Math.abs(dy) - (a.size[1] + b.size[1]) / 2;
  const side = (o, s) => (flat ? new THREE.Vector3(o.at.x + s * Math.sign(dx) * o.size[0] / 2, o.at.y, o.at.z) : new THREE.Vector3(Math.max(o.at.x - o.size[0] / 2 + 0.2, Math.min(o.at.x + o.size[0] / 2 - 0.2, (a.size[0] > b.size[0] ? b : a).at.x)), o.at.y + s * Math.sign(dy) * o.size[1] / 2, o.at.z));
  return [side(a, 1), side(b, -1)];
}
function build() {
  map.parts.forEach((p, i) => {
    hue.set(p.id, PART_HUES[i % PART_HUES.length]);
    if (p.steps.length) { // the steps stand where the part is. The part's own rows get a rail above them.
      const n = p.steps.length, w = p.size[0] / n;
      p.steps.forEach((s, k) => {
        addBox(s.id, { part: p, step: s, title: (k + 1) + ' ' + s.title, pos: [p.pos[0] - p.size[0] / 2 + (k + 0.5) * w, p.pos[1], p.pos[2]], size: [w - 0.16, p.size[1] + 0.15, p.size[2]], color: s.unseen ? '#6b7399' : BLUE, dashed: !!s.unseen });
        partOf.set(s.id, p.id);
      });
      addBox(p.id, { part: p, title: p.title, pos: [p.pos[0], p.pos[1] + p.size[1] / 2 + 0.62, p.pos[2]], size: [p.size[0] - 0.16, 0.42, p.size[2]], color: BLUE, rail: true });
    } else addBox(p.id, { part: p, title: p.title, pos: p.pos, size: p.size, color: p.proposal ? CORAL : BLUE, dashed: !!p.proposal });
    partOf.set(p.id, p.id);
  });
  for (const j of map.joins) {
    const a = boxes.get(j.from), b = boxes.get(j.to); if (!a || !b) continue;
    const [p, q] = anchor(a, b), mid = p.clone().add(q).multiplyScalar(0.5); mid.z += 0.5 + p.distanceTo(q) * 0.1;
    const geo = new THREE.BufferGeometry().setFromPoints(new THREE.QuadraticBezierCurve3(p, mid, q).getPoints(28));
    const line = new THREE.Line(geo, new THREE.LineDashedMaterial({ transparent: true })); line.computeLineDistances();
    scene.add(line); joinLines.push({ ...j, line });
  }
  drawJoins();
  for (const p of map.parts) $('fPart').append(new Option(p.title, p.id));
  for (const b of boxes.values()) relabel(b);
}

const seenOf = (j) => (state && state.joins ? state.joins[j.from + '>' + j.to] || { n: null } : null);
const sayJoin = (j) => core.joinState(j, seenOf(j), state ? state.as_of : 0);
function drawJoins() { // solid only while a stored row of the last 28 days shows it
  for (const j of joinLines) { const m = j.line.material, s = sayJoin(j); j.solid = s.solid; m.color.set(s.solid ? '#6f9ee8' : s.built ? '#8790b8' : CORAL); m.dashSize = 0.2; m.gapSize = j.solid ? 0 : 0.2; }
}

// ---------------------------------------------------------------- rows as lights
const C = (hex) => new THREE.Color(hex);
const feedColor = (f) => COLORS[f.organ] || (f.organ ? '#9aa3c7' : '#a9c6ff');
const feedsOf = (p) => p.feeds.map((f) => ({ ...f, ...(state && state.feeds[f.key]) }));
const holdsAll = (p) => p.feeds.some((f) => f.table === 'temporal_self_event' && !f.kind); // the now: every sky row
function lanesOf(p) {
  if (!holdsAll(p)) return p.feeds.map((f) => ({ key: f.key, color: feedColor(f), times: state.feeds[f.key].lights }));
  return map.parts.flatMap((o) => o.feeds.filter((f) => f.kind).map((f) => ({ key: f.key, color: feedColor(f), times: state.feeds[f.key].lights }))).filter((l) => l.times.length);
}
const newestDrawn = new Map(); // feed -> the arrival we already drew
function lightUp() {
  const now = state.as_of, span = state.hours * 3600;
  for (const p of map.parts) {
    const b = boxes.get(p.id); if (!p.feeds.length) continue;
    const lanes = lanesOf(p), placed = core.placeLights(lanes, b.size, now, span);
    if (b.lights && b.lights.n < placed.length) { b.lights.drop(); b.lights = null; }
    if (!b.lights) { b.lights = new Points(Math.max(64, Math.ceil(placed.length * 1.4))); b.group.add(b.lights.points); }
    // A crowded box gets smaller, fainter lights, so 2,000 rows read as many and not as one white block.
    const crowd = Math.min(1, Math.sqrt(26 * b.size[0] * b.size[1] / Math.max(1, placed.length))), size = 0.13 + 0.12 * crowd, tint = lanes.map((l) => C(l.color));
    let fresh = 0;
    const seen = lanes.map((l) => newestDrawn.get(p.id + '|' + l.key));
    placed.forEach((q, i) => {
      const isNew = seen[q.lane] !== undefined && q.t > seen[q.lane]; if (isNew) fresh++;
      q.key = lanes[q.lane].key; b.lights.set(i, q.x, q.y, q.z, tint[q.lane], isNew ? size * 2 : size, isNew ? 1 : (0.55 + 0.45 * (1 - (now - q.t) / span)) * (0.5 + 0.5 * crowd));
    });
    for (let i = placed.length; i < b.lights.n; i++) b.lights.set(i, 0, 0, 0, tint[0] || C(BLUE), 0, 0);
    lanes.forEach((l) => newestDrawn.set(p.id + '|' + l.key, l.times.length ? l.times[l.times.length - 1] : 0));
    b.lights.flush(); b.placed = placed;
    if (fresh) { b.flash = 1; wake(2.5); }
    const shadow = state.in_shadow.includes(p.id);
    if (!p.proposal) { b.fill.material.color.set(shadow ? AMBER : BLUE); b.edge.material.color.set(shadow ? AMBER : BLUE); }
    relabel(b);
  }
  drawJoins(); problem('store', core.storeFault(map.parts.flatMap(feedsOf)));
  const n = core.tally(Object.values(state.feeds));
  $('sum').replaceChildren(...n.filter(([s]) => s !== 'retired').flatMap(([s, k], i) => { const t = el('span', null, (i ? ' · ' : '') + k + ' ' + core.STATUS[s].word); if (s === 'writer_not_seen') t.style.color = core.STATUS[s].color; return [t]; }));
  $('sum').title = 'Feeds: kinds of row, counted by whether their newest row is as recent as usual.';
  wake();
}
function relabel(b) {
  const played = replay && replay.lit ? replay.lit[b.id] : null, kids = [el('b', null, b.title)];
  if (played) kids.push(el('small', null, played + (played === 1 ? ' step' : ' steps')));
  else if (!b.step && !replay) {
    if (b.part.proposal) kids.push(el('small', null, 'proposal'));
    else if (state) {
      const s = el('small'); core.boxTally(feedsOf(b.part)).forEach(([k, n], i) => { const t = el('span', null, (i ? ', ' : '') + n + ' ' + core.STATUS[k].word); if (k === 'writer_not_seen') t.style.color = core.STATUS[k].color; s.append(t); });
      const last = core.lastRow(feedsOf(b.part), state.as_of); if (last) s.append(' · ' + last); kids.push(s);
    }
  }
  b.label.replaceChildren(...kids);
}
let stateBusy = false, factsShown = ''; // which slow facts the open panel was drawn with
async function pollState() {
  if (stateBusy || !shown || document.hidden) return; stateBusy = true;
  try { state = await get('state?hours=' + stateHours); problem('state', state.bus_error ? 'A silent writer cannot be told from a quiet one now: ' + state.bus_error + '.' : null); problem('usual', state.baselines_error ? 'What is usual could not be read (' + state.baselines_error + '). It is tried again each minute.' : null); lightUp(); if (open && open.kind === 'parts') openParts();
    const facts = [state.baselines_as_of, !!state.joins].join(); if (facts !== factsShown && open && open.kind === 'part') openPart(open.id); factsShown = facts; }
  catch (e) { problem('state', 'The lights could not be read: ' + e.message); }
  finally { stateBusy = false; }
}

// ---------------------------------------------------------------- comets: one exchange each, along its stored steps
const TRAIL = 64, HOP = 22;
class Comet {
  constructor(data, lane, main) {
    this.data = data; this.beats = data.beats; this.plan = core.schedule(this.beats); this.clock = 0; this.color = C(LANE[lane] || LANE.background); this.main = main;
    this.pts = new Points(TRAIL); scene.add(this.pts.points); this.hops = new Map(); this.beat = -1;
    if (main) this.drawPath();
  }
  hop(a, b) {
    const key = a + '>' + b; let c = this.hops.get(key);
    if (!c) { const p = boxes.get(a).at.clone(), q = boxes.get(b).at.clone(); p.z += 0.9; q.z += 0.9; const m = p.clone().add(q).multiplyScalar(0.5); m.z += 0.8 + p.distanceTo(q) * 0.16; c = new THREE.QuadraticBezierCurve3(p, m, q); this.hops.set(key, c); }
    return c;
  }
  drawPath() { // the whole path, revealed as it is played
    const pos = []; this.shownTo = [];
    this.beats.forEach((b, i) => { const n = this.beats[i + 1]; if (b.target && n && n.target) { const q = this.hop(b.target, n.target).getPoints(HOP); for (let k = 0; k < HOP; k++) pos.push(...q[k].toArray(), ...q[k + 1].toArray()); } this.shownTo.push(pos.length / 3); });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    this.path = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: this.color, transparent: true, opacity: 0.32, depthTest: false, blending: THREE.AdditiveBlending })); this.path.frustumCulled = false; scene.add(this.path);
  }
  place(clock, out) {
    const w = core.whereAt(this.beats, this.plan, clock); if (!w || !w.from) return null;
    if (w.to && w.to !== w.from) this.hop(w.from, w.to).getPoint(w.u, out); else { out.copy(boxes.get(w.from).at); out.z += 0.9; }
    return w;
  }
  draw() {
    const p = new THREE.Vector3(); let head = null;
    for (let k = 0; k < TRAIL; k++) { // the trail is where the comet was, so it is also right after a jump
      const w = this.clock - k * 0.009 >= 0 ? this.place(this.clock - k * 0.009, p) : null; if (!k) head = w;
      const f = 1 - k / TRAIL, c = head && head.hole === 'cut' ? C('#ff5d73') : head && head.hole ? C('#8f98c0') : this.color;
      if (w) this.pts.set(k, p.x, p.y, p.z, k ? c : C('#ffffff'), k ? 0.7 * f + 0.12 : (this.main ? 1.25 : 0.95), k ? 0.7 * f * f : 1); else this.pts.set(k, 0, 0, 0, c, 0, 0);
    }
    this.pts.flush();
    if (head && head.i !== this.beat) { this.beat = head.i; const t = this.beats[head.i].target; if (t) boxes.get(t).pulse = 1; }
    if (this.path && head) { const from = head.i ? this.shownTo[head.i - 1] : 0; this.path.geometry.setDrawRange(0, from + 2 * Math.round((this.shownTo[head.i] - from) / 2 * head.u)); }
    return head;
  }
  get done() { return this.clock >= this.plan.total; }
  drop() { this.pts.drop(); if (this.path) { this.path.removeFromParent(); this.path.geometry.dispose(); this.path.material.dispose(); } }
}

// ---------------------------------------------------------------- replay
let replay = null, replaySeq = 0; const SPEEDS = [1, 3, 0.4]; let speed = 0;
const titleOf = (t) => { const b = boxes.get(t); return b ? b.title : t; };
const pathHue = (t) => (partOf.get(t) !== t ? LANE.chat : hue.get(t));
async function startReplay(id, hint) {
  const seq = ++replaySeq; stopReplay(); openRight('Reading the path…', []); open = { kind: 'nopath' }; setHash('replay/' + encodeURIComponent(id));
  if (isPhone()) toggleLeft(false);
  let d; try { d = await get('replay/' + encodeURIComponent(id)); } catch (e) {
    if (seq === replaySeq) openRight('No such exchange', [el('p', null, e.status === 404 ? 'No stored row and no stored path has this id.' : 'The path could not be read: ' + e.message), el('p', 'mono muted', id)]); return;
  }
  if (seq !== replaySeq) return;
  if (!d.beats.some((b) => b.target)) { openRight(d.label || (d.events[0] && d.events[0].label) || 'This exchange', noPath(d)); open = { kind: 'nopath' }; return; }
  const lane = hint || (d.chat || d.events.some((e) => e.kind === 'chat_turn') ? 'chat' : 'background');
  replay = { id: d.correlation_id, d, comet: new Comet(d, lane, true), playing: !REDUCED, lit: {}, lane, beat: -1 };
  for (const c of ambient) c.drop(); ambient.length = 0;
  $('bar').hidden = false; document.body.classList.add('replaying'); $('ticker').hidden = true;
  const total = replay.comet.plan.total, at = replay.comet.plan.at;
  $('segs').replaceChildren(...d.beats.map((b, i) => { const s = el('i', b.hole || ''); s.style.left = at[i] / total * 100 + '%'; s.style.width = ((at[i + 1] ?? total) - at[i]) / total * 100 + '%'; if (b.target) s.style.background = pathHue(b.target); s.title = b.hole ? core.holeText(b) : titleOf(b.target); return s; }));
  replayPanel(); setPlaying(replay.playing); layout(); refreshBoxes(); onBeat(0); wake(1);
}
function noPath(d) {
  const out = [el('div', 'flag amber', 'This cannot be followed. ' + (d.why_no_path || 'None of its stored steps lights a part.'))];
  if (d.counts) out.push(el('p', 'muted', core.countText(d.counts)));
  if ((d.near || []).length) out.push(el('h3', null, 'Near in time, not on a path'), rowsList(d.near.map((n) => ({ ...n, feed: n.kind }))));
  if (d.events.length > 1) out.push(el('h3', null, 'Rows with this id'), rowsList(d.events.map((e) => ({ t: e.t, feed: e.kind, label: e.label }))));
  return out;
}
function stopReplay() { if (!replay) return; replay.comet.drop(); replay = null; $('bar').hidden = true; document.body.classList.remove('replaying'); for (const b of boxes.values()) relabel(b); refreshBoxes(); layout(); wake(1); }
function endReplay() { replaySeq++; stopReplay(); closeRight(); }
function setPlaying(on) { if (!replay) return; if (on && replay.comet.done) replay.comet.clock = 0; replay.playing = on; $('play').textContent = on ? 'Pause' : 'Play'; wake(1); }
function seek(clock) { if (!replay) return; replay.comet.clock = Math.max(0, Math.min(replay.comet.plan.total, clock)); wake(1); }
function onBeat(i) {
  const { d, comet } = replay, b = d.beats[i]; if (!b) return; const before = replay.lit;
  replay.beat = i; replay.lit = core.litSoFar(d.beats, i);
  for (const k of new Set([...Object.keys(before), ...Object.keys(replay.lit)])) if (before[k] !== replay.lit[k]) relabel(boxes.get(k));
  $('barText').textContent = b.hole ? core.holeText(b) : titleOf(b.target) + (b.n > 1 ? ', ' + b.n + ' steps' : '') + ' · ' + nice(b.service);
  $('barTime').textContent = core.span(b.t) + ' of ' + core.span(d.ended - d.began) + ' · ' + hhmm(d.began + b.t);
  [...$('segs').children].forEach((s, k) => s.classList.toggle('done', k <= i));
  $('pos').setAttribute('aria-valuetext', $('barText').textContent);
  const rows = $('rBody').querySelectorAll('[data-beat]'); rows.forEach((r) => r.classList.toggle('on', +r.dataset.beat === i));
  const on = rows[i]; if (on && replay.playing && $('beats') && $('beats').open) { const box = $('beats').querySelector('ul'), a = on.getBoundingClientRect(), c = box.getBoundingClientRect(); if (a.top < c.top || a.bottom > c.bottom) box.scrollTop += a.top - c.top - c.height / 2; }
  refreshBoxes(); void comet;
}
function replayPanel() {
  const d = replay.d, out = [];
  out.push(el('p', 'mono muted', replay.id), el('p', null, (replay.lane === 'chat' ? 'A chat turn' : 'Background work') + ' at ' + when(d.began) + ', over ' + core.span(d.ended - d.began) + '.'));
  if (d.runs.length) out.push(el('p', 'muted', 'The answer was worked out under ' + (d.runs.length > 1 ? d.runs.length + ' other ids' : 'another id') + '. Its stored steps, rows and cost are included.'), el('p', 'mono muted', d.runs.join(' ')));
  if (d.runs_short.length) out.push(el('div', 'flag red', 'The path of ' + (d.runs.length > 1 ? d.runs_short.length + ' of these ids' : 'that id') + ' is not stored to its end. It is still coming if the turn ended minutes ago. If not, it is lost, and this replay is not whole.'));
  if (d.older_cut) out.push(el('div', 'flag red', 'This path is too long to show whole. Its oldest part is left out.'));
  if (d.counts.missing) out.push(el('div', 'flag red', d.counts.missing + ' steps of this path happened and were not stored. The red bands show where.'));
  out.push(el('p', 'muted', core.countText(d.counts) + ' ' + core.DARK));
  if (d.chat) { out.push(el('h3', null, 'The words')); if (d.chat.prompt) out.push(el('div', 'words', d.chat.prompt)); if (d.chat.response) out.push(el('div', 'words', d.chat.response)); }
  const w = d.work, free = core.costText(w);
  if (!free) {
    out.push(el('h3', null, 'What it cost')); const t = el('table'), tr = (c, ...x) => el('tr', null, ...x.map((v) => el(c, null, v)));
    t.append(tr('th', 'asked by', 'tokens', 'GPU s'), ...Object.entries(w.by).sort((a, b) => b[1].tokens - a[1].tokens || b[1].gpu_sec - a[1].gpu_sec).map(([k, v]) => tr('td', nice(k), Math.round(v.tokens).toLocaleString(), v.gpu_sec.toFixed(1))), tr('td', 'all', w.tokens == null ? 'not read' : Math.round(w.tokens).toLocaleString(), w.gpu_sec == null ? 'not read' : w.gpu_sec.toFixed(1)));
    out.push(t); if (w.partial) out.push(el('p', 'muted', 'Part of this path is not read yet, so these totals can still grow.'));
  } else out.push(el('p', 'muted', free));
  if (d.events.length) out.push(el('h3', null, 'Rows it left'), rowsList(d.events.map((e) => ({ t: e.t, feed: e.kind, label: e.label, ref: e.ref, sky: true }))));
  const det = el('details'); det.id = 'beats'; det.open = !isPhone();
  det.append(el('summary', null, 'Every stop, in ' + d.order_note));
  const ul = el('ul'); d.beats.forEach((b, i) => {
    const r = el('button', 'row ' + (b.hole || '')); r.type = 'button'; r.dataset.beat = i;
    if (b.hole) r.append(core.holeText(b)); else { const dot = el('span', 'dot'); dot.style.background = pathHue(b.target); r.append(dot, titleOf(b.target) + (b.n > 1 ? ' ×' + b.n : ''), el('small', null, '+' + core.span(b.t) + ' · ' + b.service + ' · ' + b.channels.join(', '))); }
    r.addEventListener('click', () => { setPlaying(false); seek(replay.comet.plan.at[i] + 0.001); }); ul.append(el('li', null, r));
  }); det.append(ul); out.push(det);
  if (d.unmapped.length) out.push(el('h3', null, 'Not on the map'), el('ul', 'mono', ...d.unmapped.map((u) => el('li', null, u.what + ' ×' + u.n))));
  openRight((d.events.find((e) => e.kind === 'chat_turn') || d.events[0] || { label: 'One exchange' }).label, out); open = { kind: 'replay' };
}

// ---------------------------------------------------------------- live: follow each new exchange as it is stored
const ambient = [], playedLive = new Set(); let live = false, liveFrom = null, tickerId = null, liveBusy = false;
async function pollLive() {
  if (!live || replay || liveBusy || !shown || document.hidden) return; liveBusy = true;
  try {
    const d = await get('exchanges?hours=1&limit=30'), ready = d.exchanges.filter(core.canPlay);
    if (liveFrom === null) { ready.slice(1).forEach((e) => playedLive.add(e.corr)); liveFrom = d.as_of; } // begin with the newest one only
    const next = ready.filter((e) => !playedLive.has(e.corr)).slice(0, 4);
    for (const e of next.reverse()) {
      playedLive.add(e.corr); const r = await get('replay/' + encodeURIComponent(e.corr));
      if (!live || replay) break; if (!r.beats.some((b) => b.target)) continue;
      ambient.push(new Comet(r, e.lane, false)); tickerId = e.corr;
      $('ticker').hidden = false; $('ticker').textContent = when(e.t) + ' · ' + e.label; $('ticker').title = 'Follow this one'; layout(); wake(1);
    }
    problem('live', null);
  } catch (e) { problem('live', 'New exchanges could not be read: ' + e.message); }
  finally { liveBusy = false; }
}
function setLive(on) { live = on; $('btnLive').setAttribute('aria-pressed', String(on)); if (on) pollLive(); else { liveFrom = null; for (const c of ambient) c.drop(); ambient.length = 0; $('ticker').hidden = true; layout(); wake(1); } }

// ---------------------------------------------------------------- panels
let open = null;
function openRight(title, kids) { $('rTitle').textContent = title; $('rBody').replaceChildren(...kids); $('right').hidden = false; $('rBody').scrollTop = 0; $('btnKey').setAttribute('aria-pressed', 'false'); if (isPhone() && !$('left').hidden) toggleLeft(false); layout(); }
function closeRight() { replaySeq++; $('right').hidden = true; open = null; $('btnKey').setAttribute('aria-pressed', 'false'); setHash(''); refreshBoxes(); layout(); }
function rowsList(rows) {
  return el('ul', null, ...rows.map((r) => {
    const can = r.corr || (r.ref && r.sky && framed), b = el(can ? 'button' : 'div', 'row', String(r.label || nice(r.feed)), el('small', null, when(r.t) + ' · ' + nice(r.feed) + (r.corr ? ' · follow' : can ? ' · open in the sky' : '')));
    if (r.severity && SEV[r.severity]) b.style.boxShadow = 'inset 3px 0 0 ' + SEV[r.severity];
    if (can) { b.type = 'button'; b.addEventListener('click', () => (r.corr ? startReplay(r.corr) : toParent({ type: 'orion-mind:explain', ref: r.ref, title: r.label }))); }
    return el('li', null, b);
  }));
}
function joinsOf(ids) {
  const out = [], line = (j, other, dir) => { const b = el('button', null, titleOf(other)); b.type = 'button'; b.addEventListener('click', () => openPart(other)); return el('span', 'join' + (sayJoin(j).solid ? '' : ' nb'), dir + ' ', b, ' ' + j.what, el('small', null, sayJoin(j).says)); };
  const ins = map.joins.filter((j) => ids.has(j.to)), outs = map.joins.filter((j) => ids.has(j.from));
  if (ins.length) out.push(el('h3', null, 'Receives'), ...ins.map((j) => line(j, j.from, 'from')));
  if (outs.length) out.push(el('h3', null, 'Sends'), ...outs.map((j) => line(j, j.to, 'to')));
  return out;
}
let partSeq = 0;
async function openPart(id) {
  const b = boxes.get(id); if (!b) return; const seq = ++partSeq, p = b.part, out = [];
  replaySeq++; stopReplay(); // also stops one that is still being read
  setHash('part/' + id);
  if (b.step) {
    out.push(el('p', 'ask', b.step.ask)); if (b.step.unseen) out.push(el('div', 'flag amber', b.step.unseen));
    out.push(el('p', 'muted', 'One step of a turn. Its own steps on the bus are stored per exchange, so it lights only when you follow one.'));
    const go = el('button', null, 'Follow the newest chat turn'); go.type = 'button'; go.addEventListener('click', followChat); out.push(go, ...joinsOf(new Set([id])));
    openRight(b.title, out); open = { kind: 'part', id }; refreshBoxes(); return;
  }
  out.push(el('p', 'ask', p.ask), el('p', null, p.holds)); if (p.note) out.push(el('p', 'muted', p.note));
  if (p.proposal) out.push(el('div', 'flag coral', 'A proposal. No row is stored for it yet, so it has no light. Design: ' + p.proposal));
  if (state && state.in_shadow.includes(id)) out.push(el('div', 'flag amber', 'In shadow: no declared reader, and none of its rows was cited in 28 days.'));
  if (holdsAll(p) && framed) { const s = el('button', null, 'Open as Inner Sky'); s.type = 'button'; s.addEventListener('click', () => toParent({ type: 'orion-mind:sky' })); out.push(s); }
  if (p.steps.length) { const go = el('button', null, 'Follow the newest chat turn'); go.type = 'button'; go.addEventListener('click', followChat); out.push(go); }
  if (state && p.feeds.length) {
    out.push(el('h3', null, 'What its lights are, last ' + state.hours + ' h'));
    for (const f of feedsOf(p)) out.push(feedLine(f, holdsAll(p) ? boxes.get(id).placed.length : f.lights.length));
    const writers = new Map(feedsOf(p).filter((f) => f.writer).map((f) => [f.writer, f.writer_last]));
    out.push(el('p', 'muted', 'Stored by ' + [...writers].map(([w, t]) => w + (t ? ', on the bus ' + core.ago(state.as_of - t) + ' ago' : ', not seen on the bus')).join('; ') + '. That shows the service is up, not that each loop in it runs, and nothing about the organ whose rows it stores.'));
    const cites = {}; for (const f of feedsOf(p)) for (const [o, n] of Object.entries(f.cites_28d)) cites[o] = (cites[o] || 0) + n;
    const used = Object.entries(cites).sort((a, c) => c[1] - a[1]), direct = [...new Set(p.feeds.flatMap((f) => f.readers.filter((r) => r !== f.writer)))];
    const shownRows = feedsOf(p).filter((f) => f.prime_shown_28d), listed = feedsOf(p).filter((f) => f.prime_lists && !f.prime_shown_28d && !f.retired);
    out.push(el('h3', null, 'Who uses it'));
    if (used.length) out.push(el('p', null, 'Cited in 28 days by ' + used.map(([o, n]) => nice(o) + ' ' + n).join(', ') + '.'));
    if (shownRows.length) out.push(el('p', null, "Shown to Prime's catch-up in 28 days, by Prime's own act rows: " + shownRows.map((f) => nice(f.key) + ' at least ' + f.prime_shown_28d.n + ' times, last ' + core.ago(state.as_of - f.prime_shown_28d.last) + ' ago').join('; ') + '. Shown is not the same as used.' + core.notesText(state.prime_notes)));
    if (listed.length && state.baselines_as_of) out.push(el('p', 'muted', 'The code lists ' + listed.map((f) => (f.prime_lists === 'some rows' ? 'some rows of ' : '') + nice(f.key)).join(', ') + " for Prime's catch-up (orion/temporal_self/catchup.py, as built into this Hub). No act of Prime in 28 days says that one was shown." + core.notesText(state.prime_notes)));
    if (direct.length) out.push(el('p', null, 'Declared to read its tables: ' + direct.join(', ') + '. Rows cannot confirm it.'));
    if (!used.length && !shownRows.length && !direct.length) out.push(el('p', 'muted', holdsAll(p) ? 'Every organ that reads the now. Their cites are counted at the part each row came from.' : 'No cite in 28 days and no declared reader. That cannot prove that nothing reads it.'));
  }
  out.push(...joinsOf(new Set([id])));
  const spot = el('div'); if (p.feeds.length) out.push(el('h3', null, 'Newest rows'), spot);
  openRight(p.title, out); open = { kind: 'part', id }; refreshBoxes();
  if (!p.feeds.length) return;
  spot.append(el('p', 'muted', 'Reading…'));
  try { const d = await get('part/' + encodeURIComponent(id)); if (seq === partSeq) spot.replaceChildren(...(d.failed.length ? [el('p', 'muted', 'Could not be read: ' + d.failed.map(nice).join(', ') + ".")] : []), ...(d.rows.length ? [rowsList(d.rows)] : d.failed.length ? [] : [el('p', 'muted', 'No row was ever stored.')])); }
  catch (e) { if (seq === partSeq) spot.replaceChildren(el('p', 'muted', 'The rows could not be read: ' + e.message)); }
}
function feedLine(f, n) {
  const s = core.STATUS[f.status], now = state.as_of, dot = el('span', 'dot'); dot.style.background = feedColor(f);
  const word = el('span', null, ' ' + s.word); word.style.color = s.color;
  const bits = [...(f.organ ? ['from ' + nice(f.organ)] : []), n.toLocaleString() + (n === 1 ? ' light' : ' lights')];
  if (f.last_happened) bits.push('last happened ' + core.ago(now - f.last_happened) + ' ago'); if (f.last_arrived) bits.push('last arrived ' + core.ago(now - f.last_arrived) + ' ago');
  if (f.status === 'rare') bits.push(f.rows_28d + ' rows in 28 days');
  if (f.window_sec && f.rows_28d >= 30) bits.push('usual: within ' + core.ago(f.window_sec));
  const box = el('div', 'feed', dot, el('b', null, nice(f.key)), word, el('small', null, bits.join(' · ')));
  if (f.status !== 'running') box.append(el('small', null, f.retired ? s.says + ' Since ' + f.retired + '.' : core.why(f, now, map.parts.flatMap((q) => q.feeds).filter((q) => q.writer === f.writer).length)));
  return box;
}
function openParts() {
  const key = (color, dash, text) => { const i = el('i'); i.style.borderColor = color; i.style.background = color + '22'; if (dash) i.style.borderStyle = 'dashed'; return el('p', null, i, text); };
  const k = el('div', null, key(BLUE, 0, 'A part that has rows.'), key(AMBER, 0, 'In shadow: no declared reader, and none of its rows was cited in 28 days.'), key(CORAL, 1, 'A proposal, or a join that is not built or that no stored row shows.'), key('#8790b8', 1, 'A join that is built, and no row of 28 days shows it.'), el('p', 'muted', 'Each light is one stored row. Left is ' + stateHours + ' h ago, right is now, and each kind of row keeps its own line. A box flashes when a row arrives. A label counts kinds of row, not rows. Rare kinds are named in the panel. Quiet does not mean calm.')); k.id = 'key';
  const nb = el('button', null, 'Joins no row shows'); nb.type = 'button'; nb.setAttribute('aria-pressed', String(showUnbuilt)); nb.addEventListener('click', () => { showUnbuilt = !showUnbuilt; nb.setAttribute('aria-pressed', String(showUnbuilt)); refreshBoxes(); });
  const ex = Object.entries(map.exempt_parts), top = $('rBody').scrollTop, again = open && open.kind === 'parts';
  const list = el('ul', null, ...map.parts.map((p) => { const b = el('button', 'row', p.title, el('small', null, p.proposal ? 'proposal' : state ? core.tally(feedsOf(p)).map(([s, n]) => n + ' ' + core.STATUS[s].word).join(', ') : '')); b.type = 'button'; b.addEventListener('click', () => openPart(p.id)); return el('li', null, b); }));
  openRight('The parts', [k, nb, el('h3', null, 'Open one'), list, ...(ex.length ? [el('h3', null, 'Organs in no part'), ...ex.map(([o, why]) => el('p', null, nice(o) + ': ' + why))] : [])]);
  open = { kind: 'parts' }; $('btnKey').setAttribute('aria-pressed', 'true'); if (again) $('rBody').scrollTop = top; refreshBoxes();
}
async function followChat() { try { const d = await get('exchanges?lane=chat&hours=168&limit=5'), e = d.exchanges.find((x) => x.steps); if (e) startReplay(e.corr, 'chat'); else { openRight('No chat turn', [el('p', null, d.cut ? core.listNote(d, 0, when) : 'No chat turn of the last 7 days has a stored path.')]); open = { kind: 'nopath' }; } } catch (e) { problem('list', 'Exchanges could not be read: ' + e.message); } }

// the exchange list
let trouble = false, listSeq = 0, showDark = false;
function toggleLeft(on) { if ($('left').hidden === !on) return; $('left').hidden = !on; $('btnList').setAttribute('aria-pressed', String(on)); if (on && isPhone() && !$('right').hidden) { if (replay) $('right').hidden = true; else closeRight(); } if (on) loadList(); layout(); }
async function loadList() {
  const seq = ++listSeq, q = new URLSearchParams({ lane: $('fLane').value, hours: $('fHours').value, limit: '200', trouble: String(trouble) }); if ($('fPart').value) q.set('part', $('fPart').value);
  try {
    const d = await get('exchanges?' + q); if (seq !== listSeq) return; problem('list', null);
    const can = d.exchanges.filter((e) => e.steps), dark = d.exchanges.length - can.length;
    $('dark').hidden = !dark; $('dark').textContent = (showDark ? 'Hide' : 'Show') + ' the ' + dark + ' with no stored path';
    const rows = showDark ? d.exchanges : can, note = core.listNote(d, rows.length, when);
    $('list').replaceChildren(...rows.map((e) => {
      const dot = el('span', 'dot'); dot.style.background = LANE[e.lane]; const b = el('button', 'row' + (replay && replay.id === e.corr ? ' on' : ''), dot, e.label, el('small', null, when(e.t) + ' · ' + (e.steps ? e.steps + ' steps, ' + core.span(e.seconds) + (e.cut ? ', cut' : '') + (e.run_short ? ', not whole' : '') : 'no stored path')));
      if (e.trouble) b.style.boxShadow = 'inset 3px 0 0 ' + SEV[e.trouble]; b.type = 'button'; b.addEventListener('click', () => { for (const o of $('list').querySelectorAll('.on')) o.classList.remove('on'); b.classList.add('on'); startReplay(e.corr, e.lane); }); return el('li', null, b);
    }), ...(note ? [el('li', 'muted', note)] : []));
  } catch (e) { if (seq === listSeq) { problem('list', 'Exchanges could not be read: ' + e.message); $('list').replaceChildren(); } }
}
async function loadCoverage() {
  const box = $('covBody');
  try {
    const d = await get('coverage');
    if (!d.kinds) { box.replaceChildren(el('p', 'muted', d.error ? 'It could not be worked out: ' + d.error : 'Not worked out yet. It takes a few seconds the first time.')); if (!d.error && $('cov').open) setTimeout(loadCoverage, 5000); return; }
    const t = el('table'), tr = (c, ...x) => el('tr', null, ...x.map((v) => el(c, null, v))); t.append(tr('th', 'kind', 'rows', 'with id', 'with path'), ...d.kinds.map((k) => tr('td', nice(k.kind), k.rows, k.with_id, k.with_path)));
    const p = d.paths, map1 = p ? [el('p', 'muted', 'All ' + p.paths.toLocaleString() + ' stored stretches of the last 24 h, from ' + p.services + ' services: ' + core.countText(p.counts)), ...(p.unmapped.length ? [el('div', 'flag amber', 'Not on the map: ' + p.unmapped.map((u) => u.what + ' (' + u.n + ', first ' + when(u.first) + ')').join('; '))] : [])] : [];
    box.replaceChildren(...map1, el('p', 'muted', 'Last 24 h, worked out at ' + hhmm(d.as_of) + '. Only a row with a path can be followed.'), t);
  } catch (e) { box.replaceChildren(el('p', 'muted', 'It could not be read: ' + e.message)); }
}

// ---------------------------------------------------------------- how bright each box and arrow is
let showUnbuilt = true;
function refreshBoxes() {
  const all = replay && new Set(Object.keys(replay.d.lit)), sel = open && open.kind === 'part' ? open.id : null, near = new Set([sel]);
  if (sel) for (const j of map.joins) { if (j.from === sel) near.add(j.to); if (j.to === sel) near.add(j.from); }
  for (const b of boxes.values()) b.want = replay ? (replay.lit[b.id] ? 1 : all.has(b.id) ? 0.4 : 0.13) : sel ? (near.has(b.id) ? 1 : 0.4) : 1;
  for (const j of joinLines) { const mine = sel && (j.from === sel || j.to === sel); j.line.visible = j.solid || showUnbuilt || !!mine; j.line.material.opacity = replay ? 0.05 : sel ? (mine ? 0.95 : 0.1) : j.solid ? 0.42 : 0.5; }
  wake(1.2);
}

// ---------------------------------------------------------------- layout: fit the mind into the free space
let W = 0, HH = 0;
function free() {
  let l = 0, r = innerWidth, t = isPhone() ? 54 : 58, b = innerHeight;
  const rect = (id) => ($(id).hidden ? null : $(id).getBoundingClientRect());
  if (isPhone()) { for (const id of ['left', 'right', 'bar', 'ticker']) { const q = rect(id); if (q) b = Math.min(b, q.top); } }
  else { const a = rect('left'), c = rect('right'), d = rect('bar') || rect('ticker'); if (a) l = a.right; if (c) r = c.left; if (d) b = d.top; }
  return { l, r, t, b };
}
let goal = null;
function layout() {
  const f = free(), fw = Math.max(80, f.r - f.l), fh = Math.max(80, f.b - f.t), ppu = Math.min(fw / WIDE, fh / TALL);
  W = innerWidth; HH = innerHeight; goal = { dist: HH / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * ppu) + 2, cx: (f.l + f.r) / 2, cy: (f.t + f.b) / 2 };
  if (!eased) { eased = { ...goal }; camera.position.sub(TARGET).setLength(goal.dist).add(TARGET); }
  wake(1.5);
}
let eased = null;
function applyView(dt) {
  if (!goal) return; const k = REDUCED ? 1 : 1 - Math.pow(0.002, dt), before = eased.dist;
  for (const n of ['dist', 'cx', 'cy']) { eased[n] += (goal[n] - eased[n]) * k; if (Math.abs(goal[n] - eased[n]) < 0.02) eased[n] = goal[n]; }
  if (eased.dist !== before) camera.position.sub(TARGET).multiplyScalar(eased.dist / before).add(TARGET); // keeps the person's own zoom
  camera.aspect = W / HH; camera.setViewOffset(W, HH, W / 2 - eased.cx, HH / 2 - eased.cy, W, HH);
  if (eased.dist !== goal.dist || eased.cx !== goal.cx || eased.cy !== goal.cy) wake(0.3);
}
function resize() {
  const ratio = Math.min(devicePixelRatio || 1, isPhone() ? 1.5 : 2); renderer.setPixelRatio(ratio); renderer.setSize(innerWidth, innerHeight, false); composer.setPixelRatio(ratio); composer.setSize(innerWidth, innerHeight);
  uScale.value = innerHeight * ratio / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))); layout();
}
addEventListener('resize', resize);
const v = new THREE.Vector3();
const screen = (x, y, z) => { v.set(x, y, z).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * HH, v.z]; };
function placeLabels() {
  for (const b of boxes.values()) {
    const [w, h, d] = b.size, front = b.at.z + d / 2, top = b.at.y + h / 2, thin = h < 0.75 && !b.step;
    const a = screen(b.at.x - w / 2, top, front), c = screen(b.at.x + w / 2, top, front), wide = Math.abs(c[0] - a[0]);
    const lw = Math.max(wide, thin ? 220 : b.step ? 20 : 62); b.label.style.width = lw + 'px';
    const x = (a[0] + c[0]) / 2, y = (a[1] + c[1]) / 2, above = thin && W >= 560; // on a phone there is no room above a thin box
    if (b.step && wide < 56) { if (!b.short) { b.short = true; b.label.style.fontSize = '9px'; } b.label.firstChild.textContent = b.title.split(' ')[0]; } else if (b.step) { b.label.style.fontSize = ''; b.short = false; b.label.firstChild.textContent = b.title; }
    b.label.style.transform = 'translate(' + (x - lw / 2).toFixed(1) + 'px,' + (above ? y - 3 : thin ? y : y + 3).toFixed(1) + 'px)' + (above ? ' translateY(-100%)' : '');
    b.label.style.opacity = Math.max(0.22, b.dim).toFixed(2);
    b.label.style.color = b.pulse > 0.3 ? '#fff' : '#' + b.edge.material.color.clone().lerp(C('#ffffff'), 0.62).getHexString();
  }
}

// ---------------------------------------------------------------- hover and click
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(); let down = null, hot = null;
function boxAt(x, y) { ptr.set(x / W * 2 - 1, 1 - y / HH * 2); ray.setFromCamera(ptr, camera); const hit = ray.intersectObjects([...boxes.values()].map((b) => b.fill), false)[0]; return hit ? boxes.get(hit.object.userData.id) : null; }
function lightAt(b, x, y) { let best = null, bd = 9; for (const q of b.placed) { const s = screen(b.at.x + q.x, b.at.y + q.y, b.at.z + q.z), d = Math.hypot(s[0] - x, s[1] - y); if (d < bd) { bd = d; best = q; } } return best; }
canvas.addEventListener('pointermove', (ev) => {
  if (ev.pointerType === 'touch' || ev.buttons) { $('tip').hidden = true; return; }
  const b = boxAt(ev.clientX, ev.clientY); if (b !== hot) { hot = b; wake(0.4); } canvas.style.cursor = b ? 'pointer' : 'grab'; const tip = $('tip'); if (!b) { tip.hidden = true; return; }
  const q = lightAt(b, ev.clientX, ev.clientY);
  tip.replaceChildren(el('b', null, b.title), el('br'), b.step ? b.step.ask : b.part.ask); if (q) tip.append(el('br'), el('span', 'mono muted', nice(q.key) + ', ' + when(q.t)));
  tip.hidden = false; tip.style.left = Math.max(8, Math.min(ev.clientX + 14, W - 290)) + 'px'; tip.style.top = Math.min(ev.clientY + 14, HH - 90) + 'px';
});
canvas.addEventListener('pointerleave', () => { hot = null; $('tip').hidden = true; wake(0.4); });
canvas.addEventListener('pointerdown', (ev) => { down = [ev.clientX, ev.clientY]; });
canvas.addEventListener('pointerup', (ev) => { const d = down; down = null; if (!d || Math.hypot(ev.clientX - d[0], ev.clientY - d[1]) > 6) return; const b = boxAt(ev.clientX, ev.clientY); $('tip').hidden = true; if (b) openPart(b.id); else if (!replay && open) closeRight(); });

// ---------------------------------------------------------------- buttons, keys, links
for (const b of document.querySelectorAll('[data-close]')) b.addEventListener('click', () => (b.dataset.close === 'left' ? toggleLeft(false) : replay && isPhone() ? ($('right').hidden = true, layout()) : replay ? endReplay() : closeRight()));
$('btnList').addEventListener('click', () => toggleLeft($('left').hidden)); $('btnKey').addEventListener('click', () => { if (open && open.kind === 'parts') closeRight(); else { replaySeq++; stopReplay(); setHash(''); openParts(); } }); $('btnLive').addEventListener('click', () => setLive(!live));
for (const id of ['fLane', 'fPart']) $(id).addEventListener('change', loadList);
$('fHours').addEventListener('change', () => { stateHours = +$('fHours').value; newestDrawn.clear(); loadList(); pollState(); });
$('fTrouble').addEventListener('click', () => { trouble = !trouble; $('fTrouble').setAttribute('aria-pressed', String(trouble)); loadList(); });
$('dark').addEventListener('click', () => { showDark = !showDark; loadList(); });
$('paste').addEventListener('submit', (ev) => { ev.preventDefault(); const id = $('pasteId').value.trim(); if (id) startReplay(id); });
$('cov').addEventListener('toggle', () => { if ($('cov').open) loadCoverage(); });
$('play').addEventListener('click', () => setPlaying(!replay.playing)); $('end').addEventListener('click', endReplay);
$('speed').addEventListener('click', () => { speed = (speed + 1) % SPEEDS.length; $('speed').textContent = SPEEDS[speed] + '×'; });
$('pos').addEventListener('input', () => { setPlaying(false); seek($('pos').value / 1000 * replay.comet.plan.total); });
$('copy').addEventListener('click', async () => {
  const url = location.origin + '/static/inner-sky.html#replay/' + encodeURIComponent(replay.id); let ok = true;
  try { await navigator.clipboard.writeText(url); } catch (_e) { const t = el('textarea'); t.value = url; document.body.append(t); t.select(); try { ok = document.execCommand('copy'); } catch (_e2) { ok = false; } t.remove(); }
  $('copy').textContent = ok ? 'Copied' : 'Could not copy'; setTimeout(() => { $('copy').textContent = 'Copy link'; }, 1600);
});
$('ticker').addEventListener('click', () => { if (tickerId) startReplay(tickerId); });
addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape') { if (replay) endReplay(); else if (open) closeRight(); return; }
  if (replay && ev.key === ' ' && !/^(INPUT|SELECT|BUTTON|SUMMARY|TEXTAREA)$/.test(ev.target.tagName)) { ev.preventDefault(); setPlaying(!replay.playing); }
});
function setHash(h) { history.replaceState(null, '', h ? '#' + h : location.pathname + location.search); }
function toParent(msg) { if (framed) window.parent.postMessage(msg, location.origin); }
function go(hash) { const h = core.parseHash(hash); if (!h) return; if (h.view === 'replay') startReplay(h.id); else openPart(h.id); }
addEventListener('hashchange', () => go(location.hash));
let shown = true; // the sky page says when this view is folded away; then nothing is drawn or read
addEventListener('message', (ev) => {
  if (ev.origin !== location.origin || ev.source !== window.parent || !ev.data) return;
  if (ev.data.type === 'orion-mind:shown') { shown = !!ev.data.on; if (shown) { resize(); pollState(); pollLive(); } }
  if (ev.data.type === 'orion-mind:open') go(ev.data.hash);
});
document.addEventListener('visibilitychange', () => { if (!document.hidden) { pollState(); pollLive(); wake(); } });

// ---------------------------------------------------------------- frame
let last = performance.now() / 1000, told = '';
function frame() {
  requestAnimationFrame(frame);
  const now = performance.now() / 1000, dt = Math.min(0.1, now - last); last = now;
  if (!shown) return;
  if (replay && replay.playing) { replay.comet.clock += dt * SPEEDS[speed]; if (replay.comet.done) { replay.comet.clock = replay.comet.plan.total; setPlaying(false); } wake(0.5); }
  if (ambient.length) wake(0.3);
  controls.update(); if (now > awakeUntil) return;
  applyView(dt); camera.updateMatrixWorld();
  if (replay) { const h = replay.comet.draw(); if (h && h.i !== replay.beat) onBeat(h.i); const f = replay.comet.clock / replay.comet.plan.total; $('head').style.left = f * 100 + '%'; if (document.activeElement !== $('pos') || replay.playing) $('pos').value = f * 1000; }
  for (let i = ambient.length - 1; i >= 0; i--) { const c = ambient[i]; c.clock += dt * 1.2; c.draw(); if (c.done) { c.drop(); ambient.splice(i, 1); } }
  const here = replay && replay.d.beats[replay.beat] ? replay.d.beats[replay.beat].target : null;
  for (const b of boxes.values()) {
    b.dim += (b.want - b.dim) * (REDUCED ? 1 : 1 - Math.pow(0.01, dt)); b.pulse *= Math.pow(0.12, dt); b.flash *= Math.pow(0.3, dt); if (b.pulse > 0.02 || b.flash > 0.02) wake(0.2);
    const glow = Math.max(b.pulse, b.flash * 0.7, here === b.id ? 0.55 : 0, hot === b ? 0.35 : 0);
    b.fill.material.opacity = (b.rail ? 0.05 : 0.085) * b.dim + 0.3 * glow; b.edge.material.opacity = Math.min(1, (b.rail ? 0.35 : 0.8) * b.dim + 0.6 * glow);
    if (b.lights) b.lights.uDim.value = Math.min(1.4, b.dim * b.dim + glow * 0.6);
  }
  composer.render(); placeLabels();
  const at = [...boxes.values()].find((b) => holdsAll(b.part)); if (at && framed) { const s = screen(at.at.x, at.at.y, at.at.z), m = Math.round(s[0]) + ',' + Math.round(s[1]); if (m !== told) { told = m; toParent({ type: 'orion-mind:now-at', x: s[0], y: s[1] }); } }
}

// ---------------------------------------------------------------- start
map = await get('map'); build(); resize(); refreshBoxes();
window.__mindStarted = true;
window.__mind = { boxes, get replay() { return replay; }, get state() { return state; }, get ambient() { return ambient; }, startReplay, openPart, seek, setPlaying, setLive, screen }; // for the browser eval and the console
requestAnimationFrame(frame);
if (!isPhone() && innerWidth >= 1100) toggleLeft(true);
pollState().then(() => { if (!REDUCED && !core.parseHash(location.hash)) setLive(true); });
setInterval(pollState, STATE_MS); setInterval(pollLive, LIVE_MS); setInterval(() => { if (!$('left').hidden && shown && !document.hidden && !$('left').contains(document.activeElement)) loadList(); }, 60000);
go(location.hash); toParent({ type: 'orion-mind:ready' }); // the sky answers with what was asked while this page loaded
