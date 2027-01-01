// Inner Sky Body tab: 3D/4D fantastic-voyage renderer over GET /api/inner-sky/body-voyage.
// Every node, edge, host, organ, and timestamp comes strictly from the live payload.
// Nothing here invents an organ, host, part, or label.
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/+esm';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js/+esm';
import { EffectComposer } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/EffectComposer.js/+esm';
import { RenderPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/RenderPass.js/+esm';
import { UnrealBloomPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/UnrealBloomPass.js/+esm';
import { OutputPass } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/postprocessing/OutputPass.js/+esm';

const core = window.OrionBodyVoyageCore; // body-voyage-core.js: the pure half, unit-tested
const pane = document.getElementById('voyagePane');
if (pane) {
  const canvas = document.getElementById('bavCanvas');
  const overlay = document.getElementById('bavOverlay');
  const schematic = document.getElementById('bavSchematic');
  const timeView = document.getElementById('bavTimeView');
  const drawer = document.getElementById('bavDrawer');
  const lensBar = document.getElementById('bavLensBar');
  const staleBanner = document.getElementById('bavStaleBanner');
  const backBtn = document.getElementById('bavBackBtn');
  const lensBtn = document.getElementById('bavLensBtn');
  const idsBtn = document.getElementById('bavIdsBtn');
  const metaEl = pane.querySelector('.bav-meta');
  const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

  const RUNGS = ['portrait', 'capacities', 'organs', 'parts', 'flows'];
  const PROJECTIONS = ['structure', 'placement', 'status', 'time', 'vsm'];
  const DEFAULT_PROJECTION = {
    portrait: 'structure',
    capacities: 'vsm',
    organs: 'structure',
    parts: 'structure',
    flows: 'structure',
  };
  const VALID_PROJECTIONS = {
    portrait: ['structure', 'placement', 'status', 'time'],
    capacities: ['vsm', 'structure', 'status', 'time'],
    organs: ['structure', 'placement', 'status', 'time', 'vsm'],
    parts: ['structure', 'placement', 'status', 'time', 'vsm'],
    flows: ['structure', 'placement', 'status', 'time', 'vsm'],
  };

  let loaded = false;
  let loadPromise = null;
  let visible = false;
  let data = null;
  let frameNum = 1;
  let selectedSnapIdx = -1;
  let showPreCutover = false;

  // Interactive lens state & traversal history (PR #5952 section 4)
  let currentSpec = null; // { rung, projection, focus_id, at, join_at, mode: 'voyage'|'lens', frame? }
  let activeLensPayload = null;
  let lensReqSeq = 0;
  let lensAbort = null;
  const navStack = []; // prior currentSpec snapshots for Back button

  // WebGL state (lazily created on first open)
  let renderer = null;
  let scene = null;
  let camera = null;
  let controls = null;
  let composer = null;
  let bloomPass = null;
  let rafId = 0;
  let lastTs = 0;

  // Per-frame animated hooks, projected labels, clickable 3D targets, and Frame 8 split scenes
  let activeLabels = []; // { el, pos: THREE.Vector3, parent?, camera?, viewportEl? }
  let clickTargets = []; // { obj: THREE.Object3D, node: object, rung: string, projection: string }
  let frameTick = null;
  let timeSplit = null; // { leftScene, rightScene, leftCam, rightCam, leftCard, rightCard, rotY, rotX, dragging }
  let sharedTextures = null;
  let studioEnvMap = null;
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  let pointerDownAt = null;

  // ------------------------------------------------------------------ utilities
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function seededRand(seedStr) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seedStr.length; i++) {
      h ^= seedStr.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return () => {
      h = (Math.imul(h ^ (h >>> 15), 2246822519) + 3266489917) >>> 0;
      return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
    };
  }

  function compactIso(ts) {
    if (!ts) return '';
    return String(ts).replace(/\+00:00$/, 'Z').replace(/\.\d+Z$/, 'Z');
  }

  // What the current frame really put on the screen. The payload's counts say what the server sent; a frame can draw
  // fewer, so each renderer that cuts reports its own number here.
  let drawn = {};
  function noteDrawn(what, shown, opts = {}) {
    drawn[what] = { shown, ...opts };
  }

  function drawCounts(item) {
    const lines = core.countLines(item && item.counts, drawn);
    if (!lines.length) return;
    const box = el('div', 'bav-counts');
    lines.forEach((l) => box.append(el('div', l.cut ? 'is-cut' : '', l.text)));
    const foot = timeView.querySelector('.bav-time-foot-left');
    if (foot) {
      box.classList.add('is-inline');
      foot.append(box);
    } else {
      if (schematic.querySelector('#bavArrow')) box.classList.add('is-low'); // the flow labels fill the top corner
      overlay.append(box);
    }
  }

  // When Orion wrote the words shown, so an old line does not read as today's.
  function writtenOn(at) {
    return at ? ` (written ${String(at).slice(0, 10)})` : '';
  }

  function unreadSummary(item, voyage) {
    if (item && item.unread && item.unread.length) return item.unread;
    // An earlier day answers for itself: today's unread sources are not that day's.
    if (item && item.day_note) return [];
    return (voyage && voyage.unread) || [];
  }

  function makeGlowTexture(innerHex, midHex, outerHex) {
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    const g = c.getContext('2d');
    const grad = g.createRadialGradient(64, 64, 2, 64, 64, 64);
    grad.addColorStop(0.0, innerHex);
    grad.addColorStop(0.28, midHex);
    grad.addColorStop(0.62, outerHex);
    grad.addColorStop(1.0, 'rgba(0,0,0,0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  function makeShadowTexture() {
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 128;
    const g = c.getContext('2d');
    const grad = g.createRadialGradient(64, 64, 6, 64, 64, 62);
    grad.addColorStop(0.0, 'rgba(0,0,0,0.88)');
    grad.addColorStop(0.5, 'rgba(0,0,0,0.45)');
    grad.addColorStop(1.0, 'rgba(0,0,0,0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  }

  function makeBrushedMetalTextures() {
    const w = 512;
    const h = 256;
    const albedoC = document.createElement('canvas');
    albedoC.width = w;
    albedoC.height = h;
    const ag = albedoC.getContext('2d');
    ag.fillStyle = '#383d46';
    ag.fillRect(0, 0, w, h);

    const bumpC = document.createElement('canvas');
    bumpC.width = w;
    bumpC.height = h;
    const bg = bumpC.getContext('2d');
    bg.fillStyle = '#808080';
    bg.fillRect(0, 0, w, h);

    const rng = seededRand('brushed-metal-studio-v1');
    // Fine horizontal brushed grain + subtle micro-scratches
    for (let i = 0; i < 2400; i++) {
      const y = rng() * h;
      const x = rng() * w;
      const len = 10 + rng() * 90;
      const shade = Math.floor(44 + rng() * 34);
      ag.strokeStyle = `rgba(${shade},${shade + 3},${shade + 8},0.22)`;
      ag.lineWidth = 0.6 + rng() * 0.9;
      ag.beginPath();
      ag.moveTo(x, y);
      ag.lineTo(x + len, y + (rng() - 0.5) * 1.4);
      ag.stroke();

      const bVal = Math.floor(110 + rng() * 44);
      bg.strokeStyle = `rgba(${bVal},${bVal},${bVal},0.3)`;
      bg.lineWidth = 0.7;
      bg.beginPath();
      bg.moveTo(x, y);
      bg.lineTo(x + len, y);
      bg.stroke();
    }
    // Subtle machined panel seams (latitude & longitude rings)
    ag.strokeStyle = 'rgba(14,16,20,0.68)';
    ag.lineWidth = 1.4;
    bg.strokeStyle = 'rgba(20,20,20,0.85)';
    bg.lineWidth = 1.8;
    for (const yFrac of [0.22, 0.52, 0.78]) {
      const yy = Math.round(h * yFrac);
      ag.beginPath(); ag.moveTo(0, yy); ag.lineTo(w, yy); ag.stroke();
      bg.beginPath(); bg.moveTo(0, yy); bg.lineTo(w, yy); bg.stroke();
    }
    for (const xFrac of [0.18, 0.44, 0.72, 0.91]) {
      const xx = Math.round(w * xFrac);
      ag.beginPath(); ag.moveTo(xx, 0); ag.lineTo(xx, h); ag.stroke();
      bg.beginPath(); bg.moveTo(xx, 0); bg.lineTo(xx, h); bg.stroke();
    }
    // Micro-pitting speckles
    for (let i = 0; i < 520; i++) {
      const px = rng() * w;
      const py = rng() * h;
      const r = 0.4 + rng() * 1.2;
      ag.fillStyle = rng() > 0.5 ? 'rgba(20,22,26,0.45)' : 'rgba(118,126,138,0.22)';
      ag.fillRect(px, py, r, r);
      bg.fillStyle = 'rgba(35,35,35,0.55)';
      bg.fillRect(px, py, r, r);
    }

    const albedo = new THREE.CanvasTexture(albedoC);
    albedo.wrapS = albedo.wrapT = THREE.RepeatWrapping;
    albedo.colorSpace = THREE.SRGBColorSpace;
    const bump = new THREE.CanvasTexture(bumpC);
    bump.wrapS = bump.wrapT = THREE.RepeatWrapping;
    return { albedo, bump };
  }

  function makeSlateFloorTexture() {
    const s = 256;
    const c = document.createElement('canvas');
    c.width = s;
    c.height = s;
    const g = c.getContext('2d');
    g.fillStyle = '#121418';
    g.fillRect(0, 0, s, s);
    const rng = seededRand('slate-floor-v1');
    for (let i = 0; i < 3600; i++) {
      const x = rng() * s;
      const y = rng() * s;
      const v = Math.floor(14 + rng() * 24);
      g.fillStyle = `rgba(${v},${v + 1},${v + 3},0.32)`;
      g.fillRect(x, y, 1 + rng() * 3, 1 + rng() * 3);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(6, 6);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  function getSharedTextures() {
    if (sharedTextures) return sharedTextures;
    sharedTextures = {
      cyanGlow: makeGlowTexture('rgba(235,250,255,0.98)', 'rgba(92,198,255,0.55)', 'rgba(32,120,240,0.14)'),
      warmGlow: makeGlowTexture('rgba(255,244,210,0.95)', 'rgba(255,186,92,0.45)', 'rgba(190,104,30,0.08)'),
      violetGlow: makeGlowTexture('rgba(234,205,255,0.85)', 'rgba(164,96,255,0.34)', 'rgba(102,42,190,0.06)'),
      greenGlow: makeGlowTexture('rgba(210,255,222,0.98)', 'rgba(64,245,112,0.62)', 'rgba(20,180,68,0.12)'),
      redGlow: makeGlowTexture('rgba(255,215,215,0.95)', 'rgba(255,92,92,0.55)', 'rgba(180,28,28,0.10)'),
      shadow: makeShadowTexture(),
      metal: makeBrushedMetalTextures(),
      slate: makeSlateFloorTexture(),
    };
    return sharedTextures;
  }

  function getStudioEnvMap() {
    if (studioEnvMap || !renderer) return studioEnvMap;
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x0c0e13);
    // Overhead softbox + left studio key strip + cool right rim panel for realistic brushed metal & matte graphite reflections
    const addPanel = (pos, size, color, rot) => {
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(size[0], size[1]),
        new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }),
      );
      m.position.set(...pos);
      if (rot) m.rotation.set(...rot);
      envScene.add(m);
    };
    addPanel([-8, 9, 7], [10, 6], 0xffffff, [0.55, 0.7, 0]);
    addPanel([0, 12, 0], [14, 10], 0xd8e2f0, [Math.PI / 2, 0, 0]);
    addPanel([10, 4, -6], [8, 6], 0x8ea8cf, [0, -2.1, 0]);
    addPanel([-9, -2, -8], [7, 5], 0x455066, [0, 0.8, 0]);
    studioEnvMap = pmrem.fromScene(envScene, 0.04).texture;
    disposeObject3D(envScene);
    pmrem.dispose();
    return studioEnvMap;
  }

  function paneSize() {
    const w = Math.max(1, pane.clientWidth || window.innerWidth);
    const h = Math.max(1, pane.clientHeight || window.innerHeight);
    return { w, h };
  }

  function clampLabel(el, x, y, left, top, right, bottom) {
    // CSS moves the box off the anchor: is-right hangs to the right, is-left to the left,
    // is-below sits under the point. Clamp the painted box, not a centered guess.
    const pad = 6;
    const w = Math.min(el.offsetWidth || 0, Math.max(0, right - left - pad * 2));
    const h = Math.min(el.offsetHeight || 0, Math.max(0, bottom - top - pad * 2));
    let minX = left + w / 2 + pad;
    let maxX = right - w / 2 - pad;
    let minY = top + h / 2 + 4;
    let maxY = bottom - h / 2 - 4;
    if (el.classList.contains('is-right')) {
      minX = left + pad - 12;
      maxX = right - pad - 12 - w;
    } else if (el.classList.contains('is-left')) {
      minX = left + pad + 12 + w;
      maxX = right - pad + 12;
    }
    if (el.classList.contains('is-below')) {
      minY = top + pad;
      maxY = bottom - pad - h - 8;
    }
    if (minX > maxX) {
      minX = maxX = (left + right) / 2;
    }
    if (minY > maxY) {
      minY = maxY = (top + bottom) / 2;
    }
    return {
      x: Math.min(Math.max(x, minX), maxX),
      y: Math.min(Math.max(y, minY), maxY),
    };
  }

  function syncSize() {
    if (!renderer) return;
    const { w, h } = paneSize();
    if (w < 1 || h < 1) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    composer.setSize(w, h);
  }

  // ------------------------------------------------------------------ WebGL init & disposal
  function initWebGL() {
    if (renderer) return true;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    } catch (_err) {
      return false;
    }
    const { w, h } = paneSize();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.outputColorSpace = THREE.SRGBColorSpace;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050608);
    camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 200);
    camera.position.set(0, 4.5, 13.5);

    controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 4;
    controls.maxDistance = 32;

    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    bloomPass = new UnrealBloomPass(
      new THREE.Vector2(w, h),
      0.55,
      0.55,
      0.62,
    );
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());
    return true;
  }

  function disposeObject3D(root) {
    if (!root) return;
    const shared = sharedTextures ? new Set([
      sharedTextures.cyanGlow, sharedTextures.warmGlow, sharedTextures.violetGlow,
      sharedTextures.greenGlow, sharedTextures.redGlow, sharedTextures.shadow,
      sharedTextures.metal.albedo, sharedTextures.metal.bump, sharedTextures.slate,
    ]) : new Set();

    root.traverse((obj) => {
      if (obj.isInstancedMesh && typeof obj.dispose === 'function') {
        obj.dispose();
      }
      if (obj.geometry && typeof obj.geometry.dispose === 'function') {
        obj.geometry.dispose();
      }
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          for (const key of ['map', 'bumpMap', 'roughnessMap', 'emissiveMap', 'alphaMap']) {
            if (m[key] && !shared.has(m[key]) && typeof m[key].dispose === 'function') {
              m[key].dispose();
            }
          }
          if (typeof m.dispose === 'function') m.dispose();
        }
      }
    });
  }

  function clearScene() {
    frameTick = null;
    drawn = {};
    activeLabels = [];
    clickTargets = [];
    overlay.replaceChildren();
    schematic.replaceChildren();
    schematic.style.display = 'none';
    timeView.replaceChildren();
    timeView.style.display = 'none';
    if (timeSplit) {
      disposeObject3D(timeSplit.leftScene);
      disposeObject3D(timeSplit.rightScene);
      timeSplit = null;
    }
    if (scene) {
      while (scene.children.length) {
        const ch = scene.children[0];
        scene.remove(ch);
        disposeObject3D(ch);
      }
      scene.fog = null;
      scene.environment = null;
    }
    if (camera) {
      camera.fov = 38;
      camera.updateProjectionMatrix();
    }
  }

  function makeInteractive(domEl, node, item) {
    if (!domEl || !node || !node.id) return domEl;
    domEl.classList.add('is-clickable');
    domEl.title = `Click to zoom into ${node.id}`;
    domEl.addEventListener('click', (ev) => {
      ev.stopPropagation();
      descendFromNode(node, item);
    });
    return domEl;
  }

  function registerClickMesh(obj, node, item, priority = 0) {
    if (!obj || !node || !node.id) return;
    clickTargets.push({ obj, node, item, priority });
  }

  function addProjectedLabel(textOrEl, pos, opts = {}) {
    const node = typeof textOrEl === 'string' ? el('div', 'bav-lbl', textOrEl) : textOrEl;
    if (opts.cls) node.classList.add(...opts.cls.split(/\s+/).filter(Boolean));
    if (opts.clickNode) makeInteractive(node, opts.clickNode, opts.clickItem);
    overlay.append(node);
    activeLabels.push({
      el: node,
      pos: pos.clone(),
      parent: opts.parent || null,
      camera: opts.camera || null,
      viewportEl: opts.viewportEl || null,
    });
    return node;
  }

  function updateProjectedLabels() {
    if (!activeLabels.length) return;
    const v = new THREE.Vector3();
    const { w: wFull, h: hFull } = paneSize();
    const paneBox = pane.getBoundingClientRect();
    for (const item of activeLabels) {
      const cam = item.camera || camera;
      if (!cam) continue;
      v.copy(item.pos);
      if (item.parent) {
        item.parent.updateWorldMatrix(true, false);
        v.applyMatrix4(item.parent.matrixWorld);
      }
      v.project(cam);
      if (v.z > 1 || v.z < -1) {
        item.el.style.opacity = '0';
        continue;
      }
      if (item.viewportEl) {
        const r = item.viewportEl.getBoundingClientRect();
        const rawX = r.left + (v.x * 0.5 + 0.5) * r.width;
        const rawY = r.top + (-v.y * 0.5 + 0.5) * r.height;
        const clamped = clampLabel(item.el, rawX, rawY, r.left, r.top, r.right, r.bottom);
        item.el.style.left = `${clamped.x.toFixed(1)}px`;
        item.el.style.top = `${clamped.y.toFixed(1)}px`;
        item.el.style.opacity = '1';
      } else {
        const rawX = paneBox.left + (v.x * 0.5 + 0.5) * wFull;
        const rawY = paneBox.top + (-v.y * 0.5 + 0.5) * hFull;
        const clamped = clampLabel(item.el, rawX, rawY, paneBox.left, paneBox.top, paneBox.right, paneBox.bottom);
        item.el.style.left = `${clamped.x.toFixed(1)}px`;
        item.el.style.top = `${clamped.y.toFixed(1)}px`;
        item.el.style.opacity = '1';
      }
    }
  }

  // ------------------------------------------------------------------ reusable 3D builders

  /** Architectural smoked-glass server room diorama (used in Frame 1 & Frame 4). */
  function buildHostGlassRoom(hostId, width, height, depth, opts = {}) {
    const { isLive = false, warmIntensity = 0.0, detailScale = 1.0 } = opts;
    const g = new THREE.Group();
    const rng = seededRand(`room:${hostId}`);
    const tex = getSharedTextures();

    // Floor slab
    const floorMat = new THREE.MeshStandardMaterial({
      color: isLive ? 0x171a20 : 0x0f1218,
      roughness: 0.58,
      metalness: 0.35,
    });
    const floor = new THREE.Mesh(new THREE.BoxGeometry(width, 0.07, depth), floorMat);
    floor.position.y = 0.035;
    g.add(floor);

    // Contact shadow beneath room
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(width * 1.45, depth * 1.45),
      new THREE.MeshBasicMaterial({ map: tex.shadow, transparent: true, opacity: 0.72, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = 0.005;
    g.add(shadow);

    // Interior server racks, cylindrical storage tanks, overhead pipes
    const rackMat = new THREE.MeshStandardMaterial({
      color: isLive ? 0x2a2f3a : 0x1b202b,
      roughness: 0.48,
      metalness: 0.62,
    });
    const pipeMat = new THREE.MeshStandardMaterial({
      color: isLive ? 0x4b515d : 0x272d38,
      roughness: 0.35,
      metalness: 0.75,
    });

    const cols = Math.max(2, Math.round(width * 1.35 * detailScale));
    const rows = Math.max(2, Math.round(depth * 1.15 * detailScale));
    for (let ix = 0; ix < cols; ix++) {
      for (let iz = 0; iz < rows; iz++) {
        if (rng() < 0.28) continue;
        const rx = ((ix + 0.5) / cols - 0.5) * (width * 0.8);
        const rz = ((iz + 0.5) / rows - 0.5) * (depth * 0.76);
        const rh = height * (0.28 + rng() * 0.52);
        const isTank = rng() < 0.24;
        const mesh = isTank
          ? new THREE.Mesh(new THREE.CylinderGeometry(0.11 + rng() * 0.09, 0.11 + rng() * 0.09, rh, 12), rackMat)
          : new THREE.Mesh(new THREE.BoxGeometry(0.18 + rng() * 0.24, rh, 0.16 + rng() * 0.22), rackMat);
        mesh.position.set(rx, 0.07 + rh / 2, rz);
        g.add(mesh);

        // Occasional vertical conduit pipe beside rack
        if (rng() < 0.45) {
          const ph = height * (0.55 + rng() * 0.36);
          const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, ph, 6), pipeMat);
          pipe.position.set(rx + 0.14, 0.07 + ph / 2, rz - 0.08);
          g.add(pipe);
        }
      }
    }

    // Horizontal overhead truss/pipe rails
    for (let k = 0; k < 2; k++) {
      const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, width * 0.86, 6), pipeMat);
      rail.rotation.z = Math.PI / 2;
      rail.position.set(0, height * (0.74 + k * 0.12), (k === 0 ? -0.22 : 0.22) * depth);
      g.add(rail);
    }

    // Interior practical lights (warm tungsten for active live hosts, cool subtle for quieter live hosts)
    if (isLive && warmIntensity > 0) {
      const lightColor = warmIntensity > 0.6 ? 0xffc46e : 0x9db8dc;
      const bulbColor = warmIntensity > 0.6 ? 0xffe4ad : 0xcde0ff;
      const count = warmIntensity > 0.75 ? 3 : (warmIntensity > 0.35 ? 2 : 1);
      for (let i = 0; i < count; i++) {
        const lx = count === 1 ? 0 : ((i / (count - 1)) - 0.5) * width * 0.54;
        const lz = (rng() - 0.5) * depth * 0.36;
        const ly = height * (0.56 + rng() * 0.2);
        const pt = new THREE.PointLight(lightColor, 2.2 * warmIntensity, width * 2.1, 1.7);
        pt.position.set(lx, ly, lz);
        g.add(pt);

        const bulb = new THREE.Mesh(
          new THREE.SphereGeometry(0.055, 8, 8),
          new THREE.MeshBasicMaterial({ color: bulbColor }),
        );
        bulb.position.set(lx, ly, lz);
        g.add(bulb);

        const halo = new THREE.Sprite(new THREE.SpriteMaterial({
          map: warmIntensity > 0.6 ? tex.warmGlow : tex.cyanGlow,
          transparent: true,
          opacity: 0.42 * warmIntensity,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }));
        halo.position.set(lx, ly, lz);
        halo.scale.setScalar(0.85 + warmIntensity * 0.55);
        g.add(halo);
      }
    }

    // Smoked architectural glass enclosure walls + crisp wireframe edge mullions
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: isLive ? 0x8ea4c2 : 0x5c6b82,
      transparent: true,
      opacity: isLive ? 0.11 : 0.08,
      roughness: 0.15,
      metalness: 0.1,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const boxGeo = new THREE.BoxGeometry(width, height, depth);
    const glass = new THREE.Mesh(boxGeo, glassMat);
    glass.position.y = height / 2;
    g.add(glass);

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(boxGeo),
      new THREE.LineBasicMaterial({
        color: isLive ? 0x6f7c91 : 0x3b4454,
        transparent: true,
        opacity: isLive ? 0.72 : 0.45,
      }),
    );
    edges.position.y = height / 2;
    g.add(edges);

    // Subtle mid-face vertical glass seam lines for architectural scale
    if (width > 2.6) {
      const seamMat = new THREE.LineBasicMaterial({ color: 0x5c677a, transparent: true, opacity: 0.25 });
      for (const sx of [-width * 0.18, width * 0.18]) {
        for (const sz of [-depth / 2, depth / 2]) {
          const sg = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(sx, 0, sz),
            new THREE.Vector3(sx, height, sz),
          ]);
          g.add(new THREE.Line(sg, seamMat));
        }
      }
    }
    return g;
  }

  /** Sculptural multi-lobed cellular cluster (Frame 7 organs & Frame 8 dark obsidian blackberry). */
  function buildCellularCluster(seedStr, opts = {}) {
    const {
      lobes = 4,
      spheresPerLobe = 42,
      radiusScale = 1.0,
      sphereRadius = 0.22,
      palette = 'obsidian', // 'obsidian' | 'violet' | 'smoke'
      withFilaments = true,
    } = opts;
    const rng = seededRand(`cluster:${seedStr}`);
    const group = new THREE.Group();

    // Lobe centers forming an organic clustered silhouette
    const lobeCenters = [];
    if (lobes === 4) {
      lobeCenters.push(
        new THREE.Vector3(-0.92, 0.78, 0.08).multiplyScalar(radiusScale),
        new THREE.Vector3(1.02, 0.42, -0.18).multiplyScalar(radiusScale),
        new THREE.Vector3(-0.34, -0.45, 0.48).multiplyScalar(radiusScale),
        new THREE.Vector3(0.84, -0.96, 0.14).multiplyScalar(radiusScale),
      );
    } else {
      for (let i = 0; i < lobes; i++) {
        const a = (i / lobes) * Math.PI * 2 + rng() * 0.5;
        const elev = (rng() - 0.5) * 0.9;
        const dist = (0.38 + rng() * 0.42) * radiusScale;
        lobeCenters.push(new THREE.Vector3(Math.cos(a) * dist, elev * radiusScale, Math.sin(a) * dist));
      }
    }

    const total = lobes * spheresPerLobe;
    const geo = new THREE.SphereGeometry(sphereRadius, 18, 14);
    let mat;
    if (palette === 'violet') {
      mat = new THREE.MeshPhysicalMaterial({
        color: 0x6230a8,
        emissive: 0x260e4d,
        emissiveIntensity: 0.65,
        roughness: 0.22,
        metalness: 0.12,
        clearcoat: 0.85,
        clearcoatRoughness: 0.18,
        transparent: true,
        opacity: 0.88,
      });
    } else if (palette === 'smoke') {
      mat = new THREE.MeshPhysicalMaterial({
        color: 0x4c4a47,
        emissive: 0x121215,
        emissiveIntensity: 0.25,
        roughness: 0.34,
        metalness: 0.18,
        clearcoat: 0.45,
        transparent: true,
        opacity: 0.84,
      });
    } else {
      // Matte-satin dark obsidian blackberry (Frame 8) with studio key-light readability
      mat = new THREE.MeshStandardMaterial({
        color: 0x3b3f47,
        roughness: 0.44,
        metalness: 0.2,
        envMapIntensity: 0.9,
      });
    }

    const inst = new THREE.InstancedMesh(geo, mat, total);
    const dummy = new THREE.Object3D();
    const colorTmp = new THREE.Color();
    const lobeAnchorPoints = [];

    let idx = 0;
    for (let li = 0; li < lobeCenters.length; li++) {
      const center = lobeCenters[li];
      const lobeStretch = new THREE.Vector3(
        (0.75 + rng() * 0.45) * radiusScale,
        (0.68 + rng() * 0.35) * radiusScale,
        (0.65 + rng() * 0.35) * radiusScale,
      );
      const lobePts = [];
      // Pack spheres around an organic ovoid shell (Fibonacci sphere + jitter) so it reads as a dense berry cluster
      const golden = Math.PI * (3 - Math.sqrt(5));
      for (let j = 0; j < spheresPerLobe; j++) {
        const t = (j + 0.5) / spheresPerLobe;
        const y = 1 - 2 * t;
        const r = Math.sqrt(Math.max(0, 1 - y * y));
        const theta = golden * j + li * 1.1;
        const shell = 0.68 + rng() * 0.34;
        const px = center.x + Math.cos(theta) * r * lobeStretch.x * shell;
        const py = center.y + y * lobeStretch.y * shell;
        const pz = center.z + Math.sin(theta) * r * lobeStretch.z * shell;
        dummy.position.set(px, py, pz);
        const sc = 0.78 + rng() * 0.48;
        dummy.scale.setScalar(sc);
        dummy.updateMatrix();
        inst.setMatrixAt(idx, dummy.matrix);

        if (palette === 'violet') {
          colorTmp.setHSL(0.76 + (rng() - 0.5) * 0.05, 0.62, 0.36 + rng() * 0.22);
        } else if (palette === 'smoke') {
          colorTmp.setHSL(0.1 + (rng() - 0.5) * 0.08, 0.08 + rng() * 0.06, 0.24 + rng() * 0.14);
        } else {
          const v = 0.24 + rng() * 0.12;
          colorTmp.setRGB(v, v + 0.006, v + 0.015);
        }
        inst.setColorAt(idx, colorTmp);
        if (j % 5 === 0) lobePts.push(new THREE.Vector3(px, py, pz));
        idx++;
      }
      lobeAnchorPoints.push(lobePts);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    group.add(inst);

    // Crisp silvery connective filaments bridging adjacent lobes (matching Frame 8 mock!)
    if (withFilaments && lobeAnchorPoints.length >= 2) {
      const fPos = [];
      for (let a = 0; a < lobeAnchorPoints.length; a++) {
        for (let b = a + 1; b < lobeAnchorPoints.length; b++) {
          const paList = lobeAnchorPoints[a];
          const pbList = lobeAnchorPoints[b];
          const pairs = Math.min(3, paList.length, pbList.length);
          for (let k = 0; k < pairs; k++) {
            const pA = paList[(k * 2 + b) % paList.length];
            const pB = pbList[(k * 2 + a) % pbList.length];
            if (pA.distanceTo(pB) < 2.6 * radiusScale) {
              fPos.push(pA.x, pA.y, pA.z, pB.x, pB.y, pB.z);
            }
          }
        }
      }
      if (fPos.length) {
        const fg = new THREE.BufferGeometry();
        fg.setAttribute('position', new THREE.Float32BufferAttribute(fPos, 3));
        const fMat = new THREE.LineBasicMaterial({
          color: palette === 'violet' ? 0xb484ff : 0xb8c0cc,
          transparent: true,
          opacity: palette === 'obsidian' ? 0.58 : 0.35,
        });
        group.add(new THREE.LineSegments(fg, fMat));
      }
    }

    return { group, lobeCenters };
  }

  /** Isometric 3D cutaway architectural floorplan room (Frame 7 lower tier). */
  function buildCutawayFloorplan(hostId, width, depth, opts = {}) {
    const { accentViolet = false, isLive = true } = opts;
    const g = new THREE.Group();
    const rng = seededRand(`floorplan:${hostId}`);
    const wallH = 0.68;
    const wallT = 0.08;

    const floorMat = new THREE.MeshStandardMaterial({ color: 0x16181e, roughness: 0.72, metalness: 0.2 });
    const wallMat = new THREE.MeshStandardMaterial({ color: 0x262932, roughness: 0.55, metalness: 0.32 });
    const furnMat = new THREE.MeshStandardMaterial({ color: 0x343844, roughness: 0.48, metalness: 0.48 });

    // Base slab
    const base = new THREE.Mesh(new THREE.BoxGeometry(width, 0.1, depth), floorMat);
    g.add(base);

    // Outer cutaway walls (open top)
    const backWall = new THREE.Mesh(new THREE.BoxGeometry(width, wallH, wallT), wallMat);
    backWall.position.set(0, wallH / 2, -depth / 2 + wallT / 2);
    g.add(backWall);

    const leftWall = new THREE.Mesh(new THREE.BoxGeometry(wallT, wallH, depth), wallMat);
    leftWall.position.set(-width / 2 + wallT / 2, wallH / 2, 0);
    g.add(leftWall);

    const rightWall = new THREE.Mesh(new THREE.BoxGeometry(wallT, wallH, depth), wallMat);
    rightWall.position.set(width / 2 - wallT / 2, wallH / 2, 0);
    g.add(rightWall);

    // Front wall with doorway cut
    const segW = width * 0.36;
    for (const side of [-1, 1]) {
      const fw = new THREE.Mesh(new THREE.BoxGeometry(segW, wallH * 0.72, wallT), wallMat);
      fw.position.set(side * (width / 2 - segW / 2), wallH * 0.36, depth / 2 - wallT / 2);
      g.add(fw);
    }

    // Interior room partition walls
    const partX = [-width * 0.16, width * 0.18];
    for (const px of partX) {
      const pw = new THREE.Mesh(new THREE.BoxGeometry(wallT * 0.85, wallH * 0.85, depth * 0.72), wallMat);
      pw.position.set(px, wallH * 0.425, -depth * 0.08);
      g.add(pw);
    }
    const midZ = new THREE.Mesh(new THREE.BoxGeometry(width * 0.62, wallH * 0.78, wallT * 0.85), wallMat);
    midZ.position.set(-width * 0.06, wallH * 0.39, 0.06);
    g.add(midZ);

    // Miniature server racks, consoles, and glowing status dots inside the rooms
    for (let i = 0; i < 24; i++) {
      const fx = (rng() - 0.5) * (width - 0.5);
      const fz = (rng() - 0.5) * (depth - 0.45);
      const fh = 0.16 + rng() * 0.34;
      const item = new THREE.Mesh(
        new THREE.BoxGeometry(0.16 + rng() * 0.22, fh, 0.14 + rng() * 0.2),
        furnMat,
      );
      item.position.set(fx, 0.05 + fh / 2, fz);
      g.add(item);

      if (isLive && rng() < 0.28) {
        const ledColor = accentViolet && rng() < 0.45 ? 0xb77cff : 0xffbe68;
        const led = new THREE.Mesh(
          new THREE.BoxGeometry(0.05, 0.05, 0.05),
          new THREE.MeshBasicMaterial({ color: ledColor }),
        );
        led.position.set(fx, 0.06 + fh + 0.02, fz);
        g.add(led);
      }
    }

    // Interior warm/violet practical point lights
    if (isLive) {
      const l1 = new THREE.PointLight(accentViolet ? 0xa462ff : 0xffba66, 1.4, width * 1.4, 1.8);
      l1.position.set(-width * 0.22, 0.85, -depth * 0.1);
      g.add(l1);
      const l2 = new THREE.PointLight(0xffb862, 1.1, width * 1.3, 1.8);
      l2.position.set(width * 0.24, 0.8, depth * 0.12);
      g.add(l2);
    }

    // Subtle crisp wireframe top bevel
    const rim = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(width, wallH, depth)),
      new THREE.LineBasicMaterial({ color: accentViolet ? 0x62448c : 0x3b4150, transparent: true, opacity: 0.42 }),
    );
    rim.position.y = wallH / 2;
    g.add(rim);

    return g;
  }

  // ------------------------------------------------------------------ FRAME 1: portrait / placement
  function renderFrame1(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x050608);
    scene.fog = new THREE.FogExp2(0x050608, 0.026);
    bloomPass.strength = 0.62;
    bloomPass.threshold = 0.58;
    controls.minDistance = 7;
    controls.maxDistance = 28;

    // Moody studio lighting + dark matte reflective floor
    scene.environment = getStudioEnvMap();
    scene.add(new THREE.AmbientLight(0x70809c, 0.78));
    const key = new THREE.DirectionalLight(0xdce8fa, 1.45);
    key.position.set(-6, 13, 8);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x6e85a8, 1.05);
    rim.position.set(9, 8, -7);
    scene.add(rim);

    const tex = getSharedTextures();
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(70, 70),
      new THREE.MeshStandardMaterial({
        color: 0x0b0d12,
        map: tex.slate,
        roughness: 0.44,
        metalness: 0.36,
      }),
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    // Top-center framed `whole` title pill + subtitle
    const titleWrap = el('div', 'bav-title-pill');
    const wholeNode = (item.nodes || []).find((n) => n.kind === 'whole');
    const wholeBox = el('div', 'bav-whole-box', wholeNode ? wholeNode.id : 'whole');
    if (wholeNode) {
      wholeBox.style.pointerEvents = 'auto';
      wholeBox.style.cursor = 'pointer';
      wholeBox.title = 'Click to view capacities / vsm';
      wholeBox.addEventListener('click', () => descendFromNode(wholeNode, item));
    }
    titleWrap.append(
      wholeBox,
      el('div', 'bav-subtitle', `${item.rung} / ${item.projection}`),
    );
    overlay.append(titleWrap);

    // Sort hosts: live hosts first (largest placed_parts first), then declared_only / dormant
    const hosts = (item.nodes || []).filter((n) => n.kind === 'host');
    const liveHosts = hosts
      .filter((h) => h.status === 'live')
      .sort((a, b) => Number((b.facts && b.facts.placed_parts) || 0) - Number((a.facts && a.facts.placed_parts) || 0));
    const otherHosts = hosts.filter((h) => h.status !== 'live');

    // Elevated camera angle so back/left host boxes and labels never overlap front ones
    camera.fov = 38;
    camera.updateProjectionMatrix();
    camera.position.set(0.35, 9.4, 17.6);
    controls.target.set(-0.2, 0.35, -0.4);
    controls.update();

    // Curated studio stage positions matching Frame 1 composition with zero label overlap
    const liveSlots = [
      { pos: [0.3, 0, 3.1], size: [4.5, 2.35, 2.95], warm: 1.0, rotY: 0.16 },
      { pos: [6.3, 0, 0.75], size: [3.8, 2.25, 2.65], warm: 0.48, rotY: -0.22 },
      { pos: [0.3, 0, -6.9], size: [2.95, 1.85, 2.2], warm: 0.34, rotY: 0.04 },
      { pos: [5.2, 0, -6.2], size: [2.6, 1.75, 2.0], warm: 0.28, rotY: -0.14 },
    ];
    const otherSlots = [
      { pos: [-4.6, 0, -5.0], size: [1.8, 1.48, 1.7], rotY: 0.28 },
      { pos: [-8.3, 0, -2.5], size: [1.72, 1.42, 1.62], rotY: 0.34 },
      { pos: [-6.8, 0, 2.45], size: [1.65, 1.36, 1.55], rotY: 0.26 },
      { pos: [-3.7, 0, 4.45], size: [1.6, 1.3, 1.5], rotY: 0.2 },
      { pos: [-8.9, 0, -5.2], size: [1.55, 1.28, 1.45], rotY: 0.36 },
    ];

    const roomsGroup = new THREE.Group();
    scene.add(roomsGroup);

    liveHosts.forEach((h, i) => {
      const slot = liveSlots[i] || {
        pos: [(i - 2) * 3.5, 0, -5.8],
        size: [2.4, 1.8, 2.1],
        warm: 0.28,
        rotY: 0,
      };
      const [w, ht, d] = slot.size;
      const room = buildHostGlassRoom(h.id, w, ht, d, {
        isLive: true,
        warmIntensity: slot.warm,
        detailScale: i === 0 ? 1.1 : 0.9,
      });
      room.position.set(...slot.pos);
      room.rotation.y = slot.rotY;
      roomsGroup.add(room);
      registerClickMesh(room, h, item);

      const lbl = el('div', 'bav-lbl is-below');
      lbl.append(document.createTextNode(h.id));
      const placed = Number((h.facts && (h.facts.placed_parts || h.facts.member_count)) || 0);
      const subText = placed > 0 ? `(${h.status} · ${placed} parts)` : `(${h.status || 'live'})`;
      lbl.append(el('span', 'bav-sub', subText));
      addProjectedLabel(lbl, new THREE.Vector3(slot.pos[0], 0.02, slot.pos[2] + d * 0.62), {
        parent: roomsGroup, clickNode: h, clickItem: item,
      });
    });

    otherHosts.forEach((h, i) => {
      const slot = otherSlots[i] || {
        pos: [-7.5 + (i % 3) * 2.1, 0, 4.4 + Math.floor(i / 3) * 2.1],
        size: [1.55, 1.35, 1.5],
        rotY: 0.25,
      };
      const [w, ht, d] = slot.size;
      const room = buildHostGlassRoom(h.id, w, ht, d, { isLive: false, warmIntensity: 0, detailScale: 0.85 });
      room.position.set(...slot.pos);
      room.rotation.y = slot.rotY;
      roomsGroup.add(room);
      registerClickMesh(room, h, item);

      const lbl = el('div', 'bav-lbl is-below is-dim');
      lbl.append(document.createTextNode(h.id));
      lbl.append(el('span', 'bav-sub', `(${String(h.status || 'declared_only').replace(/_/g, ' ')})`));
      addProjectedLabel(lbl, new THREE.Vector3(slot.pos[0], 0.02, slot.pos[2] + d * 0.64), {
        parent: roomsGroup, clickNode: h, clickItem: item,
      });
    });

    let t = 0;
    frameTick = (dt) => {
      if (REDUCED) return;
      t += dt;
      roomsGroup.rotation.y = Math.sin(t * 0.14) * 0.035;
    };
  }

  // ------------------------------------------------------------------ FRAME 2: capacities / vsm
  function renderFrame2(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x03050a);
    scene.environment = null;
    bloomPass.strength = 0.56;
    bloomPass.threshold = 0.52;

    camera.fov = 38;
    camera.updateProjectionMatrix();
    camera.position.set(0.3, 0.35, 12.6);
    controls.target.set(0.0, 0.0, 0.0);
    controls.minDistance = 6;
    controls.maxDistance = 24;
    controls.update();

    scene.add(new THREE.AmbientLight(0x3a6499, 0.8));
    const root = new THREE.Group();
    root.rotation.y = -0.09;
    scene.add(root);

    // Subtle dark-navy tilted glass bounding chamber framing the VSM constellation
    const chamberGeo = new THREE.BoxGeometry(11.6, 6.2, 3.2);
    const chamber = new THREE.Mesh(
      chamberGeo,
      new THREE.MeshBasicMaterial({ color: 0x0c1b33, transparent: true, opacity: 0.12, depthWrite: false, side: THREE.BackSide }),
    );
    root.add(chamber);
    root.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(chamberGeo),
      new THREE.LineBasicMaterial({ color: 0x24497a, transparent: true, opacity: 0.28 }),
    ));

    const tex = getSharedTextures();
    const capCoords = {
      'cap:s1': new THREE.Vector3(-1.95, 1.48, 0.15),
      'cap:s2': new THREE.Vector3(0.08, 1.52, 0.25),
      'cap:s3': new THREE.Vector3(2.38, 1.44, 0.08),
      'cap:s4': new THREE.Vector3(2.48, -0.05, 0.02),
      'cap:metabolism': new THREE.Vector3(1.48, -1.48, 0.18),
      'cap:s5': new THREE.Vector3(-1.85, -1.58, 0.18),
    };

    const nodes = item.nodes || [];
    const edges = item.edges || [];
    const caps = nodes.filter((n) => n.kind === 'capacity');
    const parts = nodes.filter((n) => n.kind !== 'capacity');
    const posMap = new Map();

    // Fresnel cyan glowing glass sphere shader for capacities
    const capVert = `varying vec3 vNormal; varying vec3 vView;
      void main(){ vec4 mv=modelViewMatrix*vec4(position,1.0);
      vNormal=normalize(normalMatrix*normal); vView=normalize(-mv.xyz);
      gl_Position=projectionMatrix*mv; }`;
    const capFrag = `uniform vec3 uCore; uniform vec3 uRim; varying vec3 vNormal; varying vec3 vView;
      void main(){ float f=pow(1.0-max(dot(vNormal,vView),0.0), 1.9);
      vec3 col=mix(uCore, uRim, f); float a=mix(0.45, 0.98, f);
      gl_FragColor=vec4(col, a); }`;

    caps.forEach((c, idx) => {
      const p = capCoords[c.id] || new THREE.Vector3(Math.cos(idx) * 2.2, Math.sin(idx) * 1.5, 0);
      posMap.set(c.id, p);
      const isFocus = c.id === item.focus_id;
      const r = isFocus ? 0.37 : 0.32;
      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uCore: { value: new THREE.Color(isFocus ? 0x1e66ba : 0x16529c) },
          uRim: { value: new THREE.Color(isFocus ? 0xc2ecff : 0x86d4ff) },
        },
        vertexShader: capVert,
        fragmentShader: capFrag,
        transparent: true,
        depthWrite: false,
      });
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(r, 28, 22), mat);
      sphere.position.copy(p);
      root.add(sphere);
      registerClickMesh(sphere, c, item);

      const halo = new THREE.Sprite(new THREE.SpriteMaterial({
        map: tex.cyanGlow,
        transparent: true,
        opacity: isFocus ? 0.58 : 0.44,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      halo.position.copy(p);
      halo.scale.setScalar(isFocus ? 1.52 : 1.28);
      root.add(halo);

      const lbl = el('div', 'bav-lbl is-right', c.id);
      addProjectedLabel(lbl, p.clone().add(new THREE.Vector3(r + 0.12, 0, 0)), {
        parent: root, clickNode: c, clickItem: item,
      });
    });

    // Subtle VSM backbone ring connecting adjacent capacities
    const ringOrder = ['cap:s1', 'cap:s2', 'cap:s3', 'cap:s4', 'cap:metabolism', 'cap:s5'];
    const ringPts = [];
    for (let i = 0; i < ringOrder.length; i++) {
      const a = posMap.get(ringOrder[i]);
      const b = posMap.get(ringOrder[(i + 1) % ringOrder.length]);
      if (a && b) ringPts.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
    if (ringPts.length) {
      const rg = new THREE.BufferGeometry();
      rg.setAttribute('position', new THREE.Float32BufferAttribute(ringPts, 3));
      root.add(new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: 0x3b7bc4, transparent: true, opacity: 0.34 })));
    }

    // Place holder parts cleanly outside the ring based on which capacities they hold
    const leftHolders = [];
    const bottomHolders = [];
    const rightHolders = [];
    parts.forEach((part) => {
      const targets = edges.filter((e) => e.source === part.id).map((e) => e.target);
      if (targets.includes('cap:s2') || targets.includes('cap:metabolism')) {
        bottomHolders.push(part);
      } else if (targets.includes('cap:s3') || targets.includes('cap:s4')) {
        rightHolders.push(part);
      } else {
        leftHolders.push(part);
      }
    });

    const placeHolderCube = (part, p, labelSide) => {
      posMap.set(part.id, p);
      const boxGeo = new THREE.BoxGeometry(0.62, 0.62, 0.62);
      const cube = new THREE.Mesh(boxGeo, new THREE.MeshBasicMaterial({
        color: 0x0b1f3d,
        transparent: true,
        opacity: 0.48,
      }));
      cube.position.copy(p);
      cube.rotation.set(0.18, 0.32, 0);
      root.add(cube);
      registerClickMesh(cube, part, item);

      const wire = new THREE.LineSegments(
        new THREE.EdgesGeometry(boxGeo),
        new THREE.LineBasicMaterial({ color: 0x62b8ff, transparent: true, opacity: 0.85 }),
      );
      wire.position.copy(p);
      wire.rotation.copy(cube.rotation);
      root.add(wire);

      const glow = new THREE.Sprite(new THREE.SpriteMaterial({
        map: tex.cyanGlow,
        transparent: true,
        opacity: 0.32,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      glow.position.copy(p);
      glow.scale.setScalar(1.3);
      root.add(glow);

      const offset = labelSide === 'left' ? new THREE.Vector3(-0.42, 0, 0) : new THREE.Vector3(0.42, 0, 0);
      addProjectedLabel(el('div', `bav-lbl ${labelSide === 'left' ? 'is-left' : 'is-right'}`, part.id), p.clone().add(offset), {
        parent: root, clickNode: part, clickItem: item,
      });
    };

    leftHolders.forEach((part, i) => {
      const span = Math.max(1, leftHolders.length - 1);
      const y = leftHolders.length === 1 ? 0.6 : 2.1 - (i / span) * 3.2;
      const x = -3.15 - (i % 2) * 0.25;
      placeHolderCube(part, new THREE.Vector3(x, y, 0.2), 'left');
    });
    bottomHolders.forEach((part, i) => {
      const spread = (i - (bottomHolders.length - 1) / 2) * 2.2;
      placeHolderCube(part, new THREE.Vector3(0.08 + spread, -2.55, 0.25), 'right');
    });
    rightHolders.forEach((part, i) => {
      const span = Math.max(1, rightHolders.length - 1);
      const y = rightHolders.length === 1 ? 0.4 : 1.6 - (i / span) * 2.8;
      placeHolderCube(part, new THREE.Vector3(4.1, y, 0.15), 'right');
    });

    // Glowing `holds` filaments
    const edgePts = [];
    edges.forEach((e) => {
      const a = posMap.get(e.source);
      const b = posMap.get(e.target);
      if (a && b) edgePts.push(a.x, a.y, a.z, b.x, b.y, b.z);
    });
    if (edgePts.length) {
      const eg = new THREE.BufferGeometry();
      eg.setAttribute('position', new THREE.Float32BufferAttribute(edgePts, 3));
      root.add(new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x6ac8ff, transparent: true, opacity: 0.78 })));
    }

    const capBottom = el('div', 'bav-caption-bottom');
    capBottom.append(document.createTextNode(`${item.rung} / ${item.projection}`));
    overlay.append(capBottom);

    let t = 0;
    frameTick = (dt) => {
      if (REDUCED) return;
      t += dt;
      root.rotation.y = -0.09 + Math.sin(t * 0.28) * 0.05;
    };
  }

  // ------------------------------------------------------------------ FRAME 3: parts / placement (Holder)
  function renderFrame3(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x0b0c0e);
    scene.fog = new THREE.FogExp2(0x0b0c0e, 0.038);
    bloomPass.strength = 0.28;
    bloomPass.threshold = 0.78;

    camera.fov = 34;
    camera.updateProjectionMatrix();
    camera.position.set(0.4, 1.35, 11.4);
    controls.target.set(0.45, -0.35, 0.0);
    controls.minDistance = 5;
    controls.maxDistance = 20;
    controls.update();

    // Studio macro lighting + procedural softbox env map so brushed gunmetal & textured slate pop
    scene.environment = getStudioEnvMap();
    scene.add(new THREE.AmbientLight(0xb2bccd, 1.05));
    const key = new THREE.DirectionalLight(0xf6f9ff, 3.2);
    key.position.set(-4.6, 8.2, 8.2);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xaac0df, 1.9);
    rim.position.set(7.5, 4.8, -3.5);
    scene.add(rim);
    const fill = new THREE.PointLight(0x9aa4b6, 2.2, 26);
    fill.position.set(2.8, 0.8, 7.2);
    scene.add(fill);

    const tex = getSharedTextures();

    // Textured dark studio tabletop
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(42, 42),
      new THREE.MeshStandardMaterial({
        color: 0x2c3038,
        map: tex.slate,
        bumpMap: tex.slate,
        bumpScale: 0.06,
        roughness: 0.72,
        metalness: 0.2,
        envMapIntensity: 0.85,
      }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -2.18;
    scene.add(floor);

    const partNode = (item.nodes || []).find((n) => n.kind !== 'host') || null;
    const hostNode = (item.nodes || []).find((n) => n.kind === 'host') || null;

    if (!partNode) {
      overlay.append(el('div', 'bav-warn-center', 'No focus holder part on this read.'));
      overlay.append(el('div', 'bav-caption-left', 'capacities focus to holding part'));
      return;
    }

    // Hero brushed dark titanium sphere
    const sphereCenter = new THREE.Vector3(hostNode ? -1.15 : 0.0, 0.48, 0.0);
    const sphereR = 2.28;
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(sphereR, 64, 48),
      new THREE.MeshStandardMaterial({
        color: 0x9aa2b0,
        map: tex.metal.albedo,
        bumpMap: tex.metal.bump,
        bumpScale: 0.06,
        roughness: 0.48,
        metalness: 0.52,
        envMapIntensity: 1.35,
      }),
    );
    sphere.position.copy(sphereCenter);
    scene.add(sphere);
    registerClickMesh(sphere, partNode, item);

    const sphereShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(5.6, 5.6),
      new THREE.MeshBasicMaterial({ map: tex.shadow, transparent: true, opacity: 0.85, depthWrite: false }),
    );
    sphereShadow.rotation.x = -Math.PI / 2;
    sphereShadow.position.set(sphereCenter.x, -2.16, sphereCenter.z);
    scene.add(sphereShadow);

    // Clean monospace readout floating across sphere face
    const face = el('div', 'bav-lbl is-sphere-face');
    face.append(el('div', 'bav-face-id', partNode.id));
    const row1 = el('div', 'bav-face-kv');
    row1.append(el('span', '', 'status:'), el('span', '', partNode.status || 'unknown'));
    const row2 = el('div', 'bav-face-kv');
    row2.append(el('span', '', 'kind'), el('span', '', partNode.kind || 'part'));
    face.append(row1, row2);
    addProjectedLabel(face, sphereCenter.clone().add(new THREE.Vector3(-0.08, -0.05, sphereR * 0.92)), {
      clickNode: partNode, clickItem: item,
    });

    // Grounded dark anodized host plinth + runs_on leader line only when host exists in payload
    if (hostNode) {
      const plinthPos = new THREE.Vector3(3.45, -1.72, 0.55);
      const plinthW = 2.68;
      const plinthH = 0.88;
      const plinthD = 1.88;
      const plinthGroup = new THREE.Group();
      plinthGroup.position.copy(plinthPos);
      plinthGroup.rotation.y = -0.22;

      const plinth = new THREE.Mesh(
        new THREE.BoxGeometry(plinthW, plinthH, plinthD),
        new THREE.MeshStandardMaterial({
          color: 0x5c626e,
          map: tex.slate,
          bumpMap: tex.slate,
          bumpScale: 0.04,
          roughness: 0.56,
          metalness: 0.34,
          envMapIntensity: 1.15,
        }),
      );
      plinthGroup.add(plinth);
      const plinthEdge = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(plinthW + 0.01, plinthH + 0.01, plinthD + 0.01)),
        new THREE.LineBasicMaterial({ color: 0x5c6370, transparent: true, opacity: 0.55 }),
      );
      plinthGroup.add(plinthEdge);
      scene.add(plinthGroup);

      const plinthShadow = new THREE.Mesh(
        new THREE.PlaneGeometry(3.8, 2.9),
        new THREE.MeshBasicMaterial({ map: tex.shadow, transparent: true, opacity: 0.78, depthWrite: false }),
      );
      plinthShadow.rotation.x = -Math.PI / 2;
      plinthShadow.position.set(plinthPos.x, -2.16, plinthPos.z);
      scene.add(plinthShadow);

      const hostShort = (hostNode.facts && hostNode.facts.host_id) || hostNode.id.replace(/^part:/, '');
      const plLbl = el('div', 'bav-lbl is-plinth-face');
      plLbl.append(el('div', '', hostShort), el('div', '', hostNode.id));
      registerClickMesh(plinthGroup, { ...hostNode, id: hostShort, kind: 'host' }, item);
      addProjectedLabel(plLbl, plinthPos.clone().add(new THREE.Vector3(-0.08, -0.02, plinthD * 0.55)), {
        clickNode: { ...hostNode, id: hostShort, kind: 'host' }, clickItem: item,
      });

      const edge = item.edges && item.edges[0];
      if (edge) {
        const pStart = new THREE.Vector3(sphereCenter.x, sphereCenter.y - sphereR + 0.1, 0.25);
        const pCorner = new THREE.Vector3(sphereCenter.x, -2.02, 0.38);
        const pEnd = new THREE.Vector3(plinthPos.x - plinthW * 0.48, -2.02, 0.55);
        const curve = new THREE.CurvePath();
        const cornerA = pCorner.clone().add(new THREE.Vector3(0, 0.16, 0));
        const cornerB = pCorner.clone().add(new THREE.Vector3(0.16, 0, 0));
        curve.add(new THREE.LineCurve3(pStart, cornerA));
        curve.add(new THREE.QuadraticBezierCurve3(cornerA, pCorner, cornerB));
        curve.add(new THREE.LineCurve3(cornerB, pEnd));
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 32, 0.017, 8, false),
          new THREE.MeshBasicMaterial({ color: 0xe6ecf5 }),
        );
        scene.add(tube);
        addProjectedLabel(el('div', 'bav-lbl', edge.relation || 'runs_on'), new THREE.Vector3(1.18, -1.78, 0.48));
      }
    }

    overlay.append(el('div', 'bav-caption-left', 'capacities focus to holding part'));

    let t = 0;
    frameTick = (dt) => {
      if (REDUCED) return;
      t += dt;
      sphere.rotation.y = t * 0.065;
    };
  }

  // ------------------------------------------------------------------ FRAME 4: organs / structure
  function renderFrame4(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x030506);
    bloomPass.strength = 0.68;
    bloomPass.threshold = 0.48;

    camera.fov = 38;
    camera.updateProjectionMatrix();
    camera.position.set(0, 0.4, 13.8);
    controls.target.set(0, 0.05, 0);
    controls.minDistance = 6;
    controls.maxDistance = 26;
    controls.update();

    scene.add(new THREE.AmbientLight(0x527285, 0.7));
    const key = new THREE.DirectionalLight(0xaadce0, 1.3);
    key.position.set(-4, 8, 8);
    scene.add(key);

    const organNode = (item.nodes || []).find((n) => n.kind === 'organ');
    const hostNodes = (item.nodes || []).filter((n) => n.kind === 'host');
    const memberNodes = (item.nodes || []).filter((n) => n.kind !== 'organ' && n.kind !== 'host');

    const root = new THREE.Group();
    scene.add(root);
    let membrane = null;

    if (!organNode) {
      overlay.append(el('div', 'bav-warn-center', 'No focus organ on this read.'));
    } else {
      // Smooth indexed organic deformed translucent bioluminescent teal membrane (zero polygonal faceting)
      scene.environment = getStudioEnvMap();
      const memGeo = new THREE.SphereGeometry(3.25, 72, 56);
      const posAttr = memGeo.attributes.position;
      const vTmp = new THREE.Vector3();
      for (let i = 0; i < posAttr.count; i++) {
        vTmp.fromBufferAttribute(posAttr, i);
        const n = vTmp.clone().normalize();
        const bump = 1.0
          + 0.14 * Math.sin(n.x * 2.6 + 0.5) * Math.cos(n.y * 2.1)
          + 0.09 * Math.cos(n.y * 3.1 - n.z * 2.2)
          + 0.07 * Math.sin(n.z * 2.8 + n.x * 1.9);
        vTmp.multiplyScalar(bump);
        vTmp.x *= 1.14;
        vTmp.z *= 0.68;
        posAttr.setXYZ(i, vTmp.x, vTmp.y, vTmp.z);
      }
      memGeo.computeVertexNormals();

      const memMat = new THREE.ShaderMaterial({
        uniforms: {
          uInner: { value: new THREE.Color(0x052826) },
          uRim: { value: new THREE.Color(0x28d6c2) },
        },
        vertexShader: `varying vec3 vN; varying vec3 vV;
          void main(){ vec4 mv=modelViewMatrix*vec4(position,1.0);
          vN=normalize(normalMatrix*normal); vV=normalize(-mv.xyz);
          gl_Position=projectionMatrix*mv; }`,
        fragmentShader: `uniform vec3 uInner; uniform vec3 uRim; varying vec3 vN; varying vec3 vV;
          void main(){ float f=pow(1.0-abs(dot(vN,vV)), 2.2);
          vec3 col=mix(uInner, uRim, f); float a=mix(0.32, 0.88, f);
          gl_FragColor=vec4(col, a); }`,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      membrane = new THREE.Mesh(memGeo, memMat);
      root.add(membrane);
      // Lower priority (-1) so inner hub/spoke spheres inside the translucent membrane win clicks first
      registerClickMesh(membrane, organNode, item, -1);

      const orgTitle = el('div', 'bav-lbl is-organ-title');
      orgTitle.append(el('div', '', organNode.id));
      if (organNode.label && organNode.label !== organNode.id) {
        orgTitle.append(el('span', 'bav-sub', `${organNode.label}${writtenOn(organNode.facts && organNode.facts.written_at)}`));
      }
      addProjectedLabel(orgTitle, new THREE.Vector3(0, 2.55, 0.3), {
        parent: root, clickNode: organNode, clickItem: item,
      });

      // Inner hub-and-spoke glowing teal nodes inside membrane (cap spokes to 5 so none overlap)
      const explicitHubId = organNode.facts && organNode.facts.hub;
      const { hub: hubNode, spokes, pickedBy } = core.pickSpokes(memberNodes, organNode, item.focus_id, 5);
      noteDrawn('members', spokes.length + (hubNode ? 1 : 0), { picked_by: pickedBy });

      const nodeMat = new THREE.ShaderMaterial({
        uniforms: {
          uInner: { value: new THREE.Color(0x0a3836) },
          uRim: { value: new THREE.Color(0x52f2de) },
        },
        vertexShader: `varying vec3 vN; varying vec3 vV;
          void main(){ vec4 mv=modelViewMatrix*vec4(position,1.0);
          vN=normalize(normalMatrix*normal); vV=normalize(-mv.xyz);
          gl_Position=projectionMatrix*mv; }`,
        fragmentShader: `uniform vec3 uInner; uniform vec3 uRim; varying vec3 vN; varying vec3 vV;
          void main(){ float f=pow(1.0-max(dot(vN,vV),0.0), 1.6);
          gl_FragColor=vec4(mix(uInner, uRim, f), mix(0.62, 0.96, f)); }`,
        transparent: true,
        depthWrite: false,
      });

      const hubPos = new THREE.Vector3(0.0, -0.18, 0.25);
      if (hubNode) {
        const hm = new THREE.Mesh(new THREE.SphereGeometry(0.66, 28, 22), nodeMat);
        hm.position.copy(hubPos);
        root.add(hm);
        registerClickMesh(hm, hubNode, item, 1);
        const lbl = el('div', 'bav-lbl');
        lbl.append(document.createTextNode(hubNode.id));
        if (explicitHubId && hubNode.id === explicitHubId) {
          lbl.append(el('span', 'bav-sub', '(hub)'));
        }
        addProjectedLabel(lbl, hubPos.clone().add(new THREE.Vector3(0, 0, 0.4)), {
          parent: root, clickNode: hubNode, clickItem: item,
        });
      }

      const spokeCoords = [
        new THREE.Vector3(-1.82, 1.18, 0.2),
        new THREE.Vector3(1.92, 1.15, 0.15),
        new THREE.Vector3(-2.12, -1.22, 0.2),
        new THREE.Vector3(2.05, -1.18, 0.15),
        new THREE.Vector3(0.05, -2.08, 0.15),
      ];
      const linePts = [];
      spokes.forEach((m, i) => {
        const p = spokeCoords[i];
        const sm = new THREE.Mesh(new THREE.SphereGeometry(0.46, 22, 18), nodeMat);
        sm.position.copy(p);
        root.add(sm);
        registerClickMesh(sm, m, item, 1);
        linePts.push(hubPos.x, hubPos.y, hubPos.z, p.x, p.y, p.z);
        addProjectedLabel(el('div', 'bav-lbl', m.id), p.clone().add(new THREE.Vector3(0, 0, 0.35)), {
          parent: root, clickNode: m, clickItem: item,
        });
      });
      if (linePts.length) {
        const lg = new THREE.BufferGeometry();
        lg.setAttribute('position', new THREE.Float32BufferAttribute(linePts, 3));
        root.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x3adcc9, transparent: true, opacity: 0.72 })));
      }
    }

    // Separate external architectural glass host rooms OUTSIDE the membrane
    const hostSlots = [
      { pos: [-5.15, -0.85, 0.1], rotY: 0.36, note: true },
      { pos: [5.15, -0.75, 0.1], rotY: -0.36, note: false },
      { pos: [-5.25, 2.05, -0.4], rotY: 0.32, note: false },
      { pos: [5.25, 2.05, -0.4], rotY: -0.32, note: false },
    ];
    noteDrawn('hosts', Math.min(hostNodes.length, 4), hostNodes.length > 4 ? { picked_by: 'first by id' } : {});
    hostNodes.slice(0, 4).forEach((h, i) => {
      const slot = hostSlots[i];
      const hostLive = h.status === 'live';
      const room = buildHostGlassRoom(h.id, 2.45, 1.85, 2.05, { isLive: hostLive, warmIntensity: hostLive ? 0.14 : 0, detailScale: 0.9 });
      room.position.set(...slot.pos);
      room.rotation.y = slot.rotY;
      root.add(room);
      registerClickMesh(room, h, item, 0);

      const lbl = el('div', 'bav-lbl is-below is-host-note');
      lbl.append(el('div', '', h.id));
      if (slot.note) {
        lbl.append(el('span', 'bav-sub', 'Hosts are not'));
        lbl.append(el('span', 'bav-sub', 'organ members'));
      }
      if (!hostLive) lbl.append(el('span', 'bav-sub', h.status === 'declared_only' || !h.status ? '(declared, not observed)' : `(${h.status})`));
      addProjectedLabel(lbl, new THREE.Vector3(slot.pos[0], slot.pos[1] - 0.12, slot.pos[2] + 0.9), {
        parent: root, clickNode: h, clickItem: item,
      });
    });

    const cap = el('div', 'bav-caption-bottom');
    const unseen = hostNodes.length && !hostNodes.some((h) => h.status === 'live') ? ' · hosts declared, not observed' : '';
    cap.append(el('span', 'bav-rule'), document.createTextNode(`${item.rung} / ${item.projection}${unseen}`), el('span', 'bav-rule right'));
    overlay.append(cap);

    let t = 0;
    frameTick = (dt) => {
      if (REDUCED) return;
      t += dt;
      if (membrane) membrane.rotation.y = Math.sin(t * 0.25) * 0.08;
      root.rotation.y = Math.sin(t * 0.18) * 0.04;
    };
  }

  // ------------------------------------------------------------------ FRAME 5: parts / status (Organ Members)
  function renderFrame5(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x07080a);
    bloomPass.strength = 0.18;
    bloomPass.threshold = 0.85;
    camera.position.set(0, 0, 12);
    controls.target.set(0, 0, 0);
    controls.update();

    // Subtle dark ambient depth particles behind the precision schematic
    const pCount = 120;
    const pArr = new Float32Array(pCount * 3);
    const rng = seededRand(`f5:${item.focus_id || ''}`);
    for (let i = 0; i < pCount; i++) {
      pArr[i * 3] = (rng() - 0.5) * 18;
      pArr[i * 3 + 1] = (rng() - 0.5) * 10;
      pArr[i * 3 + 2] = (rng() - 0.5) * 4;
    }
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.Float32BufferAttribute(pArr, 3));
    scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: 0x3a4250, size: 0.05, transparent: true, opacity: 0.45 })));

    schematic.style.display = 'block';
    const W = 1280;
    const H = 720;
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('class', 'bav-sch-svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

    // Subtle top-left title + bottom-left transient note
    const mkTxt = (x, y, txt, fill, size, anchor = 'start', weight = '400') => {
      const t = document.createElementNS(svgNS, 'text');
      t.setAttribute('x', x);
      t.setAttribute('y', y);
      t.setAttribute('fill', fill);
      t.setAttribute('font-family', 'IBM Plex Mono, monospace');
      t.setAttribute('font-size', String(size));
      t.setAttribute('font-weight', weight);
      t.setAttribute('text-anchor', anchor);
      t.textContent = txt;
      return t;
    };

    svg.append(mkTxt(48, 86, `${item.rung} / ${item.projection}`, '#cfd6e2', 18));
    if (item.focus_id) {
      svg.append(mkTxt(248, 86, `· ${item.focus_id}`, '#778194', 14));
    }
    svg.append(mkTxt(48, H - 72, 'transient parts omitted', '#7e8696', 14));

    // Cap visually shown schematic boxes cleanly (up to 6 live + 2 dim), expanding along strongest internal flows
    // from hub/holder so large organs draw real wiring instead of disconnected boxes.
    const allNodes = item.nodes || [];
    const pickFn = window.OrionBodyVoyageCore && window.OrionBodyVoyageCore.pickMemberBoxes;
    const picked = pickFn
      ? pickFn(allNodes, item.edges || [], 6, 2)
      : { shown: allNodes.slice(0, 8), pickedBy: 'live ones first, then up to 2 dim' };
    const shown = picked.shown;
    const shownSet = new Set(shown.map((n) => n.id));
    const membersKey = ((item.counts || []).find((c) => !c.what.startsWith('flows')) || {}).what;
    if (membersKey) noteDrawn(membersKey, shown.length, { picked_by: picked.pickedBy });

    // Staggered architectural schematic grid coordinates (exact Frame 5 v2 clean cascading flow)
    const liveSlots = [
      { x: 86, y: 152, w: 212, h: 100 },
      { x: 364, y: 174, w: 190, h: 66 },
      { x: 626, y: 172, w: 266, h: 64 },
      { x: 484, y: 374, w: 224, h: 66 },
      { x: 760, y: 294, w: 222, h: 66 },
      { x: 444, y: 506, w: 288, h: 66 },
      { x: 108, y: 350, w: 236, h: 66 },
      { x: 108, y: 484, w: 236, h: 66 },
    ];
    const dimSlots = [
      { x: 966, y: 364, w: 256, h: 86 },
      { x: 966, y: 496, w: 242, h: 86 },
    ];

    const boxMap = new Map();
    const liveShown = shown.filter((n) => n.status === 'live');
    const dimShown = shown.filter((n) => n.status !== 'live');

    liveShown.forEach((n, i) => {
      const s = liveSlots[i % liveSlots.length];
      boxMap.set(n.id, { node: n, ...s });
    });
    dimShown.forEach((n, i) => {
      const s = dimSlots[i % dimSlots.length];
      boxMap.set(n.id, { node: n, ...s });
    });

    // Draw only real intra-organ flows from the live payload (never invent synthetic edges)
    const realEdges = (item.edges || []).filter((e) => shownSet.has(e.source) && shownSet.has(e.target));
    const tracePairs = [...realEdges].sort((a, b) => (b.weight || 0) - (a.weight || 0))
      .slice(0, 14).map((e) => [e.source, e.target]);
    noteDrawn('flows between them', tracePairs.length, { picked_by: 'both ends drawn, highest weight' });

    const edgeLayer = document.createElementNS(svgNS, 'g');
    tracePairs.forEach(([srcId, dstId]) => {
      const a = boxMap.get(srcId);
      const b = boxMap.get(dstId);
      if (!a || !b) return;
      const ax = a.x + a.w / 2;
      const ay = a.y + a.h / 2;
      const bx = b.x + b.w / 2;
      const by = b.y + b.h / 2;
      const isDim = a.node.status !== 'live' || b.node.status !== 'live';
      const stroke = isDim ? '#474e5a' : '#7b8391';
      let d;
      let jx = null;
      let jy = null;
      if (Math.abs(ay - by) < 52) {
        const sx = ax < bx ? a.x + a.w : a.x;
        const ex = ax < bx ? b.x : b.x + b.w;
        const my = (ay + by) / 2;
        d = `M ${sx} ${my} L ${ex} ${my}`;
      } else if (Math.abs(ax - bx) < 60) {
        const sy = ay < by ? a.y + a.h : a.y;
        const ey = ay < by ? b.y : b.y + b.h;
        const mx = (ax + bx) / 2;
        d = `M ${mx} ${sy} L ${mx} ${ey}`;
      } else {
        const sy = ay < by ? a.y + a.h : a.y;
        const ex = ax < bx ? b.x : b.x + b.w;
        jx = ax;
        jy = by;
        d = `M ${ax} ${sy} L ${jx} ${jy} L ${ex} ${by}`;
      }
      const path = document.createElementNS(svgNS, 'path');
      path.setAttribute('d', d);
      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', stroke);
      path.setAttribute('stroke-width', '1.35');
      edgeLayer.append(path);

      if (jx != null) {
        const ring = document.createElementNS(svgNS, 'circle');
        ring.setAttribute('cx', jx);
        ring.setAttribute('cy', jy);
        ring.setAttribute('r', '4.2');
        ring.setAttribute('fill', '#07080a');
        ring.setAttribute('stroke', stroke);
        ring.setAttribute('stroke-width', '1.35');
        edgeLayer.append(ring);
      }
    });
    svg.append(edgeLayer);

    // Draw crisp schematic part plates with tiny corner status squares
    const cardLayer = document.createElementNS(svgNS, 'g');
    boxMap.forEach(({ node, x, y, w, h }) => {
      const isLive = node.status === 'live';
      const isHub = Boolean(node.facts && node.facts.is_hub);
      const grp = document.createElementNS(svgNS, 'g');
      grp.style.cursor = 'pointer';
      grp.addEventListener('click', () => descendFromNode(node, item));

      const rect = document.createElementNS(svgNS, 'rect');
      rect.setAttribute('x', x);
      rect.setAttribute('y', y);
      rect.setAttribute('width', w);
      rect.setAttribute('height', h);
      rect.setAttribute('rx', '4');
      rect.setAttribute('fill', isLive ? '#12151b' : '#0c0e12');
      rect.setAttribute('stroke', isHub ? '#eef3ff' : (isLive ? '#7f8999' : '#323844'));
      rect.setAttribute('stroke-width', isHub ? '1.8' : '1.2');
      grp.append(rect);

      // Tiny top-left corner status marker square (exact Frame 5 v2 motif!)
      const sq = document.createElementNS(svgNS, 'rect');
      sq.setAttribute('x', x - 5);
      sq.setAttribute('y', y - 5);
      sq.setAttribute('width', '11');
      sq.setAttribute('height', '11');
      sq.setAttribute('fill', '#07080a');
      sq.setAttribute('stroke', isLive ? '#c9d2e0' : '#4a5260');
      sq.setAttribute('stroke-width', '1.25');
      grp.append(sq);

      const labelTxt = node.id.length > 26 ? `${node.id.slice(0, 24)}…` : node.id;
      grp.append(mkTxt(x + 14, y + (isLive ? h / 2 + 5 : 34), labelTxt, isLive ? '#e6ecf6' : '#6e7685', 13.5, 'start', isHub ? '500' : '400'));
      if (!isLive) {
        grp.append(mkTxt(x + 14, y + 58, `(${node.status || 'dim'}, dim)`, '#58606e', 12));
      }
      cardLayer.append(grp);
    });
    svg.append(cardLayer);

    schematic.append(svg);
  }

  // ------------------------------------------------------------------ FRAME 6: flows / structure
  function renderFrame6(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x040507);
    bloomPass.strength = 0.22;
    bloomPass.threshold = 0.85;
    camera.position.set(0, 0, 12);
    controls.target.set(0, 0, 0);
    controls.update();

    schematic.style.display = 'block';
    const W = 1280;
    const H = 720;
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('class', 'bav-sch-svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

    // Arrowhead marker definition
    const defs = document.createElementNS(svgNS, 'defs');
    const marker = document.createElementNS(svgNS, 'marker');
    marker.setAttribute('id', 'bavArrow');
    marker.setAttribute('viewBox', '0 0 10 10');
    marker.setAttribute('refX', '8');
    marker.setAttribute('refY', '5');
    marker.setAttribute('markerWidth', '7');
    marker.setAttribute('markerHeight', '7');
    marker.setAttribute('orient', 'auto-start-reverse');
    const poly = document.createElementNS(svgNS, 'path');
    poly.setAttribute('d', 'M 0 1.2 L 9 5 L 0 8.8 z');
    poly.setAttribute('fill', '#dfe6f2');
    marker.append(poly);
    defs.append(marker);
    svg.append(defs);

    const mkTxt = (x, y, txt, fill, size, anchor = 'middle', weight = '400') => {
      const t = document.createElementNS(svgNS, 'text');
      t.setAttribute('x', x);
      t.setAttribute('y', y);
      t.setAttribute('fill', fill);
      t.setAttribute('font-family', 'IBM Plex Mono, monospace');
      t.setAttribute('font-size', String(size));
      t.setAttribute('font-weight', weight);
      t.setAttribute('text-anchor', anchor);
      t.textContent = txt;
      return t;
    };

    // The payload lists edges by id. Draw the heaviest, around the asked-for part or, with none, the busiest one here.
    const edges = [...(item.edges || [])].sort((a, b) => (b.weight || 0) - (a.weight || 0));
    const touches = new Map();
    edges.forEach((e) => [e.source, e.target].forEach((id) => touches.set(id, (touches.get(id) || 0) + 1)));
    const busiest = [...touches.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))[0];
    const focusId = item.focus_id || (busiest ? busiest[0] : ((item.nodes && item.nodes[0]) ? item.nodes[0].id : ''));
    const incoming = edges.filter((e) => e.target === focusId && e.source !== focusId);
    const outgoing = edges.filter((e) => e.source === focusId && e.target !== focusId);

    // Focused center-upper obsidian box (exact Frame 6 v2 composition!)
    const center = { x: 476, y: 158, w: 264, h: 86 };
    const drawBox = (x, y, w, h, label, primary = false) => {
      const g = document.createElementNS(svgNS, 'g');
      g.style.cursor = 'pointer';
      g.addEventListener('click', () => {
        const targetNode = (item.nodes || []).find((n) => n.id === label) || { id: label, kind: 'service' };
        descendFromNode(targetNode, item);
      });
      const r = document.createElementNS(svgNS, 'rect');
      r.setAttribute('x', x);
      r.setAttribute('y', y);
      r.setAttribute('width', w);
      r.setAttribute('height', h);
      r.setAttribute('rx', '7');
      r.setAttribute('fill', primary ? '#0e1118' : '#090b10');
      r.setAttribute('stroke', primary ? '#eef3ff' : '#a6b0c2');
      r.setAttribute('stroke-width', primary ? '2' : '1.35');
      g.append(r);
      const short = label.length > 31 ? `${label.slice(0, 29)}…` : label;
      g.append(mkTxt(x + w / 2, y + h / 2 + 5, short, primary ? '#ffffff' : '#e6ecf6', primary ? 15.5 : 13.5, 'middle', primary ? '500' : '400'));
      svg.append(g);
    };

    const drawFlowPath = (d, labelText, lx, ly, anchor = 'middle') => {
      const p = document.createElementNS(svgNS, 'path');
      p.setAttribute('d', d);
      p.setAttribute('fill', 'none');
      p.setAttribute('stroke', '#cfd8e6');
      p.setAttribute('stroke-width', '1.6');
      p.setAttribute('marker-end', 'url(#bavArrow)');
      svg.append(p);

      const trim = labelText.length > 68 ? `${labelText.slice(0, 66)}…` : labelText;
      svg.append(mkTxt(lx, ly, trim, '#c5cfdf', 10.8, anchor));
    };

    // Draw incoming arrows from the left (non-overlapping above/below labels)
    incoming.slice(0, 2).forEach((e, i) => {
      const yy = center.y + 30 + i * 28;
      const ly = i === 0 ? yy - 18 : yy + 22;
      drawFlowPath(`M 150 ${yy} L ${center.x - 6} ${yy}`, `${e.id} from ${e.source}`, 290, ly, 'middle');
    });

    // Place outgoing targets in crisp non-overlapping Frame 6 v2 positions:
    const outSlots = [
      { x: 856, y: 92, w: 236, h: 52, mode: 'top-right' },
      { x: 874, y: 244, w: 292, h: 54, mode: 'mid-right' },
      { x: 862, y: 364, w: 344, h: 54, mode: 'low-right' },
      { x: 472, y: 478, w: 332, h: 52, mode: 'bottom' },
      { x: 96, y: 432, w: 236, h: 54, mode: 'bot-left' },
      { x: 96, y: 274, w: 236, h: 52, mode: 'mid-left' },
    ];

    noteDrawn('flows', Math.min(incoming.length, 2) + Math.min(outgoing.length, outSlots.length), {
      picked_by: `highest weight at ${focusId}, up to 2 in and ${outSlots.length} out`,
    });
    outgoing.slice(0, outSlots.length).forEach((e, i) => {
      const s = outSlots[i];
      drawBox(s.x, s.y, s.w, s.h, e.target, false);
      if (s.mode === 'top-right') {
        const tx = s.x + s.w * 0.48;
        const ty = s.y + s.h + 5;
        const d = `M ${center.x + center.w} ${center.y + 42} L ${tx - 12} ${center.y + 42} Q ${tx} ${center.y + 42} ${tx} ${center.y + 30} L ${tx} ${ty}`;
        drawFlowPath(d, `${e.id} to ${e.target}`, s.x + s.w * 0.42, s.y - 16, 'middle');
      } else if (s.mode === 'mid-right') {
        const y0 = center.y + center.h;
        const x0 = center.x + center.w * 0.72;
        const ty = s.y + s.h / 2;
        const d = `M ${x0} ${y0} L ${x0} ${ty - 12} Q ${x0} ${ty} ${x0 + 12} ${ty} L ${s.x - 6} ${ty}`;
        drawFlowPath(d, e.id, s.x + s.w * 0.35, s.y - 14, 'middle');
      } else if (s.mode === 'low-right') {
        const y0 = center.y + center.h;
        const x0 = center.x + center.w * 0.72;
        const ty = s.y + s.h / 2;
        const d = `M ${x0} ${y0} L ${x0} ${ty - 14} Q ${x0} ${ty} ${x0 + 14} ${ty} L ${s.x - 6} ${ty}`;
        drawFlowPath(d, e.id, s.x + s.w * 0.32, s.y - 14, 'middle');
      } else if (s.mode === 'bottom') {
        const x0 = center.x + center.w * 0.54;
        const d = `M ${x0} ${center.y + center.h} L ${x0} ${s.y - 6}`;
        drawFlowPath(d, e.id, s.x + s.w * 0.5, s.y - 26, 'middle');
      } else if (s.mode === 'bot-left') {
        const x0 = center.x + center.w * 0.32;
        const midX = s.x + s.w + 95;
        const midY = s.y - 36;
        const ty = s.y + s.h / 2;
        const d = `M ${x0} ${center.y + center.h} L ${x0} ${midY - 12} Q ${x0} ${midY} ${x0 - 12} ${midY} L ${midX + 12} ${midY} Q ${midX} ${midY} ${midX} ${midY + 12} L ${midX} ${ty - 12} Q ${midX} ${ty} ${midX - 12} ${ty} L ${s.x + s.w + 6} ${ty}`;
        drawFlowPath(d, e.id, s.x + s.w * 0.52, s.y - 16, 'middle');
      } else {
        const ty = s.y + s.h / 2;
        const midX = center.x - 54;
        const d = `M ${center.x} ${center.y + 62} L ${midX + 12} ${center.y + 62} Q ${midX} ${center.y + 62} ${midX} ${center.y + 74} L ${midX} ${ty - 12} Q ${midX} ${ty} ${midX - 12} ${ty} L ${s.x + s.w + 6} ${ty}`;
        drawFlowPath(d, e.id, s.x + s.w * 0.52, s.y - 14, 'middle');
      }
    });

    // Draw focus box on top of lines
    if (focusId) drawBox(center.x, center.y, center.w, center.h, focusId, true);

    schematic.append(svg);

    // Prominent Amber UNREAD Banner matching Frame 6 v2!
    const unread = unreadSummary(item, data);
    if (unread.length) {
      const txt = unread.map((u) => `UNREAD ${u.source}`).join(' ; ');
      overlay.append(el('div', 'bav-unread-amber', txt));
    }

    const cap = el('div', 'bav-caption-bottom');
    cap.append(document.createTextNode(`${item.rung} / ${item.projection}`));
    overlay.append(cap);
  }

  // ------------------------------------------------------------------ FRAME 7: organs / placement
  function renderFrame7(item) {
    canvas.style.display = 'block';
    scene.background = new THREE.Color(0x050609);
    bloomPass.strength = 0.65;
    bloomPass.threshold = 0.52;

    camera.fov = 38;
    camera.updateProjectionMatrix();
    camera.position.set(0, 0.85, 16.2);
    controls.target.set(0, -0.1, 0);
    controls.minDistance = 8;
    controls.maxDistance = 30;
    controls.update();

    scene.environment = getStudioEnvMap();
    scene.add(new THREE.AmbientLight(0x7c7894, 0.85));
    const key = new THREE.DirectionalLight(0xebe4ff, 2.15);
    key.position.set(-6, 10, 9);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x9a72eb, 1.55);
    rim.position.set(8, 6, -6);
    scene.add(rim);

    // Top hairline title
    const topTitle = el('div', 'bav-hairline-top');
    topTitle.append(el('div', 'bav-hl-txt', `${item.rung} / ${item.projection}`), el('div', 'bav-hl-bar'));
    overlay.append(topTitle);

    // Middle dashed divider
    const midDiv = el('div', 'bav-divider-mid');
    midDiv.append(el('span', '', 'hosts (rooms)'));
    overlay.append(midDiv);

    const size = (o) => Number((o.facts && o.facts.member_count) || 0);
    const organs = (item.nodes || []).filter((n) => n.kind === 'organ')
      .sort((a, b) => size(b) - size(a) || (a.id < b.id ? -1 : 1)).slice(0, 6);
    const hosts = (item.nodes || []).filter((n) => n.kind === 'host' && n.status === 'live').slice(0, 4);
    const displayHosts = hosts.length ? hosts : (item.nodes || []).filter((n) => n.kind === 'host').slice(0, 2);

    noteDrawn('organs', organs.length, { picked_by: 'largest first' });
    noteDrawn('hosts', displayHosts.length, { picked_by: 'live ones first' });

    const tex = getSharedTextures();
    const organPositions = new Map();
    const organClusters = [];
    const span = Math.max(1, organs.length - 1);
    const spreadX = Math.min(13.8, organs.length * 2.5);

    organs.forEach((o, i) => {
      const x = organs.length === 1 ? 0 : -spreadX / 2 + (i / span) * spreadX;
      const y = 2.02 + (i % 2 === 0 ? 0.1 : -0.08);
      const z = Math.cos((i / Math.max(1, span) - 0.5) * Math.PI) * 0.35;
      const pos = new THREE.Vector3(x, y, z);
      organPositions.set(o.id, pos);

      const totalM = Math.max(1, Number((o.facts && o.facts.member_count) || 1));
      const liveM = Number((o.facts && (o.facts.live_members || o.facts.live)) || 0);
      const isBright = (liveM / totalM) >= 0.5;
      const scale = Math.min(0.95, 0.62 + Math.log2(1 + totalM) * 0.055);

      const { group } = buildCellularCluster(o.id, {
        lobes: 6,
        spheresPerLobe: 22,
        radiusScale: 0.76 * scale,
        sphereRadius: 0.175 * scale,
        palette: isBright ? 'violet' : 'smoke',
        withFilaments: false,
      });
      group.position.copy(pos);
      scene.add(group);
      registerClickMesh(group, o, item);
      organClusters.push({ group, phase: i * 0.9 });

      if (isBright) {
        const halo = new THREE.Sprite(new THREE.SpriteMaterial({
          map: tex.violetGlow,
          transparent: true,
          opacity: 0.46,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }));
        halo.position.copy(pos);
        halo.scale.setScalar(2.6 * scale);
        scene.add(halo);
      }

      const pill = el('div', `bav-lbl is-pill ${isBright ? 'is-violet' : 'is-muted'}`, o.id);
      addProjectedLabel(pill, new THREE.Vector3(x, y - 1.38, z), { clickNode: o, clickItem: item });
    });

    // Graceful arched parabolic organ-to-organ flows (only real organ_flows from the atlas)
    const edges = (item.edges || []).filter((e) => e.source !== e.target && organPositions.has(e.source) && organPositions.has(e.target));
    edges.sort((a, b) => (b.weight || 0) - (a.weight || 0));
    noteDrawn('flows between these organs', Math.min(edges.length, 10), { total: edges.length, picked_by: 'highest weight' });
    edges.slice(0, 10).forEach((e, idx) => {
      const a = organPositions.get(e.source);
      const b = organPositions.get(e.target);
      if (!a || !b) return;
      const mid = a.clone().lerp(b, 0.5);
      const dist = a.distanceTo(b);
      mid.y += (idx % 2 === 0 ? 0.75 : -0.82) * Math.min(1.5, dist * 0.28);
      mid.z += 0.65;
      const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
      const pts = curve.getPoints(32);
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({
        color: 0xb57bff,
        transparent: true,
        opacity: 0.76,
      }));
      scene.add(line);
    });

    // Lower Tier: Isometric 3D cutaway architectural host rooms with crisp separation
    const hSpan = Math.max(1, displayHosts.length - 1);
    const roomW = displayHosts.length >= 3 ? 3.55 : 4.4;
    const hSpread = Math.min(10.6, displayHosts.length * (roomW + 0.95) - (roomW + 0.95));
    displayHosts.forEach((h, i) => {
      const hx = displayHosts.length === 1 ? 0 : -hSpread / 2 + (i / hSpan) * hSpread;
      const hy = -2.35;
      const isLiveHost = h.status === 'live';
      const room = buildCutawayFloorplan(h.id, roomW, 2.35, {
        accentViolet: isLiveHost,
        isLive: isLiveHost,
      });
      room.position.set(hx, hy, 0.35);
      room.rotation.x = 0.56;
      room.rotation.y = i === 0 ? 0.12 : (i === displayHosts.length - 1 ? -0.12 : 0);
      scene.add(room);
      registerClickMesh(room, h, item);

      const pill = el('div', `bav-lbl is-pill ${isLiveHost ? 'is-violet' : 'is-muted'}`, h.id);
      addProjectedLabel(pill, new THREE.Vector3(hx, hy - 1.18, 1.35), { clickNode: h, clickItem: item });
    });

    // Bottom legend capsule
    const legend = el('div', 'bav-legend-pill');
    const l1 = el('span');
    l1.append(el('i', 'bav-dot violet'), document.createTextNode('live (brighter)'));
    const l2 = el('span');
    l2.append(el('i', 'bav-dot muted'), document.createTextNode('dormant (dimmer)'));
    legend.append(l1, l2);
    overlay.append(legend);

    let t = 0;
    frameTick = (dt) => {
      if (REDUCED) return;
      t += dt;
      for (const c of organClusters) {
        c.group.rotation.y = Math.sin(t * 0.25 + c.phase) * 0.16;
      }
    };
  }

  // ------------------------------------------------------------------ FRAME 8: organs / time (4D Split)
  function renderFrame8(item) {
    canvas.style.display = 'block';
    timeView.style.display = 'flex';
    bloomPass.strength = 0.72;
    bloomPass.threshold = 0.55;

    const nowAsOf = (activeLensPayload && activeLensPayload.atlas_as_of) || (data && data.atlas_as_of) || '';
    const allTimeline = Array.isArray(item.timeline) ? item.timeline : [];
    const cutover = item.cutover_date || (data && data.cutover_date) || '2026-11-15';
    const hasPreCutover = allTimeline.some((t) => (t.date || '') < cutover || t.id_space === 'member_hash');
    const timeline = showPreCutover
      ? allTimeline
      : allTimeline.filter((t) => (t.date || '') >= cutover && t.id_space !== 'member_hash');
    const visibleTimeline = timeline.length ? timeline : allTimeline;

    const isArchiveDiffTime = (item.rung === 'flows' || item.rung === 'capacities')
      && Boolean(item.wired && (item.wired.born || item.wired.gone));
    if (isArchiveDiffTime && item.join_at) {
      const matchIdx = visibleTimeline.findIndex((t) => t.date === String(item.join_at).slice(0, 10) || t.taken_at === item.join_at);
      if (matchIdx >= 0) selectedSnapIdx = matchIdx;
    }
    if (selectedSnapIdx < 0 || selectedSnapIdx >= visibleTimeline.length) {
      selectedSnapIdx = visibleTimeline.length - 1;
    }
    const activeSnap = visibleTimeline[selectedSnapIdx] || null;
    const isPartsTime = item.rung === 'parts';
    const isListDiffTime = isPartsTime || isArchiveDiffTime;
    const organNode = (item.nodes || []).find((n) => n.kind === 'organ') || null;
    const organId = (organNode && organNode.id) || item.focus_id || null;
    const organNameNow = (organNode && organNode.label && organNode.label !== organNode.id) ? organNode.label : '';
    const nowMembers = Number((organNode && organNode.facts && (organNode.facts.now_members || organNode.facts.member_count)) || (activeSnap && activeSnap.now_members) || 0);
    const thenMembers = activeSnap
      ? Number(activeSnap.then_members || 0)
      : Number((organNode && organNode.facts && organNode.facts.then_members) || 0);
    const thenAt = isArchiveDiffTime ? item.join_at : (activeSnap ? activeSnap.taken_at : item.join_at);
    const born = isListDiffTime ? (item.born || []) : (activeSnap ? (activeSnap.born || []) : (item.born || []));
    const gone = isListDiffTime ? (item.gone || []) : (activeSnap ? (activeSnap.gone || []) : (item.gone || []));
    const inferredMatch = activeSnap ? activeSnap.inferred_match : (item.inferred_match || (item.inferred_matches && item.inferred_matches[0]) || null);
    const relatedMap = item.related || {};
    const nowIdSpace = (activeLensPayload && activeLensPayload.id_space) || (data && data.id_space) || 'carried';
    const mixedWithNow = !isArchiveDiffTime && Boolean(activeSnap && (activeSnap.mixed_with_now || (activeSnap.id_space && activeSnap.id_space !== nowIdSpace)));
    const snapUnread = !isArchiveDiffTime && item.snapshot_unread && !activeSnap;
    const pastUnread = String(item.note || '').startsWith('UNREAD:') ? item.note : 'no earlier snapshot';
    const snapHasOrgan = !snapUnread && !mixedWithNow && (!activeSnap || activeSnap.has_organ !== false) && Boolean(organId);

    // Non-history rungs (portrait, or flows/capacities without an archived day) explicitly say so instead of empty cards
    if ((item.rung === 'flows' || item.rung === 'capacities' || item.rung === 'portrait') && !isArchiveDiffTime) {
      timeView.style.display = 'none';
      overlay.append(el('div', 'bav-warn-center', item.note || `The ${item.rung} rung has no history yet.`));
      return;
    }

    // The cards name a few changed parts/flows; the full lists are in the payload. The now organ is drawn as one cluster.
    const nameCap = isListDiffTime ? 20 : 3;
    const cutBy = { picked_by: 'first by id' };
    noteDrawn('born parts named', snapHasOrgan || isListDiffTime ? Math.min(born.length, nameCap) : 0, { total: snapHasOrgan || isListDiffTime ? born.length : 0, ...cutBy });
    noteDrawn('gone parts named', snapHasOrgan || isListDiffTime ? Math.min(gone.length, nameCap) : 0, { total: snapHasOrgan || isListDiffTime ? gone.length : 0, ...cutBy });

    // Build Frame 8 split DOM (twin rounded cards + red UNREAD banner + timeline scrubber + footer)
    const grid = el('div', 'bav-time-grid');

    const leftCard = el('section', 'bav-time-card');
    const leftIdSpace = !isArchiveDiffTime && activeSnap && activeSnap.id_space ? ` (${activeSnap.id_space})` : '';
    const diffUnit = item.rung === 'flows' ? 'flow(s)' : (item.rung === 'capacities' ? 'holder link(s)' : 'part(s)');
    leftCard.append(
      el('div', 'bav-time-head', snapUnread ? 'SNAPSHOT UNREAD' : `SNAPSHOT ${compactIso(thenAt || 'then')}${leftIdSpace}`),
      el('div', 'bav-time-sub', isListDiffTime
        ? (snapUnread ? pastUnread : `${gone.length} ${diffUnit} gone since then`)
        : (!organId
          ? 'No focus organ on this read'
          : (snapUnread
            ? `${organId} • ${pastUnread}`
            : (mixedWithNow
              ? `Mixed id_space join refused: ${compactIso(thenAt)} (${activeSnap.id_space}) vs ${compactIso(nowAsOf)} (${nowIdSpace})`
              : (!snapHasOrgan
                ? `${organId} • not on this snapshot under that id`
                : `${inferredMatch ? inferredMatch.past_id : organId} • ${thenMembers} members`))))),
    );
    if (inferredMatch && !isListDiffTime) {
      leftCard.append(el(
        'div',
        'bav-inferred-badge',
        `Inferred match ${inferredMatch.past_id} → ${inferredMatch.now_id} (Jaccard ${Number(inferredMatch.jaccard).toFixed(3)}) — not identity`,
      ));
    }
    const relEntries = Object.entries(relatedMap);
    if (relEntries.length && !isListDiffTime) {
      const relTxt = relEntries.map(([k, v]) => `${k} → ${(v || []).join(', ')}`).join(' · ');
      leftCard.append(el('div', 'bav-inferred-badge', `Split / merge related: ${relTxt}`));
    }
    if (isListDiffTime && gone.length) {
      const list = el('div', 'bav-parts-diff');
      gone.slice(0, 20).forEach((pid) => list.append(el('div', 'bav-parts-diff-item is-gone', `- ${pid}`)));
      leftCard.append(list);
    }

    const rightCard = el('section', 'bav-time-card');
    rightCard.append(el('div', 'bav-time-head', `NOW ${compactIso(nowAsOf)}`));
    const rightSub = el('div', 'bav-time-sub');
    if (isListDiffTime) {
      rightSub.textContent = `${born.length} ${diffUnit} born since snapshot`;
      rightCard.append(rightSub);
      if (born.length) {
        const list = el('div', 'bav-parts-diff');
        born.slice(0, 20).forEach((pid) => list.append(el('div', 'bav-parts-diff-item is-born', `+ ${pid}`)));
        rightCard.append(list);
      }
    } else if (!organId) {
      rightSub.textContent = 'No focus organ on this read';
      rightCard.append(rightSub);
    } else {
      rightSub.append(document.createTextNode(`${organId}${organNameNow ? ` ("${organNameNow}")` : ''} • `));
      if (snapHasOrgan && born.length === 0 && gone.length === 0 && thenMembers === nowMembers && nowMembers > 0) {
        rightSub.append(el('span', 'is-green', 'still '), document.createTextNode(`${nowMembers} members`));
      } else {
        rightSub.append(document.createTextNode(`${nowMembers} members`));
        if (snapHasOrgan && born.length > 0) {
          rightSub.append(document.createTextNode(' '), el('span', 'is-green', `(+${born.length} born)`));
        }
        if (snapHasOrgan && gone.length > 0) {
          rightSub.append(document.createTextNode(' '), el('span', 'is-red', `(-${gone.length} gone)`));
        }
      }
      rightCard.append(rightSub);
    }

    grid.append(leftCard, rightCard);
    timeView.append(grid);

    // Full-width Crimson UNREAD Alert Banner
    const unread = unreadSummary(item, data);
    if (unread.length) {
      const banner = el('div', 'bav-time-banner');
      const warnIcon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      warnIcon.setAttribute('width', '24');
      warnIcon.setAttribute('height', '22');
      warnIcon.setAttribute('viewBox', '0 0 24 22');
      const tri = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      tri.setAttribute('d', 'M12 1.5 L23 20.5 L1 20.5 Z');
      tri.setAttribute('fill', '#e04a42');
      const bar = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      bar.setAttribute('d', 'M12 7.5 L12 14 M12 16.5 L12 17.8');
      bar.setAttribute('stroke', '#140808');
      bar.setAttribute('stroke-width', '2.3');
      bar.setAttribute('stroke-linecap', 'round');
      warnIcon.append(tri, bar);
      banner.append(warnIcon);
      const srcNames = unread.map((u) => u.source.replace(/^live:/, '')).join(', ');
      banner.append(el('span', '', `${srcNames} — UNREAD on this read, not gone.`));
      timeView.append(banner);
    }

    if (isArchiveDiffTime && (item.reader_change || []).length) {
      timeView.append(el('div', 'bav-time-banner', `Some of this may be the reader, not the body: ${item.reader_change.length} source(s) did not read the same on these two days. The ids drawer names them.`));
    }

    // Interactive Multi-Day Timeline Scrubber ending in hollow white NOW marker
    const scrubber = el('div', 'bav-scrubber');
    const track = el('div', 'bav-scrub-track');
    const stops = visibleTimeline.length
      ? visibleTimeline.map((t, idx) => ({
        label: (t.date || compactIso(t.taken_at).slice(0, 10)) + (t.id_space === 'member_hash' ? ' [mh]' : ''),
        idx,
      }))
      : (thenAt ? [{ label: compactIso(thenAt).slice(0, 10), idx: 0 }] : []);

    stops.forEach((s) => {
      const btn = el('button', 'bav-scrub-stop');
      btn.type = 'button';
      btn.setAttribute('aria-current', String(s.idx === selectedSnapIdx));
      btn.append(el('span', 'bav-pip'), el('span', '', s.label));
      btn.addEventListener('click', () => {
        selectedSnapIdx = s.idx;
        const picked = visibleTimeline[s.idx];
        if (currentSpec && currentSpec.mode === 'lens' && picked) {
          if (picked.id_space && picked.id_space !== nowIdSpace) {
            // Re-render current lens item locally to show the clear mixed id_space refusal banner
            clearScene();
            renderItem(8, item);
            renderOnce(0);
          } else {
            openLens({ ...currentSpec, join_at: picked.taken_at }, { pushHistory: false });
          }
        } else {
          drawFrame(data, 8);
        }
      });
      track.append(btn);
    });
    const nowStop = el('div', 'bav-scrub-stop is-now');
    nowStop.append(el('span', 'bav-pip'), el('span', '', 'NOW'));
    track.append(nowStop);
    scrubber.append(track);
    timeView.append(scrubber);

    // Footer: clock icon + "flows rung has no history yet." + centered "organs / time" + pre-cutover toggle
    const foot = el('div', 'bav-time-foot');
    const leftFoot = el('div', 'bav-time-foot-left');
    const clockSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    clockSvg.setAttribute('width', '16');
    clockSvg.setAttribute('height', '16');
    clockSvg.setAttribute('viewBox', '0 0 16 16');
    const circ = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    circ.setAttribute('cx', '8'); circ.setAttribute('cy', '8'); circ.setAttribute('r', '6.5');
    circ.setAttribute('fill', 'none'); circ.setAttribute('stroke', '#8c95a6'); circ.setAttribute('stroke-width', '1.3');
    const hands = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    hands.setAttribute('d', 'M8 4.4 L8 8 L10.6 9.4');
    hands.setAttribute('fill', 'none'); hands.setAttribute('stroke', '#8c95a6'); hands.setAttribute('stroke-width', '1.3');
    hands.setAttribute('stroke-linecap', 'round');
    clockSvg.append(circ, hands);
    const archiveDaysList = item.archive_days || (activeLensPayload && activeLensPayload.archive_days) || (data && data.archive_days) || [];
    leftFoot.append(
      clockSvg,
      el('span', '', archiveDaysList.length
        ? `daily archive: ${archiveDaysList.length} day(s) for flows & capacities.`
        : 'flows rung has no history yet.'),
    );
    const rightFoot = el('div');
    if (hasPreCutover) {
      const tgl = el('button', 'bav-cutover-toggle', showPreCutover ? `Hide pre-${cutover}` : `Show pre-${cutover} (member_hash)`);
      tgl.type = 'button';
      tgl.addEventListener('click', () => {
        showPreCutover = !showPreCutover;
        selectedSnapIdx = -1;
        if (currentSpec && currentSpec.mode === 'lens') {
          clearScene();
          renderItem(8, item);
          renderOnce(0);
        } else {
          drawFrame(data, 8);
        }
      });
      rightFoot.append(tgl);
    }
    foot.append(leftFoot, el('div', 'bav-time-foot-mid', `${item.rung} / ${item.projection}`), rightFoot);
    timeView.append(foot);

    // Build synced dual 3D obsidian blackberry cluster scenes (never invent a cluster when unread or missing)
    const envTex = getStudioEnvMap();
    const makeSplitScene = (side) => {
      const sc = new THREE.Scene();
      sc.background = new THREE.Color(0x050608);
      sc.environment = envTex;
      sc.add(new THREE.AmbientLight(0x9ca4b4, 0.82));
      const k = new THREE.DirectionalLight(0xf5f8ff, 2.85);
      k.position.set(-4.8, 7.2, 6.8);
      sc.add(k);
      const r = new THREE.DirectionalLight(0x9aa6ba, 1.35);
      r.position.set(5.5, -2.0, -4.5);
      sc.add(r);

      const pivot = new THREE.Group();
      pivot.position.set(side === 'right' && born.length ? 0.42 : 0.0, -0.32, 0);
      sc.add(pivot);

      const cam = new THREE.PerspectiveCamera(34, 1.4, 0.1, 100);
      cam.position.set(0, 0.18, 7.3);
      cam.lookAt(0, -0.25, 0);

      const shouldDrawCluster = !isListDiffTime && (side === 'right' ? Boolean(organNode) : Boolean(organNode && snapHasOrgan));
      if (!shouldDrawCluster) {
        return { sc, cam, pivot };
      }

      const { group: cluster, lobeCenters } = buildCellularCluster(organId, {
        lobes: 4,
        spheresPerLobe: 48,
        radiusScale: 0.82,
        sphereRadius: 0.175,
        palette: 'obsidian',
        withFilaments: true,
      });
      pivot.add(cluster);

      const tex = getSharedTextures();

      // Highlight born parts on RIGHT (`NOW`) with neon-green glowing sphere + green tether + callout
      if (side === 'right' && snapHasOrgan && born.length) {
        born.slice(0, 3).forEach((partId, i) => {
          const bPos = new THREE.Vector3(-2.15, 0.34 - i * 0.88, 0.55);
          const bSphere = new THREE.Mesh(
            new THREE.SphereGeometry(0.21, 24, 20),
            new THREE.MeshStandardMaterial({
              color: 0x3ef56e,
              emissive: 0x24d854,
              emissiveIntensity: 1.55,
              roughness: 0.22,
              metalness: 0.06,
            }),
          );
          bSphere.position.copy(bPos);
          pivot.add(bSphere);

          const halo = new THREE.Sprite(new THREE.SpriteMaterial({
            map: tex.greenGlow,
            transparent: true,
            opacity: 0.92,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          }));
          halo.position.copy(bPos);
          halo.scale.setScalar(1.05);
          pivot.add(halo);

          const targetLobe = lobeCenters[2] || new THREE.Vector3(-0.3, -0.3, 0.2);
          const lg = new THREE.BufferGeometry().setFromPoints([bPos, targetLobe]);
          pivot.add(new THREE.Line(lg, new THREE.LineBasicMaterial({ color: 0x56f07e, transparent: true, opacity: 0.94 })));

          const callout = el('div', 'bav-lbl is-born');
          callout.append(el('div', '', partId), el('div', '', 'marked born'));
          addProjectedLabel(callout, bPos.clone().add(new THREE.Vector3(-0.08, -0.62, 0)), {
            parent: pivot,
            camera: cam,
            viewportEl: rightCard,
          });
        });
      }

      // Highlight gone parts on LEFT (`SNAPSHOT`) with coral-red glowing sphere + tether + callout
      if (side === 'left' && snapHasOrgan && gone.length) {
        gone.slice(0, 3).forEach((partId, i) => {
          const gPos = new THREE.Vector3(-2.15, 0.34 - i * 0.88, 0.55);
          const gSphere = new THREE.Mesh(
            new THREE.SphereGeometry(0.2, 22, 18),
            new THREE.MeshStandardMaterial({
              color: 0xff5a5a,
              emissive: 0xb82424,
              emissiveIntensity: 1.25,
              roughness: 0.26,
            }),
          );
          gSphere.position.copy(gPos);
          pivot.add(gSphere);

          const halo = new THREE.Sprite(new THREE.SpriteMaterial({
            map: tex.redGlow,
            transparent: true,
            opacity: 0.78,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          }));
          halo.position.copy(gPos);
          halo.scale.setScalar(1.0);
          pivot.add(halo);

          const targetLobe = lobeCenters[2] || new THREE.Vector3(-0.3, -0.3, 0.2);
          const lg = new THREE.BufferGeometry().setFromPoints([gPos, targetLobe]);
          pivot.add(new THREE.Line(lg, new THREE.LineBasicMaterial({ color: 0xff6e6e, transparent: true, opacity: 0.88 })));

          const callout = el('div', 'bav-lbl is-gone');
          callout.append(el('div', '', partId), el('div', '', 'marked gone'));
          addProjectedLabel(callout, gPos.clone().add(new THREE.Vector3(-0.08, -0.62, 0)), {
            parent: pivot,
            camera: cam,
            viewportEl: leftCard,
          });
        });
      }

      return { sc, cam, pivot };
    };

    const left = makeSplitScene('left');
    const right = makeSplitScene('right');
    timeSplit = {
      leftScene: left.sc,
      rightScene: right.sc,
      leftCam: left.cam,
      rightCam: right.cam,
      leftPivot: left.pivot,
      rightPivot: right.pivot,
      leftCard,
      rightCard,
      rotY: 0,
      rotX: 0,
      dragging: false,
      lastX: 0,
      lastY: 0,
    };

    // Synchronized pointer drag across both snapshot & now viewports
    const onDown = (ev) => {
      if (!timeSplit) return;
      timeSplit.dragging = true;
      timeSplit.lastX = ev.clientX;
      timeSplit.lastY = ev.clientY;
    };
    leftCard.addEventListener('pointerdown', onDown);
    rightCard.addEventListener('pointerdown', onDown);

    let t = 0;
    frameTick = (dt) => {
      if (!timeSplit) return;
      if (!REDUCED && !timeSplit.dragging) t += dt;
      const autoY = Math.sin(t * 0.22) * 0.14;
      timeSplit.leftPivot.rotation.y = timeSplit.rotY + autoY;
      timeSplit.rightPivot.rotation.y = timeSplit.rotY + autoY;
      timeSplit.leftPivot.rotation.x = timeSplit.rotX;
      timeSplit.rightPivot.rotation.x = timeSplit.rotX;
    };
  }

  // ------------------------------------------------------------------ Drawer (raw IDs & lens contract)
  function updateDrawer(voyage, item) {
    drawer.replaceChildren();
    if (!item) return;
    drawer.append(el('h3', '', `${item.n}. ${item.title}`));
    const chips = el('div', 'bav-lens');
    chips.append(
      el('span', 'bav-chip', `rung ${item.rung}`),
      el('span', 'bav-chip', `projection ${item.projection}`),
    );
    if (item.focus_id) chips.append(el('span', 'bav-chip', `focus ${item.focus_id}`));
    const atLabel = (currentSpec && currentSpec.at) || 'now';
    chips.append(el('span', 'bav-chip', `at ${atLabel}`));
    if (item.join_at) chips.append(el('span', 'bav-chip', `join ${compactIso(item.join_at)}`));
    drawer.append(chips);

    const unread = unreadSummary(item, voyage);
    if (unread.length) {
      const line = unread.map((u) => `UNREAD ${u.source}${u.detail ? ` · ${u.detail}` : ''}`).join(' · ');
      const w = el('p', 'bav-note', line);
      w.style.color = '#f0a642';
      drawer.append(w);
    }
    const staleList = item.stale || (voyage && voyage.stale) || [];
    if (staleList.length) {
      const sLine = staleList.map((s) => `STALE ${s.id}${writtenOn(s.written_at)}: ${s.failed}`).join(' · ');
      const sw = el('p', 'bav-note', sLine);
      sw.style.color = '#f0a642';
      drawer.append(sw);
    }
    if ((item.unchecked || []).length) {
      const uw = el('p', 'bav-note', item.unchecked.map((s) => `CANNOT BE CHECKED ${s.id}${writtenOn(s.written_at)}: ${s.failed}. Last check that could tell: ${s.last_check}`).join(' · '));
      uw.style.color = '#f0a642';
      drawer.append(uw);
    }
    const worded = (item.nodes || []).filter((x) => x.label && x.label !== x.id);
    if (worded.length) {
      worded.slice(0, 8).forEach((x) => {
        drawer.append(el('p', 'bav-note', `${x.id} — ${x.label}${writtenOn(x.facts && x.facts.written_at)}`));
      });
    }
    (item.nodes || []).forEach((x) => {
      if (x.facts && x.facts.held_by) drawer.append(el('p', 'bav-note', `${x.id} holds ${x.facts.held_by}`));
      if (x.facts && x.facts.evidence) drawer.append(el('p', 'bav-note', `${x.id}: ${x.facts.evidence}`));
      if (x.facts && x.facts.candidates) drawer.append(el('p', 'bav-note', `${x.id}: a rule suggests ${x.facts.candidates}, not a holder`));
    });
    const unworn = item.unworn_names || [];
    if (unworn.length) {
      drawer.append(el('p', 'bav-note', `${unworn.length} of Orion's organ names are on no organ now. They stay in Orion's ledger:`));
      unworn.forEach((u) => {
        const now = (u.parts_now_in || []).join(', ');
        drawer.append(el('p', 'bav-note', `"${u.name}"${writtenOn(u.written_at)}, given to ${u.organ_id} → ${now ? `parts of it are now in ${now}` : `its parts are in no organ now${u.blind ? `, as far as this read could see (${u.blind})` : ''}`}`));
      });
    }
    (item.reader_change || []).forEach((r) => {
      drawer.append(el('p', 'bav-note', `reader changed: ${r.source} (${r.detail})`));
    });
    if (item.day_note) drawer.append(el('p', 'bav-note', item.day_note));
    if (item.note) drawer.append(el('p', 'bav-note', item.note));
    const relEntries = Object.entries(item.related || {});
    if (relEntries.length) {
      drawer.append(el('p', 'bav-ids', `related: ${relEntries.map(([k, v]) => `${k} → ${(v || []).join(', ')}`).join(' · ')}`));
    }
    ((item.counts) || []).forEach((c) => {
      drawer.append(el('p', 'bav-note', `in this lens: ${c.shown} of ${c.total} ${c.what}${c.shown < c.total && c.picked_by ? ` (${c.picked_by})` : ''}`));
    });
    const ids = (item.nodes || []).map((x) => x.id).join(' · ');
    if (ids) drawer.append(el('p', 'bav-ids', `ids: ${ids}`));
    // The Time frame names a few changed parts; here is every one.
    const day = (item.timeline || []).find((t) => t.taken_at === item.join_at) || item;
    ['born', 'gone'].forEach((k) => {
      const list = day[k] || [];
      if (list.length) drawer.append(el('p', 'bav-ids', `${k} since ${compactIso(item.join_at).slice(0, 10)} (${list.length}): ${list.join(' · ')}`));
    });
    const flows = (item.edges || []).filter((e) => String(e.id).startsWith('flow:'));
    if (flows.length) {
      drawer.append(el('p', 'bav-ids', flows.slice(0, 10).map((e) => e.id).join(' · ')));
    }
  }

  // ------------------------------------------------------------------ Interactive traversal, bookmarks & stale banner
  function updateStaleBanner(payload) {
    if (!staleBanner) return;
    if (!payload) {
      staleBanner.hidden = true;
      pane.classList.remove('has-stale-banner');
      return;
    }
    const stale = Boolean(payload.cache_stale);
    const status = payload.cache_status;
    const asOf = compactIso(payload.cache_as_of || payload.atlas_as_of || '');
    const ageH = payload.cache_age_hours;
    if (stale || status === 'unread') {
      const parts = [];
      if (stale && ageH != null) {
        parts.push(`Cache from ${asOf || 'unknown'} is ${ageH} h old (> ${payload.cache_stale_threshold_hours || 36} h) — not current`);
      } else if (stale) {
        parts.push(`Cache from ${asOf || 'unknown'} is not current`);
      }
      if (status === 'unread') {
        const kept = !stale && asOf ? `Not current: this is the body from ${asOf}. ` : '';
        parts.push(`${kept}Last refresh UNREAD: ${payload.cache_detail || 'no reason given'}`);
      }
      staleBanner.textContent = parts.join(' · ') || 'Cache is not current';
      staleBanner.hidden = false;
      pane.classList.add('has-stale-banner');
    } else {
      staleBanner.hidden = true;
      pane.classList.remove('has-stale-banner');
    }
  }

  function sameSpec(a, b) {
    if (!a || !b) return false;
    return a.rung === b.rung && a.projection === b.projection
      && (a.focus_id || null) === (b.focus_id || null)
      && (a.at || 'now') === (b.at || 'now')
      && (a.join_at || null) === (b.join_at || null);
  }

  function updateBackButton() {
    if (!backBtn) return;
    backBtn.hidden = navStack.length === 0;
  }

  function writeBookmark(spec) {
    if (!visible || !spec) return;
    const qs = new URLSearchParams();
    if (spec.rung) qs.set('rung', spec.rung);
    if (spec.projection) qs.set('projection', spec.projection);
    if (spec.focus_id) qs.set('focus_id', spec.focus_id);
    if (spec.at && spec.at !== 'now') qs.set('at', spec.at);
    if (spec.join_at) qs.set('join_at', spec.join_at);
    const hash = qs.toString() ? `#body?${qs.toString()}` : '#body';
    if (window.location.hash !== hash) {
      try {
        window.history.replaceState(null, '', hash);
      } catch (_err) {
        // Ignore restricted history origins in embedded iframes.
      }
    }
  }

  function parseBookmark() {
    const h = window.location.hash || '';
    if (!h.startsWith('#body?')) return null;
    const qs = new URLSearchParams(h.slice('#body?'.length));
    const rung = qs.get('rung');
    if (!rung || !RUNGS.includes(rung)) return null;
    return {
      mode: 'lens',
      rung,
      projection: qs.get('projection') || DEFAULT_PROJECTION[rung] || 'structure',
      focus_id: qs.get('focus_id') || qs.get('focus') || null,
      at: qs.get('at') || 'now',
      join_at: qs.get('join_at') || null,
    };
  }

  function renderLensControls() {
    if (!lensBar) return;
    lensBar.replaceChildren();
    const spec = currentSpec || { rung: 'portrait', projection: 'placement', focus_id: null, at: 'now' };
    const validForRung = VALID_PROJECTIONS[spec.rung] || PROJECTIONS;

    const g1 = el('div', 'bav-lens-group');
    g1.append(el('div', 'bav-lens-group-title', 'Rung'));
    const rRow = el('div', 'bav-pill-row');
    RUNGS.forEach((r) => {
      const b = el('button', 'bav-pill-btn', r);
      b.type = 'button';
      b.setAttribute('aria-pressed', String(spec.rung === r));
      b.addEventListener('click', () => {
        const allowed = VALID_PROJECTIONS[r] || PROJECTIONS;
        const nextProj = allowed.includes(spec.projection) ? spec.projection : DEFAULT_PROJECTION[r];
        openLens({
          mode: 'lens',
          rung: r,
          projection: nextProj,
          focus_id: spec.focus_id || null,
          at: spec.at || 'now',
          join_at: nextProj === 'time' ? spec.join_at : null,
        });
      });
      rRow.append(b);
    });
    g1.append(rRow);
    lensBar.append(g1);

    const g2 = el('div', 'bav-lens-group');
    g2.append(el('div', 'bav-lens-group-title', 'Projection'));
    const pRow = el('div', 'bav-pill-row');
    PROJECTIONS.forEach((p) => {
      const b = el('button', 'bav-pill-btn', p);
      b.type = 'button';
      const ok = validForRung.includes(p);
      b.disabled = !ok;
      b.setAttribute('aria-pressed', String(spec.projection === p));
      if (!ok) b.title = `${p} is refused on rung ${spec.rung}`;
      b.addEventListener('click', () => {
        if (!ok) return;
        openLens({
          mode: 'lens',
          rung: spec.rung,
          projection: p,
          focus_id: spec.focus_id || null,
          at: spec.at || 'now',
          join_at: p === 'time' ? (spec.join_at || null) : null,
        });
      });
      pRow.append(b);
    });
    g2.append(pRow);
    lensBar.append(g2);

    if (spec.focus_id) {
      const g3 = el('div', 'bav-lens-group');
      g3.append(el('div', 'bav-lens-group-title', `Focus: ${spec.focus_id}`));
      const fRow = el('div', 'bav-pill-row');
      const clr = el('button', 'bav-pill-btn', 'Clear focus');
      clr.type = 'button';
      clr.addEventListener('click', () => openLens({ ...spec, mode: 'lens', focus_id: null }));
      const copyBtn = el('button', 'bav-pill-btn', 'Copy id');
      copyBtn.type = 'button';
      copyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(spec.focus_id);
          copyBtn.textContent = 'Copied';
          setTimeout(() => { copyBtn.textContent = 'Copy id'; }, 1200);
        } catch (_err) {
          copyBtn.textContent = spec.focus_id;
        }
      });
      const askBtn = el('button', 'bav-pill-btn', 'Ask Orion');
      askBtn.type = 'button';
      askBtn.addEventListener('click', async () => {
        const asOf = (activeLensPayload && activeLensPayload.atlas_as_of) || (data && data.atlas_as_of) || '';
        const block = `> body: ${spec.focus_id} (${spec.rung} / ${spec.projection}${asOf ? ` · as_of ${compactIso(asOf)}` : ''})`;
        if (window.parent && window.parent !== window) {
          window.parent.postMessage({ type: 'inner-sky:ask-body', ref: spec.focus_id, text: block }, location.origin);
          askBtn.textContent = 'In chat box';
          setTimeout(() => { askBtn.textContent = 'Ask Orion'; }, 1400);
        } else {
          try {
            await navigator.clipboard.writeText(block);
            askBtn.textContent = 'Copied quote';
            setTimeout(() => { askBtn.textContent = 'Ask Orion'; }, 1400);
          } catch (_err) {
            askBtn.textContent = spec.focus_id;
          }
        }
      });
      fRow.append(clr, copyBtn, askBtn);
      g3.append(fRow);
      lensBar.append(g3);
    }
  }

  function descendFromNode(node, item) {
    if (!node || !node.id) return;
    const rung = (item && item.rung) || (currentSpec && currentSpec.rung) || 'portrait';
    const proj = (item && item.projection) || (currentSpec && currentSpec.projection) || 'structure';
    const id = node.id;

    // Fantastic voyage descent order (PR #5952 section 4):
    // portrait -> capacities -> holding part -> organ (membership) -> members -> part flows
    if (id === 'whole') {
      openLens({ mode: 'lens', rung: 'capacities', projection: 'vsm', focus_id: null, at: 'now' });
      return;
    }
    if (node.kind === 'host' || id.startsWith('host:')) {
      const hostId = id.startsWith('host:') ? id : id.replace(/^part:/, '');
      if (rung === 'organs' && currentSpec && currentSpec.focus_id === hostId) {
        openLens({ mode: 'lens', rung: 'parts', projection: 'placement', focus_id: hostId, at: 'now' });
      } else {
        openLens({ mode: 'lens', rung: 'organs', projection: 'placement', focus_id: hostId, at: 'now' });
      }
      return;
    }
    if (node.kind === 'capacity' || id.startsWith('cap:')) {
      openLens({ mode: 'lens', rung: 'capacities', projection: 'vsm', focus_id: id, at: 'now' });
      return;
    }
    if (node.kind === 'organ' || id.startsWith('organ:')) {
      if (rung === 'organs' && proj === 'structure' && currentSpec && currentSpec.focus_id === id) {
        openLens({ mode: 'lens', rung: 'parts', projection: 'status', focus_id: id, at: 'now' });
      } else if (rung === 'organs' && proj === 'placement') {
        openLens({ mode: 'lens', rung: 'organs', projection: 'structure', focus_id: id, at: 'now' });
      } else {
        openLens({ mode: 'lens', rung: 'parts', projection: 'status', focus_id: id, at: 'now' });
      }
      return;
    }
    // Part node:
    if (rung === 'capacities') {
      openLens({ mode: 'lens', rung: 'parts', projection: 'placement', focus_id: id, at: 'now' });
    } else if (rung === 'parts' && proj === 'placement') {
      openLens({ mode: 'lens', rung: 'organs', projection: 'structure', focus_id: id, at: 'now' });
    } else {
      openLens({ mode: 'lens', rung: 'flows', projection: 'structure', focus_id: id, at: 'now' });
    }
  }

  function frameTemplateForLens(lens) {
    const spec = lens.spec || {};
    const rung = spec.rung || 'organs';
    const proj = spec.projection || 'structure';
    if (proj === 'time') return 8;
    if (rung === 'portrait') return 1;
    if (rung === 'capacities') return 2;
    if (rung === 'flows') return 6;
    if (rung === 'parts') {
      const nonHosts = (lens.nodes || []).filter((n) => n.kind !== 'host');
      if (proj === 'placement' && nonHosts.length <= 1) return 3;
      return 5;
    }
    // organs:
    const organCount = (lens.nodes || []).filter((n) => n.kind === 'organ').length;
    if (spec.focus_id && !spec.focus_id.startsWith('host:') && organCount <= 1) return 4;
    return 7;
  }

  function adaptLensToItem(lens) {
    const spec = lens.spec || {};
    const moments = lens.available_moments || (data && data.available_moments) || [];
    const pastMoment = (lens.moments || []).find((m) => m.at && m.at !== lens.atlas_as_of);
    const organNode = (lens.nodes || []).find((n) => n.kind === 'organ');
    const pastOrgan = (lens.nodes || []).find((n) => n.kind === 'organ_past');
    const isArchiveRung = spec.rung === 'flows' || spec.rung === 'capacities';
    const archiveDays = lens.archive_days || (data && data.archive_days) || [];
    const timeline = isArchiveRung
      ? archiveDays.map((d) => ({
        taken_at: d,
        date: d,
        id_space: lens.id_space || 'carried',
        mixed_with_now: false,
        has_organ: true,
        then_members: 0,
        now_members: 0,
        born: [],
        gone: [],
        inferred_match: null,
      }))
      : moments.map((m) => {
        const isActive = Boolean(pastMoment && (m.taken_at === pastMoment.at || m.date === String(pastMoment.at).slice(0, 10)));
        return {
          taken_at: m.taken_at,
          date: m.date,
          id_space: m.id_space,
          mixed_with_now: Boolean(m.id_space && m.id_space !== (lens.id_space || 'carried')),
          has_organ: isActive ? Boolean(pastOrgan) : true,
          then_members: isActive && pastOrgan ? Number((pastOrgan.facts && pastOrgan.facts.member_count) || 0) : 0,
          now_members: organNode ? Number((organNode.facts && organNode.facts.member_count) || 0) : 0,
          born: isActive ? (lens.born || []) : [],
          gone: isActive ? (lens.gone || []) : [],
          inferred_match: isActive && lens.inferred_matches && lens.inferred_matches[0] ? lens.inferred_matches[0] : null,
        };
      });
    return {
      n: frameTemplateForLens(lens),
      title: `${spec.rung} / ${spec.projection}`,
      rung: spec.rung,
      projection: spec.projection,
      focus_id: spec.focus_id || null,
      join_at: spec.join_at || (pastMoment && pastMoment.at) || null,
      nodes: lens.nodes || [],
      edges: lens.edges || [],
      unread: lens.unread || [],
      stale: lens.stale || [],
      unchecked: lens.unchecked || [],
      unworn_names: lens.unworn_names || [],
      day_note: lens.day_note || '',
      wired: lens.wired || {},
      related: lens.related || {},
      reader_change: lens.reader_change || [],
      archive_days: lens.archive_days || [],
      note: lens.note || '',
      counts: spec.projection === 'time' ? [] : (lens.counts || []),
      born: lens.born || [],
      gone: lens.gone || [],
      inferred_matches: lens.inferred_matches || [],
      timeline,
      cutover_date: lens.cutover_date || '2026-11-15',
      snapshot_unread: (lens.unread || []).some((u) => u.source === 'reminiscence_body'
        || (u.source === 'body_history' && u.status === 'unread')),
    };
  }

  async function openLens(spec, { pushHistory = true } = {}) {
    const nextSpec = {
      mode: 'lens',
      rung: spec.rung,
      projection: spec.projection || DEFAULT_PROJECTION[spec.rung] || 'structure',
      focus_id: spec.focus_id || null,
      at: spec.at || 'now',
      join_at: spec.join_at || null,
    };
    const prevSnapshot = (pushHistory && currentSpec && !sameSpec(currentSpec, nextSpec)) ? { ...currentSpec } : null;
    if (lensAbort) lensAbort.abort();
    lensAbort = new AbortController();
    const seq = ++lensReqSeq;

    const qs = new URLSearchParams({ rung: nextSpec.rung, projection: nextSpec.projection, at: nextSpec.at });
    if (nextSpec.focus_id) qs.set('focus_id', nextSpec.focus_id);
    if (nextSpec.join_at) qs.set('join_at', nextSpec.join_at);

    try {
      const res = await fetch(`/api/inner-sky/body-lens?${qs.toString()}`, { cache: 'no-store', signal: lensAbort.signal });
      const payload = await res.json();
      if (seq !== lensReqSeq || !visible) return;
      if (!res.ok) {
        const reason = payload && payload.detail ? payload.detail : `HTTP ${res.status}`;
        const warn = overlay.querySelector('.bav-warn-center') || el('div', 'bav-warn-center');
        warn.textContent = `Refused: ${reason}`;
        if (!warn.parentNode) overlay.append(warn);
        return;
      }
      if (prevSnapshot) {
        navStack.push(prevSnapshot);
        if (navStack.length > 24) navStack.shift();
      }
      activeLensPayload = payload;
      currentSpec = {
        ...nextSpec,
        join_at: (payload.spec && payload.spec.join_at) || nextSpec.join_at,
      };
      updateStaleBanner(payload);
      updateBackButton();
      writeBookmark(currentSpec);
      renderLensControls();

      const item = adaptLensToItem(payload);
      frameNum = item.n;
      pane.querySelectorAll('.bav-nav button').forEach((b) => {
        b.setAttribute('aria-current', b.getAttribute('data-frame') === String(frameNum) ? 'true' : 'false');
      });
      if (item.timeline && item.join_at) {
        const idx = item.timeline.findIndex((t) => t.taken_at === item.join_at || t.date === String(item.join_at).slice(0, 10));
        if (idx >= 0) selectedSnapIdx = idx;
      }
      metaEl.textContent = `${compactIso(payload.atlas_as_of)} · ${item.rung}/${item.projection}${item.focus_id ? ` · ${item.focus_id}` : ''}`;
      if (!initWebGL()) {
        clearScene();
        overlay.append(el('div', 'bav-warn-center', 'UNREAD WebGL is unavailable in this browser.'));
        return;
      }
      clearScene();
      updateDrawer(payload, item);
      renderItem(item.n, item);
      renderOnce(0);
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (seq !== lensReqSeq || !visible) return;
      clearScene();
      overlay.append(el('div', 'bav-warn-center', `UNREAD lens error: ${err && err.message ? err.message : err}`));
    }
  }

  function goBack() {
    if (!navStack.length) return;
    const prev = navStack.pop();
    updateBackButton();
    if (prev.mode === 'voyage' && data) {
      currentSpec = prev;
      showFrame(prev.frame || 1, { pushHistory: false });
    } else {
      openLens(prev, { pushHistory: false });
    }
  }

  // ------------------------------------------------------------------ Frame dispatcher & render loop
  const RENDERERS = {
    1: renderFrame1, 2: renderFrame2, 3: renderFrame3, 4: renderFrame4,
    5: renderFrame5, 6: renderFrame6, 7: renderFrame7, 8: renderFrame8,
  };

  // Every frame goes through here, so every frame says how much of the body it shows.
  function renderItem(n, item) {
    (RENDERERS[n] || renderFrame1)(item);
    drawCounts(item);
    if (item.day_note) { // one earlier day on its own: say on the picture what that day could not read
      const seen = overlay.querySelector('.bav-unread-amber');
      if (seen) seen.remove(); // the same sources, without the day
      const said = el('div', 'bav-unread-amber', item.day_note);
      // At the top, small: at the bottom it covered the names of the machines.
      Object.assign(said.style, { whiteSpace: 'normal', bottom: 'auto', top: '96px', font: '500 12px var(--f-mono)', padding: '8px 16px', maxWidth: 'min(640px, calc(100vw - 48px))' });
      overlay.append(said);
    }
  }

  function drawFrame(voyage, n) {
    if (!initWebGL()) {
      clearScene();
      overlay.append(el('div', 'bav-warn-center', 'UNREAD WebGL is unavailable in this browser.'));
      return;
    }
    clearScene();
    const item = voyage && voyage.frames && voyage.frames.find((f) => f.n === n);
    if (!item) {
      overlay.append(el('div', 'bav-warn-center', 'UNREAD this frame is missing from the live voyage.'));
      return;
    }
    currentSpec = {
      mode: 'voyage',
      frame: n,
      rung: item.rung,
      projection: item.projection,
      focus_id: item.focus_id || null,
      at: 'now',
      join_at: item.join_at || null,
    };
    updateStaleBanner(voyage);
    updateBackButton();
    writeBookmark(currentSpec);
    renderLensControls();
    updateDrawer(voyage, item);

    renderItem(n, item);
    renderOnce(0);
  }

  function renderOnce(dt) {
    if (!renderer || !visible) return;
    if (frameTick) frameTick(dt);

    if (timeSplit) {
      const { w, h } = paneSize();
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, w, h);
      renderer.setClearColor(0x050608, 1);
      renderer.clear();

      const drawCard = (cardEl, sc, cam) => {
        const rect = cardEl.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return;
        const head = cardEl.querySelector('.bav-time-sub') || cardEl.querySelector('.bav-time-head');
        const padTop = head ? Math.max(8, Math.ceil(head.getBoundingClientRect().bottom - rect.top + 10)) : 8;
        const left = Math.max(0, Math.floor(rect.left + 2));
        const top = Math.floor(rect.top + padTop);
        const bottom = Math.max(0, Math.floor(h - rect.bottom + 2));
        const cw = Math.max(1, Math.floor(rect.width - 4));
        const ch = Math.max(1, Math.floor(rect.bottom - top - 4));
        cam.aspect = cw / ch;
        cam.updateProjectionMatrix();
        renderer.setScissorTest(true);
        renderer.setScissor(left, bottom, cw, ch);
        renderer.setViewport(left, bottom, cw, ch);
        renderer.render(sc, cam);
      };
      drawCard(timeSplit.leftCard, timeSplit.leftScene, timeSplit.leftCam);
      drawCard(timeSplit.rightCard, timeSplit.rightScene, timeSplit.rightCam);
      renderer.setScissorTest(false);
      updateProjectedLabels();
    } else {
      // The Time frame leaves the viewport on its right-hand card. Without this the next frame is drawn inside it.
      renderer.setScissorTest(false);
      const sized = paneSize();
      renderer.setViewport(0, 0, sized.w, sized.h);
      controls.update();
      composer.render();
      updateProjectedLabels();
    }
  }

  function animate(ts) {
    if (!visible) {
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(animate);
    const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
    lastTs = ts;
    renderOnce(dt);
  }

  function showFrame(n, { pushHistory = false } = {}) {
    const targetFrame = ((n - 1 + 8) % 8) + 1;
    if (pushHistory && currentSpec && !(currentSpec.mode === 'voyage' && currentSpec.frame === targetFrame)) {
      navStack.push({ ...currentSpec });
      if (navStack.length > 24) navStack.shift();
    }
    frameNum = targetFrame;
    pane.querySelectorAll('.bav-nav button').forEach((b) => {
      b.setAttribute('aria-current', b.getAttribute('data-frame') === String(frameNum) ? 'true' : 'false');
    });
    if (data && Array.isArray(data.frames) && data.frames.length) {
      drawFrame(data, frameNum);
    }
  }

  async function load() {
    if (loadPromise) return loadPromise;
    metaEl.textContent = 'Reading body lens cache…';
    loadPromise = (async () => {
      try {
        const res = await fetch('/api/inner-sky/body-voyage', { cache: 'no-store' });
        if (!res.ok) {
          let errMsg = `HTTP ${res.status}`;
          try {
            const errBody = await res.json();
            if (errBody && errBody.disabled) {
              loaded = false;
              data = null;
              metaEl.textContent = errBody.detail || 'Body tab is disabled';
              clearScene();
              overlay.append(el('div', 'bav-warn-center', errBody.detail || 'Body tab is disabled'));
              return;
            }
            if (errBody && errBody.detail) errMsg = String(errBody.detail);
          } catch (_) {
            if (res.status === 404) errMsg = 'HTTP 404 (Body tab route not loaded yet — Hub rebuild pending)';
          }
          throw new Error(errMsg);
        }
        const payload = await res.json();
        updateStaleBanner(payload);
        if (payload.source === 'unread' || !(payload.frames && payload.frames.length)) {
          const detail = (payload.unread && payload.unread[0] && payload.unread[0].detail) || 'body lens cache';
          loaded = false;
          data = null;
          metaEl.textContent = `UNREAD ${detail}`;
          clearScene();
          overlay.append(el('div', 'bav-warn-center', `UNREAD ${detail}`));
          return;
        }
        data = payload;
        loaded = true;
        const holder = (data.focus && data.focus.holder) || data.holder_part || 'none';
        const organ = (data.focus && data.focus.organ) || data.holder_organ;
        metaEl.textContent = `${compactIso(data.atlas_as_of)} · ${holder}${organ ? ` · ${organ}` : ''}`;
        selectedSnapIdx = -1;
        if (visible) {
          const bookmarked = parseBookmark();
          if (bookmarked) {
            await openLens(bookmarked, { pushHistory: false });
          } else {
            showFrame(frameNum);
          }
        }
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        loaded = false;
        data = null;
        metaEl.textContent = `UNREAD ${msg}`;
        clearScene();
        overlay.append(el('div', 'bav-warn-center', `UNREAD live voyage: ${msg}`));
      } finally {
        loadPromise = null;
      }
    })();
    return loadPromise;
  }

  // Navigation & controls wiring
  pane.querySelectorAll('.bav-nav button').forEach((b) => {
    b.addEventListener('click', () => showFrame(Number(b.getAttribute('data-frame')), { pushHistory: true }));
  });
  const prevBtn = document.getElementById('bavPrev');
  const nextBtn = document.getElementById('bavNext');
  if (prevBtn) prevBtn.addEventListener('click', () => showFrame(frameNum - 1));
  if (nextBtn) nextBtn.addEventListener('click', () => showFrame(frameNum + 1));
  if (backBtn) backBtn.addEventListener('click', goBack);

  if (lensBtn && lensBar) {
    lensBtn.addEventListener('click', () => {
      const next = lensBar.hidden;
      lensBar.hidden = !next;
      lensBtn.setAttribute('aria-expanded', String(next));
      if (next && drawer) {
        drawer.hidden = true;
        if (idsBtn) idsBtn.setAttribute('aria-expanded', 'false');
      }
      if (next) renderLensControls();
    });
  }

  if (idsBtn && drawer) {
    idsBtn.addEventListener('click', () => {
      const next = drawer.hidden;
      drawer.hidden = !next;
      idsBtn.setAttribute('aria-expanded', String(next));
      if (next && lensBar) {
        lensBar.hidden = true;
        if (lensBtn) lensBtn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  // 3D raycast click-to-descend (picks highest-priority, nearest hit; ignores orbit drags > 6 px)
  canvas.addEventListener('pointerdown', (ev) => {
    pointerDownAt = { x: ev.clientX, y: ev.clientY };
  });
  canvas.addEventListener('click', (ev) => {
    if (!visible || timeSplit || !camera || !clickTargets.length) return;
    if (pointerDownAt && Math.hypot(ev.clientX - pointerDownAt.x, ev.clientY - pointerDownAt.y) > 6) return;
    const rect = canvas.getBoundingClientRect();
    pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    let best = null;
    for (const target of clickTargets) {
      const hits = raycaster.intersectObject(target.obj, true);
      if (hits && hits.length) {
        const dist = hits[0].distance;
        const prio = target.priority || 0;
        if (!best || prio > best.prio || (prio === best.prio && dist < best.dist)) {
          best = { target, dist, prio };
        }
      }
    }
    if (best) descendFromNode(best.target.node, best.target.item);
  });

  window.addEventListener('keydown', (ev) => {
    if (!visible) return;
    if (ev.target && /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
    if (ev.key >= '1' && ev.key <= '8') showFrame(Number(ev.key));
    else if (ev.key === 'ArrowRight') showFrame(frameNum + 1);
    else if (ev.key === 'ArrowLeft') showFrame(frameNum - 1);
  });

  window.addEventListener('pointermove', (ev) => {
    if (!timeSplit || !timeSplit.dragging) return;
    const dx = ev.clientX - timeSplit.lastX;
    const dy = ev.clientY - timeSplit.lastY;
    timeSplit.lastX = ev.clientX;
    timeSplit.lastY = ev.clientY;
    timeSplit.rotY += dx * 0.008;
    timeSplit.rotX = Math.max(-0.6, Math.min(0.6, timeSplit.rotX + dy * 0.006));
  });
  const endTimeDrag = () => {
    if (timeSplit) timeSplit.dragging = false;
  };
  window.addEventListener('pointerup', endTimeDrag);
  window.addEventListener('pointercancel', endTimeDrag);
  window.addEventListener('blur', endTimeDrag);

  window.addEventListener('resize', () => {
    syncSize();
    if (visible) renderOnce(0);
  });

  window.OrionBodyVoyage = {
    showPane(on) {
      visible = Boolean(on);
      document.body.classList.toggle('voyage-on', visible);
      pane.hidden = !visible;
      const tabBtn = document.getElementById('viewBody');
      if (tabBtn) tabBtn.setAttribute('aria-pressed', String(visible));
      if (visible) {
        syncSize();
        if (!loaded) {
          load();
        } else {
          const bm = parseBookmark();
          if (bm && !sameSpec(bm, currentSpec)) {
            openLens(bm, { pushHistory: false });
          } else if (currentSpec && currentSpec.mode === 'lens') {
            openLens(currentSpec, { pushHistory: false });
          } else if (data && Array.isArray(data.frames) && data.frames.length) {
            drawFrame(data, frameNum);
          }
        }
        if (!rafId) {
          lastTs = 0;
          rafId = requestAnimationFrame(animate);
        }
      } else if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    },
    showFrame,
    openLens,
    goBack,
  };
}
