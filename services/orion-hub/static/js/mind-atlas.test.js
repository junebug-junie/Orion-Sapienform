const test = require("node:test");
const assert = require("node:assert/strict");
const atlas = require("./mind-atlas.js");

test("doors are not nodes, and openai without the door prefix stays", () => {
  assert.equal(atlas.isDoor("http:openai"), true);
  assert.equal(atlas.isDoor("http:openai/ai-town"), true);
  assert.equal(atlas.isDoor("orion-llm-gateway"), true);
  assert.equal(atlas.isDoor("openai"), false);
  assert.equal(atlas.isDoor("hub"), false);
  assert.equal(atlas.normalize("orion-hub"), "hub");
  assert.equal(atlas.keepContact({ src: "http:anthropic", dst: "hub" }), false);
  assert.equal(atlas.keepContact({ src: "openai", dst: "hub" }), true);
});

test("a lens is one number, never the sum of the three", () => {
  const call = { rail: "model_call", work_tokens: 10, work_gpu_sec: 7, count: 4 };
  const hop = { rail: "bus_hop", work_tokens: 10, work_gpu_sec: 7, count: 4 };
  const hold = { rail: "gpu_hold", work_tokens: 10, work_gpu_sec: 7, count: 4 };
  assert.equal(atlas.lensWeight(call, "tokens"), 10);
  assert.equal(atlas.lensWeight(hold, "gpu"), 7);
  assert.equal(atlas.lensWeight(hop, "messages"), 4);
  assert.equal(atlas.lensWeight(call, "messages"), 0);
  assert.equal(atlas.lensWeight(hop, "tokens"), 0);
  assert.equal(atlas.lensWeight(hold, "messages"), 0);
  assert.notEqual(atlas.lensWeight(call, "tokens"), 21);
});

test("a gap is not drawn as a quiet zero, and a partial window stays an undercount", () => {
  const gap = atlas.sparkMark({ gap: true, label: "missing window (issue #5028). Not a quiet hour." }, "tokens");
  assert.equal(gap.kind, "gap");
  assert.equal(gap.weight, null);
  assert.match(gap.label, /Not a quiet hour/);
  const partial = atlas.sparkMark({
    partial: true,
    partial_label: "This window is partial. It is an undercount.",
    concepts: [{ level: 1, mass: 12, event: "born" }],
  }, "tokens");
  assert.equal(partial.kind, "partial");
  assert.equal(partial.weight, 12);
  assert.match(partial.label, /undercount/);
});

test("token clouds use mass, and a message lens does not add tokens", () => {
  const row = {
    concepts: [{ level: 1, mass: 50, event: "born" }],
    contacts: [
      { src: "hub", dst: "mind", rail: "bus_hop", work_tokens: 50, work_gpu_sec: 9, count: 3 },
      { src: "hub", dst: "lane", rail: "gpu_hold", work_tokens: 50, work_gpu_sec: 9, count: 3 },
    ],
  };
  assert.equal(atlas.sparkMark(row, "tokens").weight, 50);
  assert.equal(atlas.sparkMark(row, "messages").weight, 3);
  assert.equal(atlas.sparkMark(row, "gpu").weight, 9);
});

test("a cloud born is not a family-tree birth, and there is no floor badge", () => {
  const cloud = atlas.conceptView({
    concept_id: "cloud:1", level: 1, name: "agent", mass: 4, event: "born",
    members: { agent: 1, "http:openai": 1 }, above_floor: true,
  });
  const family = atlas.conceptView({
    concept_id: "ma:1", level: 0, name: "request", mass: 4, event: "born", members: { hub: 1 },
  });
  assert.equal(cloud.family_event, false);
  assert.match(cloud.event_note, /not a family-tree birth/);
  assert.deepEqual(cloud.members, { agent: 1 });
  assert.equal(family.family_event, true);
  assert.equal(family.event, "born");
  assert.equal("above_floor" in cloud, false);
  assert.equal(atlas.familyTree, true);
});

test("dark rails stay unlit and grow no edges", () => {
  const rails = atlas.darkRails({ dark_rails: [{ rail: "embeddings_chroma", note: "no row" }] });
  assert.equal(rails[0].lit, false);
  assert.deepEqual(rails[0].edges, []);
  assert.equal(rails[0].label, "no row");
});

test("rest_share is not calm, a low Q is no regions, and turnover 0 is frozen", () => {
  const lines = atlas.measureLine({
    measures: { contact_q: 0.01, link_turnover: 0, rest_share: 1 },
    measure_notes: { contact_q: "no regions", link_turnover: "frozen", rest_share: "not a calm state" },
  });
  assert.ok(lines.some((line) => line.includes("no regions")));
  assert.ok(lines.some((line) => line.includes("frozen")));
  assert.ok(lines.some((line) => line.includes("not a calm state")));
  assert.equal(lines.some((line) => /is calm/.test(line)), false);
});

test("no model work is withheld until the reducer has looked", () => {
  assert.equal(atlas.modelWorkLine({ looked: false, say_no_model_work: false }), null);
  assert.equal(atlas.modelWorkLine({ looked: true, say_no_model_work: true, text: "looked and attached nothing" }), "looked and attached nothing");
  const empty = { looked: true, say_no_model_work: true, text: "looked and attached nothing" };
  const held = { looked: true, say_no_model_work: false, text: null };
  assert.equal(atlas.attachedNothing({ model_work: empty, gpu_work: held }), null);
  assert.equal(atlas.attachedNothing({ model_work: empty, gpu_work: empty }), "looked and attached nothing");
  assert.equal(atlas.attachedNothing({ model_work: { looked: false, say_no_model_work: false }, gpu_work: empty }), null);
});

test("cloud mass stays tokens, and a step with no organ is not called a door", () => {
  assert.equal(atlas.cloudMassUnit(), "tokens");
  assert.equal(atlas.stepCaption({ door: true, node: false, organ: "llm-gateway", channel: "orion:x" }), "door, not a node");
  assert.equal(atlas.stepCaption({ door: false, node: true, organ: "llm-gateway" }), "door, not a node");
  const blank = atlas.stepCaption({ door: false, node: false, organ: null, channel: "orion:mind:run" });
  assert.equal(blank.includes("door"), false);
  assert.equal(blank, "orion:mind:run");
  assert.equal(atlas.stepCaption({ door: false, node: true, organ: "equilibrium-service", channel: "orion:x" }), "equilibrium-service orion:x");
});

test("a partial window names its skipped buckets, and the gpu lens says released only", () => {
  const line = atlas.partialDetail({
    partial: true,
    partial_label: "This window is partial. It is an undercount.",
    measures: { skipped_partial_buckets: 2, read_failures: [] },
  });
  assert.match(line, /undercount/);
  assert.match(line, /Skipped buckets: 2/);
  assert.match(line, /Read failures: 0/);
  assert.match(line, /stored window/);
  const named = atlas.partialDetail({
    partial: true,
    measures: { read_failures: ["shown", "cites"] },
  });
  assert.match(named, /Read failures: 2 \(shown, cites\)/);
  assert.equal(atlas.gpuLensNote("gpu"), "GPU seconds are released holds only.");
  assert.equal(atlas.gpuLensNote("tokens"), null);
  const age = atlas.windowAge("2026-12-12T18:00:00Z", Date.parse("2026-12-13T03:00:00Z"));
  assert.equal(age.hours, 9);
});

test("the live drawing uses the route weight, and an id is not a name", () => {
  const contact = { rail: "model_call", work_tokens: 99, weight: 5 };
  assert.equal(atlas.drawnWeight(contact, "tokens"), 5);
  assert.equal(atlas.drawnWeight({ rail: "bus_hop", count: 3 }, "messages"), 3);
  assert.equal(atlas.displayName({ name: "cloud:6h:1", concept_id: "cloud:6h:1", name_is_id: true }), atlas.UNNAMED);
  assert.equal(atlas.displayName({ name: "agent · durable-runs", concept_id: "cloud:1" }), "agent · durable-runs");
  assert.equal(atlas.notLookedLine({ model_work: { looked: false } }), atlas.NOT_LOOKED);
  assert.equal(atlas.notLookedLine({ model_work: { looked: true, say_no_model_work: true } }), null);
  assert.match(atlas.STORED_RAILS, /stored list/);
});

test("the voyage reaches one source row, and the tract names arrival order", () => {
  let state = atlas.reduceVoyage(null, { type: "home" });
  state = atlas.reduceVoyage(state, { type: "cloud", id: "cloud:1" });
  state = atlas.reduceVoyage(state, { type: "concept", id: "ma:1" });
  state = atlas.reduceVoyage(state, { type: "organ", id: "hub" });
  state = atlas.reduceVoyage(state, { type: "tract", id: "cid-1" });
  state = atlas.reduceVoyage(state, { type: "row", ref: "experience:chat_turn:1" });
  assert.equal(state.stage, "row");
  assert.equal(state.cloudId, "cloud:1");
  assert.equal(state.conceptId, "ma:1");
  assert.equal(state.organ, "hub");
  assert.equal(state.correlationId, "cid-1");
  assert.equal(state.ref, "experience:chat_turn:1");
  assert.equal(atlas.ORDER_NOTE, "order of arrival, not cause");
  assert.match(atlas.CITE_AGE, /not a call duration/);
  assert.match(atlas.CITE_GAP, /4566/);
  assert.equal(atlas.NEAR, "near in time, not on a path");
});

test("a wait is not a missing window, and the stylesheet is inserted", () => {
  assert.equal(atlas.newestIndex([
    { gap: false },
    { gap: true },
    { gap: false },
  ]), 2);
  assert.equal(atlas.newestIndex([{ gap: true }, { gap: false }, { gap: true }]), 1);
  assert.equal(atlas.newestIndex([]), 0);
  assert.equal(atlas.gapSentence("loading", null), null);
  assert.equal(atlas.gapSentence("ready", null), null);
  assert.match(atlas.gapSentence("ready", { gap: true, label: "missing window (issue #5028). Not a quiet hour." }), /5028/);
  assert.match(atlas.gapSentence("error", { gap: true, label: "missing window (issue #5028). Not a quiet hour." }), /5028/);
  assert.equal(atlas.LOADING.includes("5028"), false);
  const held = [];
  const style = atlas.installCss({
    getElementById: () => null,
    createElement: () => ({ id: "", textContent: "" }),
    head: { appendChild: (node) => held.push(node) },
  });
  assert.equal(held.length, 1);
  assert.equal(style.id, "mind-atlas-css");
  assert.match(style.textContent, /flex-shrink:0/);
  assert.match(style.textContent, /\.mind-atlas-narrow \.mind-atlas-main/);
  assert.match(style.textContent, /min-height:160px/);
  assert.match(style.textContent, /mind-atlas-tip/);
  assert.match(style.textContent, /mind-atlas-crow/);
  assert.equal(style.textContent.includes("min-height:320px"), false);
});

let JSDOM = null;
try { ({ JSDOM } = require("jsdom")); } catch (_) { JSDOM = null; }

test("mount inserts the stylesheet and says the hours are loading", { skip: !JSDOM }, async () => {
  const dom = new JSDOM(`<!doctype html><body>
    <div id="ekgAtlasTabs">
      <button type="button" data-ekg-tab="sky">Inner Sky</button>
      <button type="button" data-ekg-tab="clouds">Clouds</button>
    </div>
    <div id="stateVisualizerContainer"></div>
    <iframe id="innerSkyFrame"></iframe>
    <div id="biometricsPreviewContainer"></div>
    <div id="mindAtlas"></div>
  </body>`);
  const win = dom.window;
  win.HTMLCanvasElement.prototype.getContext = () => ({
    setTransform() {}, clearRect() {}, fillRect() {}, fillText() {},
    beginPath() {}, arc() {}, fill() {}, stroke() {}, moveTo() {}, lineTo() {},
  });
  win.requestAnimationFrame = () => 0;
  const timers = [];
  win.setTimeout = (fn) => { timers.push(fn); return timers.length; };
  win.clearTimeout = () => {};
  win.matchMedia = () => ({ matches: true });
  function hungFetch(url, opts) {
    return new Promise((resolve, reject) => {
      if (opts && opts.signal) {
        opts.signal.addEventListener("abort", () => {
          const err = new Error("aborted");
          err.name = "AbortError";
          reject(err);
        });
      }
      hungFetch.release = resolve;
    });
  }
  win.fetch = hungFetch;
  const previousWindow = global.window;
  const previousDocument = global.document;
  global.window = win;
  global.document = win.document;
  const resolved = require.resolve("./mind-atlas.js");
  delete require.cache[resolved];
  const fresh = require("./mind-atlas.js");
  try {
    fresh.mount(win.document.getElementById("mindAtlas"), {});
    const style = win.document.getElementById("mind-atlas-css");
    assert.ok(style);
    assert.match(style.textContent, /\.mind-atlas\{display:flex/);
    win.document.querySelector('[data-ekg-tab="clouds"]').click();
    assert.ok(win.document.querySelector("[data-loading='1']"));
    assert.match(win.document.querySelector("[data-panel]").textContent, /Loading the stored hours/);
    assert.equal(win.document.body.textContent.includes("5028"), false);
    hungFetch.release({
      ok: true,
      json: async () => ({ windows: [
        { gap: false, window_start: "2026-12-12T00:00:00Z", concepts: [], contacts: [] },
        { gap: false, window_start: "2026-12-12T18:00:00Z", partial: true,
          concepts: [{ concept_id: "cloud:1", level: 1, name: "agent", mass: 10, event: "born", members: { agent: 1 } }],
          contacts: [{ src: "hub", dst: "agent", rail: "cite", weight: 1 }] },
      ] }),
    });
    await new Promise((done) => setImmediate(done));
    const slider = win.document.querySelector("[data-slider]");
    assert.equal(slider.value, "1");
    assert.match(win.document.querySelector("[data-foot]").textContent, /2026-12-12T18:00:00Z/);
    assert.match(win.document.querySelector("[data-panel]").textContent, /agent/);
    assert.match(win.document.querySelector("[data-panel]").textContent, /tokens/);
    assert.ok(win.document.querySelector("[data-cloud='cloud:1']"));
    assert.ok(win.document.querySelector(".mind-atlas-bar"));
    assert.ok(win.document.querySelector("[data-tip]"));
    assert.ok(win.document.querySelector("[data-zoom='in']"));
    assert.match(win.document.querySelector("[data-hint]").textContent, /tokens/);
    win.document.querySelector("[data-cloud='cloud:1']").click();
    assert.match(win.document.querySelector("[data-panel]").textContent, /not a family-tree birth/);
    slider.value = "0";
    slider.dispatchEvent(new win.Event("input"));
    let releaseLens;
    win.fetch = (url, opts) => new Promise((resolve, reject) => {
      if (opts && opts.signal) {
        opts.signal.addEventListener("abort", () => {
          const err = new Error("aborted");
          err.name = "AbortError";
          reject(err);
        });
      }
      releaseLens = resolve;
    });
    win.document.querySelector("[data-lens='gpu']").click();
    assert.ok(win.document.querySelector("[data-loading='1']"));
    releaseLens({
      ok: true,
      json: async () => ({ windows: [
        { gap: false, window_start: "2026-12-11T18:00:00Z", concepts: [], contacts: [] },
        { gap: false, window_start: "2026-12-12T00:00:00Z", concepts: [], contacts: [] },
        { gap: false, window_start: "2026-12-12T18:00:00Z", concepts: [], contacts: [], partial: true },
      ] }),
    });
    await new Promise((done) => setImmediate(done));
    assert.equal(win.document.querySelector("[data-slider]").value, "1");
    assert.match(win.document.querySelector("[data-foot]").textContent, /^2026-12-12T00:00:00Z/);
    win.fetch = () => Promise.reject(new Error("HTTP 503"));
    win.document.querySelector("[data-lens='messages']").click();
    await new Promise((done) => setImmediate(done));
    assert.ok(win.document.querySelector("[data-load-error='1']"));
    assert.match(win.document.querySelector("[data-panel]").textContent, /The hours did not load/);
    assert.equal(win.document.querySelector("[data-panel]").textContent.includes("HTTP 503"), false);
    assert.match(win.document.querySelector("[data-foot]").textContent, /Newest stored window 2026-12-12T18:00:00Z/);
    win.fetch = () => Promise.resolve({
      ok: true,
      json: async () => ({ windows: [] }),
    });
    win.document.querySelector("[data-grain]").click();
    await new Promise((done) => setImmediate(done));
    assert.ok(win.document.querySelector("[data-empty='1']"));
    assert.equal(win.document.querySelector("[data-foot]").textContent, "No stored window.");
    win.fetch = hungFetch;
    win.document.querySelector("[data-lens='tokens']").click();
    timers[timers.length - 1]();
    await new Promise((done) => setImmediate(done));
    assert.ok(win.document.querySelector("[data-load-error='1']"));
    assert.match(win.document.querySelector("[data-foot]").textContent, /The hours did not load/);
    assert.ok(win.document.querySelector("[data-retry]"));
  } finally {
    delete require.cache[resolved];
    if (previousWindow === undefined) delete global.window;
    else global.window = previousWindow;
    if (previousDocument === undefined) delete global.document;
    else global.document = previousDocument;
  }
});

test("a member's share follows its stored weight", () => {
  const shares = atlas.memberShares({ big: 9, small: 1, "http:openai": 5 });
  assert.deepEqual(shares.map((part) => part.name), ["big", "small"]);
  assert.ok(Math.abs(shares[0].share - 0.9) < 1e-9);
  assert.ok(Math.abs(shares[1].share - 0.1) < 1e-9);
  const quiet = atlas.memberShares({ a: 0, b: 0 });
  assert.equal(quiet[0].share, null);
  assert.equal(quiet[1].share, null);
  const once = atlas.stepCam({ yaw: 1, clock: 2 }, 0.5, true);
  assert.ok(Math.abs(once.yaw - (1 + 0.72 * 0.5)) < 1e-9);
  assert.ok(Math.abs(once.clock - 2.5) < 1e-9);
  const again = atlas.stepCam(once, 0.25, true);
  assert.ok(Math.abs(again.yaw - once.yaw - 0.72 * 0.25) < 1e-9);
  const held = atlas.stepCam({ yaw: 1, clock: 0 }, 0.5, false);
  assert.equal(held.yaw, 1);
  assert.ok(Math.abs(held.clock - 0.5) < 1e-9);
  const back = atlas.stepCam({ yaw: 1, clock: 1 }, -1, true);
  assert.equal(back.yaw, 1);
  assert.equal(back.clock, 1);
});

test("the dots split by token mass", { skip: !JSDOM }, () => {
  const dom = new JSDOM("<!doctype html><body><div id=\"mindAtlas\"></div></body>");
  const win = dom.window;
  const counts = {};
  win.HTMLCanvasElement.prototype.getContext = () => ({
    fillStyle: "",
    setTransform() {}, clearRect() {},
    fillRect() { counts[this.fillStyle] = (counts[this.fillStyle] || 0) + 1; },
    fillText() {}, beginPath() {}, arc() {}, fill() {}, stroke() {}, moveTo() {}, lineTo() {},
  });
  win.requestAnimationFrame = () => 0;
  win.matchMedia = () => ({ matches: true });
  const previousWindow = global.window;
  const previousDocument = global.document;
  global.window = win;
  global.document = win.document;
  const resolved = require.resolve("./mind-atlas.js");
  delete require.cache[resolved];
  const fresh = require("./mind-atlas.js");
  try {
    fresh.mount(win.document.getElementById("mindAtlas"), {
      fixture: { windowsBody: { windows: [{
        gap: false,
        window_start: "2026-12-12T18:00:00Z",
        concepts: [
          { concept_id: "big", level: 1, name: "big", mass: 90, event: "born", members: { big: 9 } },
          { concept_id: "small", level: 1, name: "small", mass: 10, event: "born", members: { small: 1 } },
        ],
        contacts: [],
      }] } },
    });
    const colored = Object.entries(counts).filter(([color]) => color && color !== "#191919");
    colored.sort((a, b) => b[1] - a[1]);
    assert.ok(colored.length >= 2, JSON.stringify(counts));
    const ratio = colored[0][1] / colored[1][1];
    assert.ok(ratio > 6 && ratio < 12, String(ratio) + " " + JSON.stringify(colored));
    assert.match(win.document.querySelector("[data-panel]").textContent, /of the token groups/);
  } finally {
    delete require.cache[resolved];
    if (previousWindow === undefined) delete global.window;
    else global.window = previousWindow;
    if (previousDocument === undefined) delete global.document;
    else global.document = previousDocument;
  }
});

test("a zero mass is not a share", () => {
  const none = atlas.massShares([{ mass: 0 }, { mass: 0 }]);
  assert.deepEqual(none, [null, null]);
  const split = atlas.massShares([{ mass: 9 }, { mass: 1 }]);
  assert.ok(Math.abs(split[0] - 0.9) < 1e-9);
  assert.ok(Math.abs(split[1] - 0.1) < 1e-9);
  const one = atlas.massShares([{ mass: 0 }, { mass: 4 }]);
  assert.equal(one[0], 0);
  assert.ok(Math.abs(one[1] - 1) < 1e-9);
});

test("a zero mass paints no even split", { skip: !JSDOM }, () => {
  const dom = new JSDOM("<!doctype html><body><div id=\"mindAtlas\"></div></body>");
  const win = dom.window;
  const counts = {};
  const labels = [];
  win.HTMLCanvasElement.prototype.getContext = () => ({
    fillStyle: "",
    globalCompositeOperation: "source-over",
    setTransform() {}, clearRect() {},
    fillRect() {
      if (this.globalCompositeOperation === "lighter") {
        counts[this.fillStyle] = (counts[this.fillStyle] || 0) + 1;
      }
    },
    fillText(text) { labels.push(String(text)); },
    beginPath() {}, arc() {}, fill() {}, stroke() {}, moveTo() {}, lineTo() {},
  });
  win.requestAnimationFrame = () => 0;
  win.matchMedia = () => ({ matches: true });
  const previousWindow = global.window;
  const previousDocument = global.document;
  global.window = win;
  global.document = win.document;
  const resolved = require.resolve("./mind-atlas.js");
  delete require.cache[resolved];
  const fresh = require("./mind-atlas.js");
  try {
    fresh.mount(win.document.getElementById("mindAtlas"), {
      fixture: { windowsBody: { windows: [{
        gap: false,
        window_start: "2026-12-12T18:00:00Z",
        concepts: [
          { concept_id: "c1", level: 1, name: "quiet", mass: 0, event: "born", parent_ids: ["a", "b"], members: {} },
          { concept_id: "c2", level: 1, name: "still", mass: 0, event: "born", parent_ids: [], members: {} },
          { concept_id: "a", level: 0, name: "left", mass: 0, event: "born", members: {} },
          { concept_id: "b", level: 0, name: "right", mass: 0, event: "born", members: {} },
        ],
        contacts: [],
      }] } },
    });
    assert.deepEqual(counts, {});
    assert.ok(labels.length > 0);
    labels.forEach((text) => assert.equal(text.includes("%"), false, text));
    const panel = win.document.querySelector("[data-panel]");
    assert.match(panel.textContent, /No token mass in this window/);
    assert.equal(panel.textContent.includes("%"), false);
    panel.querySelector("[data-cloud='c1']").click();
    assert.deepEqual(counts, {});
    labels.forEach((text) => assert.equal(text.includes("%"), false, text));
    assert.match(panel.textContent, /No token mass stored for these groups/);
  } finally {
    delete require.cache[resolved];
    if (previousWindow === undefined) delete global.window;
    else global.window = previousWindow;
    if (previousDocument === undefined) delete global.document;
    else global.document = previousDocument;
  }
});
