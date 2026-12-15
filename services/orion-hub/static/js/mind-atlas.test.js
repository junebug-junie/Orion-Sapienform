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
});

test("an id is not a name, and an unlooked path says so", () => {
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

function fakeContext(extra) {
  const ctx = {};
  ["setTransform", "clearRect", "fillRect", "strokeRect", "fillText", "strokeText", "beginPath", "closePath", "arc", "fill", "stroke", "moveTo", "lineTo", "setLineDash"]
    .forEach((name) => { ctx[name] = () => {}; });
  ctx.measureText = (text) => ({ width: String(text).length * 6 });
  return Object.assign(ctx, extra || {});
}

function mounted(fixture, extra) {
  const tabs = ["sky", "clouds", "mesh", "block", "cites"].map((name) => `<button data-ekg-tab="${name}"></button>`).join("");
  const dom = new JSDOM(`<!doctype html><body><div id="ekgAtlasTabs">${tabs}</div><div id="mindAtlas"></div></body>`);
  const win = dom.window;
  if (typeof fixture === "function") win.fetch = fixture;
  const ctx = fakeContext(extra);
  win.HTMLCanvasElement.prototype.getContext = () => ctx;
  win.requestAnimationFrame = () => 0;
  win.matchMedia = () => ({ matches: true });
  const previous = { window: global.window, document: global.document };
  global.window = win;
  global.document = win.document;
  const resolved = require.resolve("./mind-atlas.js");
  delete require.cache[resolved];
  require("./mind-atlas.js").mount(win.document.getElementById("mindAtlas"), typeof fixture === "function" ? {} : { fixture });
  return {
    win,
    $: (selector) => win.document.querySelector(selector),
    panel: () => win.document.querySelector("[data-panel]").textContent,
    done() {
      delete require.cache[resolved];
      ["window", "document"].forEach((key) => {
        if (previous[key] === undefined) delete global[key];
        else global[key] = previous[key];
      });
    },
  };
}

const HOP = (src, dst, count, gap) => ({ rail: "bus_hop", src_kind: "organ", dst_kind: "organ", src, dst, count, latency_mean_sec: gap });
const SENT = (src, dst, count) => ({ rail: "bus_publish", src_kind: "organ", dst_kind: "channel", src, dst, count });
function day(start, contacts, more) {
  const end = new Date(Date.parse(start) + 6 * 3600 * 1000).toISOString();
  return Object.assign({ gap: false, window_start: start, window_end: end, concepts: [], contacts }, more || {});
}

test("a link is a hop between two organs, and the first stored day is not counted as new", () => {
  const starts = ["2026-12-12T00:00:00Z", "2026-12-12T06:00:00Z", "2026-12-12T12:00:00Z", "2026-12-12T18:00:00Z", "2026-12-13T00:00:00Z"];
  const model = atlas.buildModel({ windows: starts.map((start, i) => day(start, [
    HOP("hub", "orion-mind", 3, 0.5), HOP("mind", "hub", 1, 2.5), HOP("http:anthropic", "hub", 9, 1),
    SENT("hub", "orion:x", 70),
  ].concat(i === 4 ? [HOP("hub", "recall", 2, 1)] : []))) });
  assert.deepEqual(model.names, ["hub", "mind", "recall"]);
  assert.equal(model.frames[0].tot, 4);
  assert.equal(model.frames[0].list.length, 1);
  assert.equal(model.frames[0].dir.length, 2);
  assert.equal(model.frames[0].dir[0].gap, 0.5);
  assert.equal(model.bornMin, 4);
  assert.deepEqual(atlas.newLinks(model, 3), []);
  assert.deepEqual(atlas.newLinks(model, 4), ["0|2"]);
});

test("a gap window has no links, and a cite is drawn back to the experience it used", () => {
  const model = atlas.buildModel({ windows: [
    day("2026-12-12T00:00:00Z", [{ rail: "cite", src: "prime", src_kind: "organ", dst: "day_letter", dst_kind: "experience_kind", count: 4, latency_mean_sec: 3600 }]),
    { gap: true, window_start: "2026-12-12T06:00:00Z", window_end: "2026-12-12T12:00:00Z", contacts: [HOP("a", "b", 1, 1)] },
  ] });
  assert.equal(model.frames[1].gap, true);
  assert.equal(model.N, 0);
  assert.equal(model.cites.length, 1);
  assert.equal(model.cites[0].at - model.cites[0].from, 3600);
  assert.deepEqual(model.ring, [{ name: "prime", kind: false }, { name: "day_letter", kind: true }]);
});

test("a token cloud keeps its members' colour, and a cloud that died is not drawn", () => {
  const cloud = (id, mass, members, event) => ({ concept_id: id, level: 1, name: id, mass, members, event: event || "born" });
  const colors = atlas.cloudColors([
    { concepts: [cloud("a1", 9, { hub: 1 }), cloud("b1", 5, { mind: 1 })] },
    { gap: true },
    { concepts: [cloud("b2", 50, { mind: 1 }), cloud("a2", 1, { hub: 1 }), cloud("gone", 99, { x: 1 }, "died")] },
  ]);
  assert.equal(colors[2].b2, colors[0].b1);
  assert.equal(colors[2].a2, colors[0].a1);
  assert.equal("gone" in colors[2], false);
});

test("a window is named by its hours", () => {
  const at = (iso) => Date.parse(iso) / 1000;
  assert.equal(atlas.spanText(at("2026-12-14T18:00:00Z"), at("2026-12-15T00:00:00Z")), "Dec 14, 18:00 to 24:00 UTC");
});

const GROUPED = {
  message_groups: {
    clouds: [{ id: "mc:0", name: "vision · frames", concepts: ["mg:0", "mg:1"] }, { id: "mc:1", name: "grammar · event", concepts: ["mg:2"] }],
    concepts: [
      { id: "mg:0", name: "frames", channels: ["orion:vision:frames"], organs: ["vision-host"] },
      { id: "mg:1", name: "guard", channels: ["orion:vision:guard"], organs: [] },
      { id: "mg:2", name: "grammar", channels: ["orion:grammar:event"], organs: ["bus"] },
    ],
  },
  windows: [
    day("2026-12-12T00:00:00Z", [SENT("vision-host", "orion:vision:frames", 50), SENT("bus", "orion:grammar:event", 100)]),
    { gap: true, window_start: "2026-12-12T06:00:00Z", window_end: "2026-12-12T12:00:00Z", label: "missing window (issue #5028). Not a quiet hour." },
    day("2026-12-12T12:00:00Z", [
      SENT("vision-host", "orion:vision:frames", 600), SENT("vision-host", "orion:vision:guard", 150), SENT("bus", "orion:grammar:event", 250), HOP("vision-host", "bus", 12, 0.02),
    ], { rail_share: { message_count: 1000 }, concepts: [{ concept_id: "t1", level: 1, name: "agent · hub", mass: 40, event: "born", members: { agent: 1, hub: 1 } }] }),
  ],
};

test("clouds open on message traffic, and tokens are one click away with no second read", { skip: !JSDOM }, () => {
  const page = mounted({ windowsBody: GROUPED });
  try {
    assert.match(page.panel(), /1\.0k messages in six hours/);
    assert.match(page.panel(), /Biggest cloud: vision · frames at 75%/);
    page.$("[data-cloud='mc:0']").click();
    assert.match(page.panel(), /Groups inside/);
    page.$("[data-concept='mg:0']").click();
    assert.match(page.panel(), /vision:frames/);
    assert.ok(page.$("[data-panel] [data-organ='vision-host']"));
    page.$("[data-home]").click();
    page.$("[data-basis='tokens']").click();
    assert.match(page.panel(), /40 tokens/);
    assert.match(page.panel(), /agent · hub/);
    assert.equal(page.panel().includes("vision · frames"), false);
  } finally { page.done(); }
});

test("missing, broken or empty message groups fall back to tokens and say so", { skip: !JSDOM }, () => {
  const broken = { clouds: [{ id: "mc:0", name: "x", concepts: ["mg:9"] }], concepts: [] };
  [[undefined, "missing", /does not send message clouds yet/], [broken, "broken", /could not be read/], [{ clouds: {}, concepts: [] }, "broken", /could not be read/], [{ clouds: [], concepts: [] }, "empty", /No published message is stored/]].forEach(([groups, state, words]) => {
    const page = mounted({ windowsBody: { windows: GROUPED.windows, message_groups: groups } });
    try {
      assert.match(page.panel(), /agent · hub/);
      assert.match(page.$("[data-fallback='1']").textContent, words);
      assert.equal(page.$("#mindAtlas").getAttribute("data-clouds"), "tokens");
      assert.equal(page.$("#mindAtlas").getAttribute("data-message-groups"), state);
      assert.equal(page.$("[data-basis='messages']").disabled, true);
    } finally { page.done(); }
  });
  const page = mounted({ windowsBody: GROUPED });
  try {
    assert.equal(page.$("#mindAtlas").getAttribute("data-clouds"), "messages");
    assert.equal(page.$("[data-fallback]"), null);
    page.$("[data-basis='tokens']").click();
    assert.equal(page.$("#mindAtlas").getAttribute("data-clouds"), "tokens");
    assert.equal(page.$("[data-fallback]"), null);
    assert.equal(page.$("[data-basis='messages']").disabled, false);
  } finally { page.done(); }
});

/* ten clouds, one channel each. Cloud 9 is silent in the newest window, cloud 8 was silent before it. */
function tenClouds(newest) {
  const ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const before = [200, 100, 100, 100, 100, 100, 100, 100, 0, 100];
  const now = newest || [300, 100, 50, 101, 100, 100, 100, 100, 49, 0];
  const sent = (counts) => ids.filter((i) => counts[i]).map((i) => SENT("organ-" + i, "orion:c" + i, counts[i]));
  return {
    message_groups: {
      clouds: ids.map((i) => ({ id: "mc:" + i, name: "cloud " + i, concepts: ["mg:" + i] })),
      concepts: ids.map((i) => ({ id: "mg:" + i, name: "group " + i, channels: ["orion:c" + i], organs: ["organ-" + i] })),
    },
    windows: [day("2026-12-12T00:00:00Z", sent(before)), day("2026-12-12T06:00:00Z", sent(now))],
  };
}

test("an emptied store reads empty, and clouds name the days they were grouped from", { skip: !JSDOM }, () => {
  const bare = mounted({ windowsBody: { windows: [], message_groups: { clouds: [], concepts: [] } } });
  try { assert.equal(bare.$("#mindAtlas").getAttribute("data-message-groups"), "empty"); } finally { bare.done(); }
  const page = mounted({ windowsBody: tenClouds() });
  try { assert.match(page.$("[data-foot]").textContent, /Groups, shares, names.*from the rows of Dec 12 to Dec 12\./); } finally { page.done(); }
});

test("a gap as the first window does not hide the message clouds", { skip: !JSDOM }, () => {
  const body = tenClouds();
  body.windows.unshift({ gap: true, window_start: "2026-12-11T18:00:00Z", window_end: "2026-12-12T00:00:00Z", label: "missing window" });
  const page = mounted({ windowsBody: body });
  try {
    assert.equal(page.$("#mindAtlas").getAttribute("data-clouds"), "messages");
    assert.match(page.panel(), /1\.0k messages/);
  } finally { page.done(); }
});

test("an organ that sent messages but has no stored path says both", { skip: !JSDOM }, async () => {
  const api = hub();
  const page = mounted(api.fetch);
  try {
    page.$("[data-ekg-tab='mesh']").click();
    api.last("/windows").send(Object.assign({ grain: "6h" }, GROUPED));
    await api.settle();
    page.$("[data-panel] [data-organ='vision-host']").click();
    api.last("/organ/vision-host").send({ tracts: [], contacts: [SENT("vision-host", "orion:vision:frames", 600)] });
    await api.settle();
    assert.match(page.panel(), /It sent 600 messages in this window\. No path is stored for them/);
  } finally { page.done(); }
});

test("share is of this window, and growth is against the window before", { skip: !JSDOM }, () => {
  const model = atlas.buildModel(tenClouds());
  assert.deepEqual(model.messageClouds[1].map((c) => c.mass), [300, 100, 50, 101, 100, 100, 100, 100, 49, 0]);
  const page = mounted({ windowsBody: tenClouds() });
  const row = (i) => { const all = page.panel(); const at = all.lastIndexOf("cloud " + i); return all.slice(at, all.indexOf("group " + i, at)); };
  try {
    assert.match(page.panel(), /1\.0k messages in six hours\. One dot is less than one\./);
    assert.match(row(0), /30%/);
    assert.match(row(0), /300 messages, up 50% since the last window/);
    assert.match(row(1), /100 messages, steady since the last window/);
    assert.match(row(2), /50 messages, down 50% since the last window/);
    assert.match(row(8), /49 messages, silent in the last window/);
    assert.match(page.panel(), /Silent in this window, 100 messages in the last one\./);
    assert.equal(/NaN|Infinity/.test(page.panel()), false);
    assert.match(page.panel(), /Fastest grower: cloud 0, up 50%/);
  } finally { page.done(); }
});

test("a cloud past the eighth colour is grey, has its own name, and opens; a silent one stays listed", { skip: !JSDOM }, () => {
  const words = [];
  const page = mounted({ windowsBody: tenClouds([300, 0, 0, 0, 0, 0, 0, 0, 200, 0]) }, { fillText(text, x, y) { words.push([text, x, y]); } });
  try {
    const at = words.filter(([text]) => /^cloud 8 /.test(text)).pop();
    assert.ok(at, "the grey cloud is named on the picture");
    assert.equal(words.some(([text]) => /^cloud 9/.test(text)), false);
    assert.ok(page.$("[data-hide='mc:9']"));
    page.$("[data-canvas]").dispatchEvent(new page.win.MouseEvent("click", { clientX: at[1], clientY: at[2], bubbles: true }));
    assert.match(page.panel(), /^All clouds \/ cloud 8/);
    assert.match(page.panel(), /c8/);
  } finally { page.done(); }
});

test("a gap is an empty box on the timeline and says it is missing, never a zero bar", { skip: !JSDOM }, () => {
  let boxes = 0;
  const page = mounted({ windowsBody: GROUPED }, { strokeRect() { boxes++; } });
  try {
    assert.ok(boxes > 0);
    const slider = page.$("[data-slider]");
    slider.value = "1";
    slider.dispatchEvent(new page.win.Event("input"));
    assert.ok(page.$("[data-gap='1']"));
    assert.match(page.panel(), /Not a quiet hour/);
  } finally { page.done(); }
});

test("full screen has its own tabs, and each view has its own panel", { skip: !JSDOM }, () => {
  const page = mounted({ windowsBody: GROUPED });
  try {
    page.$("[data-full]").click();
    assert.ok(page.$("#mindAtlas").classList.contains("mind-atlas-full"));
    page.$("[data-view='mesh']").click();
    assert.match(page.panel(), /organs active/);
    assert.match(page.panel(), /Busiest links in this window/);
    assert.match(page.panel(), /20 ms/);
    page.$("[data-view='block']").click();
    assert.match(page.panel(), /The bright slice is this window/);
    page.$("[data-view='cites']").click();
    assert.match(page.panel(), /No cite is stored up to this window/);
    page.$("[data-full]").click();
    assert.equal(page.$("#mindAtlas").classList.contains("mind-atlas-full"), false);
  } finally { page.done(); }
});

/* A Hub whose answers are released by hand: calls[i].send(body) or calls[i].fail(). */
function hub() {
  const calls = [];
  const fetch = (url) => new Promise((resolve, reject) => {
    calls.push({ url, send: (body) => resolve({ ok: true, json: async () => body }), fail: () => reject(new Error("HTTP 503")) });
  });
  const settle = () => new Promise((done) => setImmediate(() => setImmediate(done)));
  const last = (part) => calls.filter((call) => call.url.includes(part)).pop();
  return { calls, fetch, settle, last };
}

const CITE = (src, dst, count) => ({ rail: "cite", src_kind: "organ", dst_kind: "experience_kind", src, dst, count, latency_mean_sec: 60 });

test("a new grain forgets the ring pick and the hidden clouds of the old one", { skip: !JSDOM }, async () => {
  const api = hub();
  const rings = [];
  const page = mounted(api.fetch, { arc(x, y, r) { if (r === 5.5) rings.push([x, y]); } });
  try {
    page.$("[data-ekg-tab='clouds']").click();
    const six = JSON.parse(JSON.stringify(GROUPED));
    six.windows[2].contacts.push(CITE("prime", "day_letter", 3), CITE("chat", "chat_turn", 2));
    api.last("/windows").send(Object.assign({ grain: "6h" }, six));
    await api.settle();
    page.$("[data-hide='mc:0']").click();
    assert.match(page.panel(), /1\.0k messages in six hours/);
    assert.match(page.panel(), /Shares leave out 1 hidden cloud\./);
    page.$("[data-ekg-tab='cites']").click();
    const [x, y] = rings.pop();
    page.$("[data-canvas]").dispatchEvent(new page.win.MouseEvent("click", { clientX: x, clientY: y, bubbles: true }));
    assert.match(page.panel(), /^All cites \/ prime/);
    page.$("[data-ekg-tab='clouds']").click();
    page.$("[data-grain]").click();
    const one = Object.assign({ grain: "1h" }, GROUPED);
    api.last("/windows").send(one);
    await api.settle();
    assert.equal(page.panel().includes("hidden cloud"), false);
    page.$("[data-ekg-tab='cites']").click();
    assert.match(page.panel(), /No cite is stored up to this window/);
  } finally { page.done(); }
});

test("a failed 1 hour read does not rename the six-hour rows on screen", { skip: !JSDOM }, async () => {
  const api = hub();
  const page = mounted(api.fetch);
  try {
    page.$("[data-ekg-tab='clouds']").click();
    api.last("/windows").send(Object.assign({ grain: "6h" }, GROUPED));
    await api.settle();
    page.$("[data-grain]").click();
    assert.match(page.panel(), /messages in six hours/);
    api.last("/windows").fail();
    await api.settle();
    assert.ok(page.$("[data-load-error='1']"));
    assert.match(page.panel(), /messages in six hours/);
    assert.match(page.$("[data-sub]").textContent, /six-hour windows/);
  } finally { page.done(); }
});

test("a late organ answer does not land on a newer window", { skip: !JSDOM }, async () => {
  const api = hub();
  const page = mounted(api.fetch);
  const path = (id, steps) => ({ tracts: [{ correlation_id: id, step_count: steps, organ_count: 2, segment_started_at: "2026-12-12T00:00:00Z" }], contacts: [] });
  try {
    page.$("[data-ekg-tab='mesh']").click();
    api.last("/windows").send(Object.assign({ grain: "6h" }, GROUPED));
    await api.settle();
    page.$("[data-panel] [data-organ='vision-host']").click();
    const slow = api.last("/organ/vision-host");
    const timers = [];
    page.win.setTimeout = (fn) => { timers.push(fn); return timers.length; };
    const slider = page.$("[data-slider]");
    slider.value = "0";
    slider.dispatchEvent(new page.win.Event("input"));
    timers.forEach((fn) => fn());
    const quick = api.last("/organ/vision-host");
    assert.notEqual(quick, slow);
    quick.send(path("right", 7));
    await api.settle();
    slow.send(path("stale", 99));
    await api.settle();
    assert.match(page.panel(), /7 steps/);
    assert.equal(page.panel().includes("99 steps"), false);
  } finally { page.done(); }
});

test("a real path always belongs to the window on screen, and failures stop", { skip: !JSDOM }, async () => {
  const api = hub();
  const page = mounted(api.fetch);
  try {
    page.$("[data-ekg-tab='mesh']").click();
    const body = JSON.parse(JSON.stringify(GROUPED));
    body.windows[0].contacts.push(HOP("vision-host", "bus", 2, 1));
    api.last("/windows").send(Object.assign({ grain: "6h" }, body));
    await api.settle();
    page.$("[data-show='paths']").click();
    assert.match(api.last("/organ/").url, /from=2026-12-12T12/);
    api.last("/organ/").send({ tracts: [{ correlation_id: "c1", organ_count: 2 }] });
    await api.settle();
    api.last("/tract/c1").fail();
    await api.settle();
    assert.match(page.panel(), /None of these paths loaded/);
    const before = api.calls.length;
    page.$("[data-ekg-tab='block']").click();
    const slider = page.$("[data-slider]");
    slider.value = "0";
    slider.dispatchEvent(new page.win.Event("input"));
    assert.equal(api.calls.length, before);
    page.$("[data-ekg-tab='mesh']").click();
    assert.equal(api.calls.length, before + 1);
    assert.match(api.last("/organ/").url, /from=2026-12-12T00/);
    assert.equal(page.panel().includes("None of these paths"), false);
  } finally { page.done(); }
});

test("a partial window says so under every view, and is not compared", { skip: !JSDOM }, () => {
  const body = JSON.parse(JSON.stringify(GROUPED));
  body.windows.splice(1, 1);
  body.windows[0].partial = true;
  body.windows[1].partial = true;
  const page = mounted({ windowsBody: body });
  try {
    assert.equal(page.panel().includes("since the last window"), false);
    ["clouds", "mesh", "block", "cites"].forEach((name) => {
      page.$(`[data-ekg-tab='${name}']`).click();
      assert.match(page.$("[data-foot]").textContent, /undercount/, name);
    });
  } finally { page.done(); }
});

test("sent by names only the organs that sent in this window", () => {
  const model = atlas.buildModel({ windows: [day("2026-12-12T00:00:00Z", [SENT("a", "orion:x", 9)]), day("2026-12-12T06:00:00Z", [SENT("b", "orion:x", 1)])] });
  assert.deepEqual(model.publishers[1]["orion:x"], ["b"]);
});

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
  win.HTMLCanvasElement.prototype.getContext = () => fakeContext();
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
    assert.match(win.document.querySelector("[data-when]").textContent, /^Dec 12, 18:00/);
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
    win.fetch = () => Promise.reject(new Error("HTTP 503"));
    win.document.querySelector("[data-grain]").click();
    await new Promise((done) => setImmediate(done));
    assert.ok(win.document.querySelector("[data-load-error='1']"));
    assert.match(win.document.querySelector("[data-panel]").textContent, /The hours did not load/);
    assert.equal(win.document.querySelector("[data-panel]").textContent.includes("HTTP 503"), false);
    win.fetch = () => Promise.resolve({
      ok: true,
      json: async () => ({ windows: [
        { gap: false, window_start: "2026-12-11T18:00:00Z", concepts: [], contacts: [] },
        { gap: false, window_start: "2026-12-12T00:00:00Z", concepts: [], contacts: [] },
        { gap: false, window_start: "2026-12-12T18:00:00Z", concepts: [], contacts: [], partial: true },
      ] }),
    });
    win.document.querySelector("[data-retry]").click();
    await new Promise((done) => setImmediate(done));
    assert.equal(win.document.querySelector("[data-slider]").value, "1");
    assert.match(win.document.querySelector("[data-when]").textContent, /^Dec 12, 00:00/);
    win.fetch = () => Promise.resolve({
      ok: true,
      json: async () => ({ windows: [] }),
    });
    win.document.querySelector("[data-grain]").click();
    await new Promise((done) => setImmediate(done));
    assert.ok(win.document.querySelector("[data-empty='1']"));
    assert.equal(win.document.querySelector("[data-foot]").textContent, "No stored window.");
    win.fetch = hungFetch;
    win.document.querySelector("[data-grain]").click();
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
});

test("the dots split by token mass", { skip: !JSDOM }, () => {
  const dom = new JSDOM("<!doctype html><body><div id=\"mindAtlas\"></div></body>");
  const win = dom.window;
  const counts = {};
  win.HTMLCanvasElement.prototype.getContext = () => fakeContext({
    fillStyle: "",
    globalCompositeOperation: "source-over",
    fillRect() { if (this.globalCompositeOperation === "lighter") counts[this.fillStyle] = (counts[this.fillStyle] || 0) + 1; },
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

test("a zero mass paints no even split", { skip: !JSDOM }, () => {
  const dom = new JSDOM("<!doctype html><body><div id=\"mindAtlas\"></div></body>");
  const win = dom.window;
  const counts = {};
  const labels = [];
  win.HTMLCanvasElement.prototype.getContext = () => fakeContext({
    fillStyle: "",
    globalCompositeOperation: "source-over",
    fillRect() {
      if (this.globalCompositeOperation === "lighter") {
        counts[this.fillStyle] = (counts[this.fillStyle] || 0) + 1;
      }
    },
    fillText(text) { labels.push(String(text)); },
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
