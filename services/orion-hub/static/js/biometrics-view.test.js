const test = require("node:test");
const assert = require("node:assert/strict");
const biometricsView = require("./biometrics-view.js");

const { shouldPoll, laneBadge } = biometricsView;

// A backgrounded tab keeps running setInterval (throttled, not stopped), so
// without this gate a Hub left open in a background tab polled
// /api/biometrics/preview/{snapshot,induction,gpu} forever with nobody
// looking -- and /induction is the route that reads a 187k-row table.
test("polls while the page is visible", () => {
  assert.equal(shouldPoll({ hidden: false }), true);
});

test("does not poll while the page is hidden", () => {
  assert.equal(shouldPoll({ hidden: true }), false);
});

// Failing open matters: a document without the Page Visibility API that we
// treated as hidden would stop refreshing forever, and stale-but-rendered
// tiles are indistinguishable from calm live ones.
test("polls when the document does not implement the Page Visibility API", () => {
  assert.equal(shouldPoll({}), true);
  assert.equal(shouldPoll(null), true);
});

// `hidden` is specified as a boolean. Anything else is not a hidden signal,
// and must not be coerced into one -- a truthy non-boolean silently pausing
// every poll is exactly the failure this guard exists to avoid.
test("only a literal boolean true counts as hidden", () => {
  assert.equal(shouldPoll({ hidden: "true" }), true);
  assert.equal(shouldPoll({ hidden: 1 }), true);
  assert.equal(shouldPoll({ hidden: undefined }), true);
});

// Stage 5.5: the GPU lane badge shows what the pool says is on the card, and
// greys out only when the server says the card is not labelled (not by string
// match -- "no pool state" is unknown, and must not render as a live lane).
test("a pool-derived lane renders as an assigned badge", () => {
  const b = laneBadge({ lane: "world, diffusion", lane_assigned: true });
  assert.equal(b.text, "world, diffusion");
  assert.equal(b.assigned, true);
  assert.match(b.className, /indigo/);
});

test("no pool state renders greyed, not as a live lane", () => {
  const b = laneBadge({ lane: "no pool state", lane_assigned: false });
  assert.equal(b.text, "no pool state");
  assert.equal(b.assigned, false);
  assert.match(b.className, /gray/);
});

test("a response without lane_assigned falls back to the unassigned string", () => {
  assert.equal(laneBadge({ lane: "unassigned" }).assigned, false);
  assert.equal(laneBadge({ lane: "chat" }).assigned, true);
  assert.equal(laneBadge({}).text, "unassigned");
});

// Motherboard heat tile: read from the node's own snapshot measurements, else from athena's
// cluster_measurements_by_node (hecate's BMC is polled by athena's proxy), and absent (not 0)
// when nobody measured it -- the tile then renders "—".
test("boardTempFor reads board_temp_c_max from the node's own snapshot", () => {
  const snap = { summary: { measurements: { board_temp_c_max: 45.0, temp_c_max: 63.0 } } };
  const athena = { cluster_measurements_by_node: { circe: { board_temp_c_max: 99.0 } } };
  assert.equal(biometricsView.boardTempFor("circe", snap, athena), 45.0);
});

test("boardTempFor falls back to athena's proxied reading (hecate)", () => {
  const own = { summary: { measurements: { temp_c_max: 63.0 } } };
  const athena = { cluster_measurements_by_node: { hecate: { chassis_watts: 401, board_temp_c_max: 40.0 } } };
  assert.equal(biometricsView.boardTempFor("hecate", own, athena), 40.0);
});

test("boardTempFor is undefined when nothing measured it", () => {
  assert.equal(biometricsView.boardTempFor("hecate", { ok: false }, null), undefined);
  assert.equal(biometricsView.boardTempFor("hecate", { summary: { measurements: {} } }, {}), undefined);
  assert.equal(biometricsView.boardTempFor("hecate", null, { cluster_measurements_by_node: { circe: {} } }), undefined);
});

// Orion's tiredness gauge (dream sleep pressure). Live 2026-10-09: 11.06 / 3.0.
const { tirednessModel } = biometricsView;
const reading = (pressure, extra = {}) => ({
  enabled: true, ready: false, too_soon: false, is_idle: true,
  pressure: { pressure, threshold: 3, idle_minutes: 30, idle_required_minutes: 45, new_counts: {}, ...extra.p },
  ...extra.flags,
});

test("tiredness puts the sleep line mid-track and fills proportionally below it", () => {
  const m = tirednessModel(reading(1.5));
  assert.equal(m.available, true);
  assert.equal(m.lineFraction, 0.5);
  assert.equal(m.fraction, 0.25);
  assert.equal(m.level, "Getting tired");
  assert.equal(m.waiting, "Not tired enough to sleep yet");
});

test("tiredness past twice the line pins the fill and says it is off the scale", () => {
  const m = tirednessModel(reading(11.06, { flags: { too_soon: true } }));
  assert.equal(m.fraction, 1);
  assert.equal(m.overflow, true);
  assert.equal(m.level, "Ready to sleep");
  assert.match(m.waiting, /6 h minimum/);
});

test("zero tiredness reads rested, and the reason it is not asleep follows the gates", () => {
  assert.equal(tirednessModel(reading(0)).level, "Rested");
  assert.equal(tirednessModel(reading(4, { flags: { is_idle: false } })).waiting, "Waiting for 15 more min with no chat");
  assert.equal(tirednessModel(reading(4, { flags: { is_idle: false }, p: { idle_minutes: null } })).waiting,
    "Can't tell how long since the last chat");
  assert.equal(tirednessModel(reading(4, { flags: { ready: true } })).waiting, "Will sleep at the next check");
  assert.equal(tirednessModel(reading(4, { flags: { enabled: false } })).waiting, "Sleep loop is off");
});

test("new material is named in plain words, in a fixed order", () => {
  const m = tirednessModel(reading(9, { p: { new_counts: { crystallization: 1, metacog: 14 } } }));
  assert.equal(m.newText, "New since last sleep: 14 self-noticed problems · 1 new memory");
  assert.equal(tirednessModel(reading(0)).newText, "Nothing new since last sleep");
});

// An unavailable dream service must not render as a calm, rested gauge.
test("a missing or malformed reading is unavailable, never rested", () => {
  assert.equal(tirednessModel({}).available, false);
  assert.equal(tirednessModel({ pressure: { pressure: 0 } }).available, false);
  assert.equal(tirednessModel({ pressure: { pressure: 1, threshold: -1 } }).available, false);
});

// Below the line but overdue: run_cycle_once's backstop sleeps once idle, so the
// gauge must not say "not tired enough" right before a sleep (review, 2026-10-09).
test("the overdue backstop is named instead of 'not tired enough'", () => {
  const overdue = { overdue: true, candidates: 12, lookback_hours: 48 };
  assert.equal(tirednessModel(reading(0.4, { flags: { ...overdue, is_idle: false } })).waiting,
    "Overdue (48 h since last sleep), waiting for 15 more min with no chat");
  assert.equal(tirednessModel(reading(0.4, { flags: overdue })).waiting, "Overdue \u2014 will sleep at the next check");
  // nothing to replay: the backstop does not fire
  assert.equal(tirednessModel(reading(0.4, { flags: { ...overdue, candidates: 0 } })).waiting, "Not tired enough to sleep yet");
  // the 6 h minimum still comes first
  assert.match(tirednessModel(reading(0.4, { flags: { ...overdue, too_soon: true } })).waiting, /6 h minimum/);
});

test("a sleep line of 0 reads always ready, not unavailable", () => {
  const m = tirednessModel(reading(0, { p: { threshold: 0 } }));
  assert.equal(m.available, true);
  assert.equal(m.level, "Ready to sleep");
  assert.equal(m.lineFraction, 0);
});

// Flicker regression: a poll must keep the previous tiles on screen until every
// reading is back, then swap in one step -- never blank the card while fetching.
function fakeDom() {
  function node() {
    return {
      children: [],
      classList: { toggle() {}, add() {}, remove() {} },
      get firstChild() { return this.children[0] || null; },
      appendChild(c) {
        if (c && c.isFragment) { this.children.push(...c.children); c.children = []; }
        else this.children.push(c);
        return c;
      },
      removeChild(c) { this.children.splice(this.children.indexOf(c), 1); },
      replaceChildren(frag) { this.children = []; this.appendChild(frag); },
    };
  }
  const grid = node();
  const status = node();
  return {
    grid,
    status,
    doc: {
      getElementById: (id) => ({ biometricsPreviewGrid: grid, biometricsPreviewStatus: status })[id] || null,
      createElement: () => node(),
      createTextNode: () => node(),
      createDocumentFragment: () => Object.assign(node(), { isFragment: true }),
    },
  };
}

test("card poll keeps the old tiles until new readings arrive, then swaps once", async () => {
  const { grid, status, doc } = fakeDom();
  const pending = [];
  global.document = doc;
  global.fetch = (url, opts) =>
    new Promise((resolve) => pending.push(() => resolve({ json: async () => ({ ok: true, node: "athena", summary: {} }) })));
  try {
    const old = { old: true };
    grid.children = [old];
    const poll = biometricsView.loadCardPreview();
    // A second tick while the first is in flight must not start another fetch round.
    assert.equal(biometricsView.loadCardPreview(), poll);
    await new Promise((r) => setImmediate(r));
    assert.deepEqual(grid.children, [old], "card blanked while fetching");
    assert.notEqual(status.textContent, "Loading…", "status flipped to Loading on a refresh");
    pending.splice(0).forEach((go) => go());
    await poll;
    assert.equal(grid.children.length, 9); // 3 nodes x (strain, power, mobo)
    assert.ok(!grid.children.includes(old));
    // The guard must release once the round finishes, or the card would freeze forever.
    const again = biometricsView.loadCardPreview();
    assert.notEqual(again, poll);
    pending.splice(0).forEach((go) => go());
    await again;
  } finally {
    delete global.document;
    delete global.fetch;
  }
});

test("a hung card request is aborted, so the guard can't freeze the card", async () => {
  const { grid, status, doc } = fakeDom();
  global.document = doc;
  let aborted = 0;
  global.fetch = (url, opts) =>
    new Promise((_, reject) => opts.signal.addEventListener("abort", () => { aborted++; reject(new Error("aborted")); }));
  const realSetTimeout = global.setTimeout;
  global.setTimeout = (fn) => realSetTimeout(fn, 0); // fire the abort timer immediately
  try {
    await biometricsView.loadCardPreview();
    assert.equal(aborted, 6); // 3 nodes x (snapshot, induction)
    assert.equal(grid.children.length, 9);
    assert.equal(status.textContent, "partial");
  } finally {
    global.setTimeout = realSetTimeout;
    delete global.document;
    delete global.fetch;
  }
});

// --- GPU subview: tiles, charts, and what to draw when a node is off ---------------------

const { gpuTileModel, gpuChartModel, gpuCardsToDraw, gpuStatusText, GPU_METRICS } = biometricsView;
const metric = (key) => GPU_METRICS.find((m) => m.key === key);

// The live card as the server sends it: nvidia-smi text for its own fields.
const LIVE_GPU = {
  index: "1",
  name: " Tesla T10",
  utilization_gpu: " 98",
  memory_used_mb: " 12505",
  memory_total_mb: " 16384",
  power_draw_watts: " 100.52",
  power_limit_watts: 150,
  temperature_c: 78,
  trend: [
    { t: "2026-12-24T11:39:58Z", utilization_gpu: " 5", temperature_c: null, memory_used_mb: 12000, power_draw_watts: 31 },
    { t: "2026-12-24T11:40:28Z", utilization_gpu: " 98", temperature_c: 78, memory_used_mb: 12505, power_draw_watts: 100.52 },
  ],
};

test("GPU tiles show real values with units, temperature included", () => {
  const tiles = gpuTileModel(LIVE_GPU);
  assert.deepEqual(tiles.map((t) => t.label), ["temperature", "busy", "memory", "power"]);
  assert.equal(tiles[0].value, "78 °C");
  assert.equal(tiles[1].value, "98%");
  assert.equal(tiles[1].tone, "critical");
  assert.equal(tiles[2].value, "12.2 / 16.0 GB");
  assert.match(tiles[2].sub, /^76% full/);
  assert.equal(tiles[2].tone, "critical");
  assert.equal(tiles[3].value, "101 W");
  assert.match(tiles[3].sub, /150 W limit/);
  tiles.forEach((t) => assert.ok(t.sub.length > 0, t.label + " says what it is"));
});

test("a GPU reading that is missing is a dash, never a zero", () => {
  const tiles = gpuTileModel({ index: "0", utilization_gpu: "[N/A]", memory_used_mb: "", temperature_c: null });
  assert.equal(tiles[0].value, "—");
  assert.equal(tiles[1].value, "—");
  assert.equal(tiles[1].tone, "neutral");
  assert.equal(tiles[2].value, "— / — GB");
  assert.equal(tiles[2].tone, "neutral");
  assert.equal(tiles[3].value, "—");
});

test("the live window charts every reading from the card's own trend", () => {
  const temp = gpuChartModel(metric("temperature_c"), LIVE_GPU, null, "live");
  assert.deepEqual(temp.series.map((p) => p.v), [78]); // the null sample is left out
  const busy = gpuChartModel(metric("utilization_gpu"), LIVE_GPU, null, "live");
  assert.deepEqual(busy.series.map((p) => p.v), [5, 98]);
  assert.deepEqual(busy.options.fixed, [0, 100]);
  const mem = gpuChartModel(metric("memory_used_mb"), LIVE_GPU, null, "live");
  assert.ok(Math.abs(mem.series[1].v - 12505 / 1024) < 1e-9); // charted in GB
  assert.equal(mem.options.ceil, 16);
  assert.equal(mem.options.unit, "GB");
});

test("a history window charts the stored averages with their peaks, and says busy % is not kept", () => {
  const history = {
    index: "1",
    memory_total_mb: 16384,
    series: {
      temperature_c: [{ t: "2026-12-23T12:00:00Z", v: 61, max: 80 }, { t: "2026-12-23T12:03:00Z", v: 62, max: 62 }],
      memory_used_mb: [{ t: "2026-12-23T12:00:00Z", v: 2048, max: 4096 }],
    },
    stats: { temperature_c: { min: 40, max: 80 }, memory_used_mb: { min: 1024, max: 4096 } },
  };
  const temp = gpuChartModel(metric("temperature_c"), LIVE_GPU, history, "24h", 180);
  assert.deepEqual(temp.series.map((p) => [p.v, p.peak]), [[61, 80], [62, 62]]);
  assert.deepEqual(temp.options.stats, { min: 40, max: 80 });
  assert.equal(temp.options.gapMs, 90000); // half a bucket: the line breaks past 1.5 buckets
  assert.equal(temp.options.lastIsAverage, true);
  assert.equal(gpuChartModel(metric("temperature_c"), LIVE_GPU, null, "live").options.lastIsAverage, undefined);
  const mem = gpuChartModel(metric("memory_used_mb"), LIVE_GPU, history, "24h", 180);
  assert.deepEqual(mem.series.map((p) => [p.v, p.peak]), [[2, 4]]);
  assert.deepEqual(mem.options.stats, { min: 1, max: 4 });
  const busy = gpuChartModel(metric("utilization_gpu"), LIVE_GPU, history, "24h", 180);
  assert.deepEqual(busy.series, []);
  assert.match(busy.options.emptyText, /50 minutes/);
  const power = gpuChartModel(metric("power_draw_watts"), LIVE_GPU, history, "24h", 180);
  assert.deepEqual(power.series, []); // no stored watts for this card: empty, not zero
  // the read worked but this card recorded nothing: the chart's own "no readings" text
  const none = gpuChartModel(metric("temperature_c"), LIVE_GPU, undefined, "24h", 180, false);
  assert.equal(none.options.emptyText, undefined);
  // the read itself failed: say that
  const failed = gpuChartModel(metric("temperature_c"), LIVE_GPU, undefined, "24h", 180, true);
  assert.equal(failed.options.emptyText, "history unavailable");
});

test("a node that is off still shows what it recorded, in a history window", () => {
  const live = [{ index: "0" }];
  assert.equal(gpuCardsToDraw(live, [{ index: "0" }, { index: "1" }]), live);
  const fromHistory = gpuCardsToDraw([], [{ index: "0", memory_total_mb: 32768 }]);
  assert.deepEqual(fromHistory, [{ index: "0", name: null, historyOnly: true, memory_total_mb: 32768 }]);
  assert.deepEqual(gpuCardsToDraw([], null), []);
});

test("the status line says why a node is silent and where to look", () => {
  assert.match(gpuStatusText("hecate", "live", { ok: true }, 2), /^2 GPU\(s\) on hecate · updated /);
  assert.equal(
    gpuStatusText("hecate", "live", { ok: false, status: "RESTING" }, 0),
    "hecate is resting (powered down on purpose) · pick 24h, 3d or 7d to see what it recorded"
  );
  assert.equal(
    gpuStatusText("hecate", "7d", { ok: false }, 2),
    "hecate is not answering · showing what it recorded over the last 7d"
  );
  assert.equal(gpuStatusText("circe", "24h", { ok: false }, 0, { ok: true, cards: [] }), "circe is not answering · nothing recorded in the last 24h");
});

test("no cards: a failed history read and a fast clock are named, never 'nothing recorded'", () => {
  const off = { ok: false };
  assert.equal(gpuStatusText("circe", "24h", off, 0, { ok: false, cards: [] }), "circe is not answering · history unavailable");
  assert.equal(
    gpuStatusText("hecate", "24h", off, 0, { ok: true, cards: [], clock_ahead_rows: 2850 }),
    "hecate is not answering · 2850 readings left out: this node's clock runs fast"
  );
  assert.match(gpuStatusText("hecate", "24h", { ok: true }, 2, { ok: true, cards: [], clock_ahead_rows: 3 }), /· 3 readings left out/);
});

test("a failed history read is held for a minute, like a good one, not retried on every poll", async () => {
  let reads = 0;
  global.fetch = () => { reads++; return Promise.reject(new Error("pool busy")); };
  const realNow = Date.now;
  let at = realNow();
  Date.now = () => at;
  try {
    for (const wait of [0, 10000, 20000, 29000]) { // 0, 10, 30 and 59 s: the tab's polls
      at += wait;
      const answer = await biometricsView.loadGpuHistory("circe", "7d");
      assert.equal(answer.payload.ok, false);
    }
    assert.equal(reads, 1);
    at += 2000; // 61 s
    await biometricsView.loadGpuHistory("circe", "7d");
    assert.equal(reads, 2);
  } finally {
    Date.now = realNow;
    delete global.fetch;
  }
});
