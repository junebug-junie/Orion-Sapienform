const test = require("node:test");
const assert = require("node:assert/strict");
const chart = require("./metric-chart.js");

test("toNumber reads nvidia-smi text and treats empty or not-a-number as absent, not zero", () => {
  assert.equal(chart.toNumber(" 44"), 44);
  assert.equal(chart.toNumber("23.62"), 23.62);
  assert.equal(chart.toNumber(0), 0);
  assert.equal(chart.toNumber(" "), null);
  assert.equal(chart.toNumber(""), null);
  assert.equal(chart.toNumber("[N/A]"), null);
  assert.equal(chart.toNumber(null), null);
  assert.equal(chart.toNumber(undefined), null);
});

test("toSeries drops points with no value or time, scales, and sorts oldest first", () => {
  const series = chart.toSeries(
    [
      { t: "2026-12-24T11:01:00Z", memory_used_mb: " 2048" },
      { t: "2026-12-24T11:00:00Z", memory_used_mb: "1024" },
      { t: "2026-12-24T11:02:00Z", memory_used_mb: "[N/A]" },
      { t: "garbage", memory_used_mb: "1" },
      { t: "2026-12-24T11:03:00Z" },
    ],
    "memory_used_mb",
    { scale: 1 / 1024 }
  );
  assert.deepEqual(series.map((p) => p.v), [1, 2]);
  assert.ok(series[0].ms < series[1].ms);
});

test("toSeries carries the bucket peak when asked", () => {
  const series = chart.toSeries([{ t: "2026-12-24T11:00:00Z", v: 61, max: 78 }], "v", { peakField: "max" });
  assert.equal(series[0].peak, 78);
});

test("splitRuns breaks the line across an outage instead of drawing through it", () => {
  const at = (min) => ({ ms: min * 60000, v: 1 });
  const runs = chart.splitRuns([at(0), at(1), at(2), at(30), at(31)]);
  assert.deepEqual(runs.map((r) => r.length), [3, 2]);
  assert.deepEqual(chart.splitRuns([]), []);
  assert.deepEqual(chart.splitRuns([at(0)]).map((r) => r.length), [1]);
});

test("splitRuns uses the expected spacing when the data is too sparse to show its own", () => {
  // two points an hour apart, expected every 5 min: a gap, not one line
  const runs = chart.splitRuns([{ ms: 0, v: 1 }, { ms: 3600000, v: 1 }], 300000);
  assert.equal(runs.length, 2);
  // without the expected spacing the same two points would be joined
  assert.equal(chart.splitRuns([{ ms: 0, v: 1 }, { ms: 3600000, v: 1 }]).length, 1);
  const three = chart.splitRuns([{ ms: 0, v: 1 }, { ms: 300000, v: 1 }, { ms: 7200000, v: 1 }], 300000);
  assert.deepEqual(three.map((r) => r.length), [2, 1]);
});

test("domain widens a flat line to minSpan and stays inside floor and ceil", () => {
  const flat = chart.domain([{ v: 44, peak: null }, { v: 44, peak: null }], { minSpan: 10 });
  assert.ok(flat.hi - flat.lo >= 10);
  assert.ok(flat.lo < 44 && flat.hi > 44);
  const floored = chart.domain([{ v: 1, peak: null }, { v: 3, peak: null }], { floor: 0, minSpan: 20 });
  assert.equal(floored.lo, 0);
  const capped = chart.domain([{ v: 15.9, peak: null }, { v: 16, peak: null }], { floor: 0, ceil: 16, minSpan: 4 });
  assert.equal(capped.hi, 16);
});

test("domain covers a bucket's peak and honours a fixed scale", () => {
  const dom = chart.domain([{ v: 60, peak: 90 }, { v: 62, peak: 63 }], {});
  assert.ok(dom.hi >= 90);
  assert.deepEqual(chart.domain([{ v: 5, peak: null }], { fixed: [0, 100] }), { lo: 0, hi: 100 });
  assert.deepEqual(chart.domain([], {}), { lo: 0, hi: 1 });
});

test("formatValue writes the unit and a dash for a missing value", () => {
  assert.equal(chart.formatValue(44.4, 0, "°C"), "44 °C");
  assert.equal(chart.formatValue(98, 0, "%"), "98%");
  assert.equal(chart.formatValue(12.21, 1, "GB"), "12.2 GB");
  assert.equal(chart.formatValue(NaN, 0, "W"), "—");
  assert.equal(chart.formatValue(null, 0, "W"), "—");
});

test("readoutText names the reading and adds the peak only when it differs", () => {
  const ms = Date.parse("2026-12-24T11:00:00Z");
  const withPeak = chart.readoutText({ ms, v: 61.2, peak: 78 }, { label: "Temperature", unit: "°C", digits: 0 });
  assert.match(withPeak, /Temperature 61 °C \(peak 78 °C\)$/);
  const same = chart.readoutText({ ms, v: 61.2, peak: 61.4 }, { label: "Temperature", unit: "°C", digits: 0 });
  assert.match(same, /Temperature 61 °C$/);
  const live = chart.readoutText({ ms, v: 98, peak: null }, { label: "Busy", unit: "%", digits: 0 });
  assert.match(live, /Busy 98%$/);
});

test("time labels: clock for the live window, weekday for a day, the date for longer", () => {
  const hour = 3600 * 1000;
  assert.equal(chart.timeLabelKind(50 * 60 * 1000), "time");
  assert.equal(chart.timeLabelKind(24 * hour), "weekday-time");
  assert.equal(chart.timeLabelKind(72 * hour), "date");
  assert.equal(chart.timeLabelKind(168 * hour), "date");
});

test("a lifted finger keeps the readout a tap showed; a mouse leaving hides it", () => {
  assert.equal(chart.hidesOnLeave("touch"), false);
  assert.equal(chart.hidesOnLeave("mouse"), true);
  assert.equal(chart.hidesOnLeave("pen"), true);
  assert.equal(chart.hidesOnLeave(undefined), true);
});

test("history points one bucket apart are joined; a missing bucket breaks the line", () => {
  const bucket = 300000;
  const at = (n) => ({ ms: n * bucket, v: 1 });
  // the GPU tab passes half a bucket as the expected spacing: the break is past 1.5 buckets
  assert.deepEqual(chart.splitRuns([at(0), at(1), at(2)], bucket / 2).map((r) => r.length), [3]);
  assert.deepEqual(chart.splitRuns([at(0), at(1), at(3), at(4)], bucket / 2).map((r) => r.length), [2, 2]);
});

test("nearestIndex picks the reading closest in time to the pointer", () => {
  const series = [{ ms: 0 }, { ms: 100 }, { ms: 1000 }];
  assert.equal(chart.nearestIndex(series, 0, 1000, 0), 0);
  assert.equal(chart.nearestIndex(series, 0, 1000, 0.12), 1);
  assert.equal(chart.nearestIndex(series, 0, 1000, 0.9), 2);
});

// --- DOM: what render() draws, and the pointer / touch readout ---------------------------
// jsdom is installed by CI (orion-static-gates.yml); without it these report as skipped.

let JSDOM;
try {
  ({ JSDOM } = require("jsdom"));
} catch (err) {
  JSDOM = null;
}
const domTest = JSDOM ? test : test.skip;

function mountChart(series, options) {
  const dom = new JSDOM('<!doctype html><body><div id="host"></div><div id="elsewhere"></div></body>');
  const saved = { window: global.window, document: global.document };
  global.window = dom.window;
  global.document = dom.window.document;
  delete require.cache[require.resolve("./metric-chart.js")];
  delete require.cache[require.resolve("./chart-hover.js")];
  require("./chart-hover.js"); // sets window.OrionChartHover, as index.html's script order does
  const live = require("./metric-chart.js");
  const doc = dom.window.document;
  const host = doc.getElementById("host");
  live.render(host, series, options);
  const plot = host.querySelector(".cursor-crosshair");
  if (plot) plot.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 112 });
  const fire = (target, type, props) => {
    const evt = new dom.window.Event(type, { bubbles: true });
    Object.assign(evt, props || {});
    target.dispatchEvent(evt);
  };
  const tip = () => host.querySelector(".whitespace-nowrap.rounded");
  const restore = () => {
    global.window = saved.window;
    global.document = saved.document;
    delete require.cache[require.resolve("./metric-chart.js")];
    delete require.cache[require.resolve("./chart-hover.js")];
  };
  return { doc, host, plot, fire, tip, restore, lib: live };
}

const SERIES = [
  { ms: Date.parse("2026-12-24T11:00:00Z"), v: 41, peak: null },
  { ms: Date.parse("2026-12-24T11:00:30Z"), v: 44, peak: null },
  { ms: Date.parse("2026-12-24T11:01:00Z"), v: 47, peak: null },
];
const TEMP = { label: "Temperature", unit: "°C", digits: 0, color: "#fb923c", minSpan: 10 };

domTest("render draws the value now, the low and high, a scale and a line", () => {
  const c = mountChart(SERIES, TEMP);
  try {
    const text = c.host.textContent;
    assert.match(text, /Temperature/);
    assert.match(text, /47 °C/);
    assert.match(text, /low 41 · high 47 °C/);
    assert.ok(c.host.querySelector("svg path[stroke='#fb923c']"), "a line in the series colour");
    assert.equal(c.host.querySelector("svg").getAttribute("aria-label"), "Temperature, now 47 °C");
  } finally {
    c.restore();
  }
});

domTest("a history chart says its head value is the latest average, not the reading now", () => {
  const c = mountChart(SERIES, Object.assign({ lastIsAverage: true }, TEMP));
  try {
    assert.match(c.host.textContent, /latest avg47 °C/);
    assert.equal(c.host.querySelector("svg").getAttribute("aria-label"), "Temperature, latest average 47 °C");
  } finally {
    c.restore();
  }
});

domTest("an empty series draws no line and says why", () => {
  const c = mountChart([], Object.assign({ emptyText: "history unavailable" }, TEMP));
  try {
    assert.equal(c.host.querySelector("svg"), null);
    assert.match(c.host.textContent, /history unavailable/);
    assert.match(c.host.textContent, /—/);
  } finally {
    c.restore();
  }
});

domTest("a label is written as text, never as markup", () => {
  const c = mountChart(SERIES, Object.assign({}, TEMP, { label: "<img src=x onerror=alert(1)>" }));
  try {
    assert.equal(c.host.querySelector("img"), null);
    assert.match(c.host.textContent, /<img src=x/);
  } finally {
    c.restore();
  }
});

domTest("a mouse shows the nearest reading and leaving hides it", () => {
  const c = mountChart(SERIES, TEMP);
  try {
    assert.ok(c.tip().classList.contains("hidden"));
    c.fire(c.plot, "pointermove", { clientX: 200, pointerType: "mouse" });
    assert.ok(!c.tip().classList.contains("hidden"));
    assert.match(c.tip().textContent, /Temperature 44 °C$/); // the middle sample
    c.fire(c.plot, "pointermove", { clientX: 399, pointerType: "mouse" });
    assert.match(c.tip().textContent, /Temperature 47 °C$/);
    c.fire(c.plot, "pointerleave", { pointerType: "mouse" });
    assert.ok(c.tip().classList.contains("hidden"));
  } finally {
    c.restore();
  }
});

domTest("a tap on a phone keeps its readout after the finger lifts, until a tap elsewhere", () => {
  const c = mountChart(SERIES, TEMP);
  try {
    c.fire(c.plot, "pointerdown", { clientX: 0, pointerType: "touch" });
    assert.match(c.tip().textContent, /Temperature 41 °C$/);
    c.fire(c.plot, "pointerleave", { pointerType: "touch" }); // the finger lifts
    c.fire(c.plot, "pointercancel", { pointerType: "touch" }); // or the page starts to scroll
    assert.ok(!c.tip().classList.contains("hidden"), "still showing");
    c.fire(c.doc.getElementById("elsewhere"), "pointerdown", { pointerType: "touch" });
    assert.ok(c.tip().classList.contains("hidden"), "closed by the tap elsewhere");
  } finally {
    c.restore();
  }
});

// The GPU tab redraws about every 30 s. Redraw into a fresh host, the way loadGpu does.
function redraw(c, series, options) {
  const next = c.doc.createElement("div");
  c.lib.render(next, series, options);
  const plot = next.querySelector(".cursor-crosshair");
  plot.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 112 });
  c.host.replaceChildren(next);
  c.lib.restoreReadout(c.host);
  return plot;
}
const KEYED = Object.assign({ key: "circe|live|0|temperature_c" }, TEMP);

domTest("a redraw keeps the readout on the same moment, and a mouse leaving still closes it", () => {
  const c = mountChart(SERIES, KEYED);
  try {
    c.fire(c.plot, "pointermove", { clientX: 200, pointerType: "mouse" });
    assert.match(c.tip().textContent, /Temperature 44 °C$/);
    const later = SERIES.slice(1).concat({ ms: Date.parse("2026-12-24T11:01:30Z"), v: 50, peak: null });
    redraw(c, later, KEYED);
    assert.ok(!c.tip().classList.contains("hidden"), "still showing after the redraw");
    assert.match(c.tip().textContent, /Temperature 44 °C$/); // same reading, though it moved left
    c.fire(c.doc.getElementById("elsewhere"), "pointermove", { pointerType: "mouse" });
    assert.ok(c.tip().classList.contains("hidden"), "closed without a leave event on the new plot");
    redraw(c, SERIES, KEYED);
    assert.ok(c.tip().classList.contains("hidden"), "a closed readout does not come back");
  } finally {
    c.restore();
  }
});

domTest("a redraw for another node or window does not carry the readout over", () => {
  const c = mountChart(SERIES, KEYED);
  try {
    c.fire(c.plot, "pointerdown", { clientX: 200, pointerType: "touch" });
    redraw(c, SERIES, Object.assign({}, KEYED, { key: "athena|live|0|temperature_c" }));
    assert.ok(c.tip().classList.contains("hidden"));
  } finally {
    c.restore();
  }
});
