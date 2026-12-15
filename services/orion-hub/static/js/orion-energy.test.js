const test = require("node:test");
const assert = require("node:assert/strict");
const tab = require("./orion-energy.js");

function bucket(over) {
  return Object.assign({
    label: "Wed Oct 21", complete: true, hours_elapsed: 24, kwh_by_source: {}, covered_hours_by_source: {},
    orion_kwh: null, house_kwh: null, house_hours: 0, overlap_hours: 0, orion_kwh_overlap: null,
    house_kwh_overlap: null, orion_share: null, orion_usd: null, orion_priced_kwh: 0, house_usd: null,
  }, over);
}

test("unknown renders as unknown, never 0", () => {
  assert.equal(tab.fmtKwh(null), "unknown");
  assert.equal(tab.fmtUsd(undefined), "unknown");
  assert.equal(tab.fmtPct(null), "unknown");
  assert.equal(tab.fmtKwh(0), "0.00 kWh");
  assert.equal(tab.fmtKwh(1234.4), "1,234 kWh");
  assert.equal(tab.fmtPct(0.5212), "52.1%");
});

test("color follows the source, not its position", () => {
  assert.equal(tab.colorFor("circe", ["circe"]), "var(--series-2)");
  assert.equal(tab.colorFor("circe", ["athena", "circe", "hecate", "cooling"]), "var(--series-2)");
  assert.equal(tab.colorFor("cooling", ["cooling"]), "var(--series-4)");
  assert.equal(tab.colorFor("atlas", ["athena", "atlas", "cooling"]), "var(--series-5)");
});

test("niceMax and label spacing", () => {
  assert.equal(tab.niceMax(0), 1);
  assert.equal(tab.niceMax(37), 50);
  assert.equal(tab.niceMax(396.7), 500);
  assert.equal(tab.labelEvery(744, 800), 66);
  assert.equal(tab.labelEvery(12, 800), 2);
});

test("tooltip names a missing source as no data and explains the share", () => {
  const b = bucket({
    kwh_by_source: { athena: 7.2 }, covered_hours_by_source: { athena: 23.8 }, orion_kwh: 7.2,
    house_kwh: 60, house_hours: 20, overlap_hours: 20, orion_share: 0.12, orion_usd: 1.1, orion_priced_kwh: 6,
    usd_by_source: { athena: 0.9 }, priced_kwh_by_source: { athena: 6 }, house_usd: 7.5, house_priced_hours: 20,
  });
  const rows = tab.tooltipRows(b, ["athena", "cooling"]);
  assert.deepEqual(rows[0], { swatch: "var(--series-1)", name: "athena", kwh: "7.20 kWh", usd: "≥$0.90", note: "99% of the time measured" });
  assert.equal(rows[1].name, "cabinet cooling");
  assert.equal(rows[1].kwh, "unknown");
  assert.equal(rows[1].usd, "unknown");
  assert.equal(rows[1].note, "no data");
  const total = rows.find((r) => r.name === "Orion total");
  assert.deepEqual([total.kwh, total.usd], ["7.20 kWh", "≥$1.10"]); // 6 of 7.2 kWh priced: never shown as the whole cost
  assert.equal(total.note, "≥: $ covers 6.00 kWh; the rest has no RMP price");
  const full = tab.tooltipRows(Object.assign({}, b, { orion_priced_kwh: 7.2, priced_kwh_by_source: { athena: 7.2 } }), ["athena"]);
  assert.equal(full[0].usd, "$0.90");
  const house = rows.find((r) => r.name === "House (RMP meter)");
  assert.deepEqual([house.kwh, house.usd], ["≥60.0 kWh", "≥$7.50"]);
  assert.equal(house.note, "20 of 24 h delivered; $ pre-tax");
  assert.equal(rows.find((r) => r.name === "Orion share").note, "of the kWh, over 20 h both meters have");
  assert.ok(tab.housePartial(b));
  assert.ok(!tab.housePartial(bucket({ house_kwh: 60, house_hours: 24 })));
});

test("tiles show the last full period, never the first days of this one", () => {
  const nov = bucket({ label: "Nov 2026", hours_elapsed: 721, overlap_hours: 717 });
  const dec = bucket({ label: "Dec 2026", complete: false, hours_elapsed: 333, overlap_hours: 290, overlap_priced_hours: 290,
    overlap_first_day: "Dec 1", overlap_last_day: "Dec 13", orion_usd_overlap: 61.02, house_usd_overlap: 132.98,
    start: "2026-12-01T07:00:00Z", end: "2027-01-01T07:00:00Z" });
  const pick = tab.tileBucket([nov, dec]);
  assert.equal(pick.bucket.label, "Nov 2026"); // Juniper's bug: half of December read as "a month"
  assert.match(tab.periodText(pick, "month"), /^Tiles show Nov 2026, the last full month RMP has sent\./);
  assert.equal(tab.soFarText([nov, dec], pick, "month"), "Dec 2026 so far (Dec 1 to Dec 13): Orion $61.02 of the house's $132.98. " +
    "At this pace the whole month comes to about $157 of $341, pre-tax.");
  const early = Object.assign({}, dec, { overlap_priced_hours: 40 });
  assert.doesNotMatch(tab.soFarText([nov, early], pick, "month"), /pace/); // too few days to project
  assert.equal(tab.soFarText([dec], tab.tileBucket([dec]), "month"), ""); // the tiles already show it
  // a finished week RMP has sent 87% of waits for the rest
  const full = bucket({ label: "Week of Nov 30", hours_elapsed: 168, overlap_hours: 168 });
  const late = bucket({ label: "Week of Dec 7", hours_elapsed: 168, overlap_hours: 146 });
  assert.equal(tab.tileBucket([full, late]).bucket.label, "Week of Nov 30");
});

test("with no full period the tiles name the days they cover", () => {
  const q3 = bucket({ label: "Q3 2026", hours_elapsed: 2208, overlap_hours: 201 });
  const q4 = bucket({ label: "Q4 2026", complete: false, hours_elapsed: 1798, overlap_hours: 1740,
    overlap_first_day: "Oct 1", overlap_last_day: "Dec 13" });
  assert.match(tab.periodText(tab.tileBucket([q3, q4]), "quarter"),
    /^Tiles show Q4 2026, not a full quarter: both meters cover only Oct 1 to Dec 13\./);
  // RMP has sent 2 h of the newest day: the day before is the honest tile
  const sat = bucket({ label: "Sat Dec 12", overlap_hours: 24 }), sun = bucket({ label: "Sun Dec 13", overlap_hours: 2 });
  const now = bucket({ label: "Dec 2026", complete: false, orion_kwh: 30 });
  assert.equal(tab.tileBucket([sat, sun]).bucket.label, "Sat Dec 12");
  assert.match(tab.periodText(tab.tileBucket([sun, now]), "day"), /^Tiles show Sun Dec 13, not a full day: both meters cover only 2 h of it/);
  assert.match(tab.periodText(tab.tileBucket([now]), "month"), /RMP has sent no hour here/);
  assert.equal(tab.tileBucket([]), null);
  assert.equal(tab.tileBucket([now]).bucket.label, "Dec 2026"); // nothing to compare: still name the period
});

test("leading periods nobody measured are dropped; gaps and the last period never are", () => {
  const empty = bucket({ label: "2024" }), house = bucket({ label: "2025", house_kwh: 5 });
  const hole = bucket({ label: "hole" }), orion = bucket({ label: "2026", orion_kwh: 1 });
  assert.deepEqual(tab.trimLeadingEmpty([empty, empty, house, hole, orion]).map((b) => b.label), ["2025", "hole", "2026"]);
  assert.deepEqual(tab.trimLeadingEmpty([empty, empty]).map((b) => b.label), ["2024"]);
});

test("tooltip says how many partly measured hours the share left out", () => {
  const rows = tab.tooltipRows(bucket({ overlap_hours: 20, partial_hours: 2, orion_share: 0.5 }), []);
  assert.equal(rows.find((r) => r.name === "Orion share").note, "of the kWh, over 20 h both meters have; 2 partly measured h left out");
});

test("a failed load blanks the previous numbers instead of leaving them up", () => {
  const els = {};
  const doc = { getElementById: (id) => (els[id] = els[id] || { innerHTML: "old", textContent: "old" }) };
  tab.clearView(doc);
  assert.equal(els.oeKwhChart.innerHTML, "");
  assert.equal(els.oeUsdChart.innerHTML, "");
  assert.equal(els.oePeriod.innerHTML, "");
  assert.equal(els.oeTable.innerHTML, "");
  assert.equal(els.oeShare.textContent, "unknown");
  assert.equal(els.oeOrionUsd.textContent, "unknown");
});

test("a delivered but unpriced house period says there is no price; a fully priced one has no ≥", () => {
  const house = (over) => tab.tooltipRows(bucket(over), []).find((r) => r.name === "House (RMP meter)");
  assert.equal(house({ house_kwh: 102, house_hours: 24, house_priced_hours: 0 }).note, "24 of 24 h delivered; no RMP price yet");
  const full = house({ house_kwh: 102, house_hours: 24, house_priced_hours: 24, house_usd: 12 });
  assert.deepEqual([full.kwh, full.usd], ["102 kWh", "$12.00"]);
});

test("an empty bucket blames the missing meter, not RMP", () => {
  const rows = tab.tooltipRows(bucket({ house_kwh: 323, house_hours: 146 }), ["athena"]);
  assert.equal(rows.find((r) => r.name === "Orion share").note, "no Orion data");
  const orion = rows.find((r) => r.name === "Orion total");
  assert.deepEqual([orion.kwh, orion.usd, orion.note], ["unknown", "unknown", "no Orion data"]);
  const noHouse = tab.tooltipRows(bucket({ orion_kwh: 5, kwh_by_source: { athena: 5 } }), ["athena"]);
  assert.equal(noHouse.find((r) => r.name === "Orion share").note, "needs RMP data");
});

test("delta point and tooltip: the rest of the house is house minus Orion over the same hours", () => {
  const b = bucket({ overlap_hours: 24, orion_kwh_overlap: 54, house_kwh_overlap: 102, orion_share: 0.529 });
  assert.deepEqual(tab.deltaPoint(b), { house: 102, orion: 54, rest: 48, partial: false });
  const lagging = bucket({ complete: false, hours_elapsed: 13.5, overlap_hours: 2, orion_kwh_overlap: 4, house_kwh_overlap: 7 });
  assert.equal(tab.deltaPoint(lagging).partial, true);
  const nearlyFullWeek = bucket({ hours_elapsed: 168, overlap_hours: 160, orion_kwh_overlap: 340, house_kwh_overlap: 660 });
  assert.equal(tab.deltaPoint(nearlyFullWeek).partial, false);
  assert.equal(tab.deltaPoint(bucket({ house_kwh: 60, house_hours: 20 })), null);
  const rest = tab.tooltipRows(b, []).find((r) => r.name === "Rest of the house");
  assert.equal(rest.kwh, "48.0 kWh");
  assert.equal(rest.note, "house 102 kWh − Orion 54.0 kWh, same 24 h");
});

test("Orion above the house (whole-kWh rounding) is explained, not shown as a bare negative", () => {
  const b = bucket({ hours_elapsed: 1, overlap_hours: 1, orion_kwh_overlap: 1.4, house_kwh_overlap: 1, orion_share: 1.4 });
  assert.equal(tab.deltaPoint(b).rest < 0, true);
  const rest = tab.tooltipRows(b, []).find((r) => r.name === "Rest of the house");
  assert.equal(rest.note, "Orion read above the house: RMP rounds each hour to whole kWh");
});
