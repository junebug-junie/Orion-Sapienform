const test = require("node:test");
const assert = require("node:assert/strict");
const tab = require("./orion-energy.js");

function bucket(over) {
  return Object.assign({ measured_hours: over.hours_elapsed === undefined ? 24 : over.hours_elapsed,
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
    kwh_by_source: { athena: 7.2 }, covered_hours_by_source: { athena: 23.9 }, orion_kwh: 7.2,
    house_kwh: 60, house_hours: 20, overlap_hours: 20, orion_share: 0.12, orion_usd: 1.1, orion_priced_kwh: 6, orion_hours: 24, orion_priced_hours: 20,
    usd_by_source: { athena: 0.9 }, priced_kwh_by_source: { athena: 6 }, house_usd: 7.5, house_priced_hours: 20,
  });
  const rows = tab.tooltipRows(b, ["athena", "cooling"]);
  assert.deepEqual(rows[0], { swatch: "var(--series-1)", name: "athena", kwh: "7.20 kWh", usd: "≥$0.90", note: "100% of the time measured" });
  assert.equal(rows[1].name, "cabinet cooling");
  assert.equal(rows[1].kwh, "unknown");
  assert.equal(rows[1].usd, "unknown");
  assert.equal(rows[1].note, "no data");
  const total = rows.find((r) => r.name === "Orion total");
  assert.deepEqual([total.kwh, total.usd], ["7.20 kWh", "≥$1.10"]); // 6 of 7.2 kWh priced: never shown as the whole cost
  assert.equal(total.note, "≥: $ covers 20 of 24 h; the rest has no RMP price");
  const full = tab.tooltipRows(Object.assign({}, b, { orion_priced_kwh: 7.2, priced_kwh_by_source: { athena: 7.2 } }), ["athena"]);
  assert.equal(full[0].usd, "$0.90");
  assert.match(tab.tooltipRows(Object.assign({}, b, { orion_priced_kwh: 7.2, orion_priced_hours: 24 }), ["athena"])
    .find((r) => r.name === "Orion total").note, /^\$ over 24 h /);
  const house = rows.find((r) => r.name === "House (RMP meter)");
  assert.deepEqual([house.kwh, house.usd], ["≥60.0 kWh", "≥$7.50"]);
  assert.equal(house.note, "20 of 24 h delivered; $ pre-tax");
  assert.equal(rows.find((r) => r.name === "Orion share").note, "of the kWh, over 20 h both meters have");
  assert.ok(tab.housePartial(b));
  assert.ok(!tab.housePartial(bucket({ house_kwh: 60, house_hours: 24 })));
});

test("tiles show the last full period, never the first days of this one", () => {
  const nov = bucket({ label: "Nov 2026", hours_elapsed: 721, overlap_hours: 717 });
  const dec = bucket({ label: "Dec 2026", complete: false, hours_elapsed: 333.5, overlap_hours: 290,
    orion_usd_carried: 69.44, orion_usd_measured: 69.35, measured_hours: 333, orion_hours: 333, carried_hours: 43, house_usd: 132.98, house_priced_hours: 290,
    start: "2026-12-01T07:00:00Z", end: "2027-01-01T07:00:00Z" });
  const pick = tab.tileBucket([nov, dec]);
  assert.equal(pick.bucket.label, "Nov 2026"); // Juniper's bug: half of December read as "a month"
  assert.match(tab.periodText(pick, "month"), /^Tiles show Nov 2026, the last full month both meters cover\./);
  assert.equal(tab.soFarText([nov, dec], pick, "month"), "Dec 2026 so far: Orion $69.44 over 333 h (43 h RMP has not priced yet are at its latest rate). " +
    "House $132.98 for the 290 h RMP has priced. At this pace the whole month comes to about $155 for Orion and $341 for the house. " +
    "It can end lower: each RMP billing cycle starts with cheaper kWh.");
  const early = Object.assign({}, dec, { house_priced_hours: 40 });
  assert.doesNotMatch(tab.soFarText([nov, early], pick, "month"), /pace/); // too few days to project
  assert.equal(tab.soFarText([nov, Object.assign({}, dec, { orion_usd_carried: null })], pick, "month"), "");
  assert.equal(tab.soFarText([nov, Object.assign({}, dec, { orion_usd_carried: null, unpriced_hours: 5 })], pick, "month"),
    "Dec 2026 so far: Orion's cost is unknown, 5 h have no recent RMP price."); // never a line that just vanishes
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
    /^Tiles show Q4 2026, not a full quarter: both meters cover only Oct 1 to Dec 13 \(1,740 h\)\./);
  // RMP has sent 2 h of the newest day: the day before is the honest tile
  const sat = bucket({ label: "Sat Dec 12", overlap_hours: 24 }), sun = bucket({ label: "Sun Dec 13", overlap_hours: 2 });
  const now = bucket({ label: "Dec 2026", complete: false, orion_kwh: 30 });
  assert.equal(tab.tileBucket([sat, sun]).bucket.label, "Sat Dec 12");
  assert.match(tab.periodText(tab.tileBucket([sun, now]), "day"), /^Tiles show Sun Dec 13, not a full day: both meters cover only 2 h of it/);
  assert.match(tab.periodText(tab.tileBucket([now]), "month"), /RMP has sent no hour here/);
  assert.equal(tab.tileBucket([]), null);
  assert.equal(tab.tileBucket([now]).bucket.label, "Dec 2026"); // nothing to compare: still name the period
});

test("a lost machine feed marks Orion's numbers as a floor and does not pull the projection down", () => {
  const nov = bucket({ label: "Nov 2026", hours_elapsed: 721, overlap_hours: 721 });
  const dec = bucket({ label: "Dec 2026", complete: false, hours_elapsed: 333.5, overlap_hours: 213, measured_hours: 213, left_out_hours: 120, orion_hours: 333, orion_kwh: 432,
    orion_priced_kwh: 432, orion_usd: 54.24, orion_usd_carried: 54.24, orion_usd_measured: 44.4, carried_hours: 0, house_usd: 132.98,
    house_priced_hours: 290, kwh_by_source: { circe: 222 }, covered_hours_by_source: { circe: 213 },
    start: "2026-12-01T07:00:00Z", end: "2027-01-01T07:00:00Z" });
  assert.match(tab.soFarText([nov, dec], tab.tileBucket([nov, dec]), "month"),
    /^Dec 2026 so far: Orion ≥\$54\.24 over 333 h, missing a machine's reading in 120 h\..* about \$155 for Orion/);
  const silent = [{ source: "hecate", last_hour: "2026-12-10T04:00:00Z", last_label: "Dec 9 9pm" }];
  const held = tab.soFarText([nov, dec], tab.tileBucket([nov, dec]), "month", silent);
  assert.match(held, /No whole-month estimate while power readings are missing\.$/);
  assert.doesNotMatch(held, /At this pace/);
  assert.equal(tab.silentText(silent), "No power reading now from hecate (last one in the hour of Dec 9 9pm). Hours without it are left out of the tiles and the share.");
  assert.equal(tab.silentText([]), "");
  assert.match(tab.silentText(silent, true), /^Orion's hourly power totals stopped updating/);
  const rows = tab.tooltipRows(dec, ["circe"]);
  assert.equal(rows[0].kwh, "≥222 kWh");
  const total = rows.find((r) => r.name === "Orion total");
  assert.deepEqual([total.kwh, total.usd, total.note], ["≥432 kWh", "≥$54.24", "≥: every machine was measured in 213 of 334 h"]);
  // RMP did send these hours: do not blame it
  const hour = bucket({ label: "Dec 13 1am", hours_elapsed: 1, house_hours: 1, house_kwh: 3, partial_hours: 1, orion_kwh: 1, measured_hours: 0 });
  assert.match(tab.periodText(tab.tileBucket([hour]), "hour"), /one of Orion's meters is missing in all of them/);
});

test("new year: the Year tiles keep last year's readings, the first days of January go on the line below", () => {
  const y26 = bucket({ label: "2026", hours_elapsed: 8760, overlap_hours: 2380, overlap_first_day: "Sep 22", overlap_last_day: "Dec 31" });
  const y27 = bucket({ label: "2027", complete: false, hours_elapsed: 120, overlap_hours: 96, orion_hours: 119, orion_usd_carried: 25,
    carried_hours: 0, house_usd: 41.5, house_priced_hours: 96 });
  const pick = tab.tileBucket([y26, y27]);
  assert.equal(pick.bucket.label, "2026");
  assert.match(tab.periodText(pick, "year"), /only Sep 22 to Dec 31 \(2,380 h\)/);
  assert.equal(tab.soFarText([y26, y27], pick, "year"), "2027 so far: Orion $25.00 over 119 h. House $41.50 for the 96 h RMP has priced.");
  // once this year has more readings than last year, it takes the tiles
  assert.equal(tab.tileBucket([y26, Object.assign({}, y27, { hours_elapsed: 2600, overlap_hours: 2500 })]).bucket.label, "2027");
});

test("a full month that lost some hours shows its numbers as a floor and says how many hours", () => {
  const draw = (b) => {
    const els = {};
    tab.renderTiles({ getElementById: (id) => (els[id] = els[id] || {}) }, [b], "month");
    return els;
  };
  const oct = bucket({ label: "Oct 2026", hours_elapsed: 744, overlap_hours: 675, overlap_priced_hours: 675, orion_kwh: 1600,
    orion_kwh_overlap: 1450, house_kwh_overlap: 2700, orion_share: 0.537, orion_usd_overlap: 180, house_usd_overlap: 340 });
  const lost = draw(oct);
  assert.deepEqual([lost.oeOrionKwh.textContent, lost.oeOrionUsd.textContent, lost.oeHouseUsd.textContent], ["≥1,450 kWh", "≥$180.00", "≥$340.00"]);
  assert.equal(lost.oeHouseKwhNote.textContent, "675 of 744 h, the hours both meters have");
  assert.equal(lost.oeHouseUsdNote.textContent, "675 of 744 h, pre-tax, without fixed charges");
  const whole = draw(Object.assign({}, oct, { overlap_hours: 744, overlap_priced_hours: 744 }));
  assert.deepEqual([whole.oeOrionKwh.textContent, whole.oeOrionUsdNote.textContent], ["1,450 kWh", "744 h, pre-tax"]);
});

test("leading periods nobody measured are dropped; gaps and the last period never are", () => {
  const empty = bucket({ label: "2024" }), house = bucket({ label: "2025", house_kwh: 5 });
  const hole = bucket({ label: "hole" }), orion = bucket({ label: "2026", orion_kwh: 1 });
  assert.deepEqual(tab.trimLeadingEmpty([empty, empty, house, hole, orion]).map((b) => b.label), ["2025", "hole", "2026"]);
  assert.deepEqual(tab.trimLeadingEmpty([empty, empty]).map((b) => b.label), ["2024"]);
});

test("tooltip says how many hours the share left out, blackouts included", () => {
  // 24 h day: 20 fully measured, 1 partly, 3 with no Orion row at all
  const rows = tab.tooltipRows(bucket({ orion_kwh: 40, overlap_hours: 20, measured_hours: 20, partial_hours: 1, left_out_hours: 4, orion_share: 0.5 }), []);
  assert.equal(rows.find((r) => r.name === "Orion share").note, "of the kWh, over 20 h both meters have; 4 h left out, not every machine was measured");
  const first = tab.tooltipRows(bucket({ orion_kwh: 40, overlap_hours: 20, left_out_hours: 0, readings_start_day: "Sep 21" }), []);
  assert.equal(first.find((r) => r.name === "Orion share").note, "of the kWh, over 20 h both meters have; Orion's readings start Sep 21");
  // the hour still running is partly covered: not a missing machine, and not a whole hour
  const now = tab.tooltipRows(bucket({ complete: false, hours_elapsed: 20.4, orion_kwh: 40, overlap_hours: 5, measured_hours: 20, partial_hours: 1,
    left_out_hours: 0, orion_hours: 21, orion_priced_hours: 5, orion_priced_kwh: 10, orion_usd: 1 }), []);
  assert.equal(now.find((r) => r.name === "Orion share").note, "of the kWh, over 5 h both meters have");
  assert.equal(now.find((r) => r.name === "Orion total").note, "≥: $ covers 5 of 20 h; the rest has no RMP price");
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
