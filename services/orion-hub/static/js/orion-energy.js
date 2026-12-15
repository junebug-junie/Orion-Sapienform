// Orion energy tab (static/orion-energy.html): Orion's own kWh by source, stacked,
// against the whole house from Rocky Mountain Power, the same in RMP dollars, plus Orion's share of the house.
// Reads GET /api/energy/orion. Unknown stays "unknown": a missing bucket is a gap, never 0.
(function () {
  "use strict";

  // Fixed per source, never by rank (dataviz reference palette, dark steps, validated).
  var SOURCE_COLORS = {
    athena: "var(--series-1)",
    circe: "var(--series-2)",
    hecate: "var(--series-3)",
    cooling: "var(--series-4)",
  };
  var EXTRA_COLORS = ["var(--series-5)", "var(--series-6)", "var(--series-7)", "var(--series-8)"];
  var SOURCE_NAMES = { cooling: "cabinet cooling" };
  var GRAINS = ["hour", "day", "week", "month", "quarter", "year"];

  function colorFor(source, sources) {
    if (SOURCE_COLORS[source]) return SOURCE_COLORS[source];
    var extras = (sources || []).filter(function (s) { return !SOURCE_COLORS[s]; });
    var i = extras.indexOf(source);
    return i >= 0 && i < EXTRA_COLORS.length ? EXTRA_COLORS[i] : "var(--ink-muted)";
  }

  function sourceName(source) {
    return SOURCE_NAMES[source] || source;
  }

  function fmtKwh(v) {
    if (v === null || v === undefined) return "unknown";
    if (Math.abs(v) >= 100) return Math.round(v).toLocaleString("en-US") + " kWh";
    return v.toFixed(Math.abs(v) >= 10 ? 1 : 2) + " kWh";
  }

  function fmtUsd(v) {
    if (v === null || v === undefined) return "unknown";
    return (v < 0 ? "-$" : "$") + Math.abs(v).toFixed(2);
  }

  function fmtPct(v) {
    if (v === null || v === undefined) return "unknown";
    return (v * 100).toFixed(1) + "%";
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    var mag = Math.pow(10, Math.floor(Math.log10(v)));
    var steps = [1, 2, 2.5, 5, 10];
    for (var i = 0; i < steps.length; i++) {
      if (steps[i] * mag >= v) return steps[i] * mag;
    }
    return 10 * mag;
  }

  // Show every k-th x label so ~70px labels never collide.
  function labelEvery(n, plotWidth) {
    if (n <= 0) return 1;
    return Math.max(1, Math.ceil((n * 70) / Math.max(plotWidth, 1)));
  }

  // House meter delivered fewer hours than the bucket has had: RMP lag or a hole.
  function housePartial(b) {
    return b.house_kwh !== null && b.house_hours < Math.floor(b.hours_elapsed) - 1;
  }

  // RMP sends meter data and prices late, so a recent period's number can cover only part of it.
  // Say so with "≥": side by side, a bare $0.51 next to 36.7 kWh would read as a price.
  // 0.5% of slack absorbs rounding.
  function atLeast(text, partial) {
    return partial && text !== "unknown" ? "≥" + text : text;
  }
  function short(part, whole) {
    return whole > 0 && (part || 0) < 0.995 * whole;
  }
  // Orion's meters missed hours of this period: what was recorded is a floor. The running hour is
  // not finished, and the hourly rows are up to 10 minutes behind, so a running period gets 1 h of slack.
  function unmeasured(b, hoursMeasured) {
    return short(hoursMeasured, Math.floor(b.hours_elapsed) - (b.complete ? 0 : 1));
  }
  // orion_hours counts the hour still running as a whole one: never say more hours than have passed.
  function orionHours(b) { return Math.min(b.orion_hours, b.hours_elapsed); }
  function orionKwhPartial(b) {
    return b.orion_kwh !== null && unmeasured(b, b.measured_hours);
  }
  function orionUsdPartial(b) {
    return orionKwhPartial(b) || orionPricePartial(b);
  }
  function orionPricePartial(b) {
    return b.orion_kwh !== null && short(b.orion_priced_kwh, b.orion_kwh);
  }
  function sourceUsdPartial(b, s) {
    return short((b.priced_kwh_by_source || {})[s], b.kwh_by_source[s]);
  }
  // The hour still running can't have been delivered, so it does not count as missing.
  function houseKwhPartial(b) {
    return b.house_kwh !== null && short(b.house_hours, Math.floor(b.hours_elapsed));
  }
  function houseUsdPartial(b) {
    return short(b.house_priced_hours, Math.floor(b.hours_elapsed));
  }

  // One row per line of the tooltip: kWh and $ side by side. "" means the column does not apply.
  function tooltipRows(b, sources) {
    var rows = [];
    var usdBy = b.usd_by_source || {};
    var oPart = orionPricePartial(b), mPart = orionKwhPartial(b), hPart = houseUsdPartial(b);
    sources.forEach(function (s) {
      var kwh = b.kwh_by_source[s];
      var covered = b.covered_hours_by_source[s];
      var note = "no data";
      if (kwh !== undefined) {
        note = b.hours_elapsed > 0 && covered !== undefined
          ? Math.min(100, Math.round((covered / b.hours_elapsed) * 100)) + "% of the time measured"
          : "";
      }
      var lost = unmeasured(b, covered);
      rows.push({ swatch: colorFor(s, sources), name: sourceName(s),
                  kwh: kwh === undefined ? "unknown" : atLeast(fmtKwh(kwh), lost),
                  usd: kwh === undefined ? "unknown" : atLeast(fmtUsd(usdBy[s]), lost || sourceUsdPartial(b, s)), note: note });
    });
    rows.push({
      name: "Orion total", kwh: atLeast(fmtKwh(b.orion_kwh), mPart), usd: atLeast(fmtUsd(b.orion_usd), mPart || oPart), strong: true,
      note: b.orion_kwh === null ? "no Orion data" : b.orion_usd === null ? "no RMP price for these hours yet"
        : oPart ? "≥: $ covers " + hours(b.orion_priced_hours) + " of " + hours(orionHours(b)) + " h; the rest has no RMP price"
        : mPart ? "≥: every machine was measured in " + hours(b.measured_hours) + " of " + hours(b.hours_elapsed) + " h"
        : "$ over " + hours(b.orion_priced_hours) + " h at the next-kWh rate, pre-tax",
    });
    rows.push({
      name: "House (RMP meter)", kwh: atLeast(fmtKwh(b.house_kwh), houseKwhPartial(b)), usd: atLeast(fmtUsd(b.house_usd), hPart), line: true,
      note: b.house_kwh === null ? "no RMP data yet"
        : b.house_hours + " of " + Math.round(b.hours_elapsed) + " h delivered; " + (b.house_usd === null ? "no RMP price yet" : "$ pre-tax" +
          (b.house_priced_hours !== b.house_hours ? ", covers " + b.house_priced_hours + " h" : "")),
    });
    var leftOut = b.left_out_hours || 0;
    rows.push({
      name: "Orion share", kwh: fmtPct(b.orion_share), usd: "",
      note: (b.overlap_hours ? "of the kWh, over " + b.overlap_hours + " h both meters have"
        : b.orion_kwh === null ? "no Orion data" : b.house_kwh === null ? "needs RMP data" : "no hour both meters have") +
        (b.orion_kwh !== null && leftOut > 0 ? "; " + hours(leftOut) + " h left out, not every machine was measured" : "") +
        (b.readings_start_day ? "; Orion's readings start " + b.readings_start_day : ""),
    });
    var delta = deltaPoint(b);
    rows.push({
      name: "Rest of the house", kwh: delta ? fmtKwh(delta.rest) : "unknown", usd: "",
      note: !delta ? "" : delta.rest < 0
        ? "Orion read above the house: RMP rounds each hour to whole kWh"
        : "house " + fmtKwh(delta.house) + " − Orion " + fmtKwh(delta.orion) + ", same " + b.overlap_hours + " h",
    });
    return rows;
  }

  // The time-frame buttons change the bucket size, and every window reaches back past the
  // first Orion reading, so whole-window totals read the same for Week through Year. The tiles
  // show one period instead: the newest FINISHED one both meters cover for 90% of its time, so
  // "Month" is a whole month next to a monthly bill, never the first days of this one. With no
  // such period (Quarter and Year, for now): the one with the most hours both meters cover, so
  // January never swaps a year's worth of readings for its own first days. Ties go to the newest.
  function tileBucket(buckets) {
    var best = -1;
    for (var i = buckets.length - 1; i >= 0; i--) {
      var b = buckets[i];
      if (!b.overlap_hours) continue;
      if (b.complete && b.overlap_hours >= 0.9 * b.hours_elapsed) return { bucket: b, why: "full" };
      if (best < 0 || b.overlap_hours > buckets[best].overlap_hours) best = i;
    }
    if (!buckets.length) return null;
    var lostFeed = buckets.some(function (x) { return x.house_hours && x.partial_hours; });
    return best < 0 ? { bucket: buckets[buckets.length - 1], why: "none", lostFeed: lostFeed } : { bucket: buckets[best], why: "some" };
  }

  // The days the share's hours fall in: "Oct 1 to Dec 13".
  function coveredDays(b) {
    if (!b.overlap_first_day) return "";
    return b.overlap_first_day === b.overlap_last_day ? b.overlap_first_day : b.overlap_first_day + " to " + b.overlap_last_day;
  }

  function hours(n) { return Math.round(n).toLocaleString("en-US"); }

  // Hours both meters cover, short of the period's: the tiles' kWh and $ are then a floor.
  function tilePartial(b) {
    return short(b.overlap_hours, Math.floor(b.hours_elapsed));
  }
  function ofHours(b, n) {
    return n < Math.floor(b.hours_elapsed) ? hours(n) + " of " + hours(b.hours_elapsed) + " h" : hours(n) + " h";
  }

  function periodText(pick, grain) {
    if (!pick) return "";
    var b = pick.bucket;
    var name = "Tiles show " + b.label;
    if (pick.why === "none") return name + (b.complete ? "" : ", so far") + ". " + (pick.lostFeed
      ? "RMP has sent hours in this view, but one of Orion's meters is missing in all of them"
      : "RMP has sent no hour here that Orion's meters also cover") + ", so the house, share and $ are unknown.";
    if (pick.why === "full") return name + ", the last full " + grain + " both meters cover. Hover a bar for any other period.";
    var long = grain !== "hour" && grain !== "day";
    return name + ", not a full " + grain + ": both meters cover only " +
      (long && coveredDays(b) ? coveredDays(b) + " (" + hours(b.overlap_hours) + " h)" : hours(b.overlap_hours) + " h of it") + ". Hover a bar for any other period.";
  }

  // The period still running, when the tiles show an earlier one. Orion's $ prices the hours RMP
  // has not priced yet at its latest rate, like the body-economy money figure, so the two agree.
  // Only Month gets a projection, and only after 3 measured and priced days: each meter's average
  // fully measured hour so far, times the hours in the month, so a lost feed does not pull it down.
  // While a machine's reading is missing there is no projection: nobody knows if it is still drawing.
  function soFarText(buckets, pick, grain, silent) {
    var b = buckets[buckets.length - 1];
    if (!pick || !b || b === pick.bucket || b.complete || grain === "hour" || grain === "day") return "";
    if (b.orion_usd_carried === null || b.orion_usd_carried === undefined) {
      return b.unpriced_hours ? b.label + " so far: Orion's cost is unknown, " + hours(b.unpriced_hours) + " h have no recent RMP price." : "";
    }
    var lost = orionKwhPartial(b);
    var text = b.label + " so far: Orion " + atLeast(fmtUsd(b.orion_usd_carried), lost) + " over " + hours(orionHours(b)) + " h" +
      (b.carried_hours ? " (" + hours(b.carried_hours) + " h RMP has not priced yet are at its latest rate)" : "") +
      (lost && b.left_out_hours ? ", missing a machine's reading in " + hours(b.left_out_hours) + " h" : "") + ". " +
      (b.house_priced_hours ? "House " + fmtUsd(b.house_usd) + " for the " + hours(b.house_priced_hours) + " h RMP has priced." : "RMP has priced no house hours yet.");
    if (grain === "month" && b.house_priced_hours >= 72 && b.measured_hours >= 72) {
      if (silent && silent.length) return text + " No whole-month estimate while power readings are missing.";
      var total = (Date.parse(b.end) - Date.parse(b.start)) / 3600000;
      text += " At this pace the whole month comes to about $" + Math.round(b.orion_usd_measured * total / b.measured_hours) +
        " for Orion and $" + Math.round(b.house_usd * total / b.house_priced_hours) +
        " for the house. It can end lower: each RMP billing cycle starts with cheaper kWh.";    }
    return text;
  }

  // Names each machine whose power reading stopped, so a frozen share has a visible cause.
  function silentText(silent, totalsStopped) {
    if (!silent || !silent.length) return "";
    if (totalsStopped) return "Orion's hourly power totals stopped updating (last one " + silent[0].last_label + "). Newer hours are missing here.";
    return "No power reading now from " + silent.map(function (s) {
      return sourceName(s.source) + " (last one in the hour of " + s.last_label + ")";
    }).join(" and ") + ". Hours without it are left out of the tiles and the share.";
  }

  // Drop the empty periods before the first reading of either meter, so a long grain does not
  // spend most of its width on years nothing was measured. Never drops a period with data.
  function trimLeadingEmpty(buckets) {
    var first = 0;
    while (first < buckets.length - 1 && buckets[first].orion_kwh === null && buckets[first].house_kwh === null) first++;
    return buckets.slice(first);
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  // --- rendering (browser only) ----------------------------------------------------------

  var M = { left: 52, right: 12, top: 12, bottom: 30 };

  function topRoundedRect(x, y, w, h, r) {
    r = Math.min(r, w / 2, h);
    return "M" + x + "," + (y + h) + "V" + (y + r) + "Q" + x + "," + y + " " + (x + r) + "," + y +
      "H" + (x + w - r) + "Q" + (x + w) + "," + y + " " + (x + w) + "," + (y + r) + "V" + (y + h) + "Z";
  }

  function axisAndGrid(W, H, yMax, fmt, ticks) {
    var out = "";
    for (var i = 0; i <= ticks; i++) {
      var v = (yMax * i) / ticks;
      var y = M.top + (H - M.top - M.bottom) * (1 - v / yMax);
      out += '<line x1="' + M.left + '" x2="' + (W - M.right) + '" y1="' + y + '" y2="' + y +
        '" stroke="' + (i === 0 ? "var(--axis)" : "var(--grid)") + '" stroke-width="1"/>';
      out += '<text x="' + (M.left - 6) + '" y="' + (y + 3) + '" text-anchor="end" font-size="10" fill="var(--ink-muted)">' +
        esc(fmt(v)) + "</text>";
    }
    return out;
  }

  function xLabels(buckets, W, H, band) {
    var every = labelEvery(buckets.length, W - M.left - M.right);
    var out = "";
    buckets.forEach(function (b, i) {
      if ((buckets.length - 1 - i) % every !== 0) return; // anchor on the newest bucket
      var x = M.left + band * (i + 0.5);
      // Keep the end labels inside the plot instead of clipping at the svg edge.
      var anchor = x + 35 > W ? "end" : (x - 35 < 0 ? "start" : "middle");
      if (anchor === "end") x = W - 2;
      out += '<text x="' + x + '" y="' + (H - 10) + '" text-anchor="' + anchor + '" font-size="10" fill="var(--ink-muted)">' +
        esc(b.label) + "</text>";
    });
    return out;
  }

  function hitTargets(buckets, W, H, band) {
    var out = "";
    buckets.forEach(function (b, i) {
      out += '<rect class="hit" data-i="' + i + '" x="' + (M.left + band * i) + '" y="' + M.top + '" width="' + band +
        '" height="' + (H - M.top - M.bottom) + '" fill="transparent"/>';
    });
    return out;
  }

  // Stacked bars per source, with the house as a line over each bar. opts.part(b, s) is a
  // source's value, opts.house(b) the house's; null or undefined draws nothing (unknown, not 0).
  function renderStackChart(el, data, opts) {
    var W = Math.max(el.clientWidth || 800, 320), H = 300;
    var buckets = data.buckets, sources = data.sources;
    var plotH = H - M.top - M.bottom;
    var band = (W - M.left - M.right) / Math.max(buckets.length, 1);
    var barW = Math.max(2, Math.min(band * 0.7, 56));
    var yMax = niceMax(Math.max.apply(null, buckets.map(function (b) {
      var sum = sources.reduce(function (acc, s) { return acc + (opts.part(b, s) || 0); }, 0);
      return Math.max(sum, opts.house(b) || 0);
    }).concat([0])));
    var y = function (v) { return M.top + plotH * (1 - v / yMax); };
    var svg = axisAndGrid(W, H, yMax, opts.axis, 4);

    buckets.forEach(function (b, i) {
      var x = M.left + band * i + (band - barW) / 2;
      var base = 0;
      var present = sources.filter(function (s) { return opts.part(b, s) > 0; });
      present.forEach(function (s, k) {
        var v = opts.part(b, s);
        var y0 = y(base), y1 = y(base + v);
        var gap = k > 0 ? 2 : 0; // 2px surface gap between stacked segments
        var h = Math.max(0, y0 - y1 - gap);
        svg += k === present.length - 1
          ? '<path d="' + topRoundedRect(x, y1, barW, h, 4) + '" fill="' + colorFor(s, sources) + '"/>'
          : '<rect x="' + x + '" y="' + y1 + '" width="' + barW + '" height="' + h + '" fill="' + colorFor(s, sources) + '"/>';
        base += v;
      });
      if (opts.unpriced && opts.unpriced(b)) {
        svg += '<circle class="unpriced" cx="' + (M.left + band * (i + 0.5)) + '" cy="' + (y(0) - 7) + '" r="' + Math.min(4, Math.max(1.5, band / 3)) +
          '" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5"/>';
      }
      var house = opts.house(b);
      var dashed = housePartial(b) || (opts.partial && opts.partial(b));
      if (house !== null && house !== undefined) {
        var hy = y(house);
        svg += '<line x1="' + (x - 4) + '" x2="' + (x + barW + 4) + '" y1="' + hy + '" y2="' + hy +
          '" stroke="var(--ink)" stroke-width="2"' + (dashed ? ' stroke-dasharray="4 3"' : "") + "/>";
      }
    });
    svg += xLabels(buckets, W, H, band) + hitTargets(buckets, W, H, band);
    el.innerHTML = '<svg width="' + W + '" height="' + H + '" role="img" aria-label="' + esc(opts.label) + '">' + svg + "</svg>";
  }

  function axisKwh(v) { return v >= 100 ? Math.round(v) : +v.toFixed(1); }
  function axisUsd(v) { return "$" + (v >= 100 ? Math.round(v) : +v.toFixed(v >= 1 ? 1 : 2)); }

  function renderKwhChart(el, data) {
    renderStackChart(el, data, {
      label: "Orion kWh by source against the house", axis: axisKwh,
      part: function (b, s) { return b.kwh_by_source[s]; },
      house: function (b) { return b.house_kwh; },
    });
  }

  function renderUsdChart(el, data) {
    renderStackChart(el, data, {
      label: "Orion cost by source against the house's RMP cost, dollars", axis: axisUsd,
      part: function (b, s) { return (b.usd_by_source || {})[s]; },
      house: function (b) { return b.house_usd; },
      partial: function (b) { return b.house_priced_hours < b.house_hours - 1; },
      unpriced: function (b) { return b.orion_kwh !== null && b.orion_usd === null; },
    });
  }

  // Orion and the house over the same hours (the share's hours), so the gap between the two
  // lines is exactly the rest of the house. Null where those hours don't exist.
  function deltaPoint(b) {
    if (!b.overlap_hours) return null;
    return {
      house: b.house_kwh_overlap, orion: b.orion_kwh_overlap, rest: b.house_kwh_overlap - b.orion_kwh_overlap,
      // Both meters cover under 90% of the period (RMP lag, a gap): a dip there is missing hours, not
      // less use. A few hours short of a full week is not worth flagging.
      partial: b.overlap_hours < 0.9 * b.hours_elapsed,
    };
  }

  function renderDeltaChart(el, data) {
    var W = Math.max(el.clientWidth || 800, 320), H = 220;
    var buckets = data.buckets;
    var plotH = H - M.top - M.bottom;
    var band = (W - M.left - M.right) / Math.max(buckets.length, 1);
    var points = buckets.map(deltaPoint);
    // Orion can read above the house in an hour (RMP rounds to whole kWh), so scale to both.
    var yMax = niceMax(Math.max.apply(null, points.map(function (p) { return p ? Math.max(p.house, p.orion) : 0; }).concat([0])));
    var y = function (v) { return M.top + plotH * (1 - Math.max(v, 0) / yMax); };
    var xAt = function (i) { return M.left + band * (i + 0.5); };
    var svg = axisAndGrid(W, H, yMax, function (v) { return v >= 100 ? Math.round(v) : +v.toFixed(1); }, 4);
    // Contiguous runs of known points: a missing period breaks both lines and the gap fill.
    var runs = [], run = [];
    points.forEach(function (p, i) {
      if (p) { run.push(i); } else if (run.length) { runs.push(run); run = []; }
    });
    if (run.length) runs.push(run);
    var gap = "", lines = "", dots = "";
    runs.forEach(function (r) {
      if (r.length === 1) {
        var i0 = r[0];
        gap += '<line x1="' + xAt(i0) + '" x2="' + xAt(i0) + '" y1="' + y(points[i0].house) + '" y2="' + y(Math.min(points[i0].orion, points[i0].house)) +
          '" stroke="var(--rest-fill)" stroke-width="10"/>';
      } else {
        var top = r.map(function (i) { return xAt(i) + "," + y(points[i].house); });
        // Never shade a negative "rest": where Orion reads above the house the fill closes to zero.
        var bottom = r.slice().reverse().map(function (i) { return xAt(i) + "," + y(Math.min(points[i].orion, points[i].house)); });
        gap += '<polygon points="' + top.concat(bottom).join(" ") + '" fill="var(--rest-fill)"/>';
      }
      ["house", "orion"].forEach(function (key) {
        var color = key === "house" ? "var(--ink)" : "var(--orion-total)";
        for (var k = 1; k < r.length; k++) {
          var a = r[k - 1], c = r[k];
          lines += '<line x1="' + xAt(a) + '" y1="' + y(points[a][key]) + '" x2="' + xAt(c) + '" y2="' + y(points[c][key]) +
            '" stroke="' + color + '" stroke-width="2"' +
            (points[a].partial || points[c].partial ? ' stroke-dasharray="4 3"' : "") + "/>";
        }
        r.forEach(function (i) {
          var hollow = points[i].partial;
          dots += '<circle cx="' + xAt(i) + '" cy="' + y(points[i][key]) + '" r="4" fill="' + (hollow ? "var(--surface)" : color) +
            '" stroke="' + (hollow ? color : "var(--surface)") + '" stroke-width="2"/>';
        });
      });
    });
    svg += gap + lines + dots + xLabels(buckets, W, H, band) + hitTargets(buckets, W, H, band);
    el.innerHTML = '<svg width="' + W + '" height="' + H + '" role="img" aria-label="Orion against the whole house, same hours, kWh">' + svg + "</svg>";
  }

  function renderDeltaLegend(el) {
    el.innerHTML = [
      '<span class="flex items-center gap-1.5"><span class="inline-block w-4 border-t-2" style="border-color:var(--ink)"></span>whole house</span>',
      '<span class="flex items-center gap-1.5"><span class="inline-block w-4 border-t-2" style="border-color:var(--orion-total)"></span>Orion (all sources)</span>',
      '<span class="flex items-center gap-1.5"><span class="inline-block w-3 h-3 rounded-sm" style="background:var(--rest-fill)"></span>rest of the house</span>',
      '<span class="flex items-center gap-1.5"><span class="inline-block w-2.5 h-2.5 rounded-full border-2" style="border-color:var(--ink-2)"></span>hollow: both meters cover only part of that period</span>',
    ].join("");
  }

  function renderLegend(el, sources, houseName, unpriced) {
    var items = sources.map(function (s) {
      return '<span class="flex items-center gap-1.5"><span class="inline-block w-3 h-3 rounded-sm" style="background:' +
        colorFor(s, sources) + '"></span>' + esc(sourceName(s)) + "</span>";
    });
    items.push('<span class="flex items-center gap-1.5"><span class="inline-block w-4 border-t-2" style="border-color:var(--ink)"></span>' + esc(houseName || "house (RMP meter)") + '</span>');
    items.push('<span class="flex items-center gap-1.5"><span class="inline-block w-4 border-t-2 border-dashed" style="border-color:var(--ink)"></span>house, RMP data still arriving</span>');
    if (unpriced) items.push('<span class="flex items-center gap-1.5"><span class="inline-block w-2.5 h-2.5 rounded-full border-2" style="border-color:var(--ink-2)"></span>no RMP price yet, not $0</span>');
    el.innerHTML = items.join("");
  }

  function renderTiles(doc, buckets, grain, silent) {
    var pick = tileBucket(buckets);
    var b = pick ? pick.bucket : null;
    var get = function (key) { return b ? b[key] : null; };
    doc.getElementById("oePeriod").textContent = periodText(pick, grain);
    doc.getElementById("oeSoFar").textContent = soFarText(buckets, pick, grain, silent);
    var gap = !!b && tilePartial(b);
    doc.getElementById("oeOrionKwh").textContent = atLeast(fmtKwh(get("orion_kwh_overlap")), gap);
    doc.getElementById("oeOrionKwhNote").textContent = !b || b.orion_kwh === null || b.orion_kwh === b.orion_kwh_overlap ? ""
      : fmtKwh(b.orion_kwh) + " incl. hours only Orion's meters have or that were partly measured";
    doc.getElementById("oeHouseKwh").textContent = atLeast(fmtKwh(get("house_kwh_overlap")), gap);
    doc.getElementById("oeHouseKwhNote").textContent = b && b.overlap_hours ? ofHours(b, b.overlap_hours) + ", the hours both meters have" : "";
    doc.getElementById("oeShare").textContent = fmtPct(get("orion_share"));
    // The share's hours again, so $ and kWh tiles compare directly.
    var part = gap || (!!b && b.overlap_priced_hours < b.overlap_hours);
    var usdNote = !b || !b.overlap_priced_hours ? "" : ofHours(b, b.overlap_priced_hours) + ", pre-tax";
    doc.getElementById("oeOrionUsd").textContent = atLeast(fmtUsd(get("orion_usd_overlap")), part);
    doc.getElementById("oeOrionUsdNote").textContent = usdNote;
    doc.getElementById("oeHouseUsd").textContent = atLeast(fmtUsd(get("house_usd_overlap")), part);
    doc.getElementById("oeHouseUsdNote").textContent = usdNote && usdNote + ", without fixed charges";
  }

  function renderTable(el, data) {
    var head = ["period"].concat(data.sources.map(sourceName), ["Orion", "house", "Orion share", "Orion $", "house $"]);
    var rows = data.buckets.slice().reverse().map(function (b) {
      var cells = [b.label + (b.complete ? "" : " (so far)")]
        .concat(data.sources.map(function (s) { return fmtKwh(b.kwh_by_source[s] === undefined ? null : b.kwh_by_source[s]); }))
        .concat([atLeast(fmtKwh(b.orion_kwh), orionKwhPartial(b)), atLeast(fmtKwh(b.house_kwh), houseKwhPartial(b)), fmtPct(b.orion_share),
          atLeast(fmtUsd(b.orion_usd), orionUsdPartial(b)), atLeast(fmtUsd(b.house_usd), houseUsdPartial(b))]);
      return "<tr>" + cells.map(function (c, i) {
        return '<td class="px-2 py-1 ' + (i ? "text-right font-mono" : "") + '">' + esc(c) + "</td>";
      }).join("") + "</tr>";
    });
    el.innerHTML = '<table class="w-full text-xs"><thead><tr>' + head.map(function (h, i) {
      return '<th class="px-2 py-1 font-medium ' + (i ? "text-right" : "text-left") + '">' + esc(h) + "</th>";
    }).join("") + "</tr></thead><tbody>" + rows.join("") + "</tbody></table>";
  }

  function tooltipHtml(b, sources) {
    var cell = function (text, strong) {
      return '<span class="text-right font-mono' + (strong ? " font-semibold" : "") + '" style="color:var(--ink)">' + esc(text) + "</span>";
    };
    return '<div class="font-semibold mb-1" style="color:var(--ink)">' + esc(b.label) + (b.complete ? "" : " (so far)") + "</div>" +
      '<div style="display:grid;grid-template-columns:1fr auto auto;column-gap:14px;align-items:center">' +
      '<span></span><span class="text-right text-[10px]" style="color:var(--ink-muted)">kWh</span>' +
      '<span class="text-right text-[10px]" style="color:var(--ink-muted)">$</span>' +
      tooltipRows(b, sources).map(function (r) {
        var mark = r.swatch ? '<span class="inline-block w-2.5 h-2.5 rounded-sm mr-1.5" style="background:' + r.swatch + '"></span>'
          : '<span class="inline-block w-2.5 mr-1.5"></span>';
        return '<span class="flex items-center' + (r.strong ? " font-semibold" : "") + '">' + mark + esc(r.name) + "</span>" +
          cell(r.kwh.replace(/ kWh$/, ""), r.strong) + cell(r.usd, r.strong) +
          (r.note ? '<span class="pl-4 text-[10px]" style="grid-column:1 / -1;color:var(--ink-muted)">' + esc(r.note) + "</span>" : "");
      }).join("") + "</div>";
  }

  function wireHover(doc, chartEls, data) {
    var tip = doc.getElementById("oeTooltip");
    chartEls.forEach(function (el) {
      el.onmousemove = function (ev) {
        var t = ev.target;
        if (!t || !t.classList || !t.classList.contains("hit")) { tip.classList.add("hidden"); return; }
        var b = data.buckets[+t.getAttribute("data-i")];
        tip.innerHTML = tooltipHtml(b, data.sources);
        tip.classList.remove("hidden");
        var x = ev.clientX + 14, y = ev.clientY + 14;
        var r = tip.getBoundingClientRect();
        if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
        if (y + r.height > window.innerHeight - 8) y = Math.max(8, window.innerHeight - r.height - 8);
        tip.style.left = Math.max(8, x) + "px";
        tip.style.top = y + "px";
        chartEls.forEach(function (other) {
          other.querySelectorAll(".hit").forEach(function (h) {
            h.setAttribute("fill", h.getAttribute("data-i") === t.getAttribute("data-i") ? "rgba(255,255,255,0.05)" : "transparent");
          });
        });
      };
      el.onmouseleave = function () {
        tip.classList.add("hidden");
        chartEls.forEach(function (other) {
          other.querySelectorAll(".hit").forEach(function (h) { h.setAttribute("fill", "transparent"); });
        });
      };
    });
  }

  var state = { grain: "day", data: null, seq: 0 };

  // A failed load must not leave the previous grain's numbers looking current.
  function clearView(doc) {
    ["oeKwhChart", "oeUsdChart", "oeDeltaChart", "oeDeltaLegend", "oeTable", "oeLegend", "oeUsdLegend", "oePeriod", "oeSoFar",
     "oeOrionKwhNote", "oeHouseKwhNote", "oeOrionUsdNote", "oeHouseUsdNote"]
      .forEach(function (id) { doc.getElementById(id).innerHTML = ""; });
    ["oeOrionKwh", "oeHouseKwh", "oeShare", "oeOrionUsd", "oeHouseUsd"]
      .forEach(function (id) { doc.getElementById(id).textContent = "unknown"; });
  }

  function render(doc) {
    var data = state.data;
    var status = doc.getElementById("oeStatus");
    if (!data || !data.ok) {
      clearView(doc);
      status.textContent = "Orion energy is unavailable right now (database not reachable).";
      return;
    }
    status.textContent = data.sources.length ? silentText(data.silent_sources, data.totals_stopped) : "No Orion energy rows yet: sql-writer fills them every 10 minutes.";
    var view = Object.assign({}, data, { buckets: trimLeadingEmpty(data.buckets) });
    renderTiles(doc, view.buckets, data.grain, data.silent_sources);
    doc.getElementById("oeHourNote").classList.toggle("hidden", data.grain !== "hour");
    renderLegend(doc.getElementById("oeLegend"), data.sources);
    renderLegend(doc.getElementById("oeUsdLegend"), data.sources, "house (RMP energy charges)", true);
    var kwh = doc.getElementById("oeKwhChart"), usd = doc.getElementById("oeUsdChart"), delta = doc.getElementById("oeDeltaChart");
    renderKwhChart(kwh, view);
    renderUsdChart(usd, view);
    renderDeltaChart(delta, view);
    renderDeltaLegend(doc.getElementById("oeDeltaLegend"));
    renderTable(doc.getElementById("oeTable"), view);
    wireHover(doc, [kwh, usd, delta], view);
  }

  function load(doc, grain) {
    state.grain = grain;
    var seq = ++state.seq;
    doc.querySelectorAll("[data-grain]").forEach(function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-grain") === grain ? "true" : "false");
    });
    return fetch("/api/energy/orion?grain=" + encodeURIComponent(grain))
      .then(function (r) { return r.json(); })
      .catch(function () { return { ok: false }; })
      .then(function (data) {
        if (seq !== state.seq) return; // a newer click won
        state.data = data;
        render(doc);
      });
  }

  function init(doc) {
    doc.querySelectorAll("[data-grain]").forEach(function (b) {
      b.addEventListener("click", function () { load(doc, b.getAttribute("data-grain")); });
    });
    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () { if (state.data) render(doc); }, 150);
    });
    load(doc, state.grain);
  }

  var api = {
    GRAINS: GRAINS, colorFor: colorFor, sourceName: sourceName, fmtKwh: fmtKwh, fmtUsd: fmtUsd,
    fmtPct: fmtPct, niceMax: niceMax, labelEvery: labelEvery, housePartial: housePartial,
    tooltipRows: tooltipRows, deltaPoint: deltaPoint, tileBucket: tileBucket, periodText: periodText, soFarText: soFarText, silentText: silentText, renderTiles: renderTiles,
    trimLeadingEmpty: trimLeadingEmpty, clearView: clearView, init: init,
  };
  if (typeof window !== "undefined") {
    window.OrionEnergyTab = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})();
