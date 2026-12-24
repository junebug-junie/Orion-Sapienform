// Line chart of real values over time, with a hover/touch readout (Biometrics -> GPU subview).
//
// One chart = one reading (temperature, watts, ...) for one thing. It shows the value now,
// a scale on the left, the time span underneath, and the exact value and time under the
// pointer. The line breaks across a gap instead of being drawn through it, and a reading
// that is missing is left out, never drawn as zero.
//
// Exposed as window.OrionMetricChart in the browser and as a CommonJS module under
// node:test (the pure helpers). Needs chart-hover.js loaded first for the time format.
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var W = 400;
  var H = 120;
  // A gap wider than this many median sample spacings breaks the line (as office-env.js).
  var GAP_FACTOR = 3;
  var chartHover =
    typeof window !== "undefined" && window.OrionChartHover
      ? window.OrionChartHover
      : typeof require === "function"
        ? require("./chart-hover.js")
        : null;

  // nvidia-smi values arrive as text (" 44", "[N/A]"). Empty or not a number means absent.
  function toNumber(raw) {
    if (raw === null || raw === undefined) return null;
    if (typeof raw === "string" && raw.trim() === "") return null;
    var v = Number(raw);
    return isFinite(v) ? v : null;
  }

  // points [{t, <field>, <peakField>?}] -> [{ms, v, peak}] oldest first. scale multiplies
  // the value (MB -> GB). A point with no usable time or value is dropped.
  function toSeries(points, field, options) {
    options = options || {};
    var scale = typeof options.scale === "number" ? options.scale : 1;
    var out = [];
    (points || []).forEach(function (p) {
      if (!p) return;
      var v = toNumber(p[field]);
      var ms = Date.parse(p.t);
      if (v === null || !isFinite(ms)) return;
      var peak = options.peakField ? toNumber(p[options.peakField]) : null;
      out.push({ ms: ms, v: v * scale, peak: peak === null ? null : peak * scale });
    });
    out.sort(function (a, b) { return a.ms - b.ms; });
    return out;
  }

  // Runs of points with no gap between them. gapMs, when given, is the spacing the data
  // should have (sparse data cannot show its own); otherwise the median spacing is used.
  function splitRuns(series, gapMs) {
    if (!series.length) return [];
    var gaps = [];
    for (var i = 1; i < series.length; i++) gaps.push(series[i].ms - series[i - 1].ms);
    var sorted = gaps.slice().sort(function (a, b) { return a - b; });
    var median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
    var base = typeof gapMs === "number" && gapMs > 0 ? gapMs : median;
    var limit = base > 0 ? base * GAP_FACTOR : Infinity;
    var runs = [[series[0]]];
    for (var j = 1; j < series.length; j++) {
      if (gaps[j - 1] > limit) runs.push([series[j]]);
      else runs[runs.length - 1].push(series[j]);
    }
    return runs;
  }

  // The scale's bottom and top. fixed: [lo, hi] is used as given. Otherwise the data's own
  // range (peaks included), widened to at least minSpan so a flat line does not look like
  // a storm, padded a little, and kept inside floor/ceil.
  function domain(series, options) {
    options = options || {};
    if (Array.isArray(options.fixed)) return { lo: options.fixed[0], hi: options.fixed[1] };
    var lo = Infinity;
    var hi = -Infinity;
    series.forEach(function (p) {
      lo = Math.min(lo, p.v);
      hi = Math.max(hi, p.v, p.peak === null || p.peak === undefined ? p.v : p.peak);
    });
    if (!isFinite(lo) || !isFinite(hi)) return { lo: 0, hi: 1 };
    var minSpan = typeof options.minSpan === "number" ? options.minSpan : 0;
    if (hi - lo < minSpan) {
      var mid = (hi + lo) / 2;
      lo = mid - minSpan / 2;
      hi = mid + minSpan / 2;
    }
    if (hi === lo) { lo -= 0.5; hi += 0.5; }
    var pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
    if (typeof options.floor === "number" && lo < options.floor) lo = options.floor;
    if (typeof options.ceil === "number" && hi > options.ceil) hi = options.ceil;
    if (hi <= lo) hi = lo + 1;
    return { lo: lo, hi: hi };
  }

  function formatValue(v, digits, unit) {
    if (typeof v !== "number" || !isFinite(v)) return "—";
    var text = v.toFixed(digits === undefined ? 0 : digits);
    if (!unit) return text;
    return unit === "%" ? text + "%" : text + " " + unit;
  }

  // Which form the time labels under a chart take: clock time for a short span, weekday
  // and time for about a day (both ends would read the same clock time), the date for more.
  function timeLabelKind(spanMs) {
    if (spanMs < 20 * 3600 * 1000) return "time";
    return spanMs <= 36 * 3600 * 1000 ? "weekday-time" : "date";
  }

  function timeLabel(ms, spanMs) {
    var when = new Date(ms);
    var kind = timeLabelKind(spanMs);
    if (kind === "date") return when.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
    var time = when.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
    return kind === "time" ? time : when.toLocaleDateString(undefined, { weekday: "short" }) + " " + time;
  }

  // "Tue, Oct 28 14:05:00 · Temperature 61 °C (peak 78 °C)". The peak is shown only when
  // the point is an average over a bucket and its peak differs from it.
  function readoutText(point, options) {
    options = options || {};
    var when = chartHover ? chartHover.formatHoverWhen(new Date(point.ms).toISOString()) : "";
    var shown = formatValue(point.v, options.digits, options.unit);
    var text = when + "  ·  " + (options.label || "value") + " " + shown;
    var peak = point.peak === null || point.peak === undefined ? null : formatValue(point.peak, options.digits, options.unit);
    if (peak !== null && peak !== shown) text += " (peak " + peak + ")";
    return text;
  }

  // Leaving the plot hides the readout for a mouse. A finger lifting off the screen also
  // "leaves", and that must not wipe what a tap just showed: touch keeps it until the next
  // tap somewhere else.
  function hidesOnLeave(pointerType) {
    return pointerType !== "touch";
  }

  // The one readout that is showing, so a tap elsewhere (or on another chart) can close it.
  var activeReadout = null;
  function closeReadoutOutside(evt) {
    if (activeReadout && !activeReadout.plot.contains(evt.target)) {
      activeReadout.hide();
      activeReadout = null;
    }
  }
  if (typeof document !== "undefined") {
    document.addEventListener("pointerdown", closeReadoutOutside, true);
    // A redraw swaps the plot under a resting mouse, and the new plot may never get its
    // "leave". Any mouse move outside it closes the readout too.
    document.addEventListener("pointermove", function (evt) {
      if (hidesOnLeave(evt.pointerType)) closeReadoutOutside(evt);
    }, true);
  }

  // Call after a redraw has put new charts in the page. A readout that was showing comes back
  // on the chart with the same options.key, at the same moment in time (or the nearest reading
  // left). When that chart is gone the readout is forgotten.
  function restoreReadout(root) {
    var held = activeReadout;
    if (!held || (root && root.contains(held.plot))) return; // nothing showing, or not redrawn
    activeReadout = null;
    if (!root || !held.key) return;
    root.querySelectorAll("[data-readout-key]").forEach(function (plot) {
      if (plot.getAttribute("data-readout-key") === held.key) plot.showReadoutAt(held.ms);
    });
  }

  // Index of the point whose time is nearest to the pointer. frac is 0..1 across the plot.
  function nearestIndex(series, tMin, tMax, frac) {
    var target = tMin + frac * (tMax - tMin);
    var best = 0;
    var bestDist = Infinity;
    for (var i = 0; i < series.length; i++) {
      var dist = Math.abs(series[i].ms - target);
      if (dist < bestDist) { bestDist = dist; best = i; }
    }
    return best;
  }

  function svgEl(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    return node;
  }

  function div(className, text) {
    var node = document.createElement("div");
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Draw one chart into host (emptied first).
  // options: label, unit, digits, color, fixed | floor / ceil / minSpan, gapMs,
  //          stats {min, max} (raw low/high for the window, when the points are averages),
  //          lastIsAverage (the newest point is a bucket average, not the reading now),
  //          emptyText,
  //          key (names this chart across redraws, for restoreReadout).
  function render(host, series, options) {
    if (!host) return;
    options = options || {};
    var color = options.color || "#818cf8";
    host.textContent = "";

    var head = div("flex items-baseline justify-between gap-2");
    var labelEl = div("min-w-0 text-[11px] uppercase tracking-wide text-gray-400", options.label || "");
    // The window's lowest and highest reading, next to the name (filled in below).
    var rangeEl = document.createElement("span");
    rangeEl.className = "ml-2 whitespace-nowrap font-mono text-[10px] normal-case tracking-normal text-gray-500";
    labelEl.appendChild(rangeEl);
    head.appendChild(labelEl);
    var nowEl = div("shrink-0 font-mono text-sm text-gray-100");
    head.appendChild(nowEl);
    host.appendChild(head);

    if (!series || !series.length) {
      nowEl.textContent = "—";
      host.appendChild(div("mt-1 flex h-28 items-center justify-center rounded border border-dashed border-gray-800 text-[11px] text-gray-500", options.emptyText || "no readings in this window"));
      return;
    }

    var last = series[series.length - 1];
    var lastText = formatValue(last.v, options.digits, options.unit);
    if (options.lastIsAverage) {
      // Not the reading now: say so, in words, next to the number.
      var prefix = document.createElement("span");
      prefix.className = "mr-1 text-[10px] text-gray-500";
      prefix.textContent = "latest avg";
      nowEl.appendChild(prefix);
      nowEl.appendChild(document.createTextNode(lastText));
    } else {
      nowEl.textContent = lastText;
    }
    nowEl.style.color = color;

    var dom = domain(series, options);
    var tMin = series[0].ms;
    var tMax = last.ms;
    var span = tMax - tMin;
    var fx = function (ms) { return span > 0 ? (ms - tMin) / span : 0.5; };
    var fy = function (v) { return Math.min(1, Math.max(0, 1 - (v - dom.lo) / (dom.hi - dom.lo))); };

    var body = div("mt-1 flex gap-1.5");
    var axis = div("flex w-9 shrink-0 flex-col justify-between text-right font-mono text-[10px] leading-none text-gray-500");
    [dom.hi, (dom.hi + dom.lo) / 2, dom.lo].forEach(function (v) {
      axis.appendChild(div("", formatValue(v, options.digits)));
    });
    body.appendChild(axis);

    var plot = div("relative h-28 min-w-0 flex-1 cursor-crosshair");
    plot.style.touchAction = "pan-y";
    // preserveAspectRatio=none stretches the drawing to the box, so x and y are plain
    // fractions of it. Dots and the readout are HTML on top, so they stay round and sharp.
    var svg = svgEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      preserveAspectRatio: "none",
      class: "absolute inset-0 h-full w-full overflow-visible",
      role: "img",
      "aria-label": (options.label || "chart") + (options.lastIsAverage ? ", latest average " : ", now ") + lastText,
    });
    [0, 0.5, 1].forEach(function (f) {
      svg.appendChild(svgEl("line", {
        x1: 0, x2: W, y1: f * H, y2: f * H,
        stroke: "#1f2937", "stroke-width": 1, "vector-effect": "non-scaling-stroke",
        "stroke-dasharray": f === 1 ? "" : "3 3",
      }));
    });
    splitRuns(series, options.gapMs).forEach(function (run) {
      var d = run
        .map(function (p, i) { return (i ? "L" : "M") + (fx(p.ms) * W).toFixed(1) + " " + (fy(p.v) * H).toFixed(1); })
        .join(" ");
      if (run.length === 1) {
        // A lone reading: a zero-length stroke with a round cap draws a round dot.
        svg.appendChild(svgEl("path", { d: d + " h0.01", fill: "none", stroke: color, "stroke-width": 4, "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
        return;
      }
      var x0 = (fx(run[0].ms) * W).toFixed(1);
      var x1 = (fx(run[run.length - 1].ms) * W).toFixed(1);
      svg.appendChild(svgEl("path", { d: d + " L" + x1 + " " + H + " L" + x0 + " " + H + " Z", fill: color, "fill-opacity": 0.12, stroke: "none" }));
      svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: color, "stroke-width": series.length > 150 ? 1.25 : 1.75, "stroke-linejoin": "round", "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
    });
    plot.appendChild(svg);

    function marker(size) {
      var node = div("pointer-events-none absolute rounded-full");
      node.style.width = size + "px";
      node.style.height = size + "px";
      node.style.margin = -size / 2 + "px 0 0 " + -size / 2 + "px";
      node.style.background = color;
      node.style.boxShadow = "0 0 0 2px #030712";
      return node;
    }
    function place(node, point) {
      node.style.left = fx(point.ms) * 100 + "%";
      node.style.top = fy(point.v) * 100 + "%";
    }
    var endDot = marker(6);
    place(endDot, last);
    plot.appendChild(endDot);

    var guide = div("pointer-events-none absolute top-0 hidden h-full w-px bg-gray-500/70");
    var hoverDot = marker(8);
    hoverDot.classList.add("hidden");
    var tip = div("pointer-events-none absolute top-0 z-10 hidden whitespace-nowrap rounded border border-gray-700 bg-gray-950/95 px-2 py-1 font-mono text-[10px] text-gray-100 shadow-lg");
    plot.appendChild(guide);
    plot.appendChild(hoverDot);
    plot.appendChild(tip);

    function show(evt) {
      var rect = plot.getBoundingClientRect();
      if (rect.width) showAt((evt.clientX - rect.left) / rect.width, rect);
    }
    function showAt(position, rect) {
      if (activeReadout && activeReadout.plot !== plot) activeReadout.hide();
      var frac = Math.min(1, Math.max(0, position));
      var point = series[nearestIndex(series, tMin, tMax, frac)];
      activeReadout = { plot: plot, hide: hide, key: options.key, ms: point.ms };
      var px = fx(point.ms) * rect.width;
      guide.style.left = px + "px";
      guide.classList.remove("hidden");
      place(hoverDot, point);
      hoverDot.classList.remove("hidden");
      tip.textContent = readoutText(point, options);
      tip.classList.remove("hidden");
      var tipWidth = tip.offsetWidth || 160;
      var left = px + 10;
      if (left + tipWidth > rect.width) left = px - tipWidth - 10;
      tip.style.left = Math.max(0, Math.min(left, Math.max(0, rect.width - tipWidth))) + "px";
    }
    function hide() {
      guide.classList.add("hidden");
      hoverDot.classList.add("hidden");
      tip.classList.add("hidden");
    }
    if (options.key) {
      plot.setAttribute("data-readout-key", options.key);
      plot.showReadoutAt = function (ms) {
        var rect = plot.getBoundingClientRect();
        if (rect.width) showAt(fx(ms), rect);
      };
    }
    // Pointer events cover mouse and touch (a tap or drag on a phone shows the readout).
    plot.addEventListener("pointermove", show);
    plot.addEventListener("pointerdown", show);
    function leave(evt) {
      if (hidesOnLeave(evt.pointerType)) hide();
    }
    plot.addEventListener("pointerleave", leave);
    plot.addEventListener("pointercancel", leave);

    body.appendChild(plot);
    host.appendChild(body);

    var stats = options.stats || {};
    var low = typeof stats.min === "number" ? stats.min : Math.min.apply(null, series.map(function (p) { return p.v; }));
    var high = typeof stats.max === "number" ? stats.max : Math.max.apply(null, series.map(function (p) { return p.peak === null || p.peak === undefined ? p.v : Math.max(p.v, p.peak); }));
    rangeEl.textContent = "low " + formatValue(low, options.digits) + " · high " + formatValue(high, options.digits, options.unit);
    var foot = div("mt-1 flex justify-between gap-2 pl-[2.625rem] font-mono text-[10px] text-gray-500");
    foot.appendChild(div("whitespace-nowrap", timeLabel(tMin, span)));
    foot.appendChild(div("whitespace-nowrap", timeLabel(tMax, span)));
    host.appendChild(foot);
  }

  var api = {
    toNumber: toNumber,
    toSeries: toSeries,
    splitRuns: splitRuns,
    domain: domain,
    formatValue: formatValue,
    readoutText: readoutText,
    nearestIndex: nearestIndex,
    timeLabelKind: timeLabelKind,
    hidesOnLeave: hidesOnLeave,
    restoreReadout: restoreReadout,
    render: render,
  };
  if (typeof window !== "undefined") window.OrionMetricChart = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
