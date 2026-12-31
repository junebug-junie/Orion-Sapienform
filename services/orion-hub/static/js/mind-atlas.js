/* Mind Atlas in the Inner Sky card.
   The drawing rules are the exported functions. The canvas only paints what they allow.
   Tokens, GPU seconds, and message counts are separate lenses. */
(function (root) {
  "use strict";

  var DOORS = { "http:anthropic": 1, "http:openai": 1, "llm-gateway": 1 };
  var COL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
  var ORDER_NOTE = "order of arrival, not cause";
  var CITE_AGE = "cite age, not a call duration";
  var CITE_GAP = "this kind does not stamp a correlation id (issue #4566)";
  var NEAR = "near in time, not on a path";
  var GAP = "missing window (issue #5028). Not a quiet hour.";
  var PARTIAL = "This window is partial. It is an undercount.";
  var NO_PATH = "no path possible: caller sends no correlation id";
  var UNMATCHED = "the id had no first publisher";
  var CLOUD_BORN = "This born is the cloud row. It is not a family-tree birth.";
  var STORED_RAILS = "Unlit rails are the stored list, not a live census.";
  var NOT_LOOKED = "This path has not been looked at.";
  var UNNAMED = "unnamed group";

  function normalize(name) {
    var text = String(name == null ? "" : name).trim().toLowerCase();
    if (text.indexOf("orion-") === 0) text = text.slice("orion-".length);
    return text;
  }

  function isDoor(name) {
    var text = normalize(name);
    if (!text) return false;
    if (DOORS[text]) return true;
    var keys = Object.keys(DOORS);
    for (var i = 0; i < keys.length; i++) {
      if (text.indexOf(keys[i] + "/") === 0) return true;
    }
    return false;
  }

  function displayName(concept) {
    if (!concept) return UNNAMED;
    var name = concept.name || "";
    if (!name || concept.name_is_id || name === concept.concept_id) return UNNAMED;
    return name;
  }

  function lensWeight(contact, lens) {
    if (!contact) return 0;
    var rail = contact.rail || "";
    if (lens === "gpu") return rail === "gpu_hold" ? (Number(contact.work_gpu_sec) || 0) : 0;
    if (lens === "messages") {
      if (rail !== "bus_publish" && rail !== "bus_hop") return 0;
      return Number(contact.count) || 0;
    }
    if (rail && rail !== "model_call") return 0;
    return Number(contact.work_tokens) || 0;
  }

  function keepContact(contact) {
    if (!contact) return false;
    if (isDoor(contact.src) || isDoor(contact.dst)) return false;
    return true;
  }

  function keepMember(name) {
    return !!name && !isDoor(name);
  }

  function memberShares(members) {
    var raw = members || {};
    var names = Object.keys(raw).filter(keepMember).sort();
    var sum = 0;
    names.forEach(function (name) { sum += Math.max(0, Number(raw[name]) || 0); });
    return names.map(function (name) {
      var weight = Math.max(0, Number(raw[name]) || 0);
      return {
        name: name,
        weight: weight,
        share: sum > 0 ? weight / sum : null,
      };
    });
  }

  function cloudMassUnit() {
    return "tokens";
  }

  function stepCaption(step) {
    if (!step) return "";
    if (step.door || isDoor(step.organ)) return "door, not a node";
    if (!step.node) return step.channel ? String(step.channel) : "";
    var organ = step.organ ? String(step.organ) : "";
    var channel = step.channel ? String(step.channel) : "";
    return (organ + (channel ? " " + channel : "")).trim();
  }

  function conceptView(concept) {
    var members = {};
    var raw = (concept && concept.members) || {};
    Object.keys(raw).forEach(function (key) {
      if (keepMember(key)) members[normalize(key)] = Number(raw[key]) || 0;
    });
    return {
      concept_id: concept.concept_id,
      level: concept.level,
      name: concept.name,
      mass: Number(concept.mass) || 0,
      event: concept.event,
      family_event: concept.level === 0,
      event_note: concept.level === 1 && concept.event === "born" ? (concept.event_note || CLOUD_BORN) : (concept.level === 1 ? concept.event_note || null : null),
      parent_ids: concept.parent_ids || [],
      members: members,
    };
  }

  function darkRails(windowRow) {
    return ((windowRow && windowRow.dark_rails) || []).map(function (rail) {
      return { rail: rail.rail, label: rail.label || rail.note || rail.rail, lit: false, edges: [] };
    });
  }

  function measureLine(windowRow) {
    var notes = (windowRow && windowRow.measure_notes) || {};
    var measures = (windowRow && windowRow.measures) || {};
    var lines = [];
    if (measures.contact_q != null) {
      lines.push(notes.contact_q === "no regions" ? "Contact Q is no regions." : "Contact Q is " + measures.contact_q + ".");
    }
    if (notes.link_turnover === "frozen") lines.push("Link turnover is frozen.");
    else if (measures.link_turnover != null) lines.push("Link turnover is " + measures.link_turnover + ".");
    if (notes.rest_share) lines.push("rest_share is " + notes.rest_share + ".");
    return lines;
  }

  function modelWorkLine(work) {
    if (!work || !work.looked) return null;
    if (work.say_no_model_work) return work.text || "looked and attached nothing";
    return null;
  }

  function attachedNothing(segment) {
    var calls = segment && segment.model_work;
    var gpu = segment && segment.gpu_work;
    if (!calls || !calls.looked || !calls.say_no_model_work) return null;
    if (gpu && gpu.looked && !gpu.say_no_model_work) return null;
    return calls.text || "looked and attached nothing";
  }

  function failureText(value) {
    if (value == null) return null;
    if (Object.prototype.toString.call(value) === "[object Array]") {
      if (!value.length) return "Read failures: 0.";
      return "Read failures: " + value.length + " (" + value.join(", ") + ").";
    }
    return "Read failures: " + value + ".";
  }

  function partialDetail(row) {
    if (!row || !row.partial) return null;
    var measures = row.measures || {};
    var bits = [row.partial_label || PARTIAL];
    if (measures.skipped_partial_buckets != null) bits.push("Skipped buckets: " + measures.skipped_partial_buckets + ".");
    var failures = failureText(measures.read_failures);
    if (failures) bits.push(failures);
    bits.push("This is the stored window.");
    return bits.join(" ");
  }

  function gpuLensNote(lens) {
    return lens === "gpu" ? "GPU seconds are released holds only." : null;
  }

  function notLookedLine(segment) {
    var work = segment && segment.model_work;
    if (!work || work.looked) return null;
    return NOT_LOOKED;
  }

  function reduceVoyage(state, action) {
    var next = {
      stage: "clouds",
      cloudId: null,
      conceptId: null,
      organ: null,
      correlationId: null,
      ref: null,
    };
    if (state) {
      next.stage = state.stage;
      next.cloudId = state.cloudId;
      next.conceptId = state.conceptId;
      next.organ = state.organ;
      next.correlationId = state.correlationId;
      next.ref = state.ref;
    }
    if (!action || !action.type || action.type === "home") {
      return { stage: "clouds", cloudId: null, conceptId: null, organ: null, correlationId: null, ref: null };
    }
    if (action.type === "cloud") {
      next.stage = "cloud";
      next.cloudId = action.id;
      next.conceptId = null;
      next.organ = null;
      next.correlationId = null;
      next.ref = null;
    } else if (action.type === "concept") {
      next.stage = "concept";
      next.conceptId = action.id;
      next.organ = null;
      next.correlationId = null;
      next.ref = null;
    } else if (action.type === "organ") {
      next.stage = "organ";
      next.organ = action.id;
      next.correlationId = null;
      next.ref = null;
    } else if (action.type === "tract") {
      next.stage = "tract";
      next.correlationId = action.id;
      next.ref = null;
    } else if (action.type === "row") {
      next.stage = "row";
      next.ref = action.ref;
    }
    return next;
  }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"]/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch];
    });
  }

  function fmt(n) {
    n = Math.round(Number(n) || 0);
    var sign = n < 0 ? "-" : "";
    n = Math.abs(n);
    if (n >= 1e6) return sign + (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return sign + (n / 1e3).toFixed(1) + "k";
    return sign + String(n);
  }

  function pct(share) {
    var x = Number(share) || 0;
    if (x >= 0.1) return Math.round(x * 100) + "%";
    if (x >= 0.001) return (x * 100).toFixed(1) + "%";
    if (x > 0) return "under 0.1%";
    return "0%";
  }

  function fibPoint(i, n, radius) {
    if (n <= 1) return { x: 0, y: 0, z: 0 };
    var y = 1 - 2 * (i + 0.5) / n;
    var ring = Math.sqrt(Math.max(0, 1 - y * y));
    var theta = i * 2.399963;
    return {
      x: Math.cos(theta) * ring * radius,
      y: y * radius,
      z: Math.sin(theta) * ring * radius,
    };
  }

  var LOADING = "Loading the stored hours.";

  function gapSentence(phase, row) {
    // A missing slot between stored windows is a gap. A wait, and an empty
    // result, are not that slot, so they do not use the issue #5028 sentence.
    if (phase === "loading" && !row) return null;
    if (!row || !row.gap) return null;
    return row.label || GAP;
  }

  function newestIndex(list) {
    var last = 0;
    var saw = false;
    (list || []).forEach(function (row, index) {
      if (row && !row.gap) {
        last = index;
        saw = true;
      }
    });
    return saw ? last : 0;
  }

  var ATLAS_CSS = [
    ".mind-atlas{display:flex;flex-direction:column;height:100%;min-height:0;box-sizing:border-box;padding:8px 10px;gap:8px;background:#0b0b0b;color:#efefef;font:13px/1.45 system-ui,-apple-system,'Segoe UI',sans-serif}",
    ".mind-atlas *{box-sizing:border-box}",
    ".mind-atlas-head,.mind-atlas-tools,.mind-atlas-footer{flex-shrink:0}",
    ".mind-atlas-head{display:none;flex-wrap:wrap;gap:6px 18px;align-items:center}",
    ".mind-atlas-head h1{font-size:17px;font-weight:650;margin:0}",
    ".mind-atlas-sub{color:#9c9c9c;flex:1 1 260px;min-width:0}",
    ".mind-atlas-tools{display:flex;flex-wrap:wrap;gap:6px;align-items:center}",
    ".mind-atlas-tools-label{color:#9c9c9c;font-size:12px}",
    ".mind-atlas-spacer{flex:1 1 auto}",
    ".mind-atlas button{font:inherit;color:#efefef;background:#191919;border:1px solid rgba(255,255,255,.10);border-radius:7px;padding:3px 9px;cursor:pointer}",
    ".mind-atlas button:hover{border-color:rgba(255,255,255,.28)}",
    ".mind-atlas button[aria-pressed='true']{background:#22344a;border-color:#338ced}",
    ".mind-atlas [hidden]{display:none!important}",
    ".mind-atlas select{font:inherit;color:#efefef;background:#191919;border:1px solid rgba(255,255,255,.10);border-radius:7px;padding:3px 6px}",
    ".mind-atlas-main{flex:1 1 auto;min-height:0;display:flex;gap:10px}",
    ".mind-atlas-stage{position:relative;flex:1 1 auto;min-width:0;min-height:160px;background:#191919;border:1px solid rgba(255,255,255,.10);border-radius:10px;overflow:hidden}",
    ".mind-atlas-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}",
    ".mind-atlas-zoom{position:absolute;right:10px;top:10px;display:flex;flex-direction:column;gap:4px}",
    ".mind-atlas-zoom button{width:30px;height:30px;padding:0;font-size:16px}",
    ".mind-atlas button:disabled{opacity:0.45;cursor:default}",
    ".mind-atlas-hint{position:absolute;left:8px;bottom:6px;max-width:calc(100% - 16px);box-sizing:border-box;padding:2px 6px;border-radius:6px;background:rgba(26,26,26,0.88);color:#9c9c9c;font-size:12px;pointer-events:none}",
    ".mind-atlas-tip{position:absolute;display:none;max-width:260px;background:#0b0b0b;border:1px solid rgba(255,255,255,.25);border-radius:7px;padding:6px 9px;font-size:12px;pointer-events:none;z-index:2}",
    ".mind-atlas-tip span{color:#9c9c9c}",
    ".mind-atlas-panel{flex:0 0 330px;min-height:0;overflow:auto;background:#191919;border:1px solid rgba(255,255,255,.10);border-radius:10px;padding:12px 14px}",
    ".mind-atlas-panel h2{font-size:12px;font-weight:650;letter-spacing:.07em;text-transform:uppercase;color:#9c9c9c;margin:14px 0 6px}",
    ".mind-atlas-panel h2:first-child{margin-top:0}",
    ".mind-atlas-panel p{margin:4px 0;color:#9c9c9c}",
    ".mind-atlas-panel p b,.mind-atlas-panel .mind-atlas-fact{color:#efefef}",
    ".mind-atlas-link{background:none!important;border:0!important;padding:0!important;text-align:left;text-decoration:underline dotted;text-underline-offset:3px}",
    ".mind-atlas-crowd{padding:8px 0;border-bottom:1px solid #303030}",
    ".mind-atlas-crow{display:flex;align-items:center;gap:8px}",
    ".mind-atlas-crow .mind-atlas-link{font-weight:650;flex:1 1 auto;min-width:0;text-decoration:none;overflow-wrap:anywhere}",
    ".mind-atlas-dot{width:10px;height:10px;border-radius:50%;flex:none}",
    ".mind-atlas-bar{height:6px;border-radius:3px;background:#303030;margin:5px 0 4px;overflow:hidden}",
    ".mind-atlas-bar i{display:block;height:100%;border-radius:3px}",
    ".mind-atlas-crowd small{display:block;color:#9c9c9c;font-size:12px}",
    ".mind-atlas-hide{padding:1px 8px!important;font-size:12px!important}",
    ".mind-atlas-tiles{display:flex;gap:8px;margin:4px 0 8px}",
    ".mind-atlas-tiles div{flex:1;min-width:0;border:1px solid rgba(255,255,255,.10);border-radius:8px;padding:8px 10px;color:#9c9c9c;font-size:12px}",
    ".mind-atlas-tiles b{display:block;font-size:19px;color:#efefef}",
    ".mind-atlas-panel table{width:100%;border-collapse:collapse;font-size:12.5px}",
    ".mind-atlas-panel th{font-weight:400;color:#9c9c9c;text-align:left;border-bottom:1px solid #474747;padding:4px}",
    ".mind-atlas-panel td{border-bottom:1px solid #303030;padding:4px;vertical-align:middle;overflow-wrap:anywhere}",
    ".mind-atlas-panel .n{text-align:right;white-space:nowrap;overflow-wrap:normal}",
    ".mind-atlas-steps{margin:6px 0;padding-left:22px}",
    ".mind-atlas-steps li{padding:2px 4px;color:#c4c4c4}",
    ".mind-atlas-steps li.on{background:#22344a;color:#fff;border-radius:4px}",
    ".mind-atlas-notes{color:#9c9c9c;margin-top:12px}",
    ".mind-atlas-notes summary{cursor:pointer}",
    ".mind-atlas-crumb{color:#9c9c9c;margin:0 0 8px!important}",
    ".mind-atlas-dash{display:inline-block;width:26px;border-top:2px dashed #fff;vertical-align:middle;margin-right:8px}",
    ".mind-atlas-footer{display:flex;flex-direction:column;gap:5px}",
    ".mind-atlas-spark{display:block;width:100%;height:34px;cursor:pointer}",
    ".mind-atlas-time{display:flex;align-items:center;gap:10px}",
    ".mind-atlas-time input{flex:1 1 auto;min-width:0;accent-color:#338ced}",
    ".mind-atlas-when{min-width:170px}",
    ".mind-atlas-foot{color:#9c9c9c;font-size:12px;margin:0}",
    ".mind-atlas-narrow .mind-atlas-main{flex-direction:column}",
    ".mind-atlas-narrow .mind-atlas-stage{flex:1 1 56%}",
    ".mind-atlas-narrow .mind-atlas-panel{flex:1 1 44%}",
    ".mind-atlas-full{position:fixed!important;inset:0;width:100vw!important;height:100vh!important;z-index:9999;background:#0b0b0b}",
    ".mind-atlas-full .mind-atlas{padding:12px 16px}",
    ".mind-atlas-full .mind-atlas-head{display:flex}",
  ].join("");

  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var GRAY = "#9c9c9c";
  var DAY = 86400;

  function epoch(iso) {
    var ms = Date.parse(iso || "");
    return isNaN(ms) ? null : ms / 1000;
  }

  function two(n) { return (n < 10 ? "0" : "") + n; }

  function dayText(ep) {
    if (ep == null) return "unknown day";
    var d = new Date(ep * 1000);
    return MONTHS[d.getUTCMonth()] + " " + d.getUTCDate();
  }

  function spanText(start, end) {
    if (start == null) return "No stored window";
    var a = new Date(start * 1000);
    var text = dayText(start) + ", " + two(a.getUTCHours()) + ":" + two(a.getUTCMinutes());
    if (end != null) {
      var b = new Date(end * 1000);
      var hour = b.getUTCHours() === 0 && b.getUTCMinutes() === 0 ? "24:00" : two(b.getUTCHours()) + ":" + two(b.getUTCMinutes());
      text += " to " + hour;
    }
    return text + " UTC";
  }

  function durText(sec) {
    if (sec == null || isNaN(sec)) return "";
    if (sec < 1) return Math.round(sec * 1000) + " ms";
    if (sec < 90) return sec.toFixed(1) + " s";
    if (sec < 5400) return Math.round(sec / 60) + " min";
    if (sec < 2 * DAY) return (sec / 3600).toFixed(1) + " h";
    return (sec / DAY).toFixed(1) + " days";
  }

  function deltaText(now, before) {
    if (!before && !now) return "silent";
    if (before === 0) return "silent in the last window";
    if (!before) return "new in this window";
    var d = (now - before) / before;
    if (Math.abs(d) < 0.03) return "steady since the last window";
    if (d >= 9.995) return "up " + Math.round(d + 1) + "x since the last window";
    return (d > 0 ? "up " : "down ") + Math.round(Math.abs(d) * 100) + "% since the last window";
  }

  function rgba(hex, a) {
    var n = parseInt(hex.slice(1), 16);
    return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + Math.max(0, Math.min(1, a)).toFixed(3) + ")";
  }

  function hash(text) {
    var h = 2166136261;
    text = String(text);
    for (var i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
    h = Math.imul(h ^ (h >>> 15), 2246822507);
    return (h ^ (h >>> 13)) >>> 0;
  }

  /* The live clouds of a window. A group that died is an event, not a cloud. */
  function cloudRows(row) {
    var list = ((row && row.concepts) || []).filter(function (c) { return c && c.event !== "died"; });
    var top = list.filter(function (c) { return c.level === 1; });
    if (!top.length) top = list.filter(function (c) { return c.level === 0; });
    return top.map(conceptView).sort(function (a, b) {
      return b.mass - a.mass || (String(a.concept_id) < String(b.concept_id) ? -1 : 1);
    });
  }

  function conceptRowsIn(row, cloud) {
    var ids = {};
    ((cloud && cloud.parent_ids) || []).forEach(function (id) { ids[id] = 1; });
    var found = ((row && row.concepts) || []).filter(function (c) {
      return c.level === 0 && c.event !== "died" && ids[c.concept_id];
    }).map(conceptView);
    return found.length ? found : (cloud ? [cloud] : []);
  }

  /* A cloud keeps the colour its members had in the window before, so a colour can be followed
     through time. It is a drawing rule, not a stored family tree. */
  function cloudColors(rows) {
    var owner = {};
    var seen = {};
    return (rows || []).map(function (row) {
      var out = {};
      var taken = {};
      if (!row || row.gap) return out;
      var clouds = cloudRows(row);
      clouds.forEach(function (cloud) {
        var votes = {};
        Object.keys(cloud.members).forEach(function (m) {
          var c = owner[m];
          if (c !== undefined && !taken[c]) votes[c] = (votes[c] || 0) + cloud.members[m] + 1e-9;
        });
        var best = -1;
        Object.keys(votes).forEach(function (c) { if (best < 0 || votes[c] > votes[best]) best = Number(c); });
        var i;
        for (i = 0; best < 0 && i < COL.length; i++) if (!taken[i] && !seen[i]) best = i;
        for (i = 0; best < 0 && i < COL.length; i++) if (!taken[i]) best = i;
        if (best >= 0) { taken[best] = 1; seen[best] = 1; }
        out[cloud.concept_id] = best;
      });
      clouds.forEach(function (cloud) {
        Object.keys(cloud.members).forEach(function (m) { owner[m] = out[cloud.concept_id]; });
      });
      return out;
    });
  }

  /* The stored windows shaped for Mesh, Block and Cites. A link is a bus hop between two organs.
     A gap window has no links and stays a gap. */
  /* "ok" only when every cloud can be opened. Anything else falls back to tokens, and the card says why. */
  function groupState(groups) {
    if (groups === undefined || groups === null) return "missing";
    if (!Array.isArray(groups.clouds) || !Array.isArray(groups.concepts)) return "broken";
    var known = {};
    var ok = groups.concepts.every(function (c) {
      if (!c || !c.id || !Array.isArray(c.channels) || !Array.isArray(c.organs)) return false;
      known[c.id] = 1;
      return true;
    }) && groups.clouds.every(function (cloud) {
      return cloud && cloud.id && Array.isArray(cloud.concepts) && cloud.concepts.every(function (id) { return known[id]; });
    });
    if (!ok) return "broken";
    return groups.clouds.length ? "ok" : "empty";
  }
  var FALLBACK = {
    missing: "This Hub does not send message clouds yet, so these are the token clouds.",
    broken: "The message clouds this Hub sent could not be read, so these are the token clouds.",
    empty: "No published message is stored, so these are the token clouds.",
  };

  function buildModel(body) {
    var rows = (body && body.windows) || [];
    var names = [];
    var index = {};
    var messages = 0;
    function id(name) {
      if (index[name] === undefined) { index[name] = names.length; names.push(name); }
      return index[name];
    }
    var frames = rows.map(function (row) {
      var frame = { gap: !row || !!row.gap, start: epoch(row && row.window_start), end: epoch(row && row.window_end), dirMap: {}, dir: [], map: {}, list: [], tot: 0 };
      if (frame.gap) return frame;
      messages += Number(row.rail_share && row.rail_share.message_count) || 0;
      (row.contacts || []).forEach(function (contact) {
        if (contact.rail !== "bus_hop" || !keepContact(contact)) return;
        if (contact.src_kind && contact.src_kind !== "organ") return;
        if (contact.dst_kind && contact.dst_kind !== "organ") return;
        var count = Number(contact.count) || 0;
        var src = normalize(contact.src);
        var dst = normalize(contact.dst);
        if (count <= 0 || !src || !dst || src === dst) return;
        var a = id(src);
        var b = id(dst);
        var key = a + ">" + b;
        var gap = contact.latency_mean_sec == null ? null : Number(contact.latency_mean_sec);
        var d = frame.dirMap[key];
        if (!d) { d = frame.dirMap[key] = { a: a, b: b, count: 0, gapSum: 0, gapN: 0 }; frame.dir.push(d); }
        d.count += count;
        if (gap != null && !isNaN(gap)) { d.gapSum += gap * count; d.gapN += count; }
        frame.tot += count;
        var pair = Math.min(a, b) + "|" + Math.max(a, b);
        if (frame.map[pair] === undefined) { frame.map[pair] = frame.list.length; frame.list.push({ a: Math.min(a, b), b: Math.max(a, b), count: 0, key: pair }); }
        frame.list[frame.map[pair]].count += count;
      });
      frame.dir.forEach(function (d) { d.gap = d.gapN ? d.gapSum / d.gapN : null; });
      return frame;
    });
    var N = names.length;
    var firstPair = {};
    var firstNode = [];
    var pairTotal = {};
    var lmax = 1;
    var amax = 1;
    frames.forEach(function (frame, fi) {
      frame.act = new Float64Array(N);
      frame.deg = new Uint16Array(N);
      frame.list.forEach(function (e) {
        frame.act[e.a] += e.count; frame.act[e.b] += e.count;
        frame.deg[e.a]++; frame.deg[e.b]++;
        if (e.count > lmax) lmax = e.count;
        if (firstPair[e.key] === undefined) firstPair[e.key] = fi;
        if (firstNode[e.a] === undefined) firstNode[e.a] = fi;
        if (firstNode[e.b] === undefined) firstNode[e.b] = fi;
        pairTotal[e.key] = (pairTotal[e.key] || 0) + e.count;
      });
      for (var i = 0; i < N; i++) if (frame.act[i] > amax) amax = frame.act[i];
    });
    /* Every link looks new in the first stored day, so that day is not counted. */
    var start0 = frames.length ? frames[0].start : null;
    var bornMin = frames.length;
    for (var f = 0; f < frames.length; f++) {
      if (start0 != null && frames[f].start != null && frames[f].start >= start0 + DAY) { bornMin = f; break; }
    }
    /* message clouds: one grouping for the whole record, with each window's own counts */
    var messageState = groupState(body && body.message_groups);
    var groups = messageState === "ok" ? body.message_groups : {};
    var conceptById = {};
    (groups.concepts || []).forEach(function (c) { conceptById[c.id] = c; });
    var publishers = [];
    var counts = rows.map(function (row, fi) {
      var of = {};
      var publish = {};
      publishers[fi] = {};
      if (!row || row.gap) return of;
      (row.contacts || []).forEach(function (contact) {
        if (contact.rail !== "bus_publish" || !keepContact(contact)) return;
        var n = Number(contact.count) || 0;
        of[contact.dst] = (of[contact.dst] || 0) + n;
        var by = publish[contact.dst] = publish[contact.dst] || {};
        var who = normalize(contact.src);
        by[who] = (by[who] || 0) + n;
      });
      Object.keys(publish).forEach(function (channel) {
        publishers[fi][channel] = Object.keys(publish[channel]).sort(function (a, b) { return publish[channel][b] - publish[channel][a]; });
      });
      return of;
    });
    function messageView(id, name, concepts, parents, of) {
      var members = {};
      var mass = 0;
      var organs = [];
      concepts.forEach(function (c) {
        (c.channels || []).forEach(function (channel) {
          if (!of[channel]) return;
          members[channel] = of[channel];
          mass += of[channel];
        });
        organs = organs.concat(c.organs || []);
      });
      return { concept_id: id, name: name, mass: mass, event: null, event_note: null, parent_ids: parents, members: members, organs: organs };
    }
    var messageClouds = counts.map(function (of) {
      return (groups.clouds || []).map(function (cloud) {
        return messageView(cloud.id, cloud.name, cloud.concepts.map(function (id) { return conceptById[id]; }), cloud.concepts, of);
      });
    });
    var messageConcepts = counts.map(function (of) {
      var views = {};
      (groups.concepts || []).forEach(function (c) { views[c.id] = messageView(c.id, c.name, [c], [], of); });
      return views;
    });
    var messageColors = {};
    var organCloud = {};
    (groups.clouds || []).forEach(function (cloud, at) {
      messageColors[cloud.id] = at < COL.length ? at : -1;
      cloud.concepts.forEach(function (id) { conceptById[id].organs.forEach(function (organ) { organCloud[organ] = at < COL.length ? at : -1; }); });
    });
    var colors = cloudColors(rows);
    var organColor = names.map(function (name) { return organCloud[name] === undefined ? -1 : organCloud[name]; });
    /* cites: an organ that used a stored experience. The dst is an experience kind, not an organ. */
    var cites = [];
    var citing = {};
    var kinds = {};
    rows.forEach(function (row, fi) {
      if (!row || row.gap) return;
      (row.contacts || []).forEach(function (contact) {
        if (contact.rail !== "cite" || !contact.src || !contact.dst) return;
        var at = (frames[fi].start + frames[fi].end) / 2;
        var age = contact.latency_mean_sec == null ? null : Number(contact.latency_mean_sec);
        citing[contact.src] = 1;
        kinds[contact.dst] = 1;
        cites.push({ frame: fi, src: contact.src, dst: contact.dst, count: Number(contact.count) || 0, age: age, at: at, from: at - (age || 0) });
      });
    });
    var ring = Object.keys(citing).sort().map(function (n) { return { name: n, kind: false }; })
      .concat(Object.keys(kinds).sort().map(function (n) { return { name: n, kind: true }; }));
    var ringIndex = {};
    ring.forEach(function (r, i) { ringIndex[(r.kind ? "k:" : "o:") + r.name] = i; });
    cites.forEach(function (c) { c.i = ringIndex["o:" + c.src]; c.j = ringIndex["k:" + c.dst]; });
    return {
      rows: rows, frames: frames, names: names, index: index, N: N, F: frames.length, messages: messages,
      firstPair: firstPair, firstNode: firstNode, pairTotal: pairTotal, lmax: Math.log1p(lmax), amax: Math.log1p(amax),
      bornMin: bornMin, colors: colors, organColor: organColor, publishers: publishers,
      messageState: messageState, messageClouds: messageClouds, messageConcepts: messageConcepts, messageColors: messageColors, organConcept: organConceptOf(groups), cites: cites, ring: ring,
      t0: frames.length ? frames[0].start : null, t1: frames.length ? frames[frames.length - 1].end : null,
    };
  }

  function organConceptOf(groups) {
    var of = {};
    (groups.concepts || []).forEach(function (c) { (c.organs || []).forEach(function (organ) { of[organ] = c.id; }); });
    return of;
  }

  function channelText(name) { return String(name).replace(/^orion:/, ""); }

  /* Links first seen in the day that ends at this window. */
  function newLinks(model, frame) {
    var now = model.frames[frame];
    if (!now || now.end == null) return [];
    return Object.keys(model.firstPair).filter(function (key) {
      var f = model.firstPair[key];
      return f >= model.bornMin && f <= frame && model.frames[f].start >= now.end - DAY;
    });
  }

  function installCss(doc) {
    var document = doc || root.document;
    if (!document || document.getElementById("mind-atlas-css")) return null;
    var style = document.createElement("style");
    style.id = "mind-atlas-css";
    style.textContent = ATLAS_CSS;
    var parent = document.head || document.documentElement;
    if (!parent || !parent.appendChild) return null;
    parent.appendChild(style);
    return style;
  }

  var api = {
    isDoor: isDoor,
    normalize: normalize,
    lensWeight: lensWeight,
    displayName: displayName,
    notLookedLine: notLookedLine,
    partialDetail: partialDetail,
    gpuLensNote: gpuLensNote,
    STORED_RAILS: STORED_RAILS,
    NOT_LOOKED: NOT_LOOKED,
    UNNAMED: UNNAMED,
    keepContact: keepContact,
    memberShares: memberShares,
    cloudMassUnit: cloudMassUnit,
    stepCaption: stepCaption,
    conceptView: conceptView,
    darkRails: darkRails,
    measureLine: measureLine,
    modelWorkLine: modelWorkLine,
    attachedNothing: attachedNothing,
    reduceVoyage: reduceVoyage,
    ORDER_NOTE: ORDER_NOTE,
    CITE_AGE: CITE_AGE,
    CITE_GAP: CITE_GAP,
    NEAR: NEAR,
    familyTree: true,
    mount: mount,
    LOADING: LOADING,
    gapSentence: gapSentence,
    newestIndex: newestIndex,
    installCss: installCss,
    buildModel: buildModel,
    cloudColors: cloudColors,
    newLinks: newLinks,
    spanText: spanText,
  };

  function ensureCss() {
    installCss(root.document);
  }

  function mount(container, options) {
    if (!container || container.dataset.atlasMounted) return;
    container.dataset.atlasMounted = "1";
    ensureCss();
    options = options || {};
    var fixture = options.fixture || root.MIND_ATLAS_FIXTURE || null;
    var grain = "6h";
    var lens = null;
    var basis = "messages";
    var mode = "clouds";
    var frame = 0;
    var body = null;
    var model = buildModel(null);
    var voyage = reduceVoyage(null, { type: "home" });
    var organBody = null;
    var tractBody = null;
    var dossier = null;
    var ringPick = -1;
    var hits = [];
    var placed = [];
    var phase = "idle";
    var requestId = 0;
    var loadError = null;
    var inflight = null;
    var reduceMotion = !!(root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches);
    var show = { labels: true, born: true, islands: false, paths: false };
    var hidden = {};
    var CAMS = {
      clouds: { yaw: 0.6, pitch: 0.3, dist: 800 },
      mesh: { yaw: 0.6, pitch: 0.32, dist: 1080 },
      block: { yaw: 0.5, pitch: 0.24, dist: 1400 },
      cites: { yaw: 0.4, pitch: 0.3, dist: 1080 },
    };
    var cam = { yaw: 0.6, pitch: 0.3, dist: 900, goal: 900, tx: 0, ty: 0, tz: 0, auto: true };
    var camLook = { x: 0, y: 0, z: 0 };
    var goalKey = "";
    var clock = 0;
    var lastFrame = 0;
    var hoverHit = null;
    var pointer = null;
    var suppressClick = false;
    var playing = false;
    var playAt = 0;
    var stageW = 320;
    var stageH = 240;
    var fov = 600;
    var onScreen = true;
    var DOTS = 5200;
    var HB = 640;

    container.innerHTML = ""
      + '<div class="mind-atlas">'
      + '  <div class="mind-atlas-head">'
      + '    <h1>Orion Mind Atlas</h1><div class="mind-atlas-sub" data-sub="1"></div>'
      + '    <button type="button" data-view="clouds">Clouds</button>'
      + '    <button type="button" data-view="mesh">Mesh</button>'
      + '    <button type="button" data-view="block">Block</button>'
      + '    <button type="button" data-view="cites">Cites</button>'
      + '  </div>'
      + '  <div class="mind-atlas-tools">'
      + '    <span class="mind-atlas-tools-label">Show</span>'
      + '    <button type="button" data-show="labels" aria-pressed="true">Names</button>'
      + '    <button type="button" data-show="born" aria-pressed="true">New links</button>'
      + '    <button type="button" data-show="islands" aria-pressed="false">Lonely islands</button>'
      + '    <button type="button" data-show="paths" aria-pressed="false">Play real paths</button>'
      + '    <span class="mind-atlas-spacer"></span>'
      + '    <span class="mind-atlas-tools-label" data-only="clouds">Clouds by</span>'
      + '    <button type="button" data-only="clouds" data-basis="messages">Messages</button>'
      + '    <button type="button" data-only="clouds" data-basis="tokens">Tokens</button>'
      + '    <label class="mind-atlas-tools-label" data-only="links">Timeline <select data-lens="1">'
      + '<option value="messages">Messages</option><option value="tokens">Tokens</option><option value="gpu">GPU seconds</option></select></label>'
      + '    <button type="button" data-grain="1h" aria-pressed="false">1 hour zoom</button>'
      + '    <button type="button" data-full="1" aria-pressed="false">Full screen</button>'
      + "  </div>"
      + '  <div class="mind-atlas-main">'
      + '    <div class="mind-atlas-stage">'
      + '      <canvas data-canvas="1" aria-label="Map of Orion. The panel lists the same data as text."></canvas>'
      + '      <div class="mind-atlas-tip" data-tip="1"></div>'
      + '      <div class="mind-atlas-zoom">'
      + '        <button type="button" data-zoom="in" aria-label="Zoom in">+</button>'
      + '        <button type="button" data-zoom="out" aria-label="Zoom out">&minus;</button>'
      + '        <button type="button" data-zoom="home" aria-label="Reset view">&#8962;</button>'
      + "      </div>"
      + '      <div class="mind-atlas-hint" data-hint="1"></div>'
      + "    </div>"
      + '    <aside class="mind-atlas-panel" data-panel="1"></aside>'
      + "  </div>"
      + '  <div class="mind-atlas-footer">'
      + '    <canvas data-spark="1" class="mind-atlas-spark" aria-hidden="true"></canvas>'
      + '    <div class="mind-atlas-time">'
      + '      <button type="button" data-play="1">&#9654; Play</button>'
      + '      <span class="mind-atlas-when" data-when="1"></span>'
      + '      <input data-slider="1" type="range" min="0" max="0" value="0" step="1" aria-label="Time window">'
      + "    </div>"
      + '    <p class="mind-atlas-foot" data-foot="1"></p>'
      + "  </div>"
      + "</div>";

    var canvas = container.querySelector("[data-canvas]");
    var panel = container.querySelector("[data-panel]");
    var spark = container.querySelector("[data-spark]");
    var slider = container.querySelector("[data-slider]");
    var foot = container.querySelector("[data-foot]");
    var whenEl = container.querySelector("[data-when]");
    var tip = container.querySelector("[data-tip]");
    var ctx = canvas.getContext("2d");
    var sctx = spark.getContext("2d");

    function windows() { return (body && body.windows) || []; }
    function current() { return windows()[frame] || null; }
    function timelineLens() { return mode === "clouds" ? (grouped() ? "messages" : "tokens") : mode === "cites" ? "cites" : lens || "messages"; }

    /* ---------- the two kinds of cloud: message groups and stored token groups ---------- */
    function grouped() { return basis === "messages" && model.messageState === "ok"; }
    function fallbackLine() { return mode === "clouds" && windows().length && model.messageState !== "ok" ? FALLBACK[model.messageState] || "" : ""; }
    function unitWord() { return grouped() ? "messages" : cloudMassUnit(); }
    function cloudsAt(f) {
      var row = windows()[f];
      if (!row || row.gap) return [];
      if (!grouped()) return cloudRows(row);
      return model.messageClouds[f].slice().sort(function (a, b) { return b.mass - a.mass; });
    }
    function conceptsOf(cloud) {
      if (!grouped()) return conceptRowsIn(current(), cloud);
      return cloud.parent_ids.map(function (id) { return model.messageConcepts[frame][id]; }).sort(function (a, b) { return b.mass - a.mass; });
    }
    function colorOf(f, id) {
      var c = grouped() ? model.messageColors[id] : (model.colors[f] || {})[id];
      return c === undefined ? -1 : c;
    }
    function sendersOf(channel) { return (model.publishers[frame] || {})[channel] || []; }
    /* what the same cloud is called in another window: its id, or the colour a token cloud keeps */
    function keyOf(f, id) { return grouped() || colorOf(f, id) < 0 ? id : "color:" + colorOf(f, id); }
    function viewOf(id) {
      if (grouped()) {
        var cloud = (model.messageClouds[frame] || []).filter(function (c) { return c.concept_id === id; })[0];
        return cloud || (model.messageConcepts[frame] || {})[id] || null;
      }
      var found = null;
      ((current() && current().concepts) || []).forEach(function (c) { if (!found && c.concept_id === id) found = c; });
      return found ? conceptView(found) : null;
    }

    /* ---------- loading ---------- */
    function apply(next, keepPlace) {
      /* ids, ring places and organ numbers belong to one read. None of them survives a new one. */
      voyage = reduceVoyage(null, { type: "home" });
      ringPick = -1;
      hidden = {};
      hoverHit = null;
      paths = noPaths("");
      var kept = null;
      var currentRow = windows()[frame];
      if (keepPlace && currentRow && currentRow.window_start) kept = currentRow.window_start;
      body = next;
      var list = windows();
      var found = -1;
      if (kept) {
        list.forEach(function (row, index) {
          if (found < 0 && row && row.window_start === kept) found = index;
        });
      }
      frame = found >= 0 ? found : newestIndex(list);
      slider.max = String(Math.max(0, list.length - 1));
      slider.value = String(frame);
      model = buildModel(body);
      layoutMesh();
      dots.reset();
      settleClouds();
      paint();
    }

    function refresh(keepPlace) {
      if (fixture) {
        phase = "ready";
        loadError = null;
        apply(fixture.windowsBody, false);
        return Promise.resolve(body);
      }
      var mine = ++requestId;
      if (inflight) inflight.abort();
      var controller = typeof AbortController === "function" ? new AbortController() : null;
      inflight = controller;
      var timer = root.setTimeout(function () {
        if (mine !== requestId || phase !== "loading") return;
        if (controller) controller.abort();
        phase = "error";
        loadError = "The hours did not load.";
        paint();
      }, 60000);
      phase = "loading";
      loadError = null;
      paint();
      var query = "/api/mind-atlas/windows?grain=" + encodeURIComponent(grain) + "&lens=tokens";
      var opts = controller ? { signal: controller.signal } : {};
      function finish(value) {
        root.clearTimeout(timer);
        return value;
      }
      var fetchFn = root.fetch || fetch;
      return fetchFn(query, opts).then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      }).then(function (payload) {
        if (mine !== requestId) return finish(null);
        phase = "ready";
        loadError = null;
        apply(payload, !!keepPlace);
        return finish(body);
      }).catch(function () {
        if (mine !== requestId) return finish(null);
        phase = "error";
        loadError = "The hours did not load.";
        paint();
        return finish(null);
      });
    }

    /* the grain of the rows on screen, which is not the one asked for while a read is open or after it fails */
    function shownGrain() { return (body && body.grain) || grain; }

    function windowQuery() {
      var row = current();
      var query = "?grain=" + encodeURIComponent(shownGrain()) + "&lens=messages";
      if (row && row.window_start) query += "&from=" + encodeURIComponent(row.window_start);
      if (row && row.window_end) query += "&to=" + encodeURIComponent(row.window_end);
      return query;
    }

    function getJson(url) {
      var fetchFn = root.fetch || fetch;
      return fetchFn(url).then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      });
    }

    var organRead = 0;
    function loadOrgan(name) {
      var mine = ++organRead;
      if (fixture && fixture.organs && fixture.organs[name]) {
        organBody = fixture.organs[name];
        paint();
        return Promise.resolve(organBody);
      }
      return getJson("/api/mind-atlas/organ/" + encodeURI(name) + windowQuery()).then(function (payload) {
        if (voyage.organ !== name || mine !== organRead) return;
        organBody = payload;
        paint();
      }).catch(function () {
        if (voyage.organ !== name || mine !== organRead) return;
        organBody = { error: "This organ did not open." };
        paint();
      });
    }

    function loadTract(id) {
      if (fixture && fixture.tracts && fixture.tracts[id]) {
        tractBody = fixture.tracts[id];
        paint();
        return Promise.resolve(tractBody);
      }
      return getJson("/api/mind-atlas/tract/" + encodeURIComponent(id)).then(function (payload) {
        if (voyage.correlationId !== id) return;
        tractBody = payload;
        paint();
      }).catch(function () {
        if (voyage.correlationId !== id) return;
        tractBody = { error: "This tract did not open." };
        paint();
      });
    }

    function loadRow(ref) {
      if (fixture && fixture.explain && fixture.explain[ref]) {
        dossier = fixture.explain[ref];
        paint();
        return Promise.resolve(dossier);
      }
      return getJson("/api/inner-sky/explain?ref=" + encodeURIComponent(ref)).then(function (payload) {
        if (voyage.ref !== ref) return;
        dossier = payload;
        paint();
      }).catch(function () {
        if (voyage.ref !== ref) return;
        dossier = { title: "This source row did not open." };
        paint();
      });
    }

    /* ---------- real paths, played over the mesh ---------- */
    function noPaths(key) {
      return { key: key, list: [], at: 0, u: 0, hold: 0, step: -1, organs: [], steps: [], loading: false, note: "", read: {}, failed: 0 };
    }
    var paths = noPaths("");
    function pathKey() { return current() ? shownGrain() + "|" + current().window_start : ""; }

    /* called by every paint: the path on screen is always from the window on screen */
    function followPaths() {
      if (!show.paths || mode !== "mesh" || playing || paths.key === pathKey()) return;
      var row = current();
      var fr = model.frames[frame];
      paths = noPaths(pathKey());
      if (!row || row.gap || !fr || !model.N || !fr.tot) { paths.note = "No path in this window."; return; }
      var busiest = 0;
      for (var i = 1; i < model.N; i++) if (fr.act[i] > fr.act[busiest]) busiest = i;
      var mine = paths;
      paths.loading = true;
      getJson("/api/mind-atlas/organ/" + encodeURI(model.names[busiest]) + windowQuery()).then(function (payload) {
        if (mine !== paths) return;
        paths.list = (payload.tracts || []).slice().sort(function (p, q) { return (q.organ_count || 0) - (p.organ_count || 0); }).slice(0, 8);
        paths.loading = false;
        paths.note = paths.list.length ? "Paths through " + model.names[busiest] + ", the busiest organ in this window." : "No path in this window.";
        if (paths.list.length) playPath(0);
        else paint();
      }).catch(function () {
        if (mine !== paths) return;
        paths.loading = false;
        paths.note = "The paths did not load.";
        paint();
      });
    }

    function playPath(at) {
      var mine = paths;
      var id = paths.list[at].correlation_id;
      paths.at = at;
      paths.u = 0;
      paths.hold = 0;
      paths.step = -1;
      function use(found) {
        paths.organs = found.organs;
        paths.steps = found.steps;
        paths.loading = false;
        paint();
      }
      if (paths.read[id]) { use(paths.read[id]); return; }
      paths.organs = [];
      paths.steps = [];
      paths.loading = true;
      getJson("/api/mind-atlas/tract/" + encodeURIComponent(id)).then(function (payload) {
        if (mine !== paths) return;
        var found = { organs: [], steps: [] };
        (payload.segments || []).forEach(function (segment) {
          (segment.steps || []).forEach(function (step) {
            if (!step || step.door || !step.node || !step.organ || isDoor(step.organ)) return;
            var i = model.index[normalize(step.organ)];
            if (i === undefined) return;
            found.organs.push(i);
            found.steps.push(stepCaption(step));
          });
        });
        paths.read[id] = found;
        use(found);
      }).catch(function () {
        if (mine !== paths) return;
        paths.failed += 1;
        paths.read[id] = { organs: [], steps: [], error: true };
        use(paths.read[id]);
      });
    }

    function stepPath(dt) {
      if (paths.key !== pathKey() || paths.loading || !paths.list.length || paths.failed >= paths.list.length) return;
      if (paths.organs.length < 2 || paths.u >= paths.organs.length - 1) {
        paths.hold += dt;
        if (paths.hold > 1.4) playPath((paths.at + 1) % paths.list.length);
        return;
      }
      paths.u = Math.min(paths.organs.length - 1, paths.u + dt * 1.7);
      var step = Math.floor(paths.u);
      if (step === paths.step) return;
      paths.step = step;
      var list = panel.querySelector("[data-steps]");
      if (!list) return;
      for (var i = 0; i < list.children.length; i++) list.children[i].className = i === step ? "on" : "";
    }

    /* ---------- camera ---------- */
    var TC = 1, TS = 0, PC = 1, PS = 0;
    function aim() {
      TC = Math.cos(cam.yaw); TS = Math.sin(cam.yaw);
      PC = Math.cos(cam.pitch); PS = Math.sin(cam.pitch);
    }
    function project(x, y, z) {
      x -= cam.tx; y -= cam.ty; z -= cam.tz;
      var x1 = x * TC - z * TS;
      var z1 = x * TS + z * TC;
      var y1 = y * PC - z1 * PS;
      var d = cam.dist + y * PS + z1 * PC;
      if (d < 40) return null;
      var s = fov / d;
      return { x: stageW / 2 + x1 * s, y: stageH / 2 - y1 * s, s: s, d: d };
    }
    function fit() {
      var full = container.classList.contains("mind-atlas-full");
      var width = full ? (root.innerWidth || container.clientWidth || 0) : (container.clientWidth || 0);
      container.classList.toggle("mind-atlas-narrow", width > 0 && width < 900);
    }
    function size(el, h) {
      var rect = el.getBoundingClientRect();
      var w = Math.max(40, rect.width || container.clientWidth || 320);
      var tall = h || Math.max(80, rect.height || 240);
      var dpr = Math.min(2, root.devicePixelRatio || 1);
      var pw = Math.round(w * dpr);
      var ph = Math.round(tall * dpr);
      if (el.width !== pw) el.width = pw;
      if (el.height !== ph) el.height = ph;
      return { w: w, h: tall, dpr: dpr };
    }
    function syncGoal() {
      var key = mode + "|" + voyage.stage + "|" + (voyage.cloudId || "") + "|" + (voyage.conceptId || "") + "|" + (voyage.organ || "");
      if (key === goalKey) return;
      var changed = goalKey.split("|")[0] !== mode;
      goalKey = key;
      if (changed) {
        cam.yaw = CAMS[mode].yaw;
        cam.pitch = CAMS[mode].pitch;
        cam.auto = true;
      }
      cam.goal = CAMS[mode].dist;
      if (mode === "clouds") {
        if (voyage.conceptId) cam.goal = 330;
        else if (voyage.cloudId) cam.goal = 560;
      } else if (mode === "mesh" && voyage.organ) cam.goal = 560;
      if (changed) cam.dist = cam.goal;
    }

    /* ---------- labels ---------- */
    function label(x, y, text, strong, big) {
      if (!big) return putLabel(x, y, text, strong, big);
      var tries = [0, 18, -18, 36, -36];
      for (var i = 0; i < tries.length; i++) if (putLabel(x, y + tries[i], text, strong, big)) return true;
      return false;
    }
    function putLabel(x, y, text, strong, big) {
      var px = big ? (stageW < 700 ? 12.5 : 13.5) : 11.5;
      ctx.font = (strong ? "600 " : "") + px + "px system-ui,-apple-system,'Segoe UI',sans-serif";
      var w = (ctx.measureText(text) || {}).width || text.length * 6;
      var lx = x + 9;
      var ly = y - 7;
      if (lx + w > stageW - 4) lx = x - 9 - w;
      if (lx < 4) lx = 4;
      var lh = big ? 19 : 14;
      for (var i = 0; i < placed.length; i++) {
        var p = placed[i];
        if (lx < p[0] + p[2] + 3 && lx + w + 3 > p[0] && ly < p[1] + lh && ly + lh > p[1]) return false;
      }
      placed.push([lx, ly, w]);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(25,25,25,0.85)";
      ctx.strokeText(text, lx, y + 4);
      ctx.fillStyle = strong ? "#efefef" : "#c4c4c4";
      ctx.fillText(text, lx, y + 4);
      return true;
    }
    function segment(a, b) {
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    function disc(p, r) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, 6.2832);
    }
    function colorAt(i) { return i >= 0 && i < COL.length ? COL[i] : GRAY; }

    /* ---------- clouds: every dot is a share of stored tokens ---------- */
    var place = { clouds: [], concepts: [], members: {}, flows: {}, total: 0, all: 0, off: 0 };

    function homeOf(name) {
      var h = hash(name);
      var y = ((h & 1023) / 1023) * 2 - 1;
      var th = ((h >>> 10) & 4095) / 4095 * 6.2832;
      var r = Math.sqrt(Math.max(0, 1 - y * y));
      return { x: Math.cos(th) * r, y: y * 0.7, z: Math.sin(th) * r };
    }

    /* a step that shares no factor with n, so the heavy clouds do not all land at the top */
    function spread(n) {
      function gcd(a, b) { return b ? gcd(b, a % b) : a; }
      var k = Math.max(1, Math.round(n * 0.45));
      while (gcd(k, n) !== 1) k++;
      return k;
    }

    function placeClouds() {
      var row = current();
      place = { clouds: [], concepts: [], members: {}, flows: {}, total: 0, all: 0, off: 0 };
      if (!row || row.gap) return;
      var list = cloudsAt(frame);
      list.forEach(function (cloud) {
        var key = keyOf(frame, cloud.concept_id);
        var off = !!hidden[key];
        var at = { x: 0, y: 0, z: 0 };
        if (grouped()) at = fibPoint(Number(cloud.concept_id.split(":")[1]) * spread(list.length) % list.length, list.length, 1);
        else memberShares(cloud.members).forEach(function (part) {
          var h = homeOf(part.name);
          var w = part.share == null ? 1 : part.share;
          at.x += h.x * w; at.y += h.y * w; at.z += h.z * w;
        });
        var len = Math.sqrt(at.x * at.x + at.y * at.y + at.z * at.z) || 1;
        var entry = { id: cloud.concept_id, view: cloud, key: key, color: colorOf(frame, cloud.concept_id), hidden: off, mass: cloud.mass, x: at.x / len * 240, y: at.y / len * 170, z: at.z / len * 240 };
        place.clouds.push(entry);
        place.all += cloud.mass;
        if (off) place.off += 1;
        else place.total += cloud.mass;
      });
      place.clouds.forEach(function (cloud) {
        cloud.share = !cloud.hidden && place.total > 0 ? cloud.mass / place.total : null;
        cloud.r = 26 + 120 * Math.sqrt(cloud.share || 0);
      });
      for (var pass = 0; pass < 60; pass++) {
        for (var i = 0; i < place.clouds.length; i++) for (var j = 0; j < i; j++) {
          var a = place.clouds[i];
          var b = place.clouds[j];
          var dx = a.x - b.x || 0.01;
          var dy = a.y - b.y;
          var dz = a.z - b.z;
          var d = Math.sqrt(dx * dx + dy * dy + dz * dz);
          var want = a.r + b.r + (place.clouds.length > 5 ? 14 : 50);
          if (d >= want) continue;
          var push = (want - d) / d * 0.5;
          a.x += dx * push; a.y += dy * push; a.z += dz * push;
          b.x -= dx * push; b.y -= dy * push; b.z -= dz * push;
        }
      }
      if (place.clouds.length === 1) { place.clouds[0].x = 0; place.clouds[0].y = 0; place.clouds[0].z = 0; }
      place.clouds.forEach(function (cloud) {
        var open = voyage.cloudId === cloud.id ? 1.6 : 1;
        var inner = conceptsOf(cloud.view);
        inner.forEach(function (concept, ci) {
          var off = fibPoint(ci, inner.length, (26 + 22 * Math.sqrt(inner.length)) * open);
          var entry = { id: concept.concept_id, view: concept, cloud: cloud, mass: concept.mass, x: cloud.x + off.x, y: cloud.y + off.y, z: cloud.z + off.z };
          place.concepts.push(entry);
          var parts = memberShares(concept.members).sort(function (p, q) { return (q.share || 0) - (p.share || 0) || (p.name < q.name ? -1 : 1); });
          var grow = voyage.conceptId === concept.concept_id ? 2 : open;
          parts.forEach(function (part, mi) {
            var o = fibPoint(mi, parts.length, (10 + 9 * Math.sqrt(parts.length)) * grow);
            place.members[part.name] = { name: part.name, cloud: cloud, concept: entry, share: part.share, mass: part.share == null ? 0 : concept.mass * part.share, x: entry.x + o.x, y: entry.y + o.y, z: entry.z + o.z, n: 0 };
          });
        });
      });
      /* the name sits on the dots: the centre of mass, not the centre of the layout */
      place.clouds.concat(place.concepts).forEach(function (entry) {
        var sum = 0;
        var at = { x: 0, y: 0, z: 0 };
        Object.keys(place.members).forEach(function (name) {
          var m = place.members[name];
          if ((m.cloud !== entry && m.concept !== entry) || !(m.mass > 0)) return;
          sum += m.mass;
          at.x += m.x * m.mass; at.y += m.y * m.mass; at.z += m.z * m.mass;
        });
        entry.at = sum > 0 ? { x: at.x / sum, y: at.y / sum, z: at.z / sum } : { x: entry.x, y: entry.y, z: entry.z };
      });
      if (grouped()) placeFlows();
      place.clouds.forEach(function (cloud) {
        if (voyage.cloudId === cloud.id && !voyage.conceptId) { camLook = { x: cloud.x, y: cloud.y, z: cloud.z }; }
      });
      place.concepts.forEach(function (concept) {
        if (voyage.conceptId === concept.id) camLook = { x: concept.x, y: concept.y, z: concept.z };
      });
      if (!voyage.cloudId && !voyage.conceptId) camLook = { x: 0, y: 0, z: 0 };
    }

    /* dots that travel: hops between two organs, at the same messages-per-dot as the clouds */
    function placeFlows() {
      var fr = model.frames[frame];
      var at = {};
      if (!fr || fr.gap) return;
      place.concepts.forEach(function (concept) {
        var organs = concept.view.organs || [];
        organs.forEach(function (organ, i) {
          var off = fibPoint(i, organs.length, 8 + 5 * Math.sqrt(organs.length));
          at[organ] = { x: concept.x + off.x, y: concept.y + off.y, z: concept.z + off.z, concept: concept };
        });
      });
      fr.dir.forEach(function (d) {
        var a = at[model.names[d.a]];
        var b = at[model.names[d.b]];
        if (!a || !b || a.concept.cloud.hidden || b.concept.cloud.hidden) return;
        place.flows["flow:" + d.a + ">" + d.b] = { from: a, to: b, cloud: a.concept.cloud, concept: a.concept, mass: d.count, lap: 0.9 + 0.9 * Math.log(1 + (d.gap || 0) * 1000) / 2.3026 };
      });
    }

    var dots = (function () {
      var key = null, X = null, Y = null, Z = null, A = null, phaseOf = null, speed = null, rho = null, fresh = null, lap = null, unit = 1;
      function spot(k) { return k == null ? null : place.members[k] || place.flows[k] || null; }
      function build() {
        if (X) return;
        key = new Array(DOTS);
        X = new Float32Array(DOTS); Y = new Float32Array(DOTS); Z = new Float32Array(DOTS);
        A = new Float32Array(DOTS * 6); phaseOf = new Float32Array(DOTS); speed = new Float32Array(DOTS); rho = new Float32Array(DOTS);
        fresh = new Uint8Array(DOTS); lap = new Float32Array(DOTS);
        var seed = 20261215;
        function rn() { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; }
        function unitVec() {
          var y = rn() * 2 - 1;
          var t = rn() * 6.2832;
          var r = Math.sqrt(Math.max(0, 1 - y * y));
          return [Math.cos(t) * r, y, Math.sin(t) * r];
        }
        for (var p = 0; p < DOTS; p++) {
          var u = unitVec();
          var w = unitVec();
          var v = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
          var len = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) || 1;
          A.set([u[0], u[1], u[2], v[0] / len, v[1] / len, v[2] / len], p * 6);
          phaseOf[p] = rn() * 6.2832;
          speed[p] = (0.25 + 0.6 * rn()) * (rn() < 0.5 ? -1 : 1);
          rho[p] = Math.min(1.7, Math.sqrt(-2 * Math.log(rn() + 1e-6)) * 0.55);
        }
      }
      return {
        reset: function () {
          build();
          var max = 0;
          windows().forEach(function (row, f) {
            var sum = 0;
            cloudsAt(f).forEach(function (cloud) { sum += cloud.mass; });
            if (sum > max) max = sum;
          });
          unit = max > 0 ? max / (DOTS * 0.88) : 0;
        },
        unit: function () { return unit; },
        share: function () {
          build();
          var want = {};
          var total = 0;
          var names = Object.keys(place.members);
          names.forEach(function (name) {
            var m = place.members[name];
            m.n = !m.cloud.hidden && m.mass > 0 && unit > 0 ? Math.max(1, Math.round(m.mass / unit)) : 0;
            total += m.n;
          });
          Object.keys(place.flows).forEach(function (name) {
            place.flows[name].n = unit > 0 ? Math.round(place.flows[name].mass / unit) : 0;
            total += place.flows[name].n;
            names.push(name);
          });
          names.forEach(function (name) {
            var m = spot(name);
            if (total > DOTS && m.n > 1) m.n = Math.max(1, Math.floor(m.n * DOTS / total));
            want[name] = m.n;
          });
          var have = {};
          var free = [];
          var p;
          for (p = 0; p < DOTS; p++) {
            var k = key[p];
            if (k != null && (have[k] || 0) < (want[k] || 0)) have[k] = (have[k] || 0) + 1;
            else { if (k == null) fresh[p] = 1; key[p] = null; free.push(p); }
          }
          var f = 0;
          names.forEach(function (name) {
            while ((have[name] || 0) < want[name] && f < free.length) {
              p = free[f++];
              key[p] = name;
              have[name] = (have[name] || 0) + 1;
            }
          });
          for (; f < free.length; f++) fresh[free[f]] = 1;
        },
        step: function (t, jump) {
          if (!X) return;
          var pace = reduceMotion ? 0 : 1;
          for (var p = 0; p < DOTS; p++) {
            var m = spot(key[p]);
            if (!m) continue;
            var i = p * 6;
            if (m.from) {
              var u = (t * pace / m.lap + phaseOf[p]) % 1;
              var arc = Math.sin(u * 3.14159) * 14;
              var fx = m.from.x + (m.to.x - m.from.x) * u + A[i] * arc;
              var fy = m.from.y + (m.to.y - m.from.y) * u + A[i + 1] * arc;
              var fz = m.from.z + (m.to.z - m.from.z) * u + A[i + 2] * arc;
              if (fresh[p] || u < lap[p]) { X[p] = fx; Y[p] = fy; Z[p] = fz; fresh[p] = 0; }
              else { X[p] += (fx - X[p]) * 0.3; Y[p] += (fy - Y[p]) * 0.3; Z[p] += (fz - Z[p]) * 0.3; }
              lap[p] = u;
              continue;
            }
            var r = (3.5 + 1.55 * Math.sqrt(m.n)) * rho[p];
            var th = phaseOf[p] + t * speed[p] * pace;
            var cs = Math.cos(th) * r;
            var sn = Math.sin(th) * r;
            var tx = m.x + cs * A[i] + sn * A[i + 3];
            var ty = m.y + cs * A[i + 1] + sn * A[i + 4];
            var tz = m.z + cs * A[i + 2] + sn * A[i + 5];
            if (fresh[p] || jump) { X[p] = tx; Y[p] = ty; Z[p] = tz; fresh[p] = 0; }
            else { X[p] += (tx - X[p]) * 0.1; Y[p] += (ty - Y[p]) * 0.1; Z[p] += (tz - Z[p]) * 0.1; }
          }
        },
        draw: function () {
          if (!X) return;
          ctx.globalCompositeOperation = "lighter";
          for (var c = -1; c < COL.length; c++) for (var dim = 0; dim < 2; dim++) {
            ctx.fillStyle = rgba(colorAt(c), dim ? 0.08 : 0.62);
            for (var p = 0; p < DOTS; p++) {
              var m = spot(key[p]);
              if (!m || m.cloud.color !== c) continue;
              var far = (voyage.cloudId && m.cloud.id !== voyage.cloudId) || (voyage.conceptId && m.concept.id !== voyage.conceptId) ? 1 : 0;
              if (far !== dim) continue;
              var q = project(X[p], Y[p], Z[p]);
              if (!q) continue;
              var sz = Math.max(1.2, Math.min(3.6, 2 * q.s));
              ctx.fillRect(q.x - sz / 2, q.y - sz / 2, sz, sz);
            }
          }
          ctx.globalCompositeOperation = "source-over";
        },
      };
    })();

    function settleClouds() {
      placeClouds();
      dots.share();
      dots.step(clock, false);
    }

    function drawClouds() {
      dots.draw();
      hits = [];
      var inside = !!voyage.cloudId;
      place.clouds.forEach(function (cloud) {
        var p = project(cloud.at.x, cloud.at.y, cloud.at.z);
        if (!p) return;
        var r = Math.max(13, cloud.r * 0.75 * p.s);
        if (inside && cloud.id === voyage.cloudId) return;
        if (grouped() && !(cloud.mass > 0)) return;
        hits.push({ x: p.x, y: p.y, r: r, type: "cloud", id: cloud.id });
        var hot = hoverHit && hoverHit.type === "cloud" && hoverHit.id === cloud.id;
        if (hot) { disc(p, r); ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,0.5)"; ctx.stroke(); }
        var text = displayName(cloud.view);
        if (cloud.hidden) text += "  (hidden)";
        else if (!inside && cloud.share != null) text += "  " + pct(cloud.share);
        if (!inside || hot || show.labels) label(p.x - 9, p.y, text, !inside || hot, !inside);
      });
      if (inside) {
        var mine = place.concepts.filter(function (c) { return c.cloud.id === voyage.cloudId; });
        if (!voyage.conceptId) mine.forEach(function (concept) {
          var p = project(concept.at.x, concept.at.y, concept.at.z);
          if (!p) return;
          if (mine.length > 1) hits.push({ x: p.x, y: p.y, r: 26 * p.s + 10, type: "concept", id: concept.id });
          label(p.x - 9, p.y, displayName(concept.view) + (concept.mass > 0 && concept.cloud.mass > 0 ? "  " + pct(concept.mass / concept.cloud.mass) : ""), true, false);
        });
        Object.keys(place.members).sort(function (a, b) { return place.members[b].mass - place.members[a].mass; }).forEach(function (name) {
          var m = place.members[name];
          if (m.cloud.id !== voyage.cloudId) return;
          if (voyage.conceptId ? m.concept.id !== voyage.conceptId : mine.length > 1) return;
          var p = project(m.x, m.y, m.z);
          if (!p) return;
          var kind = grouped() ? "channel" : "organ";
          hits.push({ x: p.x, y: p.y, r: 12, type: kind, id: name });
          if (show.labels) label(p.x, p.y, grouped() ? channelText(name) : name, hoverHit && hoverHit.type === kind && hoverHit.id === name, false);
        });
      }
    }

    /* ---------- mesh: organs and the hops between them ---------- */
    var sim = { x: [], y: [], z: [], vx: [], vy: [], vz: [], bx: [], bz: [], edges: [], rb: 1 };

    function layoutMesh() {
      var N = model.N;
      var seed = 3290;
      function rnd() { seed |= 0; seed = seed + 0x6D2B79F5 | 0; var t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
      sim = { x: new Float64Array(N), y: new Float64Array(N), z: new Float64Array(N), vx: new Float64Array(N), vy: new Float64Array(N), vz: new Float64Array(N), bx: [], bz: [], edges: [], rb: 1 };
      var deg = new Uint16Array(N);
      var most = 1;
      Object.keys(model.pairTotal).forEach(function (key) {
        var ends = key.split("|");
        var e = { a: Number(ends[0]), b: Number(ends[1]), key: key };
        deg[e.a]++; deg[e.b]++;
        sim.edges.push(e);
        if (model.pairTotal[key] > most) most = model.pairTotal[key];
      });
      sim.edges.forEach(function (e) {
        e.norm = 1 / Math.sqrt(Math.max(1, Math.min(deg[e.a], deg[e.b])));
        e.all = Math.log1p(model.pairTotal[e.key]) / Math.log1p(most);
        e.w = e.all;
      });
      var i;
      for (i = 0; i < N; i++) { sim.x[i] = (rnd() - 0.5) * 400; sim.y[i] = (rnd() - 0.5) * 400; sim.z[i] = (rnd() - 0.5) * 400; }
      if (N) for (i = 0; i < 420; i++) simTick();
      sim.bx = Array.prototype.slice.call(sim.x);
      sim.bz = Array.prototype.slice.call(sim.z);
      for (i = 0; i < N; i++) sim.rb = Math.max(sim.rb, Math.abs(sim.bx[i]), Math.abs(sim.bz[i]));
    }

    function simTick() {
      var N = model.N;
      var fx = new Float64Array(N), fy = new Float64Array(N), fz = new Float64Array(N);
      var i, j, dx, dy, dz, d2, f;
      for (i = 0; i < N; i++) { fx[i] = -sim.x[i] * 0.0028; fy[i] = -sim.y[i] * 0.0028; fz[i] = -sim.z[i] * 0.0028; }
      for (i = 1; i < N; i++) for (j = 0; j < i; j++) {
        dx = sim.x[i] - sim.x[j]; dy = sim.y[i] - sim.y[j]; dz = sim.z[i] - sim.z[j];
        d2 = dx * dx + dy * dy + dz * dz + 40;
        f = 9000 / (d2 * Math.sqrt(d2));
        fx[i] += dx * f; fy[i] += dy * f; fz[i] += dz * f;
        fx[j] -= dx * f; fy[j] -= dy * f; fz[j] -= dz * f;
      }
      sim.edges.forEach(function (e) {
        if (e.w < 0.003) return;
        dx = sim.x[e.b] - sim.x[e.a]; dy = sim.y[e.b] - sim.y[e.a]; dz = sim.z[e.b] - sim.z[e.a];
        var d = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01;
        f = 0.05 * e.w * e.norm * (d - 95) / d;
        fx[e.a] += dx * f; fy[e.a] += dy * f; fz[e.a] += dz * f;
        fx[e.b] -= dx * f; fy[e.b] -= dy * f; fz[e.b] -= dz * f;
      });
      for (i = 0; i < N; i++) {
        sim.vx[i] = (sim.vx[i] + fx[i]) * 0.8; sim.vy[i] = (sim.vy[i] + fy[i]) * 0.8; sim.vz[i] = (sim.vz[i] + fz[i]) * 0.8;
        var sp = Math.sqrt(sim.vx[i] * sim.vx[i] + sim.vy[i] * sim.vy[i] + sim.vz[i] * sim.vz[i]);
        if (sp > 10) { sim.vx[i] *= 10 / sp; sim.vy[i] *= 10 / sp; sim.vz[i] *= 10 / sp; }
        sim.x[i] += sim.vx[i]; sim.y[i] += sim.vy[i]; sim.z[i] += sim.vz[i];
      }
    }

    function blendMesh() {
      var fr = model.frames[frame];
      if (!fr) return;
      sim.edges.forEach(function (e) {
        var at = fr.map[e.key];
        var now = at === undefined ? 0 : Math.log1p(fr.list[at].count) / model.lmax;
        e.w += (0.4 * e.all + 0.75 * now - e.w) * 0.08;
      });
    }

    function picked() {
      if (mode === "clouds" || !voyage.organ) return -1;
      var i = model.index[normalize(voyage.organ)];
      return i === undefined ? -1 : i;
    }
    function hovered(type) { return hoverHit && hoverHit.type === type ? hoverHit.id : null; }
    function nodeR(act, s) { return (3 + 9 * Math.sqrt(Math.log1p(act) / model.amax)) * Math.min(1.9, Math.max(0.55, s)); }

    function drawLinks(P, fr, scale) {
      var sel = picked();
      var near = {};
      near[sel] = 1;
      fr.list.forEach(function (e) { if (e.a === sel) near[e.b] = 1; if (e.b === sel) near[e.a] = 1; });
      var fresh = {};
      if (show.born) newLinks(model, frame).forEach(function (key) { fresh[key] = 1; });
      var ends = {};
      fr.list.forEach(function (e) {
        var a = P[e.a];
        var b = P[e.b];
        if (!a || !b) return;
        var w = Math.log1p(e.count) / model.lmax;
        var same = model.organColor[e.a] === model.organColor[e.b] && model.organColor[e.a] >= 0;
        var alpha = 0.1 + 0.5 * w;
        var far = sel >= 0 && e.a !== sel && e.b !== sel;
        if (far) alpha *= 0.15;
        ctx.lineWidth = (0.6 + 2.6 * w) * scale;
        if (fresh[e.key]) {
          ends[e.a] = 1; ends[e.b] = 1;
          ctx.setLineDash([5, 4]);
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = "rgba(255,255,255," + (far ? 0.25 : 0.9) + ")";
        } else ctx.strokeStyle = rgba(same ? colorAt(model.organColor[e.a]) : "#8d8d8d", alpha);
        segment(a, b);
        ctx.setLineDash([]);
      });
      return { near: sel >= 0 ? near : null, ends: ends, sel: sel };
    }

    function drawMesh() {
      var fr = model.frames[frame];
      hits = [];
      if (!fr || fr.gap) return;
      var P = [];
      var i;
      for (i = 0; i < model.N; i++) P.push(project(sim.x[i], sim.y[i], sim.z[i]));
      var info = drawLinks(P, fr, 1);
      if (show.paths && paths.key === pathKey()) drawPath(P);
      var order = [];
      for (i = 0; i < model.N; i++) if (P[i] && model.firstNode[i] <= frame) order.push(i);
      order.sort(function (a, b) { return P[b].d - P[a].d; });
      var want = [];
      var hot = hovered("organ");
      order.forEach(function (n) {
        var p = P[n];
        var act = fr.act[n];
        var on = act > 0;
        var name = model.names[n];
        var r = on ? nodeR(act, p.s) : 3 * Math.min(1.6, Math.max(0.6, p.s));
        var dim = info.near && !info.near[n];
        disc(p, r);
        if (on) {
          ctx.fillStyle = rgba(colorAt(model.organColor[n]), dim ? 0.18 : 0.95);
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#191919";
          ctx.stroke();
        } else {
          ctx.lineWidth = 1;
          ctx.strokeStyle = rgba(colorAt(model.organColor[n]), dim ? 0.12 : 0.45);
          ctx.stroke();
        }
        var island = show.islands && on && fr.deg[n] <= 1;
        if (island) {
          disc(p, r + 5);
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1.3;
          ctx.strokeStyle = "rgba(255,255,255,0.9)";
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (n === info.sel || name === hot) { disc(p, r + 3); ctx.lineWidth = 1.6; ctx.strokeStyle = "#fff"; ctx.stroke(); }
        hits.push({ x: p.x, y: p.y, r: Math.max(r, 7), type: "organ", id: name });
        var rank = n === info.sel ? 0 : name === hot ? 1 : info.near && info.near[n] ? 2 : island ? 3 : info.ends[n] ? 4 : on ? 5 + (1 - Math.log1p(act) / model.amax) : 99;
        if (rank < 99) want.push({ rank: rank, n: n, p: p, r: r });
      });
      want.sort(function (a, b) { return a.rank - b.rank; });
      var shown = 0;
      want.forEach(function (w) {
        var forced = w.rank < 5;
        if (!forced && (!show.labels || shown >= 18 || (info.near && !info.near[w.n]))) return;
        if (label(w.p.x + w.r - 4, w.p.y, model.names[w.n], w.rank < 2) && !forced) shown++;
      });
    }

    function drawPath(P) {
      if (!paths.organs.length) return;
      var at = Math.min(Math.floor(paths.u), paths.organs.length - 1);
      var a = P[paths.organs[at]];
      if (!a) return;
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(255,255,255,0.55)";
      ctx.beginPath();
      var started = false;
      for (var k = 0; k <= at; k++) {
        var q = P[paths.organs[k]];
        if (!q) continue;
        if (started) ctx.lineTo(q.x, q.y); else { ctx.moveTo(q.x, q.y); started = true; }
      }
      var x = a.x;
      var y = a.y;
      var b = P[paths.organs[at + 1]];
      if (b) {
        var u = paths.u - at;
        u = u * u * (3 - 2 * u);
        x = a.x + (b.x - a.x) * u;
        y = a.y + (b.y - a.y) * u;
        ctx.lineTo(x, y);
      }
      ctx.stroke();
      disc({ x: x, y: y }, 12);
      ctx.fillStyle = "rgba(255,255,255,0.25)";
      ctx.fill();
      disc({ x: x, y: y }, 4);
      ctx.fillStyle = "#fff";
      ctx.fill();
    }

    /* ---------- time goes up: block and cites ---------- */
    function yAt(ep) {
      if (model.t0 == null || model.t1 == null || model.t1 <= model.t0) return 0;
      return ((Math.max(model.t0, Math.min(model.t1, ep)) - model.t0) / (model.t1 - model.t0) - 0.5) * HB;
    }
    function yFrame(f) {
      var fr = model.frames[f];
      return fr && fr.start != null ? yAt((fr.start + (fr.end || fr.start)) / 2) : 0;
    }
    function drawDays(x, z) {
      if (model.t0 == null) return;
      var lo = project(x, yAt(model.t0), z);
      var hi = project(x, yAt(model.t1), z);
      if (lo && hi) { ctx.lineWidth = 1; ctx.strokeStyle = "#474747"; segment(lo, hi); }
      ctx.font = "11px system-ui,sans-serif";
      ctx.fillStyle = "#9c9c9c";
      var days = Math.max(1, Math.round((model.t1 - model.t0) / DAY / 6));
      for (var ep = Math.ceil(model.t0 / DAY) * DAY; ep <= model.t1; ep += days * DAY) {
        var p = project(x, yAt(ep), z);
        if (!p) continue;
        ctx.fillRect(p.x - 4, p.y, 4, 1);
        ctx.textAlign = "right";
        ctx.fillText(dayText(ep), p.x - 7, p.y + 4);
        ctx.textAlign = "left";
      }
    }

    function drawBlock() {
      var fr = model.frames[frame];
      hits = [];
      if (!fr) return;
      var F = model.F;
      var N = model.N;
      var i, f;
      var P = [];
      for (i = 0; i < N; i++) {
        P.push([]);
        for (f = 0; f < F; f++) P[i].push(project(sim.bx[i], yFrame(f), sim.bz[i]));
      }
      var R = sim.rb * 1.08;
      var y = yFrame(frame);
      var slab = [[-R, -R], [R, -R], [R, R], [-R, R]].map(function (c) { return project(c[0], y, c[1]); });
      if (slab.every(Boolean)) {
        ctx.beginPath();
        slab.forEach(function (p, k) { if (k) ctx.lineTo(p.x, p.y); else ctx.moveTo(p.x, p.y); });
        ctx.closePath();
        ctx.fillStyle = "rgba(255,255,255,0.035)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = "rgba(255,255,255,0.28)";
        ctx.stroke();
      }
      drawDays(-R, -R);
      var sel = picked();
      function lifeline(n, from, to) {
        for (var k = from; k < to; k++) {
          if (!(model.frames[k].act[n] > 0 && model.frames[k + 1].act[n] > 0) || !P[n][k] || !P[n][k + 1]) continue;
          ctx.moveTo(P[n][k].x, P[n][k].y);
          ctx.lineTo(P[n][k + 1].x, P[n][k + 1].y);
        }
      }
      for (var c = -1; c < COL.length; c++) for (var pass = 0; pass < 2; pass++) {
        ctx.beginPath();
        for (i = 0; i < N; i++) if (model.organColor[i] === c) lifeline(i, pass ? frame : 0, pass ? F - 1 : frame);
        ctx.lineWidth = pass ? 0.8 : 1.3;
        ctx.strokeStyle = rgba(colorAt(c), pass ? 0.13 : sel >= 0 ? 0.25 : 0.6);
        ctx.stroke();
      }
      if (sel >= 0) { ctx.beginPath(); lifeline(sel, 0, F - 1); ctx.lineWidth = 2.4; ctx.strokeStyle = "#fff"; ctx.stroke(); }
      if (show.born) {
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        sim.edges.forEach(function (e) {
          var b = model.firstPair[e.key];
          if (b < model.bornMin || (sel >= 0 && e.a !== sel && e.b !== sel)) return;
          if (!P[e.a][b] || !P[e.b][b]) return;
          ctx.strokeStyle = "rgba(255,255,255," + (b > frame ? 0.07 : sel >= 0 ? 0.8 : 0.34) + ")";
          segment(P[e.a][b], P[e.b][b]);
        });
        ctx.setLineDash([]);
      }
      if (fr.gap) return;
      var slice = P.map(function (line) { return line[frame]; });
      var info = drawLinks(slice, fr, 0.85);
      var want = [];
      var hot = hovered("organ");
      for (i = 0; i < N; i++) {
        var p = slice[i];
        if (!p || fr.act[i] <= 0) continue;
        var r = nodeR(fr.act[i], p.s) * 0.8;
        disc(p, r);
        ctx.fillStyle = rgba(colorAt(model.organColor[i]), info.near && !info.near[i] ? 0.35 : 0.95);
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#191919";
        ctx.stroke();
        var name = model.names[i];
        if (i === sel || name === hot) { disc(p, r + 3); ctx.lineWidth = 1.6; ctx.strokeStyle = "#fff"; ctx.stroke(); }
        hits.push({ x: p.x, y: p.y, r: Math.max(r, 7), type: "organ", id: name });
        want.push({ rank: i === sel ? -2 : name === hot ? -1 : 1 - Math.log1p(fr.act[i]) / model.amax, p: p, r: r, name: name });
      }
      want.sort(function (a, b) { return a.rank - b.rank; });
      var shown = 0;
      want.forEach(function (w) {
        if (w.rank >= 0 && (!show.labels || shown >= 12)) return;
        if (label(w.p.x + w.r - 4, w.p.y, w.name, w.rank < 0) && w.rank >= 0) shown++;
      });
    }

    function kindText(name) { return String(name).replace(/_/g, " "); }

    function citesUpTo() {
      return model.cites.filter(function (c) { return c.frame <= frame; });
    }

    function drawCites() {
      hits = [];
      var fr = model.frames[frame];
      var n = model.ring.length;
      if (!fr || !n) return;
      var now = fr.end == null ? model.t1 : fr.end;
      var at = model.ring.map(function (_, i) { return { x: Math.cos(i / n * 6.2832) * 250, z: Math.sin(i / n * 6.2832) * 250 }; });
      model.ring.forEach(function (item, i) {
        var lo = project(at[i].x, -HB / 2, at[i].z);
        var hi = project(at[i].x, HB / 2, at[i].z);
        if (!lo || !hi) return;
        ctx.lineWidth = 1;
        ctx.strokeStyle = ringPick === i ? "rgba(255,255,255,0.7)" : "rgba(255,255,255,0.14)";
        segment(lo, hi);
      });
      drawDays(-290, -120);
      var most = 1;
      model.cites.forEach(function (c) { if (c.count > most) most = c.count; });
      citesUpTo().forEach(function (c) {
        if (ringPick >= 0 && c.i !== ringPick && c.j !== ringPick) ctx.strokeStyle = "rgba(51,140,237,0.06)";
        else ctx.strokeStyle = rgba(COL[0], 0.3 + 0.5 * Math.log1p(c.count) / Math.log1p(most));
        ctx.lineWidth = 0.8 + 2 * Math.log1p(c.count) / Math.log1p(most);
        ctx.beginPath();
        var begun = false;
        for (var k = 0; k <= 14; k++) {
          var u = k / 14;
          var pull = 1 - 0.45 * Math.sin(u * 3.14159);
          var p = project((at[c.j].x + (at[c.i].x - at[c.j].x) * u) * pull, yAt(c.from) + (yAt(c.at) - yAt(c.from)) * u, (at[c.j].z + (at[c.i].z - at[c.j].z) * u) * pull);
          if (!p) continue;
          if (begun) ctx.lineTo(p.x, p.y); else { ctx.moveTo(p.x, p.y); begun = true; }
        }
        ctx.stroke();
        var end = project(at[c.i].x, yAt(c.at), at[c.i].z);
        if (end) { disc(end, 1.6 + 2.2 * Math.log1p(c.count) / Math.log1p(most)); ctx.fillStyle = "rgba(196,196,196,0.8)"; ctx.fill(); }
      });
      ctx.beginPath();
      for (var i = 0; i <= n; i++) {
        var q = project(at[i % n].x, yAt(now), at[i % n].z);
        if (!q) continue;
        if (i) ctx.lineTo(q.x, q.y); else ctx.moveTo(q.x, q.y);
      }
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(255,255,255,0.3)";
      ctx.stroke();
      var hot = hovered("ring");
      model.ring.forEach(function (item, i) {
        var p = project(at[i].x, yAt(now), at[i].z);
        if (!p) return;
        var on = i === ringPick || i === hot;
        disc(p, item.kind ? 4 : 5.5);
        ctx.fillStyle = on ? "#fff" : item.kind ? COL[0] : "#c4c4c4";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#191919";
        ctx.stroke();
        hits.push({ x: p.x, y: p.y, r: 10, type: "ring", id: i });
        if (show.labels || on) label(p.x, p.y, kindText(item.name), on || !item.kind);
      });
    }

    function drawStage() {
      var box = size(canvas);
      stageW = box.w;
      stageH = box.h;
      fov = 600 * Math.max(0.42, Math.min(1.15, Math.min(stageW / 800, stageH / 520)));
      ctx.setTransform(box.dpr, 0, 0, box.dpr, 0, 0);
      ctx.clearRect(0, 0, stageW, stageH);
      placed = [];
      hits = [];
      aim();
      var row = current();
      if (!row) return;
      if (row.gap && mode !== "block" && mode !== "cites") {
        ctx.font = "13px system-ui,sans-serif";
        ctx.fillStyle = "#9c9c9c";
        ctx.textAlign = "center";
        ctx.fillText(row.label || GAP, stageW / 2, stageH / 2);
        ctx.textAlign = "left";
        return;
      }
      if (mode === "clouds") drawClouds();
      else if (mode === "mesh") drawMesh();
      else if (mode === "block") drawBlock();
      else drawCites();
    }

    /* ---------- timeline ---------- */
    function railValue(row, which) {
      if (!row || row.gap) return 0;
      var rail = row.rail_share || {};
      var field = which === "gpu" ? "gpu_sec" : which === "messages" ? "message_count" : "model_tokens";
      if (rail[field] != null) return Number(rail[field]) || 0;
      var sum = 0;
      (row.contacts || []).forEach(function (contact) { if (keepContact(contact)) sum += lensWeight(contact, which); });
      return sum;
    }

    function drawSpark() {
      var box = size(spark, 34);
      sctx.setTransform(box.dpr, 0, 0, box.dpr, 0, 0);
      sctx.clearRect(0, 0, box.w, box.h);
      var rows = windows();
      if (!rows.length) return;
      var which = timelineLens();
      var bw = box.w / rows.length;
      var most = 0;
      var bars = rows.map(function (row, f) {
        if (!row || row.gap) return null;
        var parts = [];
        if (which === "cites") {
          var cites = 0;
          model.cites.forEach(function (c) { if (c.frame === f) cites += c.count; });
          parts.push([cites, COL[0]]);
        } else if (mode === "clouds") {
          cloudsAt(f).forEach(function (cloud) {
            if (!hidden[keyOf(f, cloud.concept_id)]) parts.push([cloud.mass, colorAt(colorOf(f, cloud.concept_id))]);
          });
        } else parts.push([railValue(row, which), "#5d6b80"]);
        var sum = parts.reduce(function (s, p) { return s + p[0]; }, 0);
        if (sum > most) most = sum;
        return parts;
      });
      bars.forEach(function (parts, f) {
        var x = f * bw + 1;
        var w = Math.max(1, bw - 2);
        sctx.globalAlpha = 1;
        if (!parts) {
          sctx.strokeStyle = "#5a5a5a";
          sctx.lineWidth = 1;
          sctx.strokeRect(x + 0.5, box.h - 11.5, Math.max(1, w - 1), 10);
          return;
        }
        var y = box.h - 3;
        sctx.globalAlpha = f === frame ? 1 : f < frame ? 0.7 : 0.35;
        parts.forEach(function (part) {
          var h = most > 0 ? (box.h - 9) * part[0] / most : 0;
          if (h < 0.4) return;
          sctx.fillStyle = part[1];
          sctx.fillRect(x, y - h, w, h);
          y -= h;
        });
        if (rows[f].partial) { sctx.fillStyle = "#d28e05"; sctx.fillRect(x, box.h - 2, w, 2); }
        if (f === frame) { sctx.globalAlpha = 1; sctx.fillStyle = "#fff"; sctx.fillRect(x, 0, w, 2); }
      });
      sctx.globalAlpha = 1;
    }

    /* ---------- panel ---------- */
    function share(value) {
      if (value == null || value === "") return "unknown";
      return pct(Number(value));
    }
    function hoursText() { return shownGrain() === "1h" ? "one hour" : "six hours"; }
    function link(name) {
      return '<button type="button" class="mind-atlas-link" data-organ="' + esc(name) + '">' + esc(name) + "</button>";
    }
    function tiles(list) {
      return '<div class="mind-atlas-tiles">' + list.map(function (t) { return "<div><b>" + esc(t[0]) + "</b>" + esc(t[1]) + "</div>"; }).join("") + "</div>";
    }
    function crumb(home) {
      var html = '<p class="mind-atlas-crumb"><button type="button" class="mind-atlas-link" data-home="1">' + esc(home) + "</button>";
      function step(kind, id, text, last) {
        return " / " + (last ? esc(text) : '<button type="button" class="mind-atlas-link" data-' + kind + '="' + esc(id) + '">' + esc(text) + "</button>");
      }
      if (mode === "clouds" && voyage.cloudId) html += step("cloud", voyage.cloudId, nameOf(voyage.cloudId), voyage.stage === "cloud");
      if (mode === "clouds" && voyage.conceptId) html += step("concept", voyage.conceptId, nameOf(voyage.conceptId), voyage.stage === "concept");
      if (voyage.organ) html += step("organ", voyage.organ, voyage.organ, voyage.stage === "organ");
      if (voyage.correlationId) html += " / one path";
      return html + "</p>";
    }
    function nameOf(id) {
      var found = viewOf(id);
      return found ? displayName(found) : "a group from another window";
    }

    function notesHtml(row) {
      var html = '<details class="mind-atlas-notes"><summary>About these numbers</summary>';
      if (row.partial) html += '<p data-partial="1">' + esc(partialDetail(row)) + "</p>";
      html += "<p>" + esc(NO_PATH) + ": <b>" + esc(share(row.no_correlation_share)) + "</b></p>";
      html += "<p>" + esc(UNMATCHED) + ": <b>" + esc(share(row.unmatched_share)) + "</b></p>";
      html += "<p>Unattributed share: <b>" + esc(share(row.unattributed_share)) + "</b></p>";
      measureLine(row).forEach(function (line) { html += "<p>" + esc(String(line).replace(/(\d+\.\d{3})\d+/g, "$1")) + "</p>"; });
      if (row.roles && Object.keys(row.roles).length) {
        var roles = Object.keys(row.roles).map(function (key) { return key.replace(/_/g, " ") + " " + row.roles[key]; }).join(", ");
        html += "<p>Roles, as counts in this window: " + esc(roles) + ".</p>";
      }
      if ((row.dark_rails || []).length) html += "<p>" + esc(STORED_RAILS) + "</p>";
      darkRails(row).forEach(function (rail) {
        html += '<p data-dark="1">Unlit. ' + esc(rail.label) + ".</p>";
      });
      if (mode === "clouds" && grouped()) html += "<p>Message clouds are grouped when this page loads, once for the whole record. They are not the stored token groups, and they have no family tree.</p>";
      html += "<p>On the timeline, an amber foot is a partial window and an empty box is a missing one.</p>";
      return html + "</details>";
    }

    function cloudsHtml(row) {
      var html = "<h2>What Orion is made of, this window</h2>";
      if (fallbackLine()) html += '<p class="mind-atlas-fact" data-fallback="1">' + esc(fallbackLine()) + "</p>";
      var prior = windows()[frame - 1];
      /* a partial window is an undercount, so growth into or out of one is not growth */
      var compare = !!prior && !prior.gap && !prior.partial && !row.partial;
      var total = place.all;
      var live = place.clouds.filter(function (c) { return !c.hidden; });
      var before = {};
      if (prior && !prior.gap) cloudsAt(frame - 1).forEach(function (cloud) { before[keyOf(frame - 1, cloud.concept_id)] = cloud.mass; });
      if (!(total > 0)) html += "<p>" + (grouped() ? "No message in this window." : "No token mass in this window.") + "</p>";
      else {
        html += "<p><b>" + esc(fmt(total)) + "</b> " + unitWord() + " in " + hoursText() + (dots.unit() < 1 ? ". One dot is less than one. " : ". One dot is about <b>" + esc(fmt(dots.unit())) + "</b> " + unitWord() + ". ")
          + (grouped() ? "Each cloud is a group of channels that the traffic sorted itself into, from who publishes what and who talks to whom." : "Each cloud is a group of organs and models that share model work. The name is its heaviest members, not a topic.")
          + " Click one to go inside.</p>";
        if (grouped() && place.clouds.length > COL.length) html += "<p>Grey clouds are the smaller ones. Each opens like the rest.</p>";
        if (place.off) html += "<p>Shares leave out " + place.off + (place.off === 1 ? " hidden cloud." : " hidden clouds.") + "</p>";
        if (live.length && live[0].share != null) html += '<p class="mind-atlas-fact">Biggest cloud: <b>' + esc(displayName(live[0].view)) + "</b> at " + esc(pct(live[0].share)) + (grouped() ? "" : " of the token groups") + ".</p>";
        var fastest = null;
        if (compare) live.forEach(function (cloud) {
          var was = before[cloud.key];
          if (!was) return;
          var up = (cloud.mass - was) / was;
          if (up > 0.03 && (!fastest || up > fastest.up)) fastest = { up: up, cloud: cloud };
        });
        if (fastest) html += '<p class="mind-atlas-fact">Fastest grower: <b>' + esc(displayName(fastest.cloud.view)) + "</b>, " + esc(deltaText(fastest.cloud.mass, before[fastest.cloud.key]).replace(" since the last window", "")) + ".</p>";
      }
      if (!grouped() && Number(row.unattributed_share) > 0) html += "<p>The percents leave out " + esc(share(row.unattributed_share)) + " of the work, which had no owner.</p>";
      place.clouds.forEach(function (cloud) {
        var members = grouped()
          ? conceptsOf(cloud.view).filter(function (c) { return c.mass > 0; }).map(displayName)
          : memberShares(cloud.view.members).sort(function (a, b) { return (b.share || 0) - (a.share || 0); }).map(function (m) { return m.name; });
        var more = members.length > 6 ? " and " + (members.length - 6) + " more" : "";
        var line = cloud.mass > 0 ? fmt(cloud.mass) + " " + unitWord() + (compare ? ", " + deltaText(cloud.mass, before[cloud.key]) : "") + ". "
          : grouped() ? "Silent in this window" + (compare && before[cloud.key] > 0 ? ", " + fmt(before[cloud.key]) + " messages in the last one." : ".") : "";
        html += '<div class="mind-atlas-crowd"><div class="mind-atlas-crow"><span class="mind-atlas-dot" style="background:' + colorAt(cloud.color) + '"></span>'
          + '<button type="button" class="mind-atlas-link" data-cloud="' + esc(cloud.id) + '">' + esc(displayName(cloud.view)) + "</button>"
          + "<span>" + (cloud.share == null ? "" : esc(pct(cloud.share))) + "</span>"
          + '<button type="button" class="mind-atlas-hide" data-hide="' + esc(cloud.key) + '">' + (cloud.hidden ? "Show" : "Hide") + "</button></div>"
          + '<div class="mind-atlas-bar"><i style="width:' + ((cloud.share || 0) * 100).toFixed(1) + "%;background:" + colorAt(cloud.color) + '"></i></div>'
          + "<small>" + esc(line + members.slice(0, 6).join(grouped() ? ", " : " · ") + more) + "</small></div>";
      });
      if (grouped()) return html;
      var changes = {};
      (row.concepts || []).forEach(function (concept) {
        if (concept.level !== 0 || !concept.event || concept.event === "continued") return;
        (changes[concept.event] = changes[concept.event] || []).push(displayName(concept));
      });
      if (Object.keys(changes).length) {
        html += "<h2>What changed in the groups</h2>";
        Object.keys(changes).forEach(function (event) {
          html += "<p><b>" + esc(event.charAt(0).toUpperCase() + event.slice(1)) + ":</b> " + esc(changes[event].join(", ")) + "</p>";
        });
      }
      return html;
    }

    function cloudHtml() {
      var cloud = viewOf(voyage.cloudId) || { members: {}, parent_ids: [] };
      var html = crumb("All clouds");
      if (cloud.event_note) html += "<p>" + esc(cloud.event_note) + "</p>";
      var inner = conceptsOf(cloud);
      if (inner.every(function (concept) { return !(concept.mass > 0); })) html += grouped() ? "<p>No message in this window.</p>" : "<p>No token mass stored for these groups.</p>";
      if (inner.length > 1) {
        html += "<h2>Groups inside</h2>";
        inner.forEach(function (concept) {
          html += '<p><button type="button" class="mind-atlas-link" data-concept="' + esc(concept.concept_id) + '">' + esc(displayName(concept)) + "</button> "
            + (concept.mass > 0 ? esc(fmt(concept.mass)) + " " + esc(unitWord()) + ". " : "silent. ") + esc(concept.event || "") + "</p>";
        });
        return html;
      }
      return html + membersHtml(inner[0] || cloud);
    }

    function channelsHtml(concept) {
      var names = Object.keys(concept.members).sort(function (a, b) { return concept.members[b] - concept.members[a]; });
      var html = "<h2>Channels</h2>";
      if (!names.length) html += "<p>No message in this window.</p>";
      else {
        html += '<table><tr><th>Channel</th><th>Sent by</th><th class="n">Messages</th></tr>';
        names.slice(0, 40).forEach(function (name) {
          var by = sendersOf(name);
          html += "<tr><td>" + esc(channelText(name)) + "</td><td>" + by.slice(0, 3).map(link).join(", ") + (by.length > 3 ? " and " + (by.length - 3) + " more" : "") + '</td><td class="n">' + esc(fmt(concept.members[name])) + "</td></tr>";
        });
        html += "</table>";
        if (names.length > 40) html += "<p>and " + (names.length - 40) + " more.</p>";
      }
      if ((concept.organs || []).length) html += "<h2>Organs</h2><p>" + concept.organs.map(link).join(", ") + "</p>";
      return html;
    }

    function membersHtml(concept) {
      if (grouped()) return channelsHtml(concept);
      var parts = memberShares(concept.members).sort(function (a, b) { return (b.share || 0) - (a.share || 0); });
      var html = "<h2>Members</h2>";
      if (parts.length && parts.every(function (part) { return part.share == null; })) html += "<p>No member weights stored.</p>";
      html += "<table>";
      parts.forEach(function (part) {
        html += "<tr><td>" + link(part.name) + '</td><td class="n">' + (part.share == null ? "" : esc(pct(part.share))) + '</td><td class="n">'
          + (part.share == null || !(concept.mass > 0) ? "" : esc(fmt(part.share * concept.mass)) + " tokens") + "</td></tr>";
      });
      return html + "</table>";
    }

    function linksTable(list, fromTo) {
      var html = "<table><tr>" + (fromTo ? "<th>From</th><th>To</th>" : "<th>Partner</th><th></th>") + '<th class="n">Hops</th><th class="n">Mean gap</th></tr>';
      list.forEach(function (d) {
        html += "<tr><td>" + link(d.x) + "</td><td>" + (fromTo ? link(d.y) : esc(d.y)) + '</td><td class="n">' + esc(fmt(d.count)) + '</td><td class="n">' + esc(durText(d.gap)) + "</td></tr>";
      });
      return html + "</table>";
    }

    function pathHtml() {
      var html = "<h2>A real path</h2>";
      if (paths.key !== pathKey()) return html + "<p>The paths load when the timeline stops.</p>";
      html += "<p>" + esc(paths.note || "Loading the paths of this window.") + "</p>";
      if (!paths.list.length) return html;
      if (paths.failed >= paths.list.length) return html + "<p>None of these paths loaded.</p>";
      html += "<p>Path " + (paths.at + 1) + " of " + paths.list.length + ". Read it as " + esc(ORDER_NOTE) + ".</p>";
      if (paths.loading) return html + "<p>Loading this path.</p>";
      if (!paths.steps.length) return html + "<p>" + (paths.read[paths.list[paths.at].correlation_id].error ? "This path did not load." : "This path has no organ on the map.") + "</p>";
      return html + '<ol class="mind-atlas-steps" data-steps="1">' + paths.steps.map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("") + "</ol>";
    }

    function meshHtml() {
      var fr = model.frames[frame];
      var active = 0;
      var lonely = [];
      for (var i = 0; i < model.N; i++) {
        if (fr.act[i] > 0) active++;
        if (fr.act[i] > 0 && fr.deg[i] <= 1) lonely.push(model.names[i]);
      }
      var html = "";
      if (mode === "mesh" && show.paths) html += pathHtml();
      html += "<h2>This window, " + hoursText() + "</h2>";
      html += tiles([[String(active), "organs active"], [String(fr.list.length), "links"], [fmt(fr.tot), "hops"]]);
      var fresh = newLinks(model, frame);
      html += "<h2>New links in the last 24 hours</h2>";
      if (model.bornMin >= model.F) html += "<p>The record is one day old or less. Every link looks new in the first day, so none is counted yet.</p>";
      else {
        if (fresh.length) {
          html += '<p><span class="mind-atlas-dash"></span>drawn as a white dashed line</p><table>';
          fresh.slice(0, 12).forEach(function (key) { var ends = key.split("|"); html += "<tr><td>" + link(model.names[ends[0]]) + "</td><td>" + link(model.names[ends[1]]) + "</td></tr>"; });
          html += "</table>";
          if (fresh.length > 12) html += "<p>and " + (fresh.length - 12) + " more.</p>";
        } else html += "<p>None.</p>";
        var born = Object.keys(model.firstPair).filter(function (key) { return model.firstPair[key] >= model.bornMin && model.firstPair[key] <= frame; }).length;
        html += "<p>" + born + " links have been born since " + esc(dayText(model.frames[model.bornMin].start)) + ". The first day of the record is not counted, because every link looks new there.</p>";
      }
      if (mode === "block") html += "<p>The bright slice is this window. Solid lines below it are the past. Each dashed bridge marks the first time two organs talked.</p>";
      if (mode === "mesh") {
        html += "<h2>Lonely islands: " + lonely.length + "</h2><p>Organs with one partner in this window.</p>";
        if (lonely.length) html += "<p>" + lonely.map(link).join(", ") + "</p>";
      }
      var top = fr.dir.slice().sort(function (a, b) { return b.count - a.count; }).slice(0, 14)
        .map(function (d) { return { x: model.names[d.a], y: model.names[d.b], count: d.count, gap: d.gap }; });
      if (top.length) html += "<h2>Busiest links in this window</h2>" + linksTable(top, true);
      html += "<p>Colour follows the message cloud an organ sits in. Grey is one of the small clouds.</p>";
      return html;
    }

    function organHtml() {
      var name = voyage.organ;
      var html = crumb(mode === "clouds" ? "All clouds" : "All organs");
      html += "<h2>" + esc(name) + "</h2>";
      var i = model.index[normalize(name)];
      var fr = model.frames[frame];
      if (i !== undefined && fr && !fr.gap) {
        html += tiles([[fmt(fr.act[i]), "hops"], [String(fr.deg[i]), fr.deg[i] === 1 ? "partner" : "partners"], [dayText(model.frames[model.firstNode[i]].start), "first seen"]]);
        var partners = fr.dir.filter(function (d) { return d.a === i || d.b === i; }).sort(function (a, b) { return b.count - a.count; }).slice(0, 12)
          .map(function (d) { return d.a === i ? { x: model.names[d.b], y: "sent to", count: d.count, gap: d.gap } : { x: model.names[d.a], y: "heard from", count: d.count, gap: d.gap }; });
        if (partners.length) html += linksTable(partners, false);
      }
      if (!organBody) return html + "<p>Loading this organ.</p>";
      if (organBody.error) return html + '<p data-organ-error="1">' + esc(organBody.error) + "</p>";
      if ((organBody.siblings || []).length) html += "<p>Also stored, not this node: " + esc(organBody.siblings.join(", ")) + ".</p>";
      var tracts = organBody.tracts || [];
      if (tracts.length) {
        html += "<h2>Paths through it</h2>";
        if (organBody.tracts_capped) html += "<p>The newest ones. The list is cut.</p>";
        tracts.forEach(function (tract) {
          var at = epoch(tract.segment_started_at);
          var text = at == null ? "a path" : spanText(at, null).replace(" UTC", "");
          if (tract.step_count != null) text += " · " + tract.step_count + " steps";
          if (tract.organ_count != null) text += " · " + tract.organ_count + " organs";
          html += '<p><button type="button" class="mind-atlas-link" data-tract="' + esc(tract.correlation_id) + '" title="' + esc(tract.correlation_id) + '">' + esc(text) + "</button>"
            + (tract.has_source === false ? " (no source row)" : "") + "</p>";
        });
      }
      (organBody.cite_gaps || []).forEach(function (gap) {
        html += '<p data-cite-gap="1">' + esc(gap.label || CITE_GAP) + "</p>";
        (gap.near || []).forEach(function (near) { html += "<p>" + esc(near.label || NEAR) + "</p>"; });
      });
      var cites = (organBody.contacts || []).filter(function (c) { return c.rail === "cite"; });
      if (cites.length) {
        html += "<h2>Experiences it cited</h2>";
        cites.forEach(function (c) { html += "<p>" + esc(kindText(c.dst)) + ", " + esc(fmt(c.count)) + " times" + (c.latency_mean_sec == null ? "" : ", about " + esc(durText(c.latency_mean_sec)) + " old") + "</p>"; });
      }
      if (!tracts.length && !(organBody.cite_gaps || []).length && !(organBody.contacts || []).length) {
        html += '<p data-organ-empty="1">No path in this window, and no contact row for this name.</p>';
      } else if (!tracts.length) {
        var sent = (organBody.contacts || []).reduce(function (sum, c) { return sum + (c.rail === "bus_publish" ? Number(c.count) || 0 : 0); }, 0);
        html += sent > 0
          ? '<p data-sent-no-path="1">It sent ' + esc(fmt(sent)) + " messages in this window. No path is stored for them, so this does not show who they reached. A link is only stored when another organ sends a message with the same correlation id.</p>"
          : "<p>No path in this window.</p>";
      }
      return html;
    }

    function tractHtml() {
      var html = crumb(mode === "clouds" ? "All clouds" : "All organs");
      if (!tractBody) return html + "<p>Loading this path.</p>";
      if (tractBody.error) return html + '<p data-tract-error="1">' + esc(tractBody.error) + "</p>";
      html += '<p data-order="1">' + esc(tractBody.order_note || ORDER_NOTE) + "</p>";
      (tractBody.segments || []).forEach(function (segment) {
        var line = attachedNothing(segment);
        if (line) html += '<p data-model-work="1">Model and GPU work on this path: ' + esc(line) + ".</p>";
        var missed = notLookedLine(segment);
        if (!line && missed) html += '<p data-not-looked="1">' + esc(missed) + "</p>";
        html += '<ol class="mind-atlas-steps">';
        (segment.steps || []).forEach(function (step) {
          var caption = stepCaption(step);
          if (caption) html += "<li>" + esc(caption) + "</li>";
        });
        html += "</ol>";
      });
      html += "<h2>Source rows</h2>";
      (tractBody.source_rows || []).forEach(function (source) {
        html += '<p><button type="button" class="mind-atlas-link" data-ref="' + esc(source.ref) + '">' + esc(source.source_kind ? kindText(source.source_kind) + ", " + spanText(epoch(source.occurred_at), null) : source.ref) + "</button></p>";
      });
      if (tractBody.source_capped) html += "<p>Showing 12 source rows. The list is cut.</p>";
      if (!(tractBody.source_rows || []).length) html += "<p>No source row on this path.</p>";
      if (voyage.stage === "row") {
        if (!dossier) html += "<p>Loading the source row.</p>";
        else html += '<p data-source-row="1" class="mind-atlas-fact">' + esc(dossier.title || dossier.plain || voyage.ref) + "</p>";
      }
      return html;
    }

    function citesHtml() {
      var seen = citesUpTo();
      if (ringPick >= 0) seen = seen.filter(function (c) { return c.i === ringPick || c.j === ringPick; });
      var total = 0;
      var organs = {};
      var kinds = {};
      var pairs = {};
      seen.forEach(function (c) {
        total += c.count;
        organs[c.src] = 1;
        kinds[c.dst] = 1;
        var key = c.src + "|" + c.dst;
        var p = pairs[key] = pairs[key] || { src: c.src, dst: c.dst, count: 0, age: 0, n: 0 };
        p.count += c.count;
        if (c.age != null) { p.age += c.age * c.count; p.n += c.count; }
      });
      var html = ringPick >= 0 ? '<p class="mind-atlas-crumb"><button type="button" class="mind-atlas-link" data-home="1">All cites</button> / ' + esc(kindText(model.ring[ringPick].name)) + "</p>" : "";
      html += "<h2>Up to this window</h2>";
      html += tiles([[fmt(total), "cites"], [String(Object.keys(organs).length), "organs citing"], [String(Object.keys(kinds).length), "kinds cited"]]);
      html += "<p>A cite is one organ using an experience that Orion recorded. Each curve runs from when the experience happened to when it was cited. A white dot is an organ, a blue dot is a kind of experience.</p>";
      var top = Object.keys(pairs).map(function (key) { return pairs[key]; }).sort(function (a, b) { return b.count - a.count; }).slice(0, 18);
      if (!top.length) return html + "<p>No cite is stored up to this window.</p>";
      html += '<h2>Top cite pairs</h2><table><tr><th>Citing organ</th><th>Experience</th><th class="n">Cites</th><th class="n">Mean age</th></tr>';
      top.forEach(function (p) {
        html += "<tr><td>" + esc(kindText(p.src)) + "</td><td>" + esc(kindText(p.dst)) + '</td><td class="n">' + esc(fmt(p.count)) + '</td><td class="n">' + esc(p.n ? durText(p.age / p.n) : "") + "</td></tr>";
      });
      return html + "</table><p>The age is a " + esc(CITE_AGE) + ". These organ names come from the organ registry, a different list from the service names in Mesh.</p>";
    }

    function panelHtml(row) {
      if (row.gap && mode !== "cites") return '<p data-gap="1">' + esc(row.label || GAP) + "</p>";
      var html;
      if (mode === "cites") html = citesHtml();
      else if (voyage.stage === "organ") html = organHtml();
      else if (voyage.stage === "tract" || voyage.stage === "row") html = tractHtml();
      else if (mode !== "clouds") html = meshHtml();
      else if (voyage.stage === "cloud") html = cloudHtml();
      else if (voyage.stage === "concept") html = crumb("All clouds") + membersHtml(viewOf(voyage.conceptId) || { members: {} });
      else html = cloudsHtml(row);
      return html + (row.gap ? "" : notesHtml(row));
    }

    var HINTS = {
      clouds: "",
      mesh: "Drag to turn. Scroll to zoom. Click an organ to open it.",
      block: "Time runs upward. Each vertical line is one organ. Click a dot on the bright slice.",
      cites: "Time runs upward. Each curve is one organ citing a past experience. Click a dot on the ring.",
    };
    var FEET = {
      clouds: "Names, colours and places are worked out for this page load, so they can change later. They are not anatomy.",
      mesh: "A link is two messages that share a correlation id, seen one after the other on different organs. Order of arrival, not cause.",
      block: "The same links as Mesh, stacked through time.",
      cites: "Read from the cites stored in each window.",
    };
    var CHIPS = { labels: 1, born: { mesh: 1, block: 1 }, islands: { mesh: 1 }, paths: { mesh: 1 } };

    var panelAt = "";
    function paint() {
      fit();
      syncGoal();
      container.querySelector("[data-hint]").textContent = HINTS[mode] || "Every dot is a batch of " + unitWord() + ". Click a cloud to go inside. Click empty space to come back out.";
      container.querySelectorAll("[data-show]").forEach(function (button) {
        var key = button.getAttribute("data-show");
        button.hidden = !(CHIPS[key] === 1 || CHIPS[key][mode]);
        button.setAttribute("aria-pressed", show[key] ? "true" : "false");
      });
      container.querySelectorAll("[data-view]").forEach(function (button) { button.setAttribute("aria-pressed", button.getAttribute("data-view") === mode ? "true" : "false"); });
      container.querySelectorAll("[data-basis]").forEach(function (button) { button.setAttribute("aria-pressed", (button.getAttribute("data-basis") === "messages") === grouped() ? "true" : "false"); });
      container.querySelector("[data-basis='messages']").disabled = !!fallbackLine();
      container.setAttribute("data-clouds", grouped() ? "messages" : "tokens");
      container.setAttribute("data-message-groups", phase === "loading" && !windows().length ? "loading" : phase === "error" && !windows().length ? "error" : model.messageState);
      container.querySelectorAll("[data-only]").forEach(function (el) { el.hidden = el.getAttribute("data-only") === "clouds" ? mode !== "clouds" : mode !== "mesh" && mode !== "block"; });
      container.querySelector("[data-play]").innerHTML = playing ? "&#10073;&#10073; Pause" : "&#9654; Play";
      if ((phase === "loading" || phase === "error") && !windows().length) {
        var line = phase === "loading" ? LOADING : (loadError || "The hours did not load.");
        var attr = phase === "loading" ? 'data-loading="1"' : 'data-load-error="1"';
        var retry = phase === "error" ? ' <button type="button" data-retry="1">Try again</button>' : "";
        panel.innerHTML = "<p " + attr + ">" + esc(line) + retry + "</p>";
        foot.textContent = line;
        whenEl.textContent = "";
        drawStage();
        drawSpark();
        return;
      }
      var row = current();
      if (!row) {
        drawStage();
        drawSpark();
        panel.innerHTML = '<p data-empty="1">No stored window.</p>';
        foot.textContent = "No stored window.";
        whenEl.textContent = "";
        return;
      }
      followPaths();
      placeClouds();
      dots.share();
      drawStage();
      drawSpark();
      var banner = "";
      if (phase === "loading") banner = '<p data-loading="1">' + esc(LOADING) + "</p>";
      if (phase === "error" && loadError) banner = '<p data-load-error="1">' + esc(loadError) + ' <button type="button" data-retry="1">Try again</button></p>';
      var at = mode + "|" + basis + "|" + JSON.stringify(voyage) + "|" + ringPick;
      var top = at === panelAt ? panel.scrollTop : 0;
      panelAt = at;
      panel.innerHTML = banner + panelHtml(row);
      panel.scrollTop = top;
      whenEl.textContent = spanText(epoch(row.window_start), epoch(row.window_end));
      container.querySelector("[data-sub]").textContent = fmt(model.messages) + " messages, " + model.N + " organs, " + model.F + " " + (shownGrain() === "1h" ? "one-hour" : "six-hour") + " windows, "
        + dayText(model.t0) + " to " + dayText(model.t1 == null ? null : model.t1 - 1) + " (UTC). Every dot and line comes from a stored row.";
      var bits = [mode === "clouds" && grouped()
        ? "Groups, shares, names, colours and places are worked out for this page load, from the rows of " + dayText(model.t0) + " to " + dayText(model.t1 == null ? null : model.t1 - 1) + ". They can change later. They are not anatomy."
        : FEET[mode]];
      var gpuNote = gpuLensNote(timelineLens());
      if (gpuNote) bits.push(gpuNote);
      var stored = windows().filter(function (item) { return item && !item.gap && item.window_start; });
      var newest = stored.length ? stored[stored.length - 1] : null;
      var ago = newest ? Date.now() / 1000 - epoch(newest.window_end) : null;
      if (ago != null && !isNaN(ago)) bits.push("The newest stored window ended " + durText(Math.max(0, ago)) + " ago.");
      if (row.partial) bits.push(row.partial_label || PARTIAL);
      var gapLine = gapSentence(phase, row);
      if (gapLine) bits.push(gapLine);
      foot.textContent = bits.join(" ");
    }

    /* ---------- pointing ---------- */
    function pickHit(x, y) {
      var best = null;
      hits.forEach(function (hit) {
        var d = Math.sqrt((hit.x - x) * (hit.x - x) + (hit.y - y) * (hit.y - y));
        if (d < hit.r + 4 && (!best || hit.r < best.hit.r)) best = { hit: hit, d: d };
      });
      return best;
    }
    function tipHtml(hit) {
      var fr = model.frames[frame];
      if (hit.type === "cloud" || hit.type === "concept") {
        var list = hit.type === "cloud" ? place.clouds : place.concepts;
        var entry = list.filter(function (c) { return c.id === hit.id; })[0];
        if (!entry) return "";
        var n = Object.keys(entry.view.members).length;
        return "<b>" + esc(displayName(entry.view)) + "</b><br>" + (entry.mass > 0 ? esc(fmt(entry.mass)) + " " + unitWord() : grouped() ? "silent in this window" : "No token mass stored") + "<br><span>" + n + (grouped() ? " channels" : " members") + ". Click to go inside.</span>";
      }
      if (hit.type === "ring") {
        var count = 0;
        citesUpTo().forEach(function (c) { if (c.i === hit.id || c.j === hit.id) count += c.count; });
        return "<b>" + esc(kindText(model.ring[hit.id].name)) + "</b><br>" + (model.ring[hit.id].kind ? "cited " : "has cited ") + esc(fmt(count)) + " times so far";
      }
      if (hit.type === "channel") {
        var by = sendersOf(hit.id);
        return "<b>" + esc(channelText(hit.id)) + "</b><br>" + esc(fmt(place.members[hit.id] ? place.members[hit.id].mass : 0)) + " messages<br><span>sent by " + esc(by.slice(0, 4).join(", ")) + (by.length > 4 ? " and " + (by.length - 4) + " more" : "") + ". Click to open " + esc(by[0] || "") + ".</span>";
      }
      var i = model.index[normalize(hit.id)];
      var text = "<b>" + esc(hit.id) + "</b>";
      if (mode === "clouds" && place.members[hit.id] && place.members[hit.id].mass > 0) text += "<br>" + esc(fmt(place.members[hit.id].mass)) + " tokens";
      if (i !== undefined && fr && !fr.gap) text += "<br>" + esc(fmt(fr.act[i])) + " hops, " + fr.deg[i] + (fr.deg[i] === 1 ? " partner" : " partners");
      return text + "<br><span>Click to open.</span>";
    }
    function showTip(html, x, y) {
      tip.innerHTML = html;
      tip.style.display = "block";
      tip.style.left = Math.min(x + 14, Math.max(0, stageW - 270)) + "px";
      tip.style.top = Math.min(y + 14, Math.max(0, stageH - 70)) + "px";
    }
    function hideTip() { tip.style.display = "none"; }

    function openOrgan(name) {
      if (isDoor(name)) return;
      voyage = reduceVoyage(voyage, { type: "organ", id: name });
      organBody = null;
      hideTip();
      paint();
      loadOrgan(name);
    }
    function goHome() {
      ringPick = -1;
      voyage = reduceVoyage(null, { type: "home" });
      paint();
    }
    function backOut() {
      if (mode === "cites") { ringPick = -1; paint(); return; }
      if (voyage.correlationId) voyage = reduceVoyage(voyage, { type: "organ", id: voyage.organ });
      else if (voyage.organ && mode !== "clouds") { goHome(); return; }
      else if (voyage.organ && voyage.conceptId) voyage = reduceVoyage(voyage, { type: "concept", id: voyage.conceptId });
      else if ((voyage.organ || voyage.conceptId) && voyage.cloudId) voyage = reduceVoyage(voyage, { type: "cloud", id: voyage.cloudId });
      else { goHome(); return; }
      paint();
    }
    function goHit(hit) {
      if (!hit) { if (voyage.stage !== "clouds" || ringPick >= 0) backOut(); return; }
      if (hit.type === "ring") { ringPick = ringPick === hit.id ? -1 : hit.id; hideTip(); paint(); return; }
      if (hit.type === "channel") { var by = sendersOf(hit.id); if (by.length) openOrgan(by[0]); return; }
      if (hit.type === "organ") { openOrgan(hit.id); return; }
      voyage = reduceVoyage(voyage, { type: hit.type, id: hit.id });
      hideTip();
      paint();
    }

    function releasePointer(cancelled) {
      if (!pointer) return;
      suppressClick = !cancelled && pointer.moved;
      pointer = null;
    }
    canvas.addEventListener("pointerdown", function (event) {
      var rect = canvas.getBoundingClientRect();
      pointer = { x: event.clientX - rect.left, y: event.clientY - rect.top, yaw: cam.yaw, pitch: cam.pitch, moved: false };
      cam.auto = false;
      if (canvas.setPointerCapture && event.pointerId != null) { try { canvas.setPointerCapture(event.pointerId); } catch (err) { /* a synthetic event has no pointer */ } }
    });
    canvas.addEventListener("pointermove", function (event) {
      var rect = canvas.getBoundingClientRect();
      var x = event.clientX - rect.left;
      var y = event.clientY - rect.top;
      if (pointer) {
        var dx = x - pointer.x;
        var dy = y - pointer.y;
        if (Math.abs(dx) > 5 || Math.abs(dy) > 5) pointer.moved = true;
        cam.yaw = pointer.yaw + dx * 0.006;
        cam.pitch = Math.max(-1.35, Math.min(1.35, pointer.pitch + dy * 0.006));
        hideTip();
        return;
      }
      var found = pickHit(x, y);
      hoverHit = found ? found.hit : null;
      if (hoverHit) showTip(tipHtml(hoverHit), x, y); else hideTip();
    });
    canvas.addEventListener("pointerup", function () { releasePointer(false); });
    canvas.addEventListener("pointercancel", function () { releasePointer(true); });
    canvas.addEventListener("pointerleave", function () { if (!pointer) { hoverHit = null; hideTip(); } });
    canvas.addEventListener("wheel", function (event) {
      if (event.preventDefault) event.preventDefault();
      cam.auto = false;
      cam.goal = Math.max(180, Math.min(3000, cam.goal * Math.exp((event.deltaY || 0) * 0.0012)));
    }, { passive: false });
    canvas.addEventListener("click", function (event) {
      if (suppressClick) { suppressClick = false; return; }
      var rect = canvas.getBoundingClientRect();
      var found = pickHit(event.clientX - rect.left, event.clientY - rect.top);
      goHit(found && found.hit);
    });

    /* ---------- controls ---------- */
    var organTimer = null;
    function setFrame(next) {
      var list = windows();
      if (!list.length) return;
      next = Math.max(0, Math.min(list.length - 1, next));
      var oldKey = voyage.cloudId ? keyOf(frame, voyage.cloudId) : null;
      frame = next;
      slider.value = String(frame);
      if (voyage.organ) {
        voyage = reduceVoyage(voyage, { type: "organ", id: voyage.organ });
        organBody = null;
        root.clearTimeout(organTimer);
        organTimer = root.setTimeout(function () { if (voyage.organ) loadOrgan(voyage.organ); }, 500);
      }
      if (voyage.cloudId) {
        /* follow the cloud into the next window; leave it when it is gone */
        var same = cloudsAt(frame).map(function (c) { return c.concept_id; }).filter(function (id) { return keyOf(frame, id) === oldKey; })[0];
        if (!same) voyage = voyage.organ ? reduceVoyage(reduceVoyage(null, { type: "home" }), { type: "organ", id: voyage.organ }) : reduceVoyage(null, { type: "home" });
        else if (same !== voyage.cloudId) {
          var organ = voyage.organ;
          voyage = reduceVoyage(voyage, { type: "cloud", id: same });
          if (organ) voyage = reduceVoyage(voyage, { type: "organ", id: organ });
        }
      }
      paint();
      kickLoop();
    }

    slider.addEventListener("input", function () { playing = false; setFrame(Number(slider.value) || 0); });
    spark.addEventListener("click", function (event) {
      var rect = spark.getBoundingClientRect();
      if (rect.width) { playing = false; setFrame(Math.floor((event.clientX - rect.left) / rect.width * windows().length)); }
    });

    function setFull(on) {
      container.classList.toggle("mind-atlas-full", on);
      var button = container.querySelector("[data-full]");
      button.textContent = on ? "Exit full screen" : "Full screen";
      button.setAttribute("aria-pressed", on ? "true" : "false");
      var doc = root.document;
      if (on && container.requestFullscreen) {
        try { var asked = container.requestFullscreen(); if (asked && asked.catch) asked.catch(function () { /* the class alone still fills the window */ }); } catch (err) { /* same */ }
      }
      if (!on && doc.fullscreenElement === container && doc.exitFullscreen) doc.exitFullscreen();
      paint();
      kickLoop();
    }
    if (root.document) {
      root.document.addEventListener("fullscreenchange", function () {
        if (!root.document.fullscreenElement && container.classList.contains("mind-atlas-full")) setFull(false);
      });
      root.document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && container.classList.contains("mind-atlas-full")) setFull(false);
      });
      root.document.addEventListener("visibilitychange", function () { kickLoop(); });
    }

    container.querySelector("[data-lens]").addEventListener("change", function (event) { lens = event.target.value; paint(); });
    container.addEventListener("click", function (event) {
      var button = event.target && event.target.closest ? event.target.closest("button") : null;
      if (!button || !container.contains(button)) return;
      function has(name) { return button.hasAttribute("data-" + name); }
      function get(name) { return button.getAttribute("data-" + name); }
      if (has("home")) goHome();
      else if (has("cloud")) goHit({ type: "cloud", id: get("cloud") });
      else if (has("concept")) goHit({ type: "concept", id: get("concept") });
      else if (has("organ")) openOrgan(get("organ"));
      else if (has("tract")) {
        voyage = reduceVoyage(voyage, { type: "tract", id: get("tract") });
        tractBody = null;
        paint();
        loadTract(get("tract"));
      } else if (has("ref")) {
        voyage = reduceVoyage(voyage, { type: "row", ref: get("ref") });
        dossier = null;
        paint();
        loadRow(get("ref"));
      } else if (has("hide")) { hidden[get("hide")] = !hidden[get("hide")]; paint(); }
      else if (has("retry")) refresh(true);
      else if (has("show")) {
        show[get("show")] = !show[get("show")];
        paint();
      } else if (has("basis")) {
        basis = get("basis");
        hidden = {};
        voyage = reduceVoyage(null, { type: "home" });
        dots.reset();
        paint();
      }
      else if (has("grain")) {
        grain = grain === "6h" ? "1h" : "6h";
        button.setAttribute("aria-pressed", grain === "1h" ? "true" : "false");
        playing = false;
        voyage = reduceVoyage(null, { type: "home" });
        refresh(false);
      } else if (has("zoom")) {
        if (get("zoom") === "home") { goalKey = ""; syncGoal(); goHome(); }
        else { cam.auto = false; cam.goal = Math.max(180, Math.min(3000, cam.goal * (get("zoom") === "in" ? 0.8 : 1.25))); }
        kickLoop();
      } else if (has("play")) {
        playing = !playing;
        if (playing && frame >= windows().length - 1) setFrame(0);
        playAt = 0;
        paint();
        kickLoop();
      } else if (has("full")) setFull(!container.classList.contains("mind-atlas-full"));
      else if (has("view")) {
        var tabs = root.document.getElementById("ekgAtlasTabs");
        var tab = tabs && tabs.querySelector('[data-ekg-tab="' + get("view") + '"]');
        if (tab) tab.click(); else setMode(get("view"));
      }
    });

    /* ---------- loop: only while the card is on screen ---------- */
    var looping = false;
    function visible() {
      return started && onScreen && !container.classList.contains("hidden") && !(root.document && root.document.hidden);
    }
    function frameLoop(now) {
      if (!visible()) { looping = false; return; }
      var dt = 0.016;
      if (typeof now === "number" && lastFrame) dt = Math.min(0.05, Math.max(0, (now - lastFrame) / 1000));
      if (typeof now === "number") lastFrame = now;
      clock += dt;
      if (!reduceMotion && cam.auto) cam.yaw += dt * 0.05;
      cam.dist += (cam.goal - cam.dist) * 0.1;
      var look = mode === "clouds" ? camLook : { x: 0, y: 0, z: 0 };
      var sel = mode === "mesh" ? picked() : -1;
      if (sel >= 0) look = { x: sim.x[sel], y: sim.y[sel], z: sim.z[sel] };
      cam.tx += (look.x - cam.tx) * 0.08;
      cam.ty += (look.y - cam.ty) * 0.08;
      cam.tz += (look.z - cam.tz) * 0.08;
      if (playing && windows().length) {
        if (!playAt) playAt = now;
        else if (now - playAt > 1100) {
          playAt = now;
          if (frame >= windows().length - 1) { playing = false; paint(); } else setFrame(frame + 1);
        }
      }
      if (mode === "clouds") dots.step(clock, false);
      else if (mode === "mesh") { blendMesh(); simTick(); if (show.paths) stepPath(dt); }
      drawStage();
      if (root.requestAnimationFrame) root.requestAnimationFrame(frameLoop);
      else looping = false;
    }
    function kickLoop() {
      if (looping || !visible() || !root.requestAnimationFrame) return;
      looping = true;
      lastFrame = 0;
      root.requestAnimationFrame(frameLoop);
    }
    if (typeof root.ResizeObserver === "function") {
      try { new root.ResizeObserver(function () { if (started) { fit(); drawStage(); drawSpark(); } }).observe(container); } catch (err) { /* the test has no observer */ }
    }
    if (typeof root.IntersectionObserver === "function") {
      try { new root.IntersectionObserver(function (seen) { onScreen = seen[seen.length - 1].isIntersecting; kickLoop(); }).observe(container); } catch (err) { /* same */ }
    }

    var started = false;
    function ensure() {
      var first = !started;
      if (first) started = true;
      kickLoop();
      if (first || phase === "error") refresh(false);
    }
    function setMode(next) {
      if (mode !== next) { mode = next; hoverHit = null; hideTip(); }
      ensure();
      paint();
      kickLoop();
    }
    bindTabs(function (next) {
      if (next === "sky") return;
      setMode(next);
    });
    if (fixture) ensure();
  }

  function bindTabs(onAtlas) {
    var tabs = document.getElementById("ekgAtlasTabs");
    if (!tabs || tabs.dataset.bound) return;
    tabs.dataset.bound = "1";
    tabs.addEventListener("click", function (event) {
      var button = event.target.closest("[data-ekg-tab]");
      if (!button) return;
      var name = button.getAttribute("data-ekg-tab");
      selectTab(name);
      if (name !== "sky") onAtlas(name);
    });
  }

  function selectTab(name) {
    var sky = document.getElementById("innerSkyFrame");
    var atlas = document.getElementById("mindAtlas");
    var brain = document.getElementById("stateVisualizerContainer");
    var preview = document.getElementById("biometricsPreviewContainer");
    document.querySelectorAll("#ekgAtlasTabs [data-ekg-tab]").forEach(function (button) {
      var on = button.getAttribute("data-ekg-tab") === name;
      button.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (root.document) {
      var EventCtor = root.CustomEvent || CustomEvent;
      root.document.dispatchEvent(new EventCtor("ekg-show-brain"));
    }
    if (brain) brain.classList.remove("hidden");
    if (preview) preview.classList.add("hidden");
    if (name === "sky") {
      if (sky) sky.classList.remove("hidden");
      if (atlas) atlas.classList.add("hidden");
      return;
    }
    if (sky) sky.classList.add("hidden");
    if (atlas) atlas.classList.remove("hidden");
  }

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.OrionMindAtlas = api;
  if (root.document) {
    root.document.addEventListener("DOMContentLoaded", function () {
      var el = root.document.getElementById("mindAtlas");
      if (el) mount(el, {});
    });
  }
})(typeof window !== "undefined" ? window : globalThis);
