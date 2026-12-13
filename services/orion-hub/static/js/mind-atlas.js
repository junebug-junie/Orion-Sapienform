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

  function drawnWeight(contact, lens) {
    if (contact && contact.weight != null && contact.weight !== "") return Number(contact.weight) || 0;
    return lensWeight(contact, lens);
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

  function massShares(rows) {
    var sum = 0;
    (rows || []).forEach(function (row) { sum += Math.max(0, Number(row && row.mass) || 0); });
    return (rows || []).map(function (row) {
      var mass = Math.max(0, Number(row && row.mass) || 0);
      return sum > 0 ? mass / sum : null;
    });
  }

  function stepCam(state, dt, auto) {
    var step = Math.max(0, Number(dt) || 0);
    var yaw = Number(state && state.yaw) || 0;
    var clock = Number(state && state.clock) || 0;
    if (auto) yaw += step * 0.72;
    return { yaw: yaw, clock: clock + step, dt: step };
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

  function sparkMark(windowRow, lens) {
    if (!windowRow || windowRow.gap) return { kind: "gap", weight: null, label: (windowRow && windowRow.label) || GAP };
    var weight = 0;
    if ((lens || "tokens") === "tokens") {
      var sawCloud = false;
      (windowRow.concepts || []).forEach(function (concept) {
        if (concept.level === 1) {
          sawCloud = true;
          weight += Number(concept.mass) || 0;
        }
      });
      if (!sawCloud) {
        (windowRow.concepts || []).forEach(function (concept) {
          if (concept.level === 0 && concept.event !== "died") weight += Number(concept.mass) || 0;
        });
      }
    } else {
      (windowRow.contacts || []).forEach(function (contact) {
        if (keepContact(contact)) weight += drawnWeight(contact, lens);
      });
    }
    return {
      kind: windowRow.partial ? "partial" : "stored",
      weight: weight,
      label: windowRow.partial ? (windowRow.partial_label || PARTIAL) : null,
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

  function windowAge(iso, nowMs) {
    var t = Date.parse(iso);
    if (!iso || !isFinite(t)) return null;
    return { start: iso, hours: Math.round((nowMs - t) / 3600000) };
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

  function colorFor(id) {
    var text = String(id || "");
    var n = 0;
    for (var i = 0; i < text.length; i++) n = (n * 33 + text.charCodeAt(i)) >>> 0;
    return COL[n % COL.length];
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
    ".mind-atlas{display:flex;flex-direction:column;height:100%;min-height:0;color:#efefef;font:12px/1.45 sans-serif}",
    ".mind-atlas-tools,.mind-atlas-spark,.mind-atlas-foot,.mind-atlas input{flex-shrink:0}",
    ".mind-atlas-tools{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px}",
    ".mind-atlas-tools-label{color:#9c9c9c}",
    ".mind-atlas button{font:inherit;color:#efefef;background:#24354a;border:1px solid rgba(255,255,255,.2);border-radius:6px;padding:2px 8px;cursor:pointer}",
    ".mind-atlas-main{display:flex;flex:1;min-height:0;gap:8px}",
    ".mind-atlas-stage{position:relative;flex:1;min-width:0;min-height:160px;background:#191919;border:1px solid rgba(255,255,255,.10);border-radius:10px;overflow:hidden}",
    ".mind-atlas-stage canvas{width:100%;height:100%;display:block;cursor:grab;touch-action:none}",
    ".mind-atlas-stage canvas.mind-atlas-drag{cursor:grabbing}",
    ".mind-atlas-tip{position:absolute;pointer-events:none;display:none;z-index:2;max-width:260px;background:#0b0b0b;border:1px solid rgba(255,255,255,.10);border-radius:7px;padding:6px 9px;font-size:12px}",
    ".mind-atlas-tip span{color:#9c9c9c}",
    ".mind-atlas-zoom{position:absolute;right:10px;top:10px;display:flex;flex-direction:column;gap:4px}",
    ".mind-atlas-zoom button{width:32px;height:32px;padding:0;font-size:17px;line-height:1}",
    ".mind-atlas-hint{position:absolute;left:12px;bottom:10px;color:#9c9c9c;font-size:12px;pointer-events:none}",
    ".mind-atlas-panel{width:34%;min-width:180px;overflow:auto;padding-right:4px}",
    ".mind-atlas-narrow .mind-atlas-main{flex-direction:column}",
    ".mind-atlas-narrow .mind-atlas-panel{width:auto;min-width:0;max-height:40%}",
    ".mind-atlas-crow{display:grid;grid-template-columns:1fr auto;gap:2px 8px;align-items:center;padding:6px 0;border-bottom:1px solid #303030}",
    ".mind-atlas-crow button{text-align:left;background:transparent;border-color:transparent;padding:0;font-weight:600}",
    ".mind-atlas-sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:-1px}",
    ".mind-atlas-bar{grid-column:1/-1;height:6px;background:#303030;border-radius:3px;overflow:hidden}",
    ".mind-atlas-bar i{display:block;height:100%}",
    ".mind-atlas-crow small{grid-column:1/-1;color:#9c9c9c}",
    ".mind-atlas-notes{color:#9c9c9c;margin-top:12px}",
    ".mind-atlas-spark{width:100%;height:36px;margin-top:6px}",
    ".mind-atlas-foot{color:#9c9c9c;margin:4px 0 0}",
    ".mind-atlas-crumb{color:#9c9c9c}",
  ].join("");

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
    drawnWeight: drawnWeight,
    displayName: displayName,
    notLookedLine: notLookedLine,
    partialDetail: partialDetail,
    gpuLensNote: gpuLensNote,
    windowAge: windowAge,
    STORED_RAILS: STORED_RAILS,
    NOT_LOOKED: NOT_LOOKED,
    UNNAMED: UNNAMED,
    keepContact: keepContact,
    memberShares: memberShares,
    stepCam: stepCam,
    massShares: massShares,
    cloudMassUnit: cloudMassUnit,
    stepCaption: stepCaption,
    conceptView: conceptView,
    sparkMark: sparkMark,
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
    var lens = "tokens";
    var mode = "clouds";
    var frame = 0;
    var body = null;
    var voyage = reduceVoyage(null, { type: "home" });
    var organBody = null;
    var tractBody = null;
    var dossier = null;
    var hits = [];
    var phase = "idle";
    var requestId = 0;
    var loadError = null;
    var inflight = null;
    var reduceMotion = root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var cam = { yaw: 0.6, pitch: 0.3, dist: 900, goal: 900, tx: 0, ty: 0, tz: 0, auto: true };
    var camLook = { x: 0, y: 0, z: 0 };
    var goalKey = "";
    var clock = 0;
    var lastFrame = 0;
    var hoverHit = null;
    var pointer = null;
    var suppressClick = false;
    var dotPool = null;
    var dotKey = "";
    var stageW = 320;
    var stageH = 240;
    var DOTS = 1600;

    container.innerHTML = ""
      + '<div class="mind-atlas">'
      + '  <div class="mind-atlas-tools">'
      + '    <span class="mind-atlas-tools-label">Lens</span>'
      + '    <button type="button" data-lens="tokens" aria-pressed="true">Tokens</button>'
      + '    <button type="button" data-lens="gpu" aria-pressed="false">GPU seconds</button>'
      + '    <button type="button" data-lens="messages" aria-pressed="false">Messages</button>'
      + '    <button type="button" data-grain="1h" aria-pressed="false">1 hour zoom</button>'
      + "  </div>"
      + '  <div class="mind-atlas-main">'
      + '    <div class="mind-atlas-stage">'
      + '      <canvas data-canvas="1" aria-label="Mind atlas. A cloud of dots. Each dot is a share of the tokens."></canvas>'
      + '      <div class="mind-atlas-tip" data-tip="1"></div>'
      + '      <div class="mind-atlas-zoom">'
      + '        <button type="button" data-zoom="in" aria-label="Zoom in">+</button>'
      + '        <button type="button" data-zoom="out" aria-label="Zoom out">&minus;</button>'
      + '        <button type="button" data-zoom="home" aria-label="Reset view">&#8962;</button>'
      + "      </div>"
      + '      <div class="mind-atlas-hint" data-hint="1">Every dot is a share of the tokens. Click a cloud to go inside. Click empty space to come back out.</div>'
      + "    </div>"
      + '    <aside class="mind-atlas-panel" data-panel="1"></aside>'
      + "  </div>"
      + '  <canvas data-spark="1" class="mind-atlas-spark" aria-hidden="true"></canvas>'
      + '  <input data-slider="1" type="range" min="0" max="0" value="0" aria-label="Time window">'
      + '  <p class="mind-atlas-foot" data-foot="1"></p>'
      + "</div>";

    var canvas = container.querySelector("[data-canvas]");
    var panel = container.querySelector("[data-panel]");
    var spark = container.querySelector("[data-spark]");
    var slider = container.querySelector("[data-slider]");
    var foot = container.querySelector("[data-foot]");
    var ctx = canvas.getContext("2d");
    var sctx = spark.getContext("2d");

    function windows() {
      return (body && body.windows) || [];
    }

    function current() {
      return windows()[frame] || null;
    }

    function unit() {
      if (lens === "gpu") return "GPU seconds";
      if (lens === "messages") return "messages";
      return "tokens";
    }

    function apply(next, keepPlace) {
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
      var query = "/api/mind-atlas/windows?grain=" + encodeURIComponent(grain) + "&lens=" + encodeURIComponent(lens);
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
      }).catch(function (err) {
        if (mine !== requestId) return finish(null);
        phase = "error";
        loadError = "The hours did not load.";
        paint();
        return finish(null);
      });
    }

    function loadOrgan(name) {
      if (fixture && fixture.organs && fixture.organs[name]) {
        organBody = fixture.organs[name];
        paint();
        return Promise.resolve(organBody);
      }
      var row = current();
      var query = "/api/mind-atlas/organ/" + encodeURI(name)
        + "?grain=" + encodeURIComponent(grain) + "&lens=" + encodeURIComponent(lens);
      if (row && row.window_start) query += "&from=" + encodeURIComponent(row.window_start);
      if (row && row.window_end) query += "&to=" + encodeURIComponent(row.window_end);
      return fetch(query).then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      }).then(function (payload) {
        organBody = payload;
        paint();
      }).catch(function () {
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
      return fetch("/api/mind-atlas/tract/" + encodeURIComponent(id)).then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      }).then(function (payload) {
        tractBody = payload;
        paint();
      }).catch(function () {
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
      return fetch("/api/inner-sky/explain?ref=" + encodeURIComponent(ref)).then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      }).then(function (payload) {
        dossier = payload;
        paint();
      }).catch(function () {
        dossier = { title: "This source row did not open." };
        paint();
      });
    }

    function cloudsOf(row) {
      return ((row && row.concepts) || []).filter(function (concept) {
        return concept.level === 1;
      }).map(conceptView);
    }

    function conceptsIn(row, cloud) {
      var ids = {};
      (cloud.parent_ids || []).forEach(function (id) { ids[id] = 1; });
      return ((row && row.concepts) || []).filter(function (concept) {
        return concept.level === 0 && ids[concept.concept_id];
      }).map(conceptView);
    }

    function fit() {
      var width = container.clientWidth || 0;
      container.classList.toggle("mind-atlas-narrow", width > 0 && width < 520);
    }

    function syncGoal() {
      var key = voyage.stage + "|" + (voyage.cloudId || "") + "|" + (voyage.conceptId || "");
      if (key === goalKey) return;
      goalKey = key;
      if (!voyage.cloudId) cam.goal = 900;
      else if (!voyage.conceptId) cam.goal = 620;
      else cam.goal = 330;
    }

    function setHint() {
      var hint = container.querySelector("[data-hint]");
      if (!hint) return;
      hint.textContent = mode === "clouds"
        ? "Every dot is a share of the tokens. Click a cloud to go inside. Click empty space to come back out."
        : "The list beside the picture is the same hour.";
    }

    function paint() {
      fit();
      syncGoal();
      setHint();
      if ((phase === "loading" || phase === "error") && !windows().length) {
        var line = phase === "loading" ? LOADING : (loadError || "The hours did not load.");
        var attr = phase === "loading" ? "data-loading=\"1\"" : "data-load-error=\"1\"";
        var retry = phase === "error" ? " <button type=\"button\" data-retry=\"1\">Try again</button>" : "";
        panel.innerHTML = "<p " + attr + ">" + esc(line) + retry + "</p>";
        foot.textContent = line;
        drawStage(null);
        drawSpark();
        return;
      }
      var row = current();
      if (!row) {
        drawStage(null);
        drawSpark();
        panel.innerHTML = "<p data-empty=\"1\">No stored window.</p>";
        foot.textContent = "No stored window.";
        return;
      }
      drawStage(row);
      drawSpark();
      var banner = "";
      if (phase === "loading") banner = "<p data-loading=\"1\">" + esc(LOADING) + "</p>";
      if (phase === "error" && loadError) banner = "<p data-load-error=\"1\">" + esc(loadError) + " <button type=\"button\" data-retry=\"1\">Try again</button></p>";
      panel.innerHTML = banner + panelHtml(row);
      var mark = sparkMark(row, lens);
      var when = row ? (row.window_start || "") : "";
      var bits = [grain === "1h" ? "One hour is a zoom." : "Six hours is the map."];
      if (mode === "clouds") bits.push("Clouds are the token partition.");
      bits.push("Lens: " + unit() + ".");
      var gpuNote = gpuLensNote(lens);
      if (gpuNote) bits.push(gpuNote);
      var stored = windows().filter(function (item) { return item && !item.gap && item.window_start; });
      var newest = stored.length ? stored[stored.length - 1] : null;
      var age = newest ? windowAge(newest.window_start, Date.now()) : null;
      if (age) bits.push("Newest stored window " + age.start + ", " + age.hours + " hours old.");
      if (mark.kind === "partial") bits.push(mark.label);
      var gapLine = gapSentence(phase, row);
      if (gapLine) bits.push(gapLine);
      if (row && !row.gap) {
        bits.push(NO_PATH + ": " + share(row.no_correlation_share) + ".");
        bits.push(UNMATCHED + ": " + share(row.unmatched_share) + ".");
      }
      foot.textContent = when + " " + bits.join(" ");
    }

    function share(value) {
      if (value == null || value === "") return "unknown";
      return (Number(value) * 100).toFixed(1) + "%";
    }

    function panelHtml(row) {
      if (!row) return "<p>No stored window.</p>";
      if (row.gap) return "<p data-gap=\"1\">" + esc(row.label || GAP) + "</p>";
      return voyageHtml(row) + notesHtml(row);
    }

    function notesHtml(row) {
      var html = '<div class="mind-atlas-notes">';
      if (row.partial) html += "<p data-partial=\"1\">" + esc(partialDetail(row)) + "</p>";
      html += "<p>" + esc(NO_PATH) + ": <b>" + esc(share(row.no_correlation_share)) + "</b></p>";
      html += "<p>" + esc(UNMATCHED) + ": <b>" + esc(share(row.unmatched_share)) + "</b></p>";
      html += "<p>Unattributed share: <b>" + esc(share(row.unattributed_share)) + "</b></p>";
      measureLine(row).forEach(function (line) { html += "<p>" + esc(line) + "</p>"; });
      if (row.roles && Object.keys(row.roles).length) {
        var roles = Object.keys(row.roles).map(function (key) { return key + " " + row.roles[key]; }).join(", ");
        html += "<p>Roles, as counts in this window: " + esc(roles) + ".</p>";
      }
      if ((row.dark_rails || []).length) html += "<p>" + esc(STORED_RAILS) + "</p>";
      darkRails(row).forEach(function (rail) {
        html += "<p data-dark=\"1\">Unlit. " + esc(rail.label) + ".</p>";
      });
      html += "</div>";
      return html;
    }

    function voyageHtml(row) {
      var html = '<p class="mind-atlas-crumb"><button type="button" data-home="1">Clouds</button>';
      if (voyage.cloudId) html += " / " + esc(nameOf(row, voyage.cloudId));
      if (voyage.conceptId) html += " / " + esc(nameOf(row, voyage.conceptId));
      if (voyage.organ) html += " / " + esc(voyage.organ);
      html += "</p>";
      if (voyage.stage === "clouds") {
        var clouds = cloudsOf(row);
        var total = 0;
        var biggest = null;
        clouds.forEach(function (cloud) {
          total += cloud.mass;
          if (!biggest || cloud.mass > biggest.mass) biggest = cloud;
        });
        html += "<p>Each cloud is a token group. The name is the heaviest members, not a topic. One dot is a share of those tokens. Click a cloud to go inside.</p>";
        if (biggest && total > 0) {
          html += "<p>Biggest cloud: " + esc(displayName(biggest)) + " at " + esc(pct(biggest.mass / total)) + " of the token groups.</p>";
          html += "<p>Those percents leave out unattributed work. That number is under the list.</p>";
        } else if (biggest) {
          html += "<p>No token mass in this window.</p>";
        }
        if (!clouds.length) html += "<p>No token groups in this window.</p>";
        clouds.forEach(function (cloud) {
          var shareOf = total > 0 ? cloud.mass / total : null;
          var color = colorFor(cloud.concept_id);
          html += '<div class="mind-atlas-crow">'
            + '<button type="button" data-cloud="' + esc(cloud.concept_id) + '"><i class="mind-atlas-sw" style="background:' + color + '"></i>'
            + esc(displayName(cloud)) + "</button>"
            + "<span>" + (shareOf == null ? "" : esc(pct(shareOf))) + "</span>"
            + '<div class="mind-atlas-bar"><i style="width:' + ((shareOf || 0) * 100).toFixed(1) + "%;background:" + color + '"></i></div>'
            + "<small>" + esc(fmt(cloud.mass)) + " " + esc(cloudMassUnit()) + "</small>"
            + "</div>";
        });
        (row.concepts || []).forEach(function (concept) {
          if (concept.level !== 0) return;
          html += "<p>Family " + esc(concept.event) + ": " + esc(concept.name || concept.concept_id) + ".</p>";
        });
        return html;
      }
      if (voyage.stage === "cloud") {
        var cloud = findConcept(row, voyage.cloudId);
        html += "<p>" + esc(cloud ? cloud.event_note || CLOUD_BORN : "") + "</p>";
        var innerConcepts = conceptsIn(row, cloud || { parent_ids: [] });
        if (innerConcepts.length && innerConcepts.every(function (concept) { return !(Number(concept.mass) > 0); })) {
          html += "<p>No token mass stored for these groups.</p>";
        }
        innerConcepts.forEach(function (concept) {
          html += '<p><button type="button" data-concept="' + esc(concept.concept_id) + '">' + esc(displayName(concept))
            + "</button> " + esc(fmt(concept.mass)) + " " + esc(cloudMassUnit()) + ". " + esc(concept.event) + "</p>";
        });
        return html;
      }
      if (voyage.stage === "concept") {
        var concept = conceptView(findConcept(row, voyage.conceptId) || { members: {}, level: 0 });
        var parts = memberShares(concept.members);
        if (parts.length && parts.every(function (part) { return part.share == null; })) {
          html += "<p>No member weights stored.</p>";
        }
        parts.forEach(function (part) {
          html += '<p><button type="button" data-organ="' + esc(part.name) + '">' + esc(part.name) + "</button>";
          if (part.share != null) html += " " + esc(pct(part.share)) + " of this group.";
          html += "</p>";
        });
        return html;
      }
      if (voyage.stage === "organ") {
        if (!organBody) return html + "<p>Loading this organ.</p>";
        if (organBody.error) return html + "<p data-organ-error=\"1\">" + esc(organBody.error) + "</p>";
        if (organBody.tracts_capped) html += "<p>This list is cut at 20 paths.</p>";
        if ((organBody.siblings || []).length) {
          html += "<p>Also stored, not this node: " + esc(organBody.siblings.join(", ")) + ".</p>";
        }
        (organBody.tracts || []).forEach(function (tract) {
          var note = tract.has_source === false ? " (no source row)" : "";
          html += '<p><button type="button" data-tract="' + esc(tract.correlation_id) + '">' + esc(tract.correlation_id) + "</button>" + esc(note) + "</p>";
        });
        (organBody.cite_gaps || []).forEach(function (gap) {
          html += "<p data-cite-gap=\"1\">" + esc(gap.label || CITE_GAP) + "</p>";
          (gap.near || []).forEach(function (near) {
            html += "<p>" + esc(near.label || NEAR) + "</p>";
          });
        });
        (organBody.contacts || []).forEach(function (contact) {
          if (contact.rail !== "cite" || !contact.latency_means) return;
          html += "<p>" + esc(contact.latency_means) + "</p>";
        });
        if (!(organBody.tracts || []).length && !(organBody.cite_gaps || []).length && !(organBody.contacts || []).length) {
          html += "<p data-organ-empty=\"1\">No tract in this window, and no contact row for this name.</p>";
        } else if (!(organBody.tracts || []).length && !(organBody.cite_gaps || []).length) {
          html += "<p>No tract in this window.</p>";
        }
        return html;
      }
      if (voyage.stage === "tract" || voyage.stage === "row") {
        if (!tractBody) return html + "<p>Loading this tract.</p>";
        if (tractBody.error) return html + "<p data-tract-error=\"1\">" + esc(tractBody.error) + "</p>";
        html += "<p data-order=\"1\">" + esc(tractBody.order_note || ORDER_NOTE) + "</p>";
        (tractBody.segments || []).forEach(function (segment) {
          var line = attachedNothing(segment);
          if (line) html += "<p data-model-work=\"1\">" + esc(line) + "</p>";
          var missed = notLookedLine(segment);
          if (!line && missed) html += "<p data-not-looked=\"1\">" + esc(missed) + "</p>";
          (segment.steps || []).forEach(function (step) {
            var caption = stepCaption(step);
            if (!caption) return;
            html += "<p>" + esc(caption) + "</p>";
          });
        });
        (tractBody.source_rows || []).forEach(function (source) {
          html += '<p><button type="button" data-ref="' + esc(source.ref) + '">' + esc(source.ref) + "</button></p>";
        });
        if (tractBody.source_capped) html += "<p>Showing 12 source rows. The list is cut.</p>";
        if (!(tractBody.source_rows || []).length) html += "<p>No source row on this path.</p>";
        if (voyage.stage === "row") {
          if (!dossier) html += "<p>Loading the source row.</p>";
          else html += "<p data-source-row=\"1\">" + esc(dossier.title || dossier.plain || voyage.ref) + "</p>";
        }
        return html;
      }
      return html;
    }

    function findConcept(row, id) {
      var found = null;
      ((row && row.concepts) || []).forEach(function (concept) {
        if (concept.concept_id === id) found = concept;
      });
      return found;
    }

    function nameOf(row, id) {
      var concept = findConcept(row, id);
      return displayName(concept) || id || "";
    }

    function drawStage(row) {
      var rect = canvas.parentNode.getBoundingClientRect();
      var w = Math.max(80, rect.width || 320);
      var h = Math.max(80, rect.height || 240);
      var dpr = Math.min(2, root.devicePixelRatio || 1);
      stageW = w;
      stageH = h;
      var nextW = Math.round(w * dpr);
      var nextH = Math.round(h * dpr);
      if (canvas.width !== nextW || canvas.height !== nextH) {
        canvas.width = nextW;
        canvas.height = nextH;
      }
      if (ctx.setTransform) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#191919";
      ctx.fillRect(0, 0, w, h);
      hits = [];
      if (!row) return;
      if (row.gap) {
        ctx.fillStyle = "#9c9c9c";
        ctx.font = "14px sans-serif";
        ctx.fillText(row.label || GAP, 16, h / 2);
        return;
      }
      if (mode === "mesh") drawMesh(ctx, w, h, row);
      else if (mode === "block") drawBlock(ctx, w, h);
      else if (mode === "cites") drawCites(ctx, w, h, row);
      else drawClouds(ctx, w, h, row);
    }

    function project(x, y, z, w, h) {
      x -= cam.tx;
      y -= cam.ty;
      z -= cam.tz;
      var yawCos = Math.cos(cam.yaw);
      var yawSin = Math.sin(cam.yaw);
      var pitchCos = Math.cos(cam.pitch);
      var pitchSin = Math.sin(cam.pitch);
      var x1 = x * yawCos - z * yawSin;
      var z1 = x * yawSin + z * yawCos;
      var y1 = y * pitchCos - z1 * pitchSin;
      var z2 = y * pitchSin + z1 * pitchCos;
      var depth = cam.dist + z2;
      if (depth < 40) return null;
      var scale = (Math.min(w, h) * 1.02) / depth;
      return [w / 2 + x1 * scale, h / 2 - y1 * scale, scale, depth];
    }

    function layoutClouds(row) {
      var clouds = cloudsOf(row);
      var shares = massShares(clouds);
      var radius = clouds.length <= 1 ? 0 : 240;
      return clouds.map(function (cloud, index) {
        var point = fibPoint(index, clouds.length, radius);
        return {
          id: cloud.concept_id,
          name: displayName(cloud),
          mass: cloud.mass,
          share: shares[index],
          x: point.x,
          y: point.y,
          z: point.z,
          color: colorFor(cloud.concept_id),
          concept: cloud,
        };
      });
    }

    function layoutChildren(parent, kids) {
      var shares = massShares(kids);
      var radius = kids.length <= 1 ? 0 : 78;
      return kids.map(function (kid, index) {
        var point = fibPoint(index, kids.length, radius);
        var share = shares[index];
        return {
          id: kid.concept_id,
          name: displayName(kid),
          mass: kid.mass,
          share: share,
          x: parent.x + point.x,
          y: parent.y + point.y,
          z: parent.z + point.z,
          color: parent.color,
          concept: kid,
        };
      });
    }

    function layoutMembers(parent, concept) {
      var parts = memberShares(concept && concept.members);
      var radius = parts.length <= 1 ? 0 : 42;
      return parts.map(function (part, index) {
        var point = fibPoint(index, parts.length, radius);
        return {
          id: part.name,
          name: part.name,
          mass: part.weight,
          share: part.share,
          x: parent.x + point.x,
          y: parent.y + point.y,
          z: parent.z + point.z,
          color: parent.color,
        };
      });
    }

    function dotGroups(row) {
      var clouds = layoutClouds(row);
      var selected = null;
      clouds.forEach(function (cloud) {
        if (cloud.id === voyage.cloudId) selected = cloud;
      });
      var groups = [];
      clouds.forEach(function (cloud) {
        var inside = selected && cloud.id === selected.id && voyage.cloudId;
        if (inside && voyage.conceptId) {
          var kids = layoutChildren(cloud, conceptsIn(row, cloud.concept));
          var focus = null;
          kids.forEach(function (kid) {
            if (kid.id === voyage.conceptId) focus = kid;
          });
          var base = focus || cloud;
          var members = layoutMembers(base, (focus && focus.concept) || cloud.concept);
          var weighted = members.filter(function (member) { return member.share != null; });
          if (weighted.length) {
            weighted.forEach(function (member) {
              groups.push({
                x: member.x, y: member.y, z: member.z,
                share: cloud.share * member.share,
                color: cloud.color, dim: false, cloudId: cloud.id,
              });
            });
            return;
          }
        }
        if (inside && !voyage.conceptId) {
          var children = layoutChildren(cloud, conceptsIn(row, cloud.concept));
          var weightedKids = children.filter(function (kid) {
            return Number(kid.share) > 0 && Number(cloud.share) > 0;
          });
          if (weightedKids.length) {
            weightedKids.forEach(function (kid) {
              groups.push({
                x: kid.x, y: kid.y, z: kid.z,
                share: cloud.share * kid.share,
                color: cloud.color, dim: false, cloudId: cloud.id,
              });
            });
            return;
          }
        }
        groups.push({
          x: cloud.x, y: cloud.y, z: cloud.z, share: cloud.share,
          color: cloud.color, dim: !!(selected && cloud.id !== selected.id), cloudId: cloud.id,
        });
      });
      return { clouds: clouds, groups: groups, selected: selected };
    }

    function buildPool() {
      var seed = 20261209;
      function rand() {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 4294967296;
      }
      var pool = [];
      for (var i = 0; i < DOTS; i++) {
        var ux = rand() - 0.5;
        var uy = rand() - 0.5;
        var uz = rand() - 0.5;
        var ul = Math.sqrt(ux * ux + uy * uy + uz * uz) || 1;
        ux /= ul;
        uy /= ul;
        uz /= ul;
        var wx = rand() - 0.5;
        var wy = rand() - 0.5;
        var wz = rand() - 0.5;
        var vx = uy * wz - uz * wy;
        var vy = uz * wx - ux * wz;
        var vz = ux * wy - uy * wx;
        var vl = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1;
        pool.push({
          ax: ux, ay: uy, az: uz,
          bx: vx / vl, by: vy / vl, bz: vz / vl,
          ph: rand() * 6.283185,
          w: (0.35 + 0.7 * rand()) * (rand() < 0.5 ? -1 : 1),
          rho: Math.min(1.6, Math.sqrt(-2 * Math.log(rand() + 1e-6)) * 0.55),
          x: 0, y: 0, z: 0, on: 0, color: COL[0], dim: 0, snap: 1, spread: 20, anchor: null,
        });
      }
      return pool;
    }

    function assignDots(groups) {
      var live = (groups || []).filter(function (group) { return Number(group.share) > 0; });
      var key = live.map(function (group) {
        return [
          group.cloudId,
          group.x.toFixed(1),
          group.y.toFixed(1),
          group.z.toFixed(1),
          group.share.toFixed(4),
          group.dim ? 1 : 0,
        ].join(":");
      }).join("|");
      if (key === dotKey && dotPool) return;
      dotKey = key;
      if (!dotPool) dotPool = buildPool();
      if (!live.length) {
        dotPool.forEach(function (dot) { dot.on = 0; dot.anchor = null; });
        return;
      }
      var sum = 0;
      live.forEach(function (group) { sum += Number(group.share); });
      var counts = [];
      var used = 0;
      live.forEach(function (group, index) {
        var count = Math.max(1, Math.round(Number(group.share) / sum * DOTS));
        counts[index] = count;
        used += count;
      });
      var guard = 0;
      while (used > DOTS && guard < DOTS * 4) {
        var slot = guard % counts.length;
        if (counts[slot] > 1) {
          counts[slot] -= 1;
          used -= 1;
        }
        guard += 1;
      }
      var cursor = 0;
      live.forEach(function (group, index) {
        var spread = 12 + 52 * Math.sqrt(Math.max(group.share, 0.002));
        for (var n = 0; n < counts[index] && cursor < DOTS; n += 1, cursor += 1) {
          var dot = dotPool[cursor];
          dot.on = 1;
          dot.color = group.color;
          dot.dim = group.dim ? 1 : 0;
          dot.spread = spread;
          dot.anchor = group;
          if (dot.snap) {
            var r = spread * dot.rho;
            dot.x = group.x + r * dot.ax;
            dot.y = group.y + r * dot.ay;
            dot.z = group.z + r * dot.az;
            dot.snap = 0;
          }
        }
      });
      for (; cursor < DOTS; cursor += 1) {
        dotPool[cursor].on = 0;
        dotPool[cursor].anchor = null;
      }
    }

    function stepDots() {
      if (!dotPool) return;
      var speed = reduceMotion ? 0 : 1;
      var ease = reduceMotion ? 1 : 0.14;
      dotPool.forEach(function (dot) {
        if (!dot.on || !dot.anchor) return;
        var theta = dot.ph + clock * dot.w * speed;
        var cos = Math.cos(theta);
        var sin = Math.sin(theta);
        var radius = dot.spread * dot.rho;
        var tx = dot.anchor.x + (cos * dot.ax + sin * dot.bx) * radius;
        var ty = dot.anchor.y + (cos * dot.ay + sin * dot.by) * radius;
        var tz = dot.anchor.z + (cos * dot.az + sin * dot.bz) * radius;
        dot.x += (tx - dot.x) * ease;
        dot.y += (ty - dot.y) * ease;
        dot.z += (tz - dot.z) * ease;
      });
    }

    function textWidth(ctx2, text) {
      if (!ctx2.measureText) return String(text).length * 6.6;
      var measured = ctx2.measureText(text);
      return measured && measured.width ? measured.width : String(text).length * 6.6;
    }

    function paintLabel(ctx2, x, y, text, strong, bounds) {
      if (!ctx2.fillText) return;
      ctx2.font = (strong ? "600 " : "") + "12px sans-serif";
      var width = textWidth(ctx2, text);
      var left = x + 8;
      if (left + width > bounds.w - 4) left = x - 8 - width;
      if (left < 4) left = 4;
      var top = y - 8;
      for (var i = 0; i < placedLabels.length; i++) {
        var box = placedLabels[i];
        if (left < box[0] + box[2] + 3 && left + width + 3 > box[0] && top < box[1] + 16 && top + 16 > box[1]) return;
      }
      placedLabels.push([left, top, width]);
      ctx2.fillStyle = strong ? "#efefef" : "#c4c4c4";
      if (ctx2.strokeText) {
        ctx2.lineWidth = 3;
        ctx2.strokeStyle = "rgba(25,25,25,0.88)";
        ctx2.strokeText(text, left, y + 4);
      }
      ctx2.fillText(text, left, y + 4);
    }

    var placedLabels = [];

    function drawClouds(ctx2, w, h, row) {
      var scene = dotGroups(row);
      assignDots(scene.groups);
      stepDots();
      if (scene.selected && voyage.conceptId) {
        var focusKids = layoutChildren(scene.selected, conceptsIn(row, scene.selected.concept));
        var focus = null;
        focusKids.forEach(function (kid) {
          if (kid.id === voyage.conceptId) focus = kid;
        });
        camLook = focus || scene.selected;
      } else if (scene.selected) {
        camLook = scene.selected;
      } else {
        camLook = { x: 0, y: 0, z: 0 };
      }
      if (!scene.clouds.length) {
        ctx2.fillStyle = "#9c9c9c";
        ctx2.font = "14px sans-serif";
        if (ctx2.fillText) ctx2.fillText("No token groups in this window.", 16, 32);
        return;
      }
      ctx2.globalCompositeOperation = "lighter";
      var seenColor = {};
      scene.groups.forEach(function (group) { seenColor[group.color] = 1; });
      Object.keys(seenColor).forEach(function (color) {
        [1, 0].forEach(function (dim) {
          ctx2.fillStyle = color;
          ctx2.globalAlpha = dim ? 0.1 : 0.62;
          dotPool.forEach(function (dot) {
            if (!dot.on || dot.color !== color || dot.dim !== dim) return;
            var point = project(dot.x, dot.y, dot.z, w, h);
            if (!point || !ctx2.fillRect) return;
            var size = Math.max(1.2, Math.min(3.6, 2.1 * point[2]));
            ctx2.fillRect(point[0] - size / 2, point[1] - size / 2, size, size);
          });
        });
      });
      ctx2.globalAlpha = 1;
      ctx2.globalCompositeOperation = "source-over";
      placedLabels = [];
      if (voyage.conceptId && scene.selected) {
        var kids = layoutChildren(scene.selected, conceptsIn(row, scene.selected.concept));
        var chosen = null;
        kids.forEach(function (kid) {
          if (kid.id === voyage.conceptId) chosen = kid;
        });
        var members = layoutMembers(chosen || scene.selected, (chosen && chosen.concept) || scene.selected.concept);
        members.forEach(function (member) {
          var point = project(member.x, member.y, member.z, w, h);
          if (!point) return;
          hits.push({
            x: point[0], y: point[1], r: 16, type: "organ", id: member.id,
            name: member.name, mass: member.mass, share: member.share,
          });
          paintLabel(ctx2, point[0], point[1], member.name, true, { w: w });
        });
      } else if (voyage.cloudId && scene.selected) {
        var inner = layoutChildren(scene.selected, conceptsIn(row, scene.selected.concept));
        if (inner.length) {
          inner.forEach(function (kid) {
            var point = project(kid.x, kid.y, kid.z, w, h);
            if (!point) return;
            var kidShare = Number(kid.share);
            var radius = kidShare > 0 ? Math.max(16, (12 + 36 * Math.sqrt(kidShare)) * point[2]) : 16;
            hits.push({
              x: point[0], y: point[1], r: radius, type: "concept", id: kid.id,
              name: kid.name, mass: kid.mass, share: kid.share,
            });
            paintLabel(ctx2, point[0], point[1], kid.share == null ? kid.name : kid.name + "  " + pct(kid.share), true, { w: w });
          });
        } else {
          var alone = project(scene.selected.x, scene.selected.y, scene.selected.z, w, h);
          if (alone) paintLabel(ctx2, alone[0], alone[1], scene.selected.name, true, { w: w });
        }
      } else {
        scene.clouds.forEach(function (cloud) {
          var point = project(cloud.x, cloud.y, cloud.z, w, h);
          if (!point) return;
          var cloudShare = Number(cloud.share);
          var radius = cloudShare > 0 ? Math.max(18, (16 + 70 * Math.sqrt(cloudShare)) * point[2]) : 18;
          hits.push({
            x: point[0], y: point[1], r: radius, type: "cloud", id: cloud.id,
            name: cloud.name, mass: cloud.mass, share: cloud.share,
          });
          var hot = hoverHit && hoverHit.type === "cloud" && hoverHit.id === cloud.id;
          if (hot && ctx2.arc && ctx2.stroke) {
            ctx2.beginPath();
            ctx2.arc(point[0], point[1], radius, 0, 6.2832);
            ctx2.lineWidth = 1;
            ctx2.strokeStyle = "rgba(255,255,255,0.55)";
            ctx2.stroke();
          }
          paintLabel(ctx2, point[0], point[1], cloud.share == null ? cloud.name : cloud.name + "  " + pct(cloud.share), true, { w: w });
        });
      }
    }

    function drawMesh(ctx2, w, h, row) {
      var nodes = [];
      var seen = {};
      (row.contacts || []).forEach(function (contact) {
        if (!keepContact(contact) || drawnWeight(contact, lens) <= 0 || contact.src === contact.dst) return;
        [contact.src, contact.dst].forEach(function (name) {
          if (!seen[name]) {
            seen[name] = 1;
            nodes.push(name);
          }
        });
      });
      var pos = {};
      nodes.forEach(function (name, index) {
        var angle = index / Math.max(nodes.length, 1) * Math.PI * 2;
        pos[name] = { x: w / 2 + Math.cos(angle) * Math.min(w, h) * 0.34, y: h / 2 + Math.sin(angle) * Math.min(w, h) * 0.34 };
      });
      ctx2.strokeStyle = "rgba(255,255,255,0.35)";
      (row.contacts || []).forEach(function (contact) {
        if (!keepContact(contact) || drawnWeight(contact, lens) <= 0 || !pos[contact.src] || !pos[contact.dst]) return;
        ctx2.beginPath();
        ctx2.moveTo(pos[contact.src].x, pos[contact.src].y);
        ctx2.lineTo(pos[contact.dst].x, pos[contact.dst].y);
        ctx2.stroke();
      });
      nodes.forEach(function (name, index) {
        var p = pos[name];
        ctx2.fillStyle = COL[index % COL.length];
        ctx2.beginPath();
        ctx2.arc(p.x, p.y, 7, 0, Math.PI * 2);
        ctx2.fill();
        ctx2.fillStyle = "#efefef";
        ctx2.font = "11px sans-serif";
        ctx2.fillText(name, p.x + 8, p.y);
        hits.push({ x: p.x, y: p.y, r: 12, type: "organ", id: name });
      });
    }

    function drawBlock(ctx2, w, h) {
      var rows = windows();
      var names = [];
      var seen = {};
      rows.forEach(function (row) {
        if (row.gap) return;
        (row.contacts || []).forEach(function (contact) {
          if (!keepContact(contact) || drawnWeight(contact, lens) <= 0) return;
          [contact.src, contact.dst].forEach(function (name) {
            if (!seen[name]) { seen[name] = 1; names.push(name); }
          });
        });
      });
      var top = 16;
      var rowH = (h - 24) / Math.max(rows.length, 1);
      rows.forEach(function (row, index) {
        var y = top + index * rowH;
        if (row.gap) {
          ctx2.fillStyle = "rgba(156,156,156,0.25)";
          ctx2.fillRect(8, y, w - 16, Math.max(4, rowH - 2));
          ctx2.fillStyle = "#efefef";
          ctx2.font = "11px sans-serif";
          ctx2.fillText(row.label || GAP, 12, y + 12);
          return;
        }
        names.forEach(function (name, n) {
          var x = 20 + n * ((w - 30) / Math.max(names.length, 1));
          var weight = 0;
          (row.contacts || []).forEach(function (contact) {
            if (!keepContact(contact)) return;
            if (contact.src === name || contact.dst === name) weight += drawnWeight(contact, lens);
          });
          if (weight <= 0) return;
          ctx2.fillStyle = index === frame ? "#efefef" : COL[n % COL.length];
          ctx2.fillRect(x, y, 4, Math.min(rowH - 2, 4 + Math.log(weight + 1)));
        });
      });
    }

    function drawCites(ctx2, w, h, row) {
      var cites = (row.contacts || []).filter(function (contact) {
        return keepContact(contact) && contact.rail === "cite";
      });
      ctx2.fillStyle = "#efefef";
      ctx2.font = "12px sans-serif";
      if (!cites.length) {
        ctx2.fillText("No cites in this window.", 16, 28);
        return;
      }
      cites.slice(0, 12).forEach(function (contact, index) {
        var y = 24 + index * 18;
        ctx2.strokeStyle = COL[index % COL.length];
        ctx2.beginPath();
        ctx2.moveTo(16, y);
        ctx2.quadraticCurveTo(w / 2, y - 10, w - 16, y);
        ctx2.stroke();
        ctx2.fillText(contact.src + " → " + contact.dst, 16, y - 2);
        if (contact.latency_means) ctx2.fillText(contact.latency_means, 16, y + 12);
      });
    }

    function drawSpark() {
      var rect = spark.getBoundingClientRect();
      var w = Math.max(40, rect.width || container.clientWidth || 200);
      var h = 36;
      var dpr = Math.min(2, root.devicePixelRatio || 1);
      spark.width = Math.round(w * dpr);
      spark.height = Math.round(h * dpr);
      sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      sctx.clearRect(0, 0, w, h);
      var rows = windows();
      if (!rows.length) return;
      var bw = w / rows.length;
      if (mode === "clouds") {
        var maxCloud = 1;
        var stacks = rows.map(function (row) {
          if (!row || row.gap) return null;
          var clouds = cloudsOf(row);
          var sum = 0;
          clouds.forEach(function (cloud) { sum += cloud.mass; });
          if (sum > maxCloud) maxCloud = sum;
          return clouds;
        });
        stacks.forEach(function (clouds, index) {
          var x = index * bw + 1;
          var barW = Math.max(1, bw - 2);
          if (!clouds) {
            sctx.fillStyle = "#5a5a5a";
            sctx.fillRect(x, 4, barW, h - 8);
            return;
          }
          var y = h - 1;
          clouds.forEach(function (cloud) {
            var sh = (h - 5) * cloud.mass / maxCloud;
            if (sh < 0.4) return;
            sctx.globalAlpha = index === frame ? 1 : (index < frame ? 0.72 : 0.28);
            sctx.fillStyle = colorFor(cloud.concept_id);
            sctx.fillRect(x, y - sh, barW, sh);
            y -= sh;
          });
          sctx.globalAlpha = 1;
          if (index === frame) {
            sctx.fillStyle = "#ffffff";
            sctx.fillRect(x, 0, barW, 2);
          }
        });
        return;
      }
      var max = 1;
      var marks = rows.map(function (row) { return sparkMark(row, lens); });
      marks.forEach(function (mark) { if (mark.weight != null && mark.weight > max) max = mark.weight; });
      marks.forEach(function (mark, index) {
        var x = index * bw + 1;
        if (mark.kind === "gap") {
          sctx.fillStyle = "#5a5a5a";
          sctx.fillRect(x, 4, Math.max(1, bw - 2), h - 8);
          return;
        }
        var bh = Math.max(2, (h - 8) * (mark.weight || 0) / max);
        sctx.fillStyle = mark.kind === "partial" ? "#d28e05" : (index === frame ? "#efefef" : "#338ced");
        sctx.fillRect(x, h - bh, Math.max(1, bw - 2), bh);
      });
    }

    container.addEventListener("click", function (event) {
      var home = event.target.closest("[data-home]");
      var cloud = event.target.closest("[data-cloud]");
      var concept = event.target.closest("[data-concept]");
      var organ = event.target.closest("[data-organ]");
      var tract = event.target.closest("[data-tract]");
      var ref = event.target.closest("[data-ref]");
      var retry = event.target.closest("[data-retry]");
      var lensBtn = event.target.closest("[data-lens]");
      var grainBtn = event.target.closest("[data-grain]");
      var zoomBtn = event.target.closest("[data-zoom]");
      if (zoomBtn) {
        var which = zoomBtn.getAttribute("data-zoom");
        cam.auto = false;
        if (which === "in") cam.goal = Math.max(180, cam.goal * 0.78);
        else if (which === "out") cam.goal = Math.min(2600, cam.goal * 1.28);
        else {
          voyage = reduceVoyage(voyage, { type: "home" });
          goalKey = "clouds||";
          cam.goal = 900;
          cam.yaw = 0.6;
          cam.pitch = 0.3;
          cam.auto = true;
          paint();
        }
        return;
      }
      if (retry) {
        refresh(windows().length > 0);
        return;
      }
      if (lensBtn) {
        lens = lensBtn.getAttribute("data-lens");
        container.querySelectorAll("[data-lens]").forEach(function (button) {
          button.setAttribute("aria-pressed", button === lensBtn ? "true" : "false");
        });
        refresh(true);
        return;
      }
      if (grainBtn) {
        grain = grain === "1h" ? "6h" : "1h";
        grainBtn.setAttribute("aria-pressed", grain === "1h" ? "true" : "false");
        grainBtn.textContent = grain === "1h" ? "Back to 6 hours" : "1 hour zoom";
        refresh(false);
        return;
      }
      if (home) {
        voyage = reduceVoyage(voyage, { type: "home" });
        paint();
        return;
      }
      if (cloud) {
        voyage = reduceVoyage(voyage, { type: "cloud", id: cloud.getAttribute("data-cloud") });
        paint();
        return;
      }
      if (concept) {
        voyage = reduceVoyage(voyage, { type: "concept", id: concept.getAttribute("data-concept") });
        paint();
        return;
      }
      if (organ) {
        var organName = organ.getAttribute("data-organ");
        if (isDoor(organName)) return;
        voyage = reduceVoyage(voyage, { type: "organ", id: organName });
        organBody = null;
        paint();
        loadOrgan(organName);
        return;
      }
      if (tract) {
        var tractId = tract.getAttribute("data-tract");
        voyage = reduceVoyage(voyage, { type: "tract", id: tractId });
        tractBody = null;
        paint();
        loadTract(tractId);
        return;
      }
      if (ref) {
        var refId = ref.getAttribute("data-ref");
        voyage = reduceVoyage(voyage, { type: "row", ref: refId });
        dossier = null;
        paint();
        loadRow(refId);
      }
    });

    function pickHit(x, y) {
      var best = null;
      hits.forEach(function (hit) {
        var distance = Math.hypot(hit.x - x, hit.y - y);
        if (distance <= hit.r + 4 && (!best || distance < best.distance)) best = { hit: hit, distance: distance };
      });
      return best;
    }

    function cloudTip(hit) {
      if (!hit) return "";
      if (hit.type === "cloud") {
        var percent = hit.share == null ? "" : ", " + esc(pct(hit.share)) + " of the token groups";
        return "<b>" + esc(hit.name) + "</b><br>" + esc(fmt(hit.mass)) + " " + esc(cloudMassUnit())
          + percent + "<br><span>Click to go inside.</span>";
      }
      if (hit.type === "concept") {
        return "<b>" + esc(hit.name) + "</b><br>" + esc(fmt(hit.mass)) + " " + esc(cloudMassUnit())
          + "<br><span>Click to see who is in it.</span>";
      }
      return "<b>" + esc(hit.name) + "</b><br><span>Click to open its paths.</span>";
    }

    function showTip(html, x, y) {
      var tip = container.querySelector("[data-tip]");
      if (!tip) return;
      tip.innerHTML = html;
      tip.style.display = "block";
      var tipW = tip.offsetWidth || 180;
      var tipH = tip.offsetHeight || 52;
      tip.style.left = Math.max(4, Math.min(stageW - tipW - 4, x + 14)) + "px";
      tip.style.top = Math.max(4, Math.min(stageH - tipH - 4, y + 14)) + "px";
    }

    function hideTip() {
      var tip = container.querySelector("[data-tip]");
      if (tip) tip.style.display = "none";
    }

    function backOut() {
      if (voyage.stage === "clouds") return;
      if (voyage.conceptId && voyage.stage !== "concept" && voyage.stage !== "cloud") {
        voyage = reduceVoyage(
          { stage: "cloud", cloudId: voyage.cloudId, conceptId: null, organ: null, correlationId: null, ref: null },
          { type: "concept", id: voyage.conceptId }
        );
      } else if (voyage.stage === "concept" && voyage.cloudId) {
        voyage = reduceVoyage(null, { type: "cloud", id: voyage.cloudId });
      } else {
        voyage = reduceVoyage(null, { type: "home" });
      }
      paint();
    }

    function goHit(hit) {
      if (!hit) {
        if (mode === "clouds") backOut();
        return;
      }
      if (hit.type === "cloud") {
        voyage = reduceVoyage(voyage, { type: "cloud", id: hit.id });
      } else if (hit.type === "concept") {
        voyage = reduceVoyage(voyage, { type: "concept", id: hit.id });
      } else if (hit.type === "organ" && !isDoor(hit.id)) {
        voyage = reduceVoyage(voyage, { type: "organ", id: hit.id });
        organBody = null;
        hideTip();
        paint();
        loadOrgan(hit.id);
        return;
      } else return;
      hideTip();
      paint();
    }

    function releasePointer(cancelled) {
      if (pointer && pointer.moved) cam.auto = false;
      if (!cancelled && pointer && pointer.moved) suppressClick = true;
      if (cancelled) suppressClick = false;
      pointer = null;
      canvas.classList.remove("mind-atlas-drag");
    }

    canvas.addEventListener("pointerdown", function (event) {
      if (mode !== "clouds") return;
      suppressClick = false;
      pointer = {
        x: event.clientX,
        y: event.clientY,
        yaw: cam.yaw,
        pitch: cam.pitch,
        moved: false,
      };
      canvas.classList.add("mind-atlas-drag");
      if (canvas.setPointerCapture && event.pointerId != null) {
        try { canvas.setPointerCapture(event.pointerId); } catch (err) { /* a test canvas has no capture */ }
      }
    });
    canvas.addEventListener("pointermove", function (event) {
      var rect = canvas.getBoundingClientRect();
      var x = event.clientX - rect.left;
      var y = event.clientY - rect.top;
      if (pointer) {
        var dx = event.clientX - pointer.x;
        var dy = event.clientY - pointer.y;
        if (Math.abs(dx) + Math.abs(dy) > 5) pointer.moved = true;
        cam.yaw = pointer.yaw + dx * 0.006;
        cam.pitch = Math.max(-1.35, Math.min(1.35, pointer.pitch + dy * 0.006));
        hideTip();
        return;
      }
      if (mode !== "clouds") return;
      var found = pickHit(x, y);
      hoverHit = found ? found.hit : null;
      if (hoverHit) showTip(cloudTip(hoverHit), x, y);
      else hideTip();
    });
    canvas.addEventListener("pointerup", function () { releasePointer(false); });
    canvas.addEventListener("pointercancel", function () { releasePointer(true); });
    canvas.addEventListener("pointerleave", function () {
      if (!pointer) {
        hoverHit = null;
        hideTip();
      }
    });
    canvas.addEventListener("wheel", function (event) {
      if (mode !== "clouds") return;
      if (event.preventDefault) event.preventDefault();
      cam.auto = false;
      cam.goal = Math.max(180, Math.min(2600, cam.goal * Math.exp((event.deltaY || 0) * 0.0012)));
    }, { passive: false });
    canvas.addEventListener("click", function (event) {
      if (suppressClick) {
        suppressClick = false;
        return;
      }
      var rect = canvas.getBoundingClientRect();
      var found = pickHit(event.clientX - rect.left, event.clientY - rect.top);
      goHit(found && found.hit);
    });

    slider.addEventListener("input", function () {
      frame = Number(slider.value) || 0;
      voyage = reduceVoyage(null, { type: "home" });
      paint();
    });

    var looping = false;
    function cloudsShown() {
      return mode === "clouds" && !container.classList.contains("hidden");
    }
    function frameLoop(now) {
      if (!cloudsShown()) {
        looping = false;
        return;
      }
      fit();
      var dt = 0.016;
      if (typeof now === "number" && lastFrame) dt = Math.min(0.05, Math.max(0, (now - lastFrame) / 1000));
      if (typeof now === "number") lastFrame = now;
      if (!reduceMotion) {
        var stepped = stepCam({ yaw: cam.yaw, clock: clock }, dt, cam.auto);
        cam.yaw = stepped.yaw;
        clock = stepped.clock;
      }
      cam.dist += (cam.goal - cam.dist) * 0.12;
      cam.tx += (camLook.x - cam.tx) * 0.08;
      cam.ty += (camLook.y - cam.ty) * 0.08;
      cam.tz += (camLook.z - cam.tz) * 0.08;
      drawStage(current());
      if (root.requestAnimationFrame) root.requestAnimationFrame(frameLoop);
      else looping = false;
    }
    function kickLoop() {
      if (looping || !cloudsShown() || !root.requestAnimationFrame) return;
      looping = true;
      root.requestAnimationFrame(frameLoop);
    }
    if (typeof root.ResizeObserver === "function") {
      try { new root.ResizeObserver(function () { fit(); }).observe(container); } catch (err) { /* the test has no observer */ }
    }

    var started = false;
    function ensure() {
      var first = !started;
      if (first) started = true;
      kickLoop();
      if (first || phase === "error") refresh(false);
    }
    bindTabs(function (next) {
      if (next === "sky") return;
      mode = next;
      ensure();
      paint();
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
