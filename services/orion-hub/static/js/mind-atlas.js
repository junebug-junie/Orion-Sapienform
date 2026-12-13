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
    ".mind-atlas-stage{position:relative;flex:1;min-width:0;min-height:160px;background:#12141a;border-radius:8px;overflow:hidden}",
    ".mind-atlas-stage canvas{width:100%;height:100%;display:block}",
    ".mind-atlas-panel{width:34%;min-width:180px;overflow:auto;padding-right:4px}",
    ".mind-atlas-narrow .mind-atlas-main{flex-direction:column}",
    ".mind-atlas-narrow .mind-atlas-panel{width:auto;min-width:0;max-height:40%}",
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
    var spin = 0.4;
    var phase = "idle";
    var requestId = 0;
    var loadError = null;
    var inflight = null;
    var reduceMotion = root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches;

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
      + '    <div class="mind-atlas-stage"><canvas data-canvas="1" aria-label="Mind atlas. Tokens, not message counts."></canvas></div>'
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

    function paint() {
      fit();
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
      var html = "";
      if (row.gap) return "<p data-gap=\"1\">" + esc(row.label || GAP) + "</p>";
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
      html += voyageHtml(row);
      return html;
    }

    function voyageHtml(row) {
      var html = '<p class="mind-atlas-crumb"><button type="button" data-home="1">Clouds</button>';
      if (voyage.cloudId) html += " / " + esc(nameOf(row, voyage.cloudId));
      if (voyage.conceptId) html += " / " + esc(nameOf(row, voyage.conceptId));
      if (voyage.organ) html += " / " + esc(voyage.organ);
      html += "</p>";
      if (voyage.stage === "clouds") {
        html += "<p>Each cloud is a token group. The name is the heaviest members, not a topic.</p>";
        cloudsOf(row).forEach(function (cloud) {
          html += '<p><button type="button" data-cloud="' + esc(cloud.concept_id) + '">' + esc(displayName(cloud))
            + "</button> " + esc(fmt(cloud.mass)) + " " + esc(cloudMassUnit()) + "</p>";
          html += "<p>" + esc(cloud.event_note || "") + "</p>";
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
        conceptsIn(row, cloud || { parent_ids: [] }).forEach(function (concept) {
          html += '<p><button type="button" data-concept="' + esc(concept.concept_id) + '">' + esc(displayName(concept))
            + "</button> " + esc(concept.event) + "</p>";
        });
        return html;
      }
      if (voyage.stage === "concept") {
        var concept = conceptView(findConcept(row, voyage.conceptId) || { members: {}, level: 0 });
        Object.keys(concept.members).forEach(function (name) {
          html += '<p><button type="button" data-organ="' + esc(name) + '">' + esc(name) + "</button></p>";
        });
        return html;
      }
      if (voyage.stage === "organ") {
        if (!organBody) return html + "<p>Loading this organ.</p>";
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
        if (!(organBody.tracts || []).length && !(organBody.cite_gaps || []).length) {
          html += "<p>No tract in this window.</p>";
        }
        return html;
      }
      if (voyage.stage === "tract" || voyage.stage === "row") {
        if (!tractBody) return html + "<p>Loading this tract.</p>";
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
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#12141a";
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

    function drawClouds(ctx2, w, h, row) {
      var clouds = cloudsOf(row);
      var total = 0;
      clouds.forEach(function (cloud) { total += cloud.mass; });
      clouds.forEach(function (cloud, index) {
        var angle = spin + index / Math.max(clouds.length, 1) * Math.PI * 2;
        var ring = Math.min(w, h) * 0.28;
        var x = w / 2 + Math.cos(angle) * ring;
        var y = h / 2 + Math.sin(angle) * ring * 0.62;
        var share = total ? cloud.mass / total : 0;
        var radius = 16 + 64 * Math.sqrt(share);
        ctx2.fillStyle = COL[index % COL.length];
        ctx2.globalAlpha = voyage.cloudId && voyage.cloudId !== cloud.concept_id ? 0.25 : 0.9;
        ctx2.beginPath();
        ctx2.arc(x, y, radius, 0, Math.PI * 2);
        ctx2.fill();
        var dots = Math.max(3, Math.min(36, Math.round(Math.sqrt(Math.max(cloud.mass, 1)) / 80)));
        ctx2.globalAlpha = 0.8;
        for (var n = 0; n < dots; n++) {
          var a = n / dots * Math.PI * 2;
          ctx2.fillRect(x + Math.cos(a) * radius * 0.7, y + Math.sin(a) * radius * 0.7, 2, 2);
        }
        ctx2.globalAlpha = 1;
        ctx2.fillStyle = "#efefef";
        ctx2.font = "12px sans-serif";
        ctx2.fillText(displayName(cloud), x - radius, y - radius - 4);
        hits.push({ x: x, y: y, r: radius + 6, type: "cloud", id: cloud.concept_id });
      });
      ctx2.globalAlpha = 1;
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
      var max = 1;
      var marks = rows.map(function (row) { return sparkMark(row, lens); });
      marks.forEach(function (mark) { if (mark.weight != null && mark.weight > max) max = mark.weight; });
      var bw = w / rows.length;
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

    canvas.addEventListener("click", function (event) {
      var rect = canvas.getBoundingClientRect();
      var x = event.clientX - rect.left;
      var y = event.clientY - rect.top;
      var best = null;
      hits.forEach(function (hit) {
        var d = Math.hypot(hit.x - x, hit.y - y);
        if (d <= hit.r && (!best || d < best.d)) best = { d: d, hit: hit };
      });
      if (!best) return;
      if (best.hit.type === "cloud") {
        voyage = reduceVoyage(voyage, { type: "cloud", id: best.hit.id });
        paint();
      } else if (best.hit.type === "organ" && !isDoor(best.hit.id)) {
        voyage = reduceVoyage(voyage, { type: "organ", id: best.hit.id });
        organBody = null;
        paint();
        loadOrgan(best.hit.id);
      }
    });

    slider.addEventListener("input", function () {
      frame = Number(slider.value) || 0;
      voyage = reduceVoyage(null, { type: "home" });
      paint();
    });

    function frameLoop() {
      fit();
      if (!reduceMotion && mode === "clouds" && !container.classList.contains("hidden")) spin += 0.002;
      if (mode === "clouds") drawStage(current());
      root.requestAnimationFrame(frameLoop);
    }

    var started = false;
    function ensure() {
      var first = !started;
      if (first) {
        started = true;
        if (root.requestAnimationFrame) root.requestAnimationFrame(frameLoop);
      }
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
