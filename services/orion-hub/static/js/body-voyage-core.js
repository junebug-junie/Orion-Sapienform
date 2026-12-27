(function (global) {
  // Pure logic for the Body tab (body-voyage.js). No DOM, no WebGL: tested by body-voyage-core.test.js.

  // The "6 of 88 members" lines. counts: what the server sent and why. drawn: what a renderer really put on the
  // screen, which can be fewer; it wins. A drawn entry the server did not count is kept only when it brings a total.
  function countLines(counts, drawn) {
    var byWhat = new Map((counts || []).map(function (c) { return [c.what, Object.assign({}, c)]; }));
    Object.keys(drawn || {}).forEach(function (what) {
      var d = drawn[what];
      var c = byWhat.get(what) || { what: what, total: d.total };
      if (c.total == null) return;
      byWhat.set(what, Object.assign({}, c, { shown: d.shown, picked_by: d.picked_by || c.picked_by }));
    });
    var num = function (x) { return Number(x).toLocaleString('en-US'); };
    return Array.from(byWhat.values()).filter(function (c) { return c.total > 0; }).map(function (c) {
      var cut = c.shown < c.total;
      return { cut: cut, text: num(c.shown) + ' of ' + num(c.total) + ' ' + c.what + (cut && c.picked_by ? ' · ' + c.picked_by : '') };
    });
  }

  // Which members the Organ frame draws: the hub, then the part the reader came for, then the strongest.
  // The organ cites its members strongest first; the payload lists nodes by id.
  function pickSpokes(memberNodes, organNode, focusId, maxSpokes) {
    var facts = organNode.facts || {};
    var rank = new Map((organNode.cites || []).map(function (id, i) { return [id, i]; }));
    var at = function (n) { return rank.has(n.id) ? rank.get(n.id) : 1e9; };
    var ranked = memberNodes.slice().sort(function (a, b) { return at(a) - at(b); });
    var hub = ranked.find(function (n) { return n.id === facts.hub; }) || ranked[0] || null;
    var rest = ranked.filter(function (n) { return n !== hub; });
    var wanted = rest.find(function (n) { return n.id === focusId; });
    var why = 'the focused part';
    if (!wanted) {
      wanted = rest.find(function (n) { return n.id === facts.holder; });
      why = 'the S2 holder';
    }
    if (wanted) rest = [wanted].concat(rest.filter(function (n) { return n !== wanted; }));
    var first = hub && hub.id === facts.hub ? 'hub, then ' : '';
    return { hub: hub, spokes: rest.slice(0, maxSpokes), pickedBy: first + (wanted ? why + ', then ' : '') + 'strongest first' };
  }

  // Which member boxes Frame 5 draws: seed from hub/holder (or highest-weight wired live node) and expand along
  // strongest intra-organ flows so the schematic draws real internal wiring instead of disconnected boxes.
  function pickMemberBoxes(nodes, edges, maxLive, maxDim) {
    var all = nodes || [];
    var live = all.filter(function (n) { return n.status === 'live'; });
    var dim = all.filter(function (n) { return n.status !== 'live'; });
    var dimLimit = Math.min(dim.length, maxDim == null ? 2 : maxDim);
    var liveLimit = Math.min(live.length, dimLimit ? (maxLive == null ? 6 : maxLive) : (maxLive == null ? 6 : maxLive) + (maxDim == null ? 2 : maxDim));

    var adj = new Map();
    var totalW = new Map();
    var addEdge = function (u, v, w) {
      if (!adj.has(u)) adj.set(u, new Map());
      adj.get(u).set(v, (adj.get(u).get(v) || 0) + w);
      totalW.set(u, (totalW.get(u) || 0) + w);
    };
    (edges || []).forEach(function (e) {
      if (!e || !e.source || !e.target || e.source === e.target) return;
      var w = Number(e.weight || 1);
      addEdge(e.source, e.target, w);
      addEdge(e.target, e.source, w);
    });
    var weightTo = function (id, pickedSet) {
      var m = adj.get(id);
      if (!m) return 0;
      var sum = 0;
      pickedSet.forEach(function (pid) { sum += m.get(pid) || 0; });
      return sum;
    };

    var pickedLive = [];
    var pickedIds = new Set();
    var seeds = [
      live.find(function (n) { return n.facts && n.facts.is_hub; }),
      live.find(function (n) { return n.facts && n.facts.is_holder; }),
    ].filter(Boolean);
    seeds.forEach(function (s) {
      if (!pickedIds.has(s.id) && pickedLive.length < liveLimit) {
        pickedLive.push(s);
        pickedIds.add(s.id);
      }
    });
    var remLive = live.filter(function (n) { return !pickedIds.has(n.id); });
    while (pickedLive.length < liveLimit && remLive.length) {
      remLive.sort(function (a, b) {
        var wa = pickedIds.size ? weightTo(a.id, pickedIds) : 0;
        var wb = pickedIds.size ? weightTo(b.id, pickedIds) : 0;
        if (wb !== wa) return wb - wa;
        var ta = totalW.get(a.id) || 0;
        var tb = totalW.get(b.id) || 0;
        if (tb !== ta) return tb - ta;
        return a.id < b.id ? -1 : (a.id > b.id ? 1 : 0);
      });
      var next = remLive.shift();
      pickedLive.push(next);
      pickedIds.add(next.id);
    }

    var pickedDim = dim.slice().sort(function (a, b) {
      var wa = weightTo(a.id, pickedIds);
      var wb = weightTo(b.id, pickedIds);
      if (wb !== wa) return wb - wa;
      var ta = totalW.get(a.id) || 0;
      var tb = totalW.get(b.id) || 0;
      if (tb !== ta) return tb - ta;
      return a.id < b.id ? -1 : (a.id > b.id ? 1 : 0);
    }).slice(0, dimLimit);

    var pickedBy = 'hub + strongest internal flows' + (dimLimit ? ', plus up to ' + dimLimit + ' dim' : '');
    return { shown: pickedLive.concat(pickedDim), pickedBy: pickedBy };
  }

  var api = { countLines: countLines, pickSpokes: pickSpokes, pickMemberBoxes: pickMemberBoxes };
  global.OrionBodyVoyageCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
