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

  var api = { countLines: countLines, pickSpokes: pickSpokes };
  global.OrionBodyVoyageCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
