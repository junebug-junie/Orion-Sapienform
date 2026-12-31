// A small fake page for projects.test.js and tests/test_projects_routes.py (node only; Hub never loads it).
"use strict";

function el(tag) {
  const node = {
    tag: tag, children: [], attrs: {}, handlers: {}, _text: "", className: "", open: false, scrollTop: 0,
    appendChild: function (c) { node.children.push(c); return c; },
    removeChild: function (c) { node.children = node.children.filter(function (x) { return x !== c; }); return c; },
    get firstChild() { return node.children[0] || null; },
    setAttribute: function (k, v) { node.attrs[k] = String(v); },
    addEventListener: function (k, f) { node.handlers[k] = f; },
    set textContent(v) { node._text = String(v); node.children = []; },
    get textContent() { return node._text + node.children.map(function (c) { return c.textContent; }).join("\n"); },
    set innerHTML(_v) { throw new Error("innerHTML is not allowed"); },
  };
  return node;
}

function find(node, key, value) {
  if (node.attrs[key] !== undefined && (value === undefined || node.attrs[key] === value)) return node;
  for (const c of node.children) { const hit = find(c, key, value); if (hit) return hit; }
  return null;
}

function openKey(node, key) {
  const d = find(node, "data-key", key);
  if (!d) throw new Error("no fold " + key);
  d.open = true;
  d.handlers.toggle();
  return d;
}

// answers: url -> body, or an Error to throw. The same object can be changed between refreshes.
function page(answers) {
  const status = el("span"), list = el("div"), urls = [];
  globalThis.setInterval = function () { return 0; };
  globalThis.clearInterval = function () {};
  return {
    status: status, list: list, urls: urls,
    doc: { hidden: false, createElement: el, getElementById: function (id) { return { projectsStatus: status, projectsList: list }[id] || null; } },
    fetchFn: async function (url) {
      urls.push(url);
      const body = answers[url];
      if (body instanceof Error) throw body;
      return body ? { ok: true, status: 200, json: async function () { return body; } }
                  : { ok: false, status: 503, json: async function () { return { detail: "x" }; } };
    },
  };
}

module.exports = { el: el, page: page, find: find, openKey: openKey, textOf: function (n) { return n.textContent; },
                   tick: function () { return new Promise(function (r) { setTimeout(r, 5); }); } };
