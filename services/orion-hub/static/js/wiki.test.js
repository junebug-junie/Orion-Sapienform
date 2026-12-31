const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const wiki = require("./wiki.js");

const HOSTILE = '<img src=x onerror="alert(1)">';

function el(tag) {
  const node = {
    tag: tag, children: [], attrs: {}, handlers: {}, _text: "", className: "", hidden: false, type: "",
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

function tick() { return new Promise(function (r) { setTimeout(r, 5); }); }

test("status line counts active pages and archived pages, never a fake zero on error", () => {
  assert.equal(wiki.statusLine(null, "Could not load Orion's scratch wiki."), "Could not load Orion's scratch wiki.");
  assert.equal(wiki.statusLine({ pages: [] }), "0 scratch pages yet.");
  assert.equal(wiki.statusLine({ pages: [{ slug: "a", archived: false }] }), "1 scratch page.");
  assert.equal(
    wiki.statusLine({ pages: [{ slug: "a", archived: false }, { slug: "b", archived: true }] }),
    "1 scratch page (1 archived).",
  );
});

test("shelf renders titles, bodies, links, and versions as plain text with zero innerHTML", async () => {
  assert.equal(fs.readFileSync(path.join(__dirname, "wiki.js"), "utf8").includes(".innerHTML"), false);
  const status = el("span"), list = el("div"), detail = el("div"), toggle = el("button");
  const urls = [];
  const answers = {
    "/api/wiki": {
      ok: true,
      pages: [
        { slug: "cats", title: HOSTILE, version: 2, updated_at: "2026-12-27T01:00:00Z", archived: false, stale: false, opens: 3 },
        { slug: "old", title: "Old Note", version: 1, updated_at: "2026-11-01T00:00:00Z", archived: true, stale: false, opens: 0 },
      ],
    },
    "/api/wiki/cats": {
      ok: true, slug: "cats", title: HOSTILE, version: 2, updated_at: "2026-12-27T01:00:00Z",
      archived: false, stale: false, opens: 3, body: "Current body " + HOSTILE,
      links: ["missing-one"], missing: ["missing-one"],
      versions: [{ version: 1, written_at: "2026-12-26T01:00:00Z", bytes: 40 }, { version: 2, written_at: "2026-12-27T01:00:00Z", bytes: 50 }],
    },
    "/api/wiki/cats/versions/1": {
      ok: true, slug: "cats", title: "Cats v1", version: 1, updated_at: "2026-12-26T01:00:00Z",
      body: "Older v1 body text.", links: [], missing: [],
    },
  };
  const doc = {
    hidden: false,
    createElement: el,
    getElementById: function (id) {
      return { wikiStatus: status, wikiList: list, wikiDetail: detail, wikiShowArchived: toggle }[id] || null;
    },
  };
  const fetcher = async function (url) {
    urls.push(url);
    const data = answers[url];
    return data ? { ok: true, status: 200, json: async function () { return data; } } : { ok: false, status: 404 };
  };

  const ctrl = wiki.mount(doc, fetcher, function () { return 0; });
  await tick();

  assert.equal(status.textContent, "1 scratch page (1 archived).");
  assert.ok(find(list, "data-wiki-slug", "cats"));
  assert.equal(find(list, "data-wiki-slug", "old"), null);
  assert.equal(toggle.hidden, false);
  assert.match(detail.textContent, /Current body/);
  assert.match(detail.textContent, /Missing links: missing-one/);
  assert.match(detail.textContent, /Scratch draft/);

  // Clicking v1 fetches version 1 and shows v1's own links (none), not v2's missing-one.
  const v1Btn = find(detail, "data-wiki-version", "1");
  v1Btn.handlers.click();
  await tick();
  assert.ok(urls.includes("/api/wiki/cats/versions/1"));
  assert.match(detail.textContent, /Older v1 body text\./);
  assert.doesNotMatch(detail.textContent, /Missing links: missing-one/);

  // A no-op 60s poll does not wipe detail DOM or drop the selected older version.
  const bodyNodeBefore = find(detail, "data-wiki-body", "cats");
  await ctrl.load();
  assert.equal(find(detail, "data-wiki-body", "cats"), bodyNodeBefore);

  // Clicking Show archived reveals archived pages.
  toggle.handlers.click();
  assert.ok(find(list, "data-wiki-slug", "old"));
});

test("stale async responses from rapid clicks cannot overwrite the newer page or version", async () => {
  const status = el("span"), list = el("div"), detail = el("div"), toggle = el("button");
  const pending = {};
  const doc = {
    hidden: false,
    createElement: el,
    getElementById: function (id) {
      return { wikiStatus: status, wikiList: list, wikiDetail: detail, wikiShowArchived: toggle }[id] || null;
    },
  };
  const fetcher = function (url) {
    if (url === "/api/wiki") {
      return Promise.resolve({
        ok: true, status: 200,
        json: async function () {
          return {
            ok: true,
            pages: [
              { slug: "a", title: "Page A", version: 1, updated_at: "2026-12-27T01:00:00Z", archived: false, opens: 0 },
              { slug: "b", title: "Page B", version: 1, updated_at: "2026-12-27T01:00:00Z", archived: false, opens: 0 },
            ],
          };
        },
      });
    }
    return new Promise(function (resolve) { pending[url] = resolve; });
  };

  const ctrl = wiki.mount(doc, fetcher, function () { return 0; });
  await tick();
  // Auto-selected "a" is still in flight; switch to "b" and resolve "b" first, then resolve stale "a" late.
  const bPromise = ctrl.selectPage("b");
  pending["/api/wiki/b"]({
    ok: true, status: 200,
    json: async function () { return { ok: true, slug: "b", title: "Page B", version: 1, body: "Body B", links: [], missing: [], versions: [] }; },
  });
  await bPromise;
  pending["/api/wiki/a"]({
    ok: true, status: 200,
    json: async function () { return { ok: true, slug: "a", title: "Page A", version: 1, body: "Body A", links: [], missing: [], versions: [] }; },
  });
  await tick();
  assert.match(detail.textContent, /Body B/);
  assert.doesNotMatch(detail.textContent, /Body A/);
});

test("nested folders group in the list and keep slashes unescaped in API URLs", async () => {
  const status = el("span"), list = el("div"), detail = el("div"), toggle = el("button");
  const urls = [];
  const nestedSlug = "emergence-case-studies/grader-runs";
  const answers = {
    "/api/wiki": {
      ok: true,
      folders: ["emergence-case-studies"],
      pages: [
        { slug: nestedSlug, folder: "emergence-case-studies", title: "Grader Runs", version: 2, updated_at: "2026-12-28T05:00:00Z", archived: false, stale: false, opens: 1 },
        { slug: "cats", folder: "", title: "Cats", version: 1, updated_at: "2026-12-27T01:00:00Z", archived: false, stale: false, opens: 2 },
      ],
    },
    "/api/wiki/emergence-case-studies/grader-runs": {
      ok: true, slug: nestedSlug, folder: "emergence-case-studies", title: "Grader Runs", version: 2,
      updated_at: "2026-12-28T05:00:00Z", archived: false, stale: false, opens: 1,
      body: "Current nested body.", links: [], missing: [],
      versions: [{ version: 1, written_at: "2026-12-28T04:00:00Z", bytes: 40 }, { version: 2, written_at: "2026-12-28T05:00:00Z", bytes: 50 }],
    },
    "/api/wiki/emergence-case-studies/grader-runs/versions/1": {
      ok: true, slug: nestedSlug, folder: "emergence-case-studies", title: "Grader Runs v1", version: 1,
      updated_at: "2026-12-28T04:00:00Z", body: "Nested v1 body.", links: [], missing: [],
    },
  };
  const doc = {
    hidden: false,
    createElement: el,
    getElementById: function (id) {
      return { wikiStatus: status, wikiList: list, wikiDetail: detail, wikiShowArchived: toggle }[id] || null;
    },
  };
  const fetcher = async function (url) {
    urls.push(url);
    const data = answers[url];
    return data ? { ok: true, status: 200, json: async function () { return data; } } : { ok: false, status: 404 };
  };

  wiki.mount(doc, fetcher, function () { return 0; });
  await tick();

  assert.ok(find(list, "data-wiki-folder", ""));
  assert.ok(find(list, "data-wiki-folder", "emergence-case-studies"));
  assert.ok(find(list, "data-wiki-slug", nestedSlug));
  assert.ok(urls.includes("/api/wiki/emergence-case-studies/grader-runs"));
  assert.equal(urls.some(function (u) { return u.includes("%2F"); }), false);
  assert.match(detail.textContent, /emergence-case-studies\//);
  assert.match(detail.textContent, /Current nested body\./);

  const v1Btn = find(detail, "data-wiki-version", "1");
  v1Btn.handlers.click();
  await tick();
  assert.ok(urls.includes("/api/wiki/emergence-case-studies/grader-runs/versions/1"));
  assert.match(detail.textContent, /Nested v1 body\./);
});

test("shelf renders unlisted, guard-skipped, corrupt-moves, and collision warnings visibly", async () => {
  const status = el("span"), list = el("div"), detail = el("div"), toggle = el("button");
  const doc = {
    hidden: false,
    createElement: el,
    getElementById: function (id) {
      return { wikiStatus: status, wikiList: list, wikiDetail: detail, wikiShowArchived: toggle }[id] || null;
    },
  };
  const fetcher = async function (url) {
    if (url === "/api/wiki") {
      return {
        ok: true, status: 200,
        json: async function () {
          return {
            ok: true,
            folders: [],
            unlisted_count: 2,
            guard_skipped_count: 1,
            moves_corrupt_lines: 3,
            alias_collisions: { orig: ["a/one", "b/two"] },
            pages: [
              { slug: "cats", folder: "", title: "Cats", version: 1, updated_at: "2026-12-27T01:00:00Z", archived: false, stale: false, opens: 1 },
            ],
          };
        },
      };
    }
    return {
      ok: true, status: 200,
      json: async function () {
        return { ok: true, slug: "cats", folder: "", title: "Cats", version: 1, body: "Hi", links: [], missing: [], versions: [] };
      },
    };
  };

  wiki.mount(doc, fetcher, function () { return 0; });
  await tick();

  assert.equal(status.textContent, "1 scratch page (2 unlisted, 1 guard-skipped).");
  const banner = find(list, "data-wiki-warnings", "4");
  assert.ok(banner);
  assert.match(banner.textContent, /2 file\(s\) under wiki\/ skipped from listing/);
  assert.match(banner.textContent, /1 entry\/entries under wiki\/ refused by mesh-edge guard/);
  assert.match(banner.textContent, /3 malformed line\(s\) in \.moves\.jsonl/);
  assert.match(banner.textContent, /1 header-slug collision\(s\)/);
});
