const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const arcs = require("./arcs.js");
const home = require("./hub-home.js");

const HOSTILE = '<img src=x onerror="alert(1)">';
const SPEC = "docs/superpowers/specs/2026-12-24-living-memory-design.md";

function el(tag) {
  const node = {
    tag: tag, children: [], attrs: {}, handlers: {}, _text: "", className: "", scrollTop: 0,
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

function page(answers) {
  const status = el("span"), list = el("div"), urls = [];
  globalThis.setInterval = function () { return 0; };
  globalThis.clearInterval = function () {};
  return {
    status: status, list: list, urls: urls,
    doc: { hidden: false, createElement: el, getElementById: function (id) { return { arcsStatus: status, arcsList: list }[id] || null; } },
    fetchFn: async function (url) {
      urls.push(url);
      const body = answers[url];
      if (body instanceof Error) throw body;
      return body ? { ok: true, status: 200, json: async function () { return body; } }
                  : { ok: false, status: 503, json: async function () { return { detail: "x" }; } };
    },
  };
}

function tick() { return new Promise(function (r) { setTimeout(r, 5); }); }

function body(over) {
  return Object.assign({
    ok: true, day: "2026-12-25", written_at: "2026-12-25T13:00:00Z", stale: false, notes: [],
    sources: { github: { status: "ok" }, universe: { status: "ok" } },
    payload: {
      day: "2026-12-25",
      main_arcs: [{ spec: SPEC, status: "open", left: ["open PR #2"], session_running: true }],
      arcs: [{
        spec: SPEC, status: "open", session_running: true,
        prs: [{ number: 2, title: "open sky", state: "open" }],
        sessions: [{ title: "sky work", source: "cursor", running: true, branch: "feat/sky", worktree: "/wt/sky", headless: false }],
        done: [], left: ["open PR #2"], shared_with: [],
      }],
      no_spec: { prs: [], sessions: [] },
      unmatched_sessions: [],
      cuts: [],
    },
  }, over);
}

test("status line counts in-flight main arcs, never a fake zero on a failed load", () => {
  assert.equal(arcs.statusLine(null, "Could not load work in play."), "Could not load work in play.");
  assert.equal(arcs.statusLine({ notes: ["no_page_yet"] }), "No work-in-play page yet.");
  assert.equal(arcs.statusLine({
    stale: true, day: "2026-12-24",
    sources: { github: { status: "ok" }, universe: { status: "ok" } },
    payload: { main_arcs: [{}, {}] },
  }), "2 arcs in play. Page is stale: 2026-12-24.");
});

test("a fresh page starts with the in-flight count and names when it was written", () => {
  assert.equal(arcs.statusLine(body()), "1 arc in play. Written 2026-12-25T13:00:00Z.");
  assert.equal(arcs.statusLine(body({ payload: { main_arcs: [] } })), "0 arcs in play. Written 2026-12-25T13:00:00Z.");
  assert.equal(arcs.statusLine({ notes: ["orion_dev_arc_roundup_unavailable"] }),
    "The work-in-play table is not set up yet.");
});

test("the card shows main arcs first, then each arc's PRs and sessions, as text", () => {
  const doc = { createElement: el };
  const list = el("div");
  arcs.renderPage(doc, list, body({ payload: Object.assign(body().payload, {
    arcs: [Object.assign({}, body().payload.arcs[0], { spec: HOSTILE, prs: [{ number: 2, title: HOSTILE, state: "open" }],
      sessions: [{ title: HOSTILE, source: "cursor", running: true }] })],
    main_arcs: [{ spec: HOSTILE, status: "open", left: [], session_running: true }],
  }) }));
  const text = list.textContent;
  assert.ok(text.indexOf("Main arcs") < text.indexOf("PR #2"));
  assert.match(text, /PR #2/);
  assert.match(text, /cursor/);
  assert.match(text, /running/);
  assert.ok(text.split(HOSTILE).length > 2);
  assert.equal(find(list, "data-arc-id", HOSTILE).attrs["data-arc-id"], HOSTILE);
  assert.equal(fs.readFileSync(path.join(__dirname, "arcs.js"), "utf8").includes(".innerHTML"), false);
});

test("GitHub unread never prints a fake zero of PRs", () => {
  const doc = { createElement: el };
  const list = el("div");
  const unread = body();
  unread.sources = { github: { status: "UNREAD", reason: "github down" }, universe: { status: "ok" } };
  unread.payload.sources = unread.sources;
  arcs.renderPage(doc, list, unread);
  assert.match(list.textContent, /UNREAD/);
  assert.match(list.textContent, /github down/);
  assert.match(list.textContent, /PRs UNREAD/);
  assert.doesNotMatch(list.textContent, /0 PRs/);
  assert.doesNotMatch(list.textContent, /no PR yet/);
  assert.doesNotMatch(list.textContent, /PR #2/);
  assert.doesNotMatch(list.textContent, /open sky/);
});

test("an unknown live state is not printed as ended", () => {
  const doc = { createElement: el };
  const list = el("div");
  const pageBody = body();
  pageBody.payload.arcs[0].session_running = false;
  pageBody.payload.arcs[0].sessions = [{
    title: "cursor chat", source: "cursor", running: false, running_unknown: true,
    branch: "feat/x", worktree: "/wt/x", headless: false,
  }];
  pageBody.payload.main_arcs[0].session_running = false;
  arcs.renderPage(doc, list, pageBody);
  assert.match(list.textContent, /cursor chat/);
  assert.match(list.textContent, /unknown/);
  assert.doesNotMatch(list.textContent, /ended/);
  assert.doesNotMatch(list.textContent, /session running/);
});

test("an unread file list is named on that PR only", () => {
  const doc = { createElement: el };
  const list = el("div");
  const b = body();
  b.payload.no_spec.prs = [{ number: 9, title: "flaky", state: "open", files_unread: true }];
  b.payload.files_unread = [9];
  arcs.renderPage(doc, list, b);
  assert.match(list.textContent, /1 PR file list\(s\) UNREAD, an arc may be missing a PR/);
  assert.match(list.textContent, /PR #9  flaky  open  file list unread/);
  assert.doesNotMatch(list.textContent, /PR #2  open sky  open  file list unread/);
});

test("universe unread never prints a fake zero of sessions", () => {
  const doc = { createElement: el };
  const list = el("div");
  const unread = body();
  unread.sources = { github: { status: "ok" }, universe: { status: "UNREAD", reason: "map down" } };
  unread.payload.sources = unread.sources;
  arcs.renderPage(doc, list, unread);
  assert.match(list.textContent, /UNREAD/);
  assert.match(list.textContent, /map down/);
  assert.match(list.textContent, /sessions UNREAD/);
  assert.doesNotMatch(list.textContent, /0 sessions/);
  assert.doesNotMatch(list.textContent, /sky work/);
});

test("an UNREAD empty page never says 0 arcs in play or paints the tile as 0", () => {
  const unread = body({
    sources: { github: { status: "UNREAD", reason: "github down" }, universe: { status: "ok" } },
    payload: {
      day: "2026-12-25", main_arcs: [], arcs: [],
      no_spec: { prs: [], sessions: [] }, unmatched_sessions: [], cuts: [],
    },
  });
  unread.payload.sources = unread.sources;
  const line = arcs.statusLine(unread);
  assert.doesNotMatch(line, /0 arcs in play/);
  assert.match(line, /UNREAD/);
  assert.equal(home.tileCount("arcs", line, 0), "–");
  assert.equal(arcs.statusLine(body({ payload: { main_arcs: [] } })),
    "0 arcs in play. Written 2026-12-25T13:00:00Z.");
  const githubDown = body({
    sources: {
      github: { status: "UNREAD", reason: "github down" },
      universe: {
        status: "ok",
        snapshot_built_at: "2026-12-25T14:50:00+00:00",
        snapshot_age_seconds: 600,
      },
    },
  });
  githubDown.payload.sources = githubDown.sources;
  assert.match(arcs.statusLine(githubDown), /universe snapshot 2026-12-25T14:50:00\+00:00/);
  assert.match(arcs.statusLine(githubDown), /\d+ s old/);
});

test("card status says the daily write is off when write_enabled is false", () => {
  assert.match(arcs.statusLine(body({ write_enabled: false })), /daily write is off/i);
  assert.match(arcs.statusLine({ notes: ["no_page_yet"], write_enabled: false }), /daily write is off/i);
  assert.doesNotMatch(arcs.statusLine(body({ write_enabled: true })), /daily write is off/i);
});

test("status line names the universe snapshot age when the read succeeded", () => {
  const line = arcs.statusLine(body({
    sources: {
      github: { status: "ok" },
      universe: {
        status: "ok",
        snapshot_built_at: "2026-12-25T14:50:00+00:00",
        snapshot_age_seconds: 600,
      },
    },
  }));
  assert.match(line, /universe snapshot 2026-12-25T14:50:00\+00:00/);
  assert.match(line, /\d+ s old/);
  assert.doesNotMatch(line, /600 s old/);
});

test("a PR whose file list was cut says so", () => {
  const list = el("div");
  const b = body();
  b.payload.no_spec.prs = [{ number: 9, title: "huge", state: "open", files_cut: true }];
  arcs.renderPage({ createElement: el }, list, b);
  assert.match(list.textContent, /PR #9  huge  open  file list cut/);
});

test("mount reads the stored daily page and keeps the last list on a failed refresh", async () => {
  const answers = { "/api/arcs": body() };
  const p = page(answers);
  const card = arcs.mount(p.doc, p.fetchFn);
  await tick();
  assert.deepEqual(p.urls, ["/api/arcs"]);
  assert.equal(p.status.textContent, "1 arc in play. Written 2026-12-25T13:00:00Z.");
  assert.equal(find(p.list, "data-arc-id", SPEC).attrs["data-arc-id"], SPEC);
  answers["/api/arcs"] = new Error("down");
  await card.refresh();
  assert.equal(p.status.textContent, "Could not load work in play.");
  assert.match(p.list.textContent, /sky work/);
});
