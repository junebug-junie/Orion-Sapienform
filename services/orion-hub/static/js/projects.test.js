const test = require("node:test");
const assert = require("node:assert/strict");
const api = require("./projects.js");
const { el, page, find, openKey, textOf, tick } = require("../../tests/projects_fake_dom.js");

const HOSTILE = '<img src=x onerror="alert(1)">';
const RUN = "/api/projects/runs/intention-aaaaaaaaaaaaaaaa";

function step(over) {
  return Object.assign({ step_id: "s1", closed_at: "2026-12-15T07:56:46Z", produced: true, note: "commit: one", commit: "d2c90102df235a", commit_subject: "one",
    files: ["README.md"], files_total: 1, plan_updated: null, review_verdict: null, review_refused: null, run_id: "intention-aaaaaaaaaaaaaaaa", turn_link: "linked" }, over);
}
function project(over) {
  return Object.assign({ project_id: "proj_1", title: "Ridge", why: "map it", status: "active", opened_at: "2026-12-08T16:00:00Z", closed_at: null,
    state: { code: "waiting", text: "Waiting for Orion to take the next step." }, step_count: 1, produced_count: 1, review: null,
    plan: { status: "missing" }, open_run: null, unclosed_runs: [], steps: [step()] }, over);
}
function list(over) { return Object.assign({ ok: true, generated_at: "2026-12-16T20:00:00Z", projects: [project()], notes: [], shown_cap: 50 }, over); }
function turn(over) {
  return Object.assign({ ok: true, running: false, notes: [], turns_cap: 3, more_turns: false, turns: [{ turn_id: "t1", started_at: "2026-12-15T07:49:49Z", recorded: 9, readable: 5,
    steps: [{ index: 4, what: "said", text: "I look.", at: "2026-12-15T07:51:09Z" }], reply: { text: "Done.", chars: 5, at: "2026-12-15T07:55:43Z" } }] }, over);
}

test("the status line never reads as an empty all-clear", () => {
  assert.equal(api.statusLine({ projects: [], notes: ["orion_project_unavailable"] }), "The projects table is not set up yet.");
  assert.equal(api.statusLine({ projects: [], notes: [] }), "Orion has not opened a project yet.");
  assert.equal(api.statusLine(list({ projects: [project({ state: { code: "stuck" } }), project({ status: "closed" })] })), "1 active project, 1 ended. Something is stuck.");
  assert.equal(api.statusLine(list({ notes: ["durable_runs_unavailable"] })), "1 active project. Some of it could not be read.");
  assert.equal(api.statusLine(list({ shown_cap: 1 })), "1 active project. (newest 1 shown)");
});

test("the plan line: none, unreadable, no such part, and the step", () => {
  assert.equal(api.planLine({ status: "missing" }), "Next step: no plan yet.");
  assert.equal(api.planLine({ status: "unread" }), "Next step: PLAN.md is there, but it could not be read.");
  assert.match(api.planLine({ status: "ok", text: "x" }), /no “next step” part\.$/);
  assert.match(api.planLine({ status: "too_long", text: "x" }), /too long to show whole/);
  assert.equal(api.planLine({ status: "ok", next_step: "add sound" }), "Next step, from Orion's plan: add sound");
  assert.equal(api.planLine({ status: "ok", next_step: "add sound", changed_at: "2026-12-16T20:27:00Z" }), "Next step, from Orion's plan (last changed 2026-12-16 20:27 UTC): add sound");
  assert.equal(api.planLine(null), "");
});

test("what a step made, its files, and how a project ended", () => {
  assert.equal(api.madeLine(step()), "Made: “one” (d2c90102df)");
  assert.equal(api.madeLine(step({ produced: false, note: "no lasting trace" })), "Made nothing that lasted: no lasting trace");
  assert.equal(api.filesLine(step({ files: null })), "Files changed: could not be read.");
  assert.match(api.filesLine(step({ files_total: 3 })), /README\.md, and 2 more$/);
  assert.match(api.endedLine(project({ status: "closed", closed_at: "2026-12-09T00:00:00Z" })), /after 1 step, 1 made something\. No reason for closing is recorded\.$/);
  assert.match(api.endedLine(project({ status: "closed", review: { verdict: "stop" } })), /Orion's last review said stop\.$/);
});

test("hostile text stays text, and a review is called Orion's own judgement", () => {
  const p = page({});
  const card = api.renderProject(p.doc, { isOpen: () => true, setOpen() {}, loadTurn() {} },
    project({ title: HOSTILE, why: HOSTILE, plan: { status: "ok", next_step: HOSTILE, text: HOSTILE }, review: { verdict: "drifted", quote: HOSTILE, at: "2026-12-15T07:56:46Z" },
      steps: [step({ note: HOSTILE, commit_subject: HOSTILE, files: [HOSTILE], review_refused: HOSTILE })] }));
  assert.ok(textOf(card).split(HOSTILE).length > 9);  // the fake page throws on innerHTML
  assert.match(textOf(card), /drifted from its purpose\. Orion's own judgement, not checked\./);
});

test("a project no turn of Orion's opened says so, and only that one", () => {
  const p = page({});
  const show = (over) => textOf(api.renderProject(p.doc, { isOpen: () => false, setOpen() {}, loadTurn() {} }, project(over)));
  assert.match(show({ opened_in_turn: false, status: "closed" }), /No turn of Orion's is recorded as opening this project/);
  assert.doesNotMatch(show({ opened_in_turn: true }) + show({ opened_in_turn: null }), /No turn of Orion's/);
});

test("a step's turn loads only when the step is opened, once", async () => {
  const p = page({ "/api/projects": list(), [RUN]: turn() });
  const card = api.mount(p.doc, p.fetchFn);
  await tick();
  assert.deepEqual(p.urls, ["/api/projects"]);
  openKey(p.list, "project:proj_1");
  await tick();
  assert.deepEqual(p.urls, ["/api/projects"]);
  openKey(p.list, "step:s1");
  await tick();
  assert.deepEqual(p.urls, ["/api/projects", RUN]);
  assert.match(textOf(p.list), /Orion's closing reply/);
  p.list.scrollTop = 120;
  const steps = find(p.list, "data-turn-list");
  steps.scrollTop = 40;
  steps.handlers.scroll();
  await card.refresh();
  await tick();
  assert.equal(p.urls.filter((u) => u === RUN).length, 1);  // a finished turn does not change
  assert.equal(find(p.list, "data-key", "step:s1").open, true);  // a refresh keeps what she opened
  assert.match(textOf(p.list), /I look\./);
  assert.equal(p.list.scrollTop, 120);
  assert.notEqual(find(p.list, "data-turn-list"), steps);
  assert.equal(find(p.list, "data-turn-list").scrollTop, 40);
});

test("a running step is read again at each refresh", async () => {
  const open_run = { state: "running", run_id: "intention-aaaaaaaaaaaaaaaa", started_at: "2026-12-16T19:51:00Z", ended: null };
  const live = turn({ running: true });
  live.turns[0].reply = null;
  const answers = { "/api/projects": list({ projects: [project({ open_run, steps: [], step_count: 0, produced_count: 0 })] }), [RUN]: live };
  const p = page(answers);
  const card = api.mount(p.doc, p.fetchFn);
  await tick();
  openKey(p.list, "project:proj_1");
  openKey(p.list, "run:intention-aaaaaaaaaaaaaaaa");
  await tick();
  assert.match(textOf(p.list), /1 of 9 recorded steps so far/);
  assert.match(textOf(p.list), /the step has not ended/);
  answers[RUN] = new Error("down");
  await card.refresh();
  await tick();
  assert.equal(p.urls.filter((u) => u === RUN).length, 2);
  assert.match(textOf(p.list), /I look\.[\s\S]*Could not load newer steps\./);
});

test("between tries the row does not say running, and cut steps are said", async () => {
  const open_run = { state: "retrying", run_id: "intention-aaaaaaaaaaaaaaaa", taken_at: "2026-12-16T19:40:00Z", started_at: "2026-12-16T19:51:00Z", ended: null };
  const p = page({ "/api/projects": list({ projects: [project({ open_run, unclosed_known: false })] }) });
  api.mount(p.doc, p.fetchFn);
  await tick();
  openKey(p.list, "project:proj_1");
  assert.match(textOf(p.list), /Not finished\. Taken on at 2026-12-16 19:40 UTC, last started at 2026-12-16 19:51 UTC/);
  assert.doesNotMatch(textOf(p.list), /Running since/);
  assert.match(textOf(p.list), /Tries that ended without a step are not listed here/);
});

test("a reply stored late appears at the next refresh", async () => {
  const body = turn();
  body.turns[0].reply = null;
  const answers = { "/api/projects": list(), [RUN]: body };
  const p = page(answers);
  const card = api.mount(p.doc, p.fetchFn);
  await tick();
  openKey(p.list, "project:proj_1");
  openKey(p.list, "step:s1");
  await tick();
  assert.match(textOf(p.list), /No closing reply is stored/);
  answers[RUN] = turn();
  await card.refresh();
  await tick();
  assert.match(textOf(p.list), /Orion's closing reply/);
});

test("an older answer that comes back last does not replace the newer one", async () => {
  const waits = [];
  const p = page({});
  const card = api.mount(p.doc, () => new Promise((done) => waits.push((body) => done({ ok: true, status: 200, json: async () => body }))));
  card.refresh();
  waits[1](list({ projects: [project({ title: "Newer" })] }));
  await tick();
  waits[0](list({ projects: [project({ title: "Older" })] }));
  await tick();
  assert.match(textOf(p.list), /Newer/);
  assert.doesNotMatch(textOf(p.list), /Older/);
});

test("a step that cannot be linked says so and asks for nothing", async () => {
  const p = page({ "/api/projects": list({ projects: [project({ steps: [step({ turn_link: "none", run_id: null }), step({ step_id: "s2", turn_link: "unknown", run_id: null })] })] }) });
  api.mount(p.doc, p.fetchFn);
  await tick();
  ["project:proj_1", "step:s1", "step:s2"].forEach((k) => openKey(p.list, k));
  await tick();
  assert.match(textOf(p.list), /What Orion did in this step was not recorded under its id\./);
  assert.match(textOf(p.list), /could not be looked up now\./);
  assert.equal(p.urls.length, 1);
});

test("turn texts: no turn, nothing recorded, cut lists, missing tables, several tries", () => {
  const show = (body) => { const box = el("div"); api.renderTurn({ createElement: el }, box, body); return textOf(box); };
  assert.match(show(turn({ turns: [] })), /not recorded under its id/);
  assert.match(show(turn({ turns: [], running: true })), /has not started yet/);
  const missing = show(turn({ turns: [], notes: ["durable_runs_unavailable"] }));
  assert.match(missing, /could not be read/);
  assert.doesNotMatch(missing, /not recorded under its id/);
  const bare = turn();
  Object.assign(bare.turns[0], { recorded: 0, readable: 0, steps: [], reply: null });
  assert.match(show(bare), /No closing reply is stored[\s\S]*No step of this turn was recorded\./);
  const cut = turn();
  cut.turns[0].reply.chars = 9000;
  assert.match(show(cut), /The first 5 of 9000 characters\.[\s\S]*4 are not shown[\s\S]*The earliest 4 are left out\./);
  const two = turn({ more_turns: true });
  two.turns.push(Object.assign({}, two.turns[0], { reply: null }));
  assert.match(show(two), /Only the newest 3 tries[\s\S]*Try 2 of those shown, started [\s\S]*Try 1 of those shown, started /);
});

test("ended projects are folded, notes are shown, and a failed load keeps the old list", async () => {
  const answers = { "/api/projects": list({ notes: ["durable_runs_unavailable"], projects: [project(), project({ project_id: "proj_2", title: "Old one", status: "closed", closed_at: "2026-12-09T00:00:00Z", plan: null, steps: [] })] }) };
  const p = page(answers);
  const card = api.mount(p.doc, p.fetchFn);
  await tick();
  assert.match(textOf(p.list), /Ended projects \(1\)/);
  assert.doesNotMatch(textOf(p.list), /Old one/);
  assert.match(textOf(p.list), /cannot say whether a step is running/);
  openKey(p.list, "ended");
  assert.match(textOf(p.list), /Old one[\s\S]*Closed on 2026-12-09 00:00 UTC/);
  answers["/api/projects"] = new Error("down");
  await card.refresh();
  assert.equal(textOf(p.status), "Could not load Orion's projects. Shown: as read at 2026-12-16 20:00 UTC.");
  assert.match(textOf(p.list), /Ridge/);
  const cold = page({});
  api.mount(cold.doc, cold.fetchFn);
  await tick();
  assert.equal(textOf(cold.status), "Could not load Orion's projects.");
});
