const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const gp = require("./gpu_pool.js");

const CONFIG = {
  cards: { gpu0: { vram_gb: 32, lendable: true }, gpu1: { vram_gb: 32 }, gpu3: { vram_gb: 32 } },
  roles: {
    chat: { kind: "llm", cards: ["gpu0"], owner: ["chat"], port: 8011 },
    agent: { kind: "llm", cards: ["gpu1"], owner: ["agent"], port: 8015 },
    metacog: { kind: "llm", cards: ["gpu3"], owner: ["metacog", "fast"], port: 8012 },
    experiment: { kind: "llm", cards: ["gpu0", "gpu1", "gpu3"], owner: ["experiment"], port: 8099, operator_only: true, swap: {} },
  },
  classes: { chat: { roles: ["chat"] }, agent: { roles: ["agent", "chat"] }, metacog: { roles: ["metacog", "agent", "chat"] },
             fast: { roles: ["metacog"] }, experiment: { roles: ["experiment"] } },
};
const STATE = {
  cards: [{ card: "gpu0", lent: true, swapped_in: [] }],
  roles: [{ role: "metacog", status: "confirmed", slots: 4, ctx_per_slot: 4096, model_file: "Qwen_Qwen3-8B-Q5_K_M.gguf", profile_name: "p" },
          { role: "chat", status: "silent", slots: 1 }],
  leases: [{ lease_id: "a", role: "metacog", status: "granted" }, { lease_id: "b", role: "metacog", status: "queued" }],
};

test("cardModel places roles on their cards, spanning seats separately, with borrowers", () => {
  const m = gp.cardModel(CONFIG, STATE);
  const gpu3 = m.cards.find((c) => c.card === "gpu3");
  const metacog = gpu3.roles[0];
  assert.equal(metacog.modelFile, "Qwen_Qwen3-8B-Q5_K_M.gguf");
  assert.equal(metacog.busy, 1);                                  // queued leases hold no slot
  assert.deepEqual(metacog.borrowers, []);                         // fast is an owner, not a borrower
  assert.deepEqual(m.cards.find((c) => c.card === "gpu0").roles[0].borrowers, ["agent", "metacog"]);
  assert.equal(m.cards.find((c) => c.card === "gpu0").lent, true);
  assert.deepEqual(m.spanning.map((r) => r.name), ["experiment"]);
});

test("liveByRole counts slots in use now and grant waits from events", () => {
  const rows = gp.liveByRole(STATE, [
    { event: "granted", role: "metacog", waited_ms: 10 }, { event: "granted", role: "metacog", waited_ms: 30 },
    { event: "expired", role: "metacog" }, { event: "recalled", role: "chat" },
    { event: "unavailable", role: "metacog", reason: "shed:host_resting" }]);   // a rest is not a failure
  const m = rows.find((r) => r.role === "metacog");
  assert.equal(m.busy, 1); assert.equal(m.grants, 2); assert.equal(m.failures, 1);
  assert.equal(m.wait_p50_ms, 20);
  assert.equal(rows.find((r) => r.role === "chat").recalls, 1);
});

test("liveByClass groups by class, holder and priority", () => {
  const rows = gp.liveByClass([
    { event: "granted", work_class: "metacog", holder: "gw", priority: "system", waited_ms: 5 },
    { event: "backlogged", work_class: "metacog", holder: "gw", priority: "system" },
    { event: "granted", work_class: "fast", holder: "gw", priority: "background", waited_ms: 1 }]);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].backlogged + rows[1].backlogged, 1);
});

test("walkerPath follows the lease's transitions with time between steps", () => {
  const p = gp.walkerPath([
    { event: "admit", status: "queued", at: "2026-09-24T12:00:00+00:00" },
    { event: "grant", from: "queued", status: "granted", role: "fast", at: "2026-09-24T12:00:02+00:00" },
    { event: "release_failed", from: "granted", status: "retry_wait", at: "2026-09-24T12:00:05+00:00" }]);
  assert.deepEqual(p.edges, [["queued", "granted"], ["granted", "retry_wait"]]);
  assert.equal(p.current, "retry_wait");
  assert.equal(p.steps[1].sincePrevMs, 2000);
});

test("walker EDGES mirror the lease graph's real transition table", () => {
  const src = fs.readFileSync(path.join(__dirname, "../../../../orion/gpu_pool/lease_graph.py"), "utf8");
  const table = src.slice(src.indexOf("_TABLE"), src.indexOf("}", src.indexOf("_TABLE")));
  const pairs = new Set();
  for (const m of table.matchAll(/\("(\w+)", "\w+"\): "(\w+)"/g)) if (m[1] !== m[2]) pairs.add(`${m[1]}>${m[2]}`);
  // retry_wait failures that exhaust attempts land on dead_letter / released (lease_graph.transition)
  ["granted>dead_letter", "recalling>dead_letter", "granted>released", "recalling>released"].forEach((p) => pairs.add(p));
  const drawn = new Set(gp.EDGES.map(([a, b]) => `${a}>${b}`));
  for (const p of pairs) assert.ok(drawn.has(p), `walker is missing edge ${p}`);
  for (const [a, b] of gp.EDGES) assert.ok(gp.NODES[a] && gp.NODES[b], `${a}>${b} has no node`);
});

test("seriesModel sums grants per bucket and keeps the worst p95", () => {
  const s = gp.seriesModel([{ t: "2026-09-24T12:00:00Z", grants: 2, wait_p95_ms: 10 },
                            { t: "2026-09-24T12:00:00Z", grants: 3, wait_p95_ms: 40 },
                            { t: "2026-09-24T12:01:00Z", grants: 1, wait_p95_ms: null }]);
  assert.equal(s.length, 2); assert.equal(s[0].grants, 5); assert.equal(s[0].p95, 40); assert.equal(s[1].p95, null);
});

test("fmtMs is readable at every scale", () => {
  assert.equal(gp.fmtMs(null), "–"); assert.equal(gp.fmtMs(250), "250 ms");
  assert.equal(gp.fmtMs(2500), "2.5 s"); assert.equal(gp.fmtMs(90000), "1.5 min");
});

test("fmtAt shows a clean UTC timestamp with milliseconds", () => {
  assert.equal(gp.fmtAt("2026-09-24T12:00:01+00:00"), "2026-09-24 12:00:01.000");
  assert.equal(gp.fmtAt(null), "");
});

test("stateAgeSec reads staleness from the pool's own timestamp", () => {
  assert.equal(gp.stateAgeSec({ generated_at: "2026-09-24T12:00:00Z" }, Date.parse("2026-09-24T12:00:30Z")), 30);
  assert.equal(gp.stateAgeSec(null, 0), null);
});

test("holdClassFor finds the class that lists the role, not the role's own name", () => {
  const cfg = { classes: { soak: { roles: ["experiment"] }, chat: { roles: ["chat"] } } };
  assert.equal(gp.holdClassFor(cfg, "experiment"), "soak");
  assert.equal(gp.holdClassFor(cfg, "nowhere"), null);
});

test("backfillLabel says N+ at the pool's cap", () => {
  assert.equal(gp.backfillLabel(12), "12");
  assert.equal(gp.backfillLabel(gp.BACKFILL_LIMIT), "1000+");
});

// --- stage 4.3: holds, children, swap state --------------------------------------------------
const HOLD_STATE = {
  cards: [{ card: "gpu2", swap_state: "fault", swap_role: "agent-gpu2", actuated_roles: ["agent-gpu2"],
            actuation: { action: "load", role: "agent-gpu2", generation: 3, reason: "demand", outcome: "failed" },
            cooldown_until: null }, { card: "gpu1" }],
  swap_guards: { thermal: "hot:temp_over_hot" },   // visual_baseline guard deleted in stage 5.4
  leases: [
    { lease_id: "h1", kind: "hold", holder: "durable-runs:r1", status: "granted", role: "agent", generation: 2, granted_at: "2026-09-25T10:00:00Z" },
    { lease_id: "c1", kind: "request", hold_lease_id: "h1", status: "granted", role: "agent" },
    { lease_id: "c2", kind: "request", hold_lease_id: "h1", status: "queued" },
    { lease_id: "h2", kind: "hold", holder: "durable-runs:r2", status: "queued" },
    { lease_id: "x", kind: "request", status: "granted", role: "metacog" },
  ],
};

test("slotUse counts a hold and its running call as one slot, an idle hold as one", () => {
  assert.deepEqual(gp.slotUse(HOLD_STATE.leases), { agent: 1, metacog: 1 });
  const idle = HOLD_STATE.leases.filter((l) => l.lease_id !== "c1");
  assert.deepEqual(gp.slotUse(idle), { agent: 1, metacog: 1 });
});

test("holdModel lists holds with their calls", () => {
  const holds = gp.holdModel(HOLD_STATE);
  assert.deepEqual(holds.map((h) => h.leaseId), ["h1", "h2"]);
  assert.equal(holds[0].inFlight, 1);
  assert.equal(holds[0].waiting, 1);
  assert.deepEqual(holds[0].children.map((c) => c.lease_id), ["c1", "c2"]);
  assert.equal(holds[1].role, null);
});

test("swapModel exposes fault and the action; guardModel says which guard blocks", () => {
  const sw = gp.swapModel(HOLD_STATE);
  assert.equal(sw.gpu2.swapState, "fault");
  assert.equal(sw.gpu2.action.outcome, "failed");
  assert.deepEqual(sw.gpu2.actuatedRoles, ["agent-gpu2"]);
  assert.equal(sw.gpu1.swapState, "idle");                       // a pre-4.3 pool sends none of it
  assert.deepEqual(gp.guardModel(HOLD_STATE), [{ name: "thermal", clear: false, why: "hot:temp_over_hot" }]);
  assert.deepEqual(gp.guardModel({ swap_guards: { thermal: null } }), [{ name: "thermal", clear: true, why: null }]);
});

test("the template carries the holds and guards mount points the renderer writes to", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "templates", "gpu_pool.html"), "utf8");
  for (const id of ["holds", "swapGuards"]) assert.ok(html.includes(`id="${id}"`), id);
  assert.ok(html.includes(".swap-fault"));
});

// --- stage 5.7: enforce is the end state -------------------------------------------------------
const LAUNCH = { actuator: "circe", service: "atlas-agent-burst" };
const CFG57 = {
  roles: {
    "agent-gpu2": { kind: "llm", cards: ["gpu2"], swap: { evicts: ["diffusion"] }, launch: LAUNCH },
    diffusion: { kind: "service", cards: ["gpu2"], launch: LAUNCH },
    experiment: { kind: "llm", cards: ["gpu0", "gpu2"], operator_only: true, swap: { evicts: "all" }, launch: null },
    soak: { kind: "llm", cards: ["gpu0", "gpu2"], operator_only: true, swap: { evicts: "all" }, launch: LAUNCH },
  },
  classes: { experiment: { roles: ["experiment"] }, soak_cls: { roles: ["soak"] } },
};

test("actuationModel: a seat is actuated iff it has a launch block; the pause comes from state", () => {
  const a = gp.actuationModel(CFG57, { mode: "enforce" });
  assert.deepEqual(a.actuated, ["agent-gpu2", "soak"]);           // diffusion is a resident, not a seat
  assert.deepEqual(a.notActuatable, { experiment: "not_actuatable:experiment" });
  assert.equal(a.paused, false);
  const p = gp.actuationModel(CFG57, { actuation_paused: { paused: true, since: "2026-09-30T07:00:00Z", by: "juniper" } });
  assert.deepEqual([p.paused, p.by], [true, "juniper"]);
  assert.equal(gp.modeLabel({ mode: "enforce", actuation_paused: { paused: true } }), "mode: enforce · model loading PAUSED");
  assert.equal(gp.modeLabel({ mode: "enforce", actuation_paused: null }), "mode: enforce");
});

test("holdControlFor: refused with the pool's own reason for a seat nothing can load, in every mode", () => {
  for (const mode of ["enforce", "observe"]) {
    const h = gp.holdControlFor(CFG57, { mode }, "experiment");
    assert.equal(h.kind, "refused");
    assert.equal(h.reason, "not_actuatable:experiment");
  }
});

test("holdControlFor: a seat that can actuate gets a hold in enforce, refused in observe or while paused", () => {
  assert.deepEqual(gp.holdControlFor(CFG57, { mode: "enforce" }, "soak"), { kind: "hold", workClass: "soak_cls" });
  assert.equal(gp.holdControlFor(CFG57, { mode: "observe" }, "soak").reason, "hold_refused_observe_mode");
  assert.equal(gp.holdControlFor(CFG57, { mode: "enforce", actuation_paused: { paused: true } }, "soak").reason,
               "actuation_paused");
  // an operator hold already there can always be released, even while paused
  const held = { mode: "observe", actuation_paused: { paused: true },
                 leases: [{ lease_id: "op1", holder: "operator:hub-operator", work_class: "soak_cls", status: "queued" }] };
  assert.deepEqual(gp.holdControlFor(CFG57, held, "soak"), { kind: "release", leaseId: "op1", status: "queued" });
});

test("the template carries the emergency-stop mount point", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "templates", "gpu_pool.html"), "utf8");
  assert.ok(html.includes('id="actuationControls"'));
});

test("debugModel lists open and ended debug lanes, and the page header names them", () => {
  const state = { mode: "enforce", shed: { debug_sessions: {
    "agent-deep": { role: "agent-deep", state: "waiting_for_normal_model", actor: "juniper", purpose: "p", closed_by: "pool", close_reason: "time_limit", normal_profile: "deep.thinker.v1", expected_profile: "deep.thinker.v1" },
    agent: { role: "agent", state: "open", actor: "juniper", purpose: "q", backend: "lapilli", expires_at: "2026-12-24T22:00:00Z" } } } };
  const m = gp.debugModel(state);
  assert.deepEqual(m.map((d) => [d.role, d.open]), [["agent", true], ["agent-deep", false]]);
  assert.equal(m[1].expectedProfile, "deep.thinker.v1");
  assert.equal(gp.modeLabel(state), "mode: enforce · debug lane: agent, agent-deep");
  assert.deepEqual(gp.debugModel({ shed: {} }), []);   // a pool from before debug lanes
  assert.deepEqual(gp.debugModel(null), []);
});

test("a run Orion started is named and linked, and any other holder is shown as it is", () => {
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const names = { "intention-1": { name: "Carrying out a promise: <b>", url: "/prime/gate/act_1" }, "intention-2": { name: "x", url: "javascript:alert(1)" } };
  assert.equal(gp.holderHtml("durable-runs:intention-1", names, esc),
    '<a href="/prime/gate/act_1" target="_blank" rel="noopener" title="durable-runs:intention-1">Carrying out a promise: &lt;b></a>');
  assert.equal(gp.holderHtml("durable-runs:intention-2", names, esc), "durable-runs:intention-2");
  assert.equal(gp.holderHtml("durable-runs:constructor", names, esc), "durable-runs:constructor");
  assert.equal(gp.holderHtml("orion-<hub>", names, esc), "orion-&lt;hub>");
  assert.equal(gp.holderHtml(null, undefined, esc), "");
});
