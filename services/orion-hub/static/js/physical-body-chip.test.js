const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chipText, chipTitle, cameraLine, sessionText } = require("./physical-body-chip.js");

test("never published reads as never published, not idle", () => {
  assert.equal(chipText({ status: "never_published", state: null }), "Body: never published");
});

test("live chip shows age and mode/owner", () => {
  const data = { status: "live", age_s: 2.4, state: { control_mode: "RC_CONTROL", command_owner: "physical_rc" } };
  assert.equal(chipText(data), "Body: live 2s · RC_CONTROL/physical_rc");
});

test("title lists leaves and the last outcome", () => {
  const data = {
    status: "stale",
    state: { uno: { availability: "stale" }, serial: { availability: "stale" }, e_stop: { availability: "not_fitted" } },
    outcomes: [{ status: "interrupted_manual_takeover", reason: "rc stick moved" }],
    received_count: 3,
    invalid_count: 1,
  };
  const t = chipTitle(data);
  assert.match(t, /uno=stale serial=stale e_stop=not_fitted battery=unknown/);
  assert.match(t, /last outcome: interrupted_manual_takeover \(rc stick moved\)/);
  assert.match(t, /received 3, invalid 1/);
});

test("title shows camera live or stale with the frame age", () => {
  const data = { status: "live", state: {} };
  assert.match(chipTitle(data, { available: true, stale: false, age_sec: 1.2 }), /camera: live \(1s\)/);
  assert.match(chipTitle(data, { available: true, stale: true, age_sec: 85 }), /camera: stale \(85s\)/);
});

test("camera with no frame or a failed read says so, never live", () => {
  assert.equal(cameraLine({ available: false, reason: "no_frame_seen_yet" }), "camera: no frame (no_frame_seen_yet)");
  assert.equal(cameraLine(null), "camera: unknown (frame read failed)");
  assert.doesNotMatch(chipTitle({ status: "live", state: {} }), /camera:/);
});

test("live but undrivable shows in the chip text (issue #4713)", () => {
  const base = { status: "live", age_s: 1, state: { control_mode: "SAFE_IDLE", command_owner: "none" } };
  const notReady = { ...base, state: { ...base.state, serial: { availability: "observed", value: { proto: 2, ready: false } } } };
  assert.equal(chipText(notReady), "Body: live 1s · SAFE_IDLE/none · undrivable (link not ready)");
  const old = { ...base, state: { ...base.state, serial: { availability: "observed", value: { proto: 1, ready: false } } } };
  assert.equal(chipText(old), "Body: live 1s · SAFE_IDLE/none · undrivable (proto 1)");
  const ok = { ...base, state: { ...base.state, serial: { availability: "observed", value: { proto: 2, ready: true } } } };
  assert.equal(chipText(ok), "Body: live 1s · SAFE_IDLE/none");
});

// --- Phase 6: the Orion session lease (state.orion_session) ---

function withSession(session, status = "live") {
  return {
    status,
    age_s: 1,
    state: { control_mode: "SAFE_IDLE", command_owner: "none", orion_session: session },
    outcomes: [{ status: "completed", reason: "ttl", why: "I want to see the door" }],
  };
}

const LEASE = {
  lease_id: "session:juniper:abc",
  who: "juniper",
  armed_at: "2026-12-09T19:00:00Z",
  expires_at: "2026-12-09T19:15:00Z",
  moves_max: 10,
};

test("session lifecycle on the chip: none, waiting, live with moves left, ended with its reason", () => {
  // Never armed: the chip text is unchanged and the title says so.
  const none = withSession(null);
  assert.equal(chipText(none), "Body: live 1s · SAFE_IDLE/none");
  assert.match(chipTitle(none), /session: none armed/);
  // Armed, RC proof not seen yet.
  const pending = withSession({ ...LEASE, status: "pending_rc_proof", moves_used: 0 });
  assert.equal(chipText(pending), "Body: live 1s · SAFE_IDLE/none · session waiting for RC proof");
  // Live: moves left = moves_max - moves_used.
  const live = withSession({ ...LEASE, status: "live", live_at: "2026-12-09T19:00:20Z", moves_used: 3 });
  assert.equal(chipText(live), "Body: live 1s · SAFE_IDLE/none · session live, 7 moves left");
  assert.match(chipTitle(live), /session: live, 7 moves left, 3 of 10 moves used, armed by juniper, expires 2026-12-09T19:15:00Z/);
  const last = withSession({ ...LEASE, status: "live", live_at: "2026-12-09T19:00:20Z", moves_used: 9 });
  assert.equal(sessionText(last), "session live, 1 move left");
  // Ended: the reason word is shown, and no expiry.
  const ended = withSession({ ...LEASE, status: "ended", moves_used: 4, ended_reason: "rc_takeover" });
  assert.equal(chipText(ended), "Body: live 1s · SAFE_IDLE/none · session ended: rc_takeover");
  assert.match(chipTitle(ended), /session: ended: rc_takeover, 4 of 10 moves used, armed by juniper$/m);
  assert.doesNotMatch(chipTitle(ended), /expires/);
});

test("a stale body never shows its last session as live", () => {
  const stale = withSession({ ...LEASE, status: "live", live_at: "2026-12-09T19:00:20Z", moves_used: 3 }, "stale");
  assert.equal(sessionText(stale), "session unknown (body stale)");
  assert.doesNotMatch(chipText(stale), /session live/);
  // An ended session stays ended whatever the body status: an ended lease never revives.
  const ended = withSession({ ...LEASE, status: "ended", moves_used: 4, ended_reason: "link_lost" }, "unreachable");
  assert.equal(sessionText(ended), "session ended: link_lost");
});

test("the chip never shows a move's why (Phase 6 spec 6.2: status and reason only)", () => {
  const live = withSession({ ...LEASE, status: "live", live_at: "2026-12-09T19:00:20Z", moves_used: 1 });
  assert.doesNotMatch(chipText(live) + chipTitle(live), /door/);
});

test("the Hub page has the chip element and loads this script", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "templates", "index.html"), "utf8");
  assert.match(html, /id="physicalBodyChip"/);
  assert.match(html, /<script src="\/static\/js\/physical-body-chip\.js\?v=\{\{HUB_UI_ASSET_VERSION\}\}" defer><\/script>/);
});
