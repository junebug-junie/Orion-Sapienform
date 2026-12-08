const test = require("node:test");
const assert = require("node:assert/strict");
const { chipText, chipTitle, cameraLine } = require("./physical-body-chip.js");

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
