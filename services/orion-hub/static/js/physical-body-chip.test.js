const test = require("node:test");
const assert = require("node:assert/strict");
const { chipText, chipTitle } = require("./physical-body-chip.js");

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
