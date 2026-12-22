const test = require("node:test");
const assert = require("node:assert/strict");
const bills = require("./orion-energy-bills.js");

test("a blank line is left out, never sent as 0", () => {
  assert.deepEqual(bills.payloadFrom({ kwh_billed: "2800", taxes: " ", credits: "-0.5", due_date: "" }),
    { kwh_billed: 2800, credits: -0.5 });
});

test("dates do not shift by time zone", () => {
  assert.equal(bills.fmtDay("2026-10-01"), "Oct 1, 2026");
});

test("names the missing stretch", () => {
  assert.equal(bills.missingText([{ start: "2026-10-19", end: "2026-12-18", bills: 2 }]),
    "No bill on file for Oct 19, 2026 to Dec 18, 2026 (about 2 bills).");
  assert.equal(bills.missingText([]), "");
});

test("a replaced bill has landed only once the new copy is on file", () => {
  const p = { billing_period_start: "2026-10-19", billing_period_end: "2026-11-18" };
  const row = (at) => [Object.assign({ retrieved_at: at }, p)];
  assert.equal(bills.landed(row("2026-12-01T00:00:00Z"), p, "2026-12-22T10:00:00Z"), false);
  assert.equal(bills.landed(row("2026-12-22T10:00:40Z"), p, "2026-12-22T10:00:00Z"), true);
});

test("server errors read as sentences", () => {
  assert.equal(bills.errorText({ detail: "No." }), "No.");
  assert.equal(bills.errorText({ detail: { code: "already_on_file", message: "On file." } }), "On file.");
  assert.equal(bills.errorText({ detail: [{ loc: ["body", "kwh_billed"], msg: "too small" }] }), "kWh billed: too small");
  assert.match(bills.errorText(null), /Nothing was saved/);
});
