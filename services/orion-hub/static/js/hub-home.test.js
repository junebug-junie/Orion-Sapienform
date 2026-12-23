const test = require("node:test");
const assert = require("node:assert/strict");
const home = require("./hub-home.js");

test("a tile says unknown, never 0, while its card has not loaded", () => {
  assert.equal(home.tileCount("people", "Loading…", 0), "–");
  assert.equal(home.tileCount("wants", "Could not load Orion's wants.", 0), "–");
  assert.equal(home.tileCount("asks", "Can't reach the Hub to load Orion's questions.", 0), "–");
  assert.equal(home.tileCount("wants", "The wants table is not set up yet.", 0), "–");
  assert.equal(home.tileCount("projects", "The projects table is not set up yet.", 0), "–");
  assert.equal(home.tileCount("asks", "Orion has no open questions for you.", 0), "0");
  assert.equal(home.tileCount("projects", "Could not load Orion's projects. Shown: as read at 9:00.", 3), "3");
});

test("a tile's number is the card's own total, not the length of a capped list", () => {
  assert.equal(home.tileCount("wants", "119 wants held. (newest 100 shown)", 100), "119");
  assert.equal(home.tileCount("people", "Orion knows 23 people and 1 animal by name.", 27), "24");
  assert.equal(home.tileCount("projects", "2 active projects, 4 ended.", 6), "2");
});

test("chores count comes from the board's own line", () => {
  assert.equal(home.tileCount("chores", "12 open issues on the board. Orion's order leads on 2.", 0), "12");
  assert.equal(home.tileCount("chores", "The board did not load.", 0), "–");
});

test("schedule count is 0 only after a good refresh with nothing waiting", () => {
  assert.equal(home.scheduleCount("3 schedule(s) need attention · 1 overdue.", false, "Last refresh: 9:00"), 3);
  assert.equal(home.scheduleCount("", true, "Last refresh: 9:00"), 0);
  assert.equal(home.scheduleCount("", true, "Schedule list failed (503)"), "–");
  assert.equal(home.scheduleCount("", true, "Loading schedules…"), null);
});

test("the ticker shows only stories with a headline, and no filler", () => {
  const payload = { run: {}, digest: { date: "2026-12-22", items: [
    { category: "ai_technology", title: " A ", summary: "S", why_it_matters: "W" }, { category: "science", title: "" }, null,
    { category: "ai_technology", title: "B" }] } };
  const stories = home.pulseStories(payload);
  assert.deepEqual(stories.map((s) => s.title), ["A", "B"]);
  assert.deepEqual(home.pulseSections(stories), ["ai technology"]);
  assert.equal(home.pulseDate(payload), "2026-12-22");
  assert.deepEqual(home.pulseStories(null), []);
  assert.equal(home.pulseDate({}), "");
});

test("asking about a story quotes it and leaves the question to Juniper", () => {
  assert.equal(home.storyQuote({ title: "A", summary: "one\ntwo" }), "> World Pulse: A\n> one two\n\n");
  assert.equal(home.storyQuote({ title: "A", summary: "" }), "> World Pulse: A\n\n");
});

test("turn settings line names every switch", () => {
  assert.equal(home.settingsSummary({ recall: true, noWrite: false, tts: false, room: true, posture: "Strict" }),
    "Recall on · No-write off · TTS off · Social room on · Strict");
  // The posture is only sent while the social room is on (app.js), so it is only named then.
  assert.equal(home.settingsSummary({ recall: true, room: false, posture: "Strict" }), "Recall on · No-write off · TTS off · Social room off");
});
