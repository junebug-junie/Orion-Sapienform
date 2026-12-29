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
  assert.equal(home.tileCount("arcs", "2 arcs in play. Page is stale: 2026-12-24.", 2), "2");
  assert.equal(home.tileCount("arcs", "Could not load work in play.", 0), "–");
  assert.equal(home.tileCount("arcs", "No work-in-play page yet.", 0), "–");
  assert.equal(home.tileCount("arcs", "github UNREAD github down.", 0), "–");
  assert.equal(home.tileCount("arcs", "github UNREAD github down.", 3), "–");
  assert.equal(home.tileCount("wiki", "2 scratch pages (1 archived).", 2), "2");
  assert.equal(home.tileCount("wiki", "0 scratch pages yet.", 0), "0");
  assert.equal(home.tileCount("wiki", "Could not load Orion's scratch wiki.", 2), "–");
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
  assert.equal(home.scheduleCount("Several schedules need attention", false, "Last refresh: 9:00"), "–");
});

test("the ticker shows only stories with a headline, and no filler", () => {
  const payload = { run: {}, digest: { date: "2026-12-22", items: [
    { category: "ai_technology", title: " A ", summary: "S", why_it_matters: "W" }, { category: "science", title: "" }, null,
    { category: "ai_technology", title: "B" }] } };
  const stories = home.pulseStories(payload);
  assert.deepEqual(stories.map((s) => s.title), ["A", "B"]);
  assert.deepEqual(home.pulseSections(stories), ["AI technology"]);
  assert.deepEqual(home.pulseStories(null), []);
});

test("asking about a story quotes it and leaves the question to Juniper", () => {
  assert.equal(home.storyQuote({ title: "A", summary: "one\ntwo" }), "> World Pulse: A\n> one two\n\n");
  assert.equal(home.storyQuote({ title: "A", summary: "" }, "r1"), "> World Pulse (run r1): A\n\n");
  assert.equal(home.storyQuote({ title: "A", summary: "" }), "> World Pulse: A\n\n");
});

test("turn settings line names every switch", () => {
  assert.equal(home.settingsSummary({ recall: true, noWrite: false, tts: false, room: true, posture: "Strict" }),
    "Recall on · No-write off · TTS off · Social room on · Strict");
  // The posture is only sent while the social room is on (app.js), so it is only named then.
  assert.equal(home.settingsSummary({ recall: true, room: false, posture: "Strict" }), "Recall on · No-write off · TTS off · Social room off");
});

test("the ticker names the day a digest was made, and says when it is old", () => {
  const p = { run: {}, digest: { date: "2026-12-21", generated_at: "2026-12-22T19:00:00Z", items: [] } };
  assert.deepEqual(home.pulseDay(p, new Date("2026-12-23T19:00:00Z")), { text: "Dec 22", old: false });
  assert.deepEqual(home.pulseDay(p, new Date("2026-12-25T19:00:00Z")), { text: "Dec 22 · 3 days old", old: true });
  // Whole days that have passed, never rounded up: 37 hours is 1 day, 60 hours is 2.
  assert.equal(home.pulseDay(p, new Date("2026-12-24T08:00:00Z")).text, "Dec 22 · 1 day old");
  assert.equal(home.pulseDay(p, new Date("2026-12-25T07:00:00Z")).text, "Dec 22 · 2 days old");
  assert.deepEqual(home.pulseDay(null, new Date()), { text: "", old: false });
});

test("an empty ticker says why in words, never a run id", () => {
  const now = new Date("2026-12-22T20:00:00Z");
  assert.equal(home.pulseNote(undefined, "No run loaded.", now), "Loading World Pulse…");
  assert.equal(home.pulseNote(null, "No world pulse run available.", now), "No world pulse run available.");
  assert.equal(home.pulseNote({ run: { run_id: "4f2a" }, digest: { generated_at: "2026-12-22T19:00:00Z" } }, "Run 4f2a", now),
    "The World Pulse of Dec 22 has no stories.");
});

test("a line that only repeats the headline is not shown again", () => {
  const line = "A bill passes (1 articles across 1 sources)";
  const story = (summary, why) => home.pulseStories({ digest: { items: [{ title: "A bill passes", summary: summary, why_it_matters: why }] } })[0];
  assert.deepEqual(story(line, line), { section: "", title: "A bill passes", summary: "1 articles across 1 sources", why: "" });
  assert.equal(story("A bill passes", "It caps exports.").summary, "");
  assert.equal(story("A bill passes", "It caps exports.").why, "It caps exports.");
});
