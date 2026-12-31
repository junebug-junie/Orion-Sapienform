const test = require('node:test');
const assert = require('node:assert/strict');
const sitting = require('./sitting.js');

test('only a thumbnail id becomes a picture address', () => {
  const h = 'ab'.repeat(32);
  assert.equal(sitting.thumbUrl('thumb:' + h), '/api/vision/crop-thumbs/' + h);
  for (const bad of ['thumb:../x', 'https://x/y.jpg', '', null]) assert.equal(sitting.thumbUrl(bad), '');
});

test('the start says how many there are, and says so when there are fewer than planned', () => {
  assert.equal(sitting.introText({ ready: 110, named_visits: 60, goal: 60 }), 'There are 110 visits to check.');
  assert.match(sitting.introText({ ready: 31, named_visits: 12, goal: 60 }), /^There are 31 visits to check\. .*only 12 visits so far, and 60 are needed/);
  assert.match(sitting.introText({ ready: 0, named_visits: 0, goal: 60 }), /^There is nothing to check right now/);
  assert.equal(sitting.introText({ open: { answered: 7, total: 90 } }), 'You have checked 7 of 90 visits. You can go on where you stopped.');
});

test('the next card is the first one without an answer', () => {
  assert.equal(sitting.nextCard([{ answered: true }, { answered: false }, { answered: false }]), 1);
  assert.equal(sitting.nextCard([{ answered: true }]), -1);
});

test('the name Orion said is not offered as who it really was', () => {
  const people = [{ name: 'Ana' }, { name: 'Bo' }];
  assert.deepEqual(sitting.otherPeople(people, ' ana').map((p) => p.name), ['Bo']);
});

test('problems are said in words, never as a code', () => {
  assert.match(sitting.problem('ask_schema_missing'), /database tables have not been added/);
  assert.match(sitting.problem('sitting_no_access'), /not allowed/);
  assert.equal(sitting.problem('something_else'), 'That did not work. Please try again.');
});

test('one line per camera', () => {
  assert.equal(sitting.countLine({ right: 18, wrong: 1, unsure: 3 }), "18 right, 1 wrong, 3 can't tell");
});

test('visits without a name are announced after the others, or alone', () => {
  assert.equal(sitting.introText({ ready: 60, named_visits: 60, goal: 60, who: 10 }),
    'There are 60 visits to check. After them come up to 10 visits no camera could put a name to. Those cards ask who it is.');
  assert.match(sitting.introText({ ready: 0, named_visits: 0, goal: 60, who: 1 }), /^There is no name to check right now, but there is up to 1 visit no camera/);
  assert.equal(sitting.introText({ ready: 60, named_visits: 60, goal: 60, who: 0 }), 'There are 60 visits to check.');
  assert.equal(sitting.whoLine({ named: 3, stranger: 1, mixed: 0, unsure: 2 }), "you named 3, 1 you don't know, 0 with more than one person, 2 can't tell");
});

test('the line on the Hub starts with the number that is left, for the tile', () => {
  assert.equal(sitting.statusLine({ open: { answered: 14, total: 51 } }), '37 left to check. You have done 14 of 51.');
  assert.equal(sitting.statusLine({ ready: 31, who: 0 }), '31 to check.');
  assert.equal(sitting.statusLine({ ready: 31, who: 10 }), '31 to check, and up to 10 with no name yet.');
  assert.equal(sitting.statusLine({ ready: 0, who: 4 }), '4 at most, all with no name yet.');
  // 0 because all is checked, and 0 because nobody has looked for days, must not read the same.
  assert.equal(sitting.statusLine({ ready: 0, last_looked: 'Monday 29 December, 8:02 PM' }), '0 to check. Orion last worked out who was on camera on Monday 29 December, 8:02 PM.');
  assert.equal(sitting.statusLine({ ready: 0, last_looked: null }), '0 to check. Orion has not worked out who was on camera yet.');
  const gate = { clue: 'Face', checked: 17, needed: 60, wrong: 2, allowed: 1, passed: false };
  const locked = 'No camera may tell Orion a name from a face yet. Face: 17 of 60 checks count, 2 of them wrong. At most 1 may be, so more checks alone cannot change that.';
  assert.equal(sitting.statusLine({ ready: 2, who: 8, gate }), '2 to check, and up to 8 with no name yet. ' + locked);
  assert.equal(sitting.statusLine({ open: { answered: 14, total: 51 }, gate }), '37 left to check. You have done 14 of 51. ' + locked);
  assert.ok(sitting.statusLine({ ready: 0, last_looked: null, gate }).endsWith(' yet. ' + locked));
  assert.ok(sitting.introText({ ready: 2, named_visits: 2, goal: 60, gate }).endsWith(locked));
  assert.ok(sitting.statusLine({ ready: 2, gate: { ...gate, wrong: 1 } }).endsWith('17 of 60 checks count, 1 of them wrong (at most 1 may be).'));
  assert.equal(sitting.statusLine({ ready: 2, gate: { ...gate, passed: true } }), '2 to check.');
  const short = { ...gate, checked: 0, wrong: 0, could: 14, could_people: 4, people_needed: 8 };
  assert.ok(sitting.statusLine({ ready: 23, gate: short }).endsWith(' The visits there are now can bring that to 14 at most, with 4 of the 8 people needed.'));
  assert.ok(!sitting.statusLine({ ready: 70, gate: { ...short, could: 60, could_people: 8 } }).includes('at most, with'));
});
