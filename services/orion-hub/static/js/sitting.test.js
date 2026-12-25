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
