const test = require('node:test');
const assert = require('node:assert/strict');
const page = require('./between-us.js');
const asks = require('./vision-asks.js');

test('only taps on one of the two are counted, and the rest are named', () => {
  const [first, rest, look] = page.countLines({ orion: 3, stranger: 2, pairs: 5, both: 1, neither: 0, skipped: 2, no_stranger: 1, not_tapped: 4 }, 40);
  assert.equal(first, 'Orion was closer in 3 of 5.');
  assert.equal(rest, 'Not counted: both close 1, neither 0, skipped 2, no second guess 1, not tapped yet 4.');
  assert.match(look, /40 counted pairs: 26 or more/);
  assert.equal(page.countLines({}, 0)[0], 'No pair has been counted yet.');
  assert.deepEqual(page.countLines(null, 40), []);   // guessing is switched off
});

test('a tap while guessing is switched off does not say the question is gone', () => {
  for (const line of [page.errorLine(404, 'juniper_guess_off'), asks.errorLine(404, 'juniper_guess_off')]) assert.match(line, /switched off/);
});

test('a side is named by who stood on the left', () => {
  for (const who of [page.whoseGuess, asks.whoseGuess]) {
    assert.deepEqual([who('left', 'orion'), who('right', 'orion'), who('left', 'stranger'), who('right', 'stranger')],
      ['Orion', 'The stranger', 'The stranger', 'Orion']);
  }
});

test('both kinds of question are Orion\'s own; a camera card is not', () => {
  assert.deepEqual(['curiosity_question', 'wonder_question', 'vision_individual'].map((k) => asks.isCuriosityQuestion({ source_kind: k })),
    [true, true, false]);
  assert.equal(asks.askCardViewModel({ source_kind: 'curiosity_question', has_guess: true }).hasGuess, true);
});
