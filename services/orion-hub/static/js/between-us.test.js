const test = require('node:test');
const assert = require('node:assert/strict');
const page = require('./between-us.js');
const asks = require('./vision-asks.js');

test('only taps on one of the two are counted, and the rest are named', () => {
  const [first, models, rest, left_out, removed, look] = page.countLines({ orion: 3, stranger: 2, pairs: 5, both: 1, neither: 0, skipped: 2, no_stranger: 1,
    not_tapped: 4, other_model: 2, model_unknown: 1, seen: 3, not_checked: 1, taps_removed: 2 }, 40, [{ model: 'tern-small', pairs: 4 }, { model: 'wren-big', pairs: 1 }]);
  assert.equal(models, 'Counted pairs by the model that made both guesses: tern-small 4, wren-big 1.');
  assert.match(look, /does not read GitHub itself, AI Town/);
  assert.match(look, /more often than luck would give\. That may be because they know you, or because a whole run/);
  assert.doesNotMatch(look, /means they know you/);
  assert.equal(left_out, "Tapped but not counted: 2 not the same model, 1 model unknown, 3 where Orion's guess was already in something you could read, " +
    "1 where that could not be checked.");
  assert.equal(removed, '2 taps removed by Forget.');
  assert.match(look, /copied words, not the same idea/);
  assert.equal(first, 'Orion was closer in 3 of 5.');
  assert.equal(rest, 'Not counted: both close 1, neither 0, skipped 2, no second guess 1, not tapped yet 4.');
  assert.match(look, /40 counted pairs, with 2 taps removed by Forget: 26 or more/);
  assert.equal(page.countLines({}, 0)[0], 'No pair has been counted yet.');
  assert.deepEqual(page.countLines(null, 40), []);   // guessing is switched off
});

test('how often the marks were asked is shown, and that it could not be read', () => {
  const days = [{ day: '2027-01-03', asks: 12, held: 1, refused: 2, hub_asks: 40, hub_held: 3 }, { day: '2027-01-02', asks: 31, held: 0, refused: 0 }];
  assert.equal(page.askedLine(days), "Texts from outside Hub checked against what you took back, on 2027-01-03: 12, held back 1, refused because a day's limit was reached 2. " +
    "Most in one day in the last two weeks: 31. Hub's own checks that day: 40, held back 3.");
  assert.match(page.askedLine(null), /could not be read/);
  assert.deepEqual([page.askedLine([]), page.askedLine(undefined)], ['', '']);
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
