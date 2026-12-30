# The sitting is a tile and a pop-up on the Hub home, in the Hub's own style

## Why this exists

The page where Juniper checks who Orion saw on the cameras was hard to find and looked like it belonged somewhere else. It was a separate page behind a small text link inside the "People Orion knows" card, and it had its own light and dark colours. She asked for it as a pop-up beside Chores and Orion's projects, in the house style.

## The broader arc

"Recognize anyone": Orion says a person's name from a camera only after Juniper's own checks show that the names there are right (`docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md`). Those checks are made on this page, so it has to be easy to reach.

## What came before

- PR #5913 built the sitting and its page. This keeps the same cards and routes.
- PR #6032 added naming each picture, the "Who is this?" cards and "Look again". All of that works the same in the pop-up.

## Related tickets

None. Juniper asked for this directly on 2026-12-29.

## What this changes

- The Hub home has a tenth tile, "Who was it?", with the number of visits left to check.
- Its button opens the sitting as a pop-up over the Hub. On a phone the pop-up takes the whole screen, so the answer buttons stay in reach.
- It uses the Hub's dark colours, buttons and spacing.
- Closing it keeps the place: opening it again shows the same card. While it is closed, the keys Y, N, T and U do nothing.
- The small text link in the people card is gone.
- An answer stays until she takes it back. A second, different answer to the same card, from an old tab or another device, is refused and she is told.

## What this does not do

- It does not change what is asked, or what Orion hears.
- An undone answer leaves no readable history (see Risks).
- The address `/sitting` still works, with the same script and the same style. It is the same sitting, not a second one.
- Escape now closes the pop-up, also while she is picking a name. On `/sitting` it still goes one step back.
- Not verified on the running system, and not checked on a real iPhone.

## Summary

- `templates/index.html`: tile, `#sittingCard`, pop-up `#hubPopSitting`. It uses the pop-up code `hub-home.js` already has (Escape, Tab, focus given back, click outside).
- `static/css/sitting.css` (new): every rule is under `#sittingRoot`, so its short class names (`.card`, `.top`, `.no`) reach nothing else on the home. `templates/sitting.html` loses its own style block.
- `static/js/sitting.js`: `mountHub` writes the card's line and builds the sitting the first time the pop-up opens. `mount` takes the pop-up it is in. The page load makes one `GET /api/sitting`, which writes nothing: on the live Hub 45 to 95 ms with a sitting open, 90 to 240 ms with none open (it then counts what a new one would hold), and 3.4 s once on a first call. Coming back to the tab asks again at most once a minute.
- `scripts/sitting_routes.py`: `_not_over_another` refuses a different answer to an answered card (409 `already_answered`), inside the transaction. "Look again" sends `again`. `GET /api/sitting` also gives `last_looked`.
- `static/js/hub-home.js`, `static/css/hub-home.css`: the new tile and deck.

## Env/config changes

None. No schema, channel, table or grant changes.

## Tests run

```text
Browser, Playwright 1.66 image: test_sitting_browser_smoke.py (Firefox 1280 px, WebKit 390 px) and test_hub_home_browser_smoke.py: 45 passed
After the review fixes: test_sitting_browser_smoke.py 32 passed; its 8 new or changed cases fail on the script before them
node --test services/orion-hub/static/js/*.test.js: 755 passed
test_sitting_routes.py on a throwaway Postgres 16: 65 passed, on Python 3.12 and in Hub's own image (Python 3.10). test_hub_home_layout.py: passed
With the server guard: both browser files 53 passed
```

New browser tests: the whole sitting inside the pop-up (tile number, answers in reach at 720 px high, closed keys answer nothing, an answer given elsewhere is picked up, close from the end page), and a Hub that cannot read the sitting shows a dash, never 0.

## Evals run

None apply: this changes a page, not a judgement.

## Review findings fixed

An independent review found four, all in opening the pop-up again. Each has a browser test that fails on the script before the fix.

- Finding: the second tap of a double tap on "Go on" could answer the card under it.
  - Fix: opening starts the same 300 ms pause a new card has.
  - Evidence: `test_a_double_tap_on_go_on_answers_nothing`
- Finding: after a finished sitting, U on the start page took back a saved answer.
  - Fix: opening from the start or end page forgets the last sitting.
  - Evidence: last step of `test_the_sitting_is_a_tile_and_a_pop_up_on_the_hub_home`
- Finding: closing while an answer was being saved left an old number on the tile, and a failed save was never told.
  - Fix: the line is read again when the save ends, and the message waits until she opens the pop-up again.
  - Evidence: `test_an_answer_that_ends_after_closing_is_counted_and_a_failed_one_is_told`
- Finding: a slow start page could cover a card that was already shown.
  - Fix: a start page that comes after something else was shown is dropped.
  - Evidence: `test_a_start_page_that_comes_late_does_not_cover_a_card`

A second look at the fixes found two more:

- Finding: the second tap on "Go on" could still hit Undo.
  - Fix: Undo has the same pause after opening.
  - Evidence: `test_a_double_tap_on_go_on_answers_nothing`
- Finding: "Look again" at a card that was undone on another device would have counted, though she had seen the results.
  - Fix: refused (409 `card_is_open_again`), and the page asks the card as an open one.
  - Evidence: `test_another_answer_to_an_answered_card_is_refused_and_changes_nothing`

Orion's review 1/3 (they approve, on the condition that the server guards the answers):

- Finding: the server let a second answer replace the first without a word.
  - Fix: refused unless undo came first. Two devices at once: one is kept whole, the others get 409.
  - Evidence: `test_another_answer_to_an_answered_card_is_refused_and_changes_nothing`, `test_two_devices_answer_one_card_at_once_and_one_whole_answer_stays`
- Finding: a 0 on the tile could mean "all checked" or "nothing was looked at".
  - Fix: with a 0 the card says when Orion last worked out who was on camera.
  - Evidence: `sitting.test.js`

Orion's review 2/3 (they still approve; seven questions):

- Finding: a refused answer left no trace.
  - Fix: a log line `sitting_answer_refused` with the answer before, the one asked for and the reason, never a name. Orion can read Hub's log through their Docker door.
  - Evidence: `test_another_answer_to_an_answered_card_is_refused_and_changes_nothing`
- Finding: "0 to check" could read as done while no camera may say a name.
  - Fix: the card and the start page say how far the gate is, and when more checks cannot open it.
  - Evidence: `test_the_state_says_how_far_the_gate_is_and_gives_up_as_a_whole`, `sitting.test.js`
- Finding: a stalled database could hold the tile's number for about 40 s.
  - Fix: 20 s for the whole read, then "please try again". On Hub's Python 3.10 a timeout gave an error 500 before; now it is a 503.
  - Evidence: the same test, run inside Hub's own image: see the tests above

Orion's review 3/3 (they approve; five questions):

- Finding: the line about the gate was missing while a sitting is open, and did not say which clue it is about.
  - Fix: it is on the tile in every state, and names the clue ("Face: 17 of 60 checks count").
  - Evidence: `test_the_state_says_how_far_the_gate_is_and_gives_up_as_a_whole`, `sitting.test.js`

## Restart required

Only orion-hub.

## Risks / concerns

- **The gate for names from faces cannot open under the rule that runs now.** Live on 2026-12-30: 17 checks count, 2 are wrong (each a single face under 30 pixels wide; none of the 16 right ones is), and at most 1 may be wrong over all cameras. A wrong one counts for as long as that rule runs, so more checks do not help. The page now says so. The numbers of the gate, or a new naming rule that starts from zero, are Juniper's decision and not in this PR.
- "Can't tell" is final for the score once a sitting is finished: she has seen the results, so a later answer is not blind. It still teaches faces.
- Undo has never been used on a live "wrong" card (0 of 40 corrections withdrawn). It is tested on Postgres only.
- An undone "right" or "can't tell" leaves only a log line (`sitting_answer ... before=right verdict=None`), not a row Orion can read. An undone "wrong" keeps its withdrawn correction. A readable history needs a new table and a read grant, so it is Juniper's call.
- Two devices looking again at the same card at the same moment: the later answer replaces the earlier one. It changes no verdict and no count.
- The real page on the live Hub is checked right after the deploy, not before: the tests play the API.
- Severity: low. The Hub's own key handling and the sitting's both listen on the page. A test covers Escape and the four answer keys with the pop-up closed.
