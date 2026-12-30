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

## What this does not do

- It does not change what is asked, what is saved, or what Orion hears.
- The address `/sitting` still works, with the same script and the same style. It is the same sitting, not a second one.
- Escape now closes the pop-up, also while she is picking a name. On `/sitting` it still goes one step back.
- Not verified on the running system, and not checked on a real iPhone.

## Summary

- `templates/index.html`: tile, `#sittingCard`, pop-up `#hubPopSitting`. It uses the pop-up code `hub-home.js` already has (Escape, Tab, focus given back, click outside).
- `static/css/sitting.css` (new): every rule is under `#sittingRoot`, so its short class names (`.card`, `.top`, `.no`) reach nothing else on the home. `templates/sitting.html` loses its own style block.
- `static/js/sitting.js`: `mountHub` writes the card's line and builds the sitting the first time the pop-up opens. `mount` takes the pop-up it is in. The page load makes one `GET /api/sitting`, which writes nothing (45 to 95 ms on the live Hub).
- `static/js/hub-home.js`, `static/css/hub-home.css`: the new tile and deck.

## Env/config changes

None. No schema, channel, table or grant changes.

## Tests run

```text
Browser, Playwright 1.66 image: test_sitting_browser_smoke.py (Firefox 1280 px, WebKit 390 px) and test_hub_home_browser_smoke.py: 45 passed
After the review fixes: test_sitting_browser_smoke.py 32 passed; its 8 new or changed cases fail on the script before them
node --test services/orion-hub/static/js/*.test.js: 755 passed
test_hub_home_layout.py and the parts of test_sitting_routes.py that need no database: passed. Its Postgres tests run in CI; no route changed.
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

## Restart required

Only orion-hub.

## Risks / concerns

- Severity: low. The Hub's own key handling and the sitting's both listen on the page. A test covers Escape and the four answer keys with the pop-up closed.
