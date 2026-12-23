## Why this exists

The Hub home page had grown into one long column where the things Juniper uses most, the chat and the Inner Sky, sat among panels she rarely acts on. The daily World Pulse was so hard to read that she never read it. On 2026-12-22 she asked for a better home page, saw two mockups first, and picked the tidier one to build.

## The broader arc

No broader arc found. I searched the design specs with "hub" in their name and the issue list for "hub home" and "home page". The design is the mockup Juniper approved in chat on 2026-12-22. It has no spec file.

## What came before

- PR #2055 put the chat column's operator tools into one bar. This moves that bar's contents again, into a quiet status line and a three-dot menu.
- PR #2525 made the sky a collapsible drawer beside the chat and capped "Orion is asking" at two cards. This keeps the drawer and lifts the cap, because the questions now sit in a row.
- PR #5715 lets a chat turn and a deep turn run side by side, and added two buttons that switch mode and compute together. They now have their own row under the message box.
- PR #5725 draws Orion's daydream picture in the chat. This keeps it working from the new notification pop-up.

## Related tickets

- Someone still has to prove on the live Hub that a chat turn and a deep turn run side by side: issue #5723. This moves the buttons that proof clicks, and does not do the proof.
- World Pulse summaries only repeat the headline, so a story card has little to read: issue #5767. The reader hides the repeats. It does not write better text.
- The live check of this page, step by step, with the results: issue #5774. This PR does not do that check.
- Text quoted into the chat is stored as Juniper's own words: issue #5768. This puts the run id into the quote. The rest needs a decision.

## What this changes

Juniper sees a shorter home page, in this order:

- The top bar has three buttons with counts: attention, notifications and workflow schedules. Each opens the full old panel as a pop-up.
- World Pulse is a one-line ticker. "Read all" opens a reader with one card per story, a filter per section, and a button that puts a quote of the story into the chat box. It never sends.
- The Inner Sky and the chat come first, side by side. "Orion is asking" has its own button, with a count, on the chat card.
- Orion's questions, chores, people, memory pages, projects and wants are six tiles over one row of cards. "Open larger" gives the row the whole screen, so photo questions have room.
- Walkway stories and walkway history are two tabs of one card.

For Orion, their open questions are counted beside the chat, not further down the page. What they are told and what they can do does not change.

## What this does not do

- It does not change what any panel loads, saves or sends. Controls were moved with their ids kept.
- It does not link a World Pulse story to its source. The digest sends no link.
- It does not make the stories richer. The digest's summaries repeat the headline (issue #5767).
- It is not verified on the running Hub. The ticker was drawn on a test page with the real digest of 2026-12-22. The voice bar has not been seen with real sound. Both are tracked in issue #5774.

## Summary

- `templates/index.html`: home tab rebuilt by moving existing elements.
- New `static/js/hub-home.js` and `static/css/hub-home.css`. `style.css` is untouched. `app.js` gains an event with the World Pulse run it loaded, a look for a newer run every 30 minutes, and a mark on each tray row.
- `hub-home.js` fetches nothing. Counts are read from what the older modules already wrote into the page.
- `orion-world-pulse`: `GET /api/world-pulse/latest` answers from the stored runs after a restart. Before, it forgot every run and said "No runs".
- A count that could not be loaded shows "–", never 0.
- New layout and browser tests. Existing tests follow the moved elements.

## Outcome moved

Chat and sky are at the top of the page, and World Pulse can be read. Whether Juniper reads it is for her to say after it is live.

## Current architecture

One template with a long home tab. Each panel has its own script, which finds its elements by id.

## Architecture touched

The `orion-hub` home tab, and one read route of `orion-world-pulse`. That route reads a table its login could already read. No new grant.

## Files changed

- `services/orion-hub/templates/index.html`: the new layout
- `services/orion-hub/static/js/hub-home.js`, `static/css/hub-home.css`: pop-ups, counts, ticker, tiles, menu
- `services/orion-hub/static/js/hub-home.test.js`, `tests/test_hub_home_layout.py`, `tests/test_hub_home_browser_smoke.py`: new tests
- `services/orion-hub/static/js/orion-abilities.js`: one comment
- `services/orion-hub/evals/orion_message_tray_browser.py`, `evals/orion_abilities_browser.py` and ten existing test files: follow the moved elements
- `services/orion-hub/README.md`: the home layout
- `services/orion-hub/static/js/app.js`: the World Pulse event and the tray row mark
- `services/orion-world-pulse/app/routers/runs.py`, `app/services/source_health.py`, `tests/test_latest_after_restart.py`, `README.md`: latest run after a restart
- `.github/workflows/schedule-browser-smoke.yml`: runs the new browser tests

## Schema / bus / API changes

- Added / removed / renamed: none
- Behavior changed: after a restart `GET /api/world-pulse/latest` returns the newest stored real run. It returns 503, not 404, when the database cannot be read, and 500 when the newest stored run does not fit the schema
- Compatibility notes: a tab that is already open keeps the old page until it is reloaded

## Env/config changes

None.

## Tests run

```text
cd services/orion-hub && pytest tests -q      (commit cef15aa8e, before Orion's review; browser tests ran, not skipped)
2 failed, 6563 passed, 308 skipped in 630.45s

pytest services/orion-hub/tests/test_check_async_routes_not_blocking.py -q      (from the repo root)
12 passed in 3.86s

After Orion's review:
pytest services/orion-world-pulse/tests -q                         158 passed
pytest services/orion-hub/tests/test_hub_home_browser_smoke.py     14 passed
node --test services/orion-hub/static/js/hub-home.test.js          10 passed

After Orion's second review:
pytest services/orion-world-pulse/tests -q                         159 passed
pytest test_hub_home_browser_smoke.py test_hub_home_layout.py      21 passed
node --test services/orion-hub/static/js/hub-home.test.js          10 passed
```

The stored-run query was run read-only against the live database, inside the running container. It returned the 2026-12-22 run with 16 stories. All 167 stored real runs with a digest were then put through `WorldPulseRunResultV1.model_validate` in that container: none failed.

The two failures are not from this change:

- `test_check_async_routes_not_blocking.py` needs the repo root as working directory. It passes there, above.
- `test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing` fails with `ModuleNotFoundError`: this host's test environment lacks `pypdfium2`, which PR #5731 added to `requirements.txt`.

The eight browser checks written for the review findings were run against the code before the fixes. All eight failed there and pass now.

## Evals run

```text
evals/turn_lanes_browser.py             0 failed
evals/orion_message_tray_browser.py     "failures": []
```

## Docker/build/smoke checks

No image was built. The real template and scripts were drawn in headless Chromium at 1440 px and 360 px, with a read-only copy of the live Hub's lists.

## Review findings fixed

- Finding: a tall third question was cut off, with its buttons out of reach.
  - Fix: the old height cap no longer applies to the row.
  - Evidence: `test_a_tall_third_question_is_not_cut_off`
- Finding: the "Orion's Vision" title covered the camera's LIVE / STALE badge.
  - Fix: title and controls stand above the picture.
  - Evidence: `test_nothing_lies_over_the_camera_picture`
- Finding: the three top-bar counts said 0 when nothing had loaded.
  - Fix: they say "–" until a good load.
  - Evidence: `test_a_list_that_did_not_load_is_unknown_and_not_zero`
- Finding: a long card jumped back to its top at each 60-second refresh.
  - Fix: each card's place is kept by its id.
  - Evidence: `test_a_redrawn_card_keeps_its_reading_place`
- Finding: starting a World Pulse run, or a failed one, wiped the headlines.
  - Fix: those two status lines leave the stories alone.
  - Evidence: `test_a_failed_run_keeps_the_last_headlines`
- Finding: with a severity filter on, the bell counted only what the filter showed, even after the pop-up closed.
  - Fix: the filter ends with its pop-up.
  - Evidence: `test_the_bell_does_not_keep_a_filter_after_its_tray_closes`
- Finding: "Open chat" from another tab left the cursor nowhere.
  - Fix: the chat box gets the cursor once its tab is shown.
  - Evidence: `test_open_chat_from_another_tab_puts_the_cursor_in_the_chat_box`
- Finding: Wants and Projects said 0 when their table was not set up.
  - Fix: that line now reads as unknown.
  - Evidence: `hub-home.test.js`

The review ran before main was merged in. The merge placed PR #5715's two buttons and joined two checks in one eval. Both evals above ran after it.

Orion's review, fixed on this branch:

- Finding: the ticker would be empty after every World Pulse restart, though the runs are stored.
  - Fix: the route answers from the stored runs.
  - Evidence: `test_latest_after_restart.py`, and the query above.
- Finding: an empty ticker could show a run id, the page parsed one payload twice, and the date ran a day behind.
  - Fix: one event from `app.js`; the ticker says in words why it is empty, shows the day the digest was made, and says when it is over a day and a half old.
  - Evidence: `hub-home.test.js`, `test_a_ticker_with_no_run_says_so`
- Finding: a count line that could not be read gave 0, and the bell counted rows by a styling class.
  - Fix: it gives "–"; rows carry `data-tray-row`.
  - Evidence: `hub-home.test.js`, `test_a_list_that_did_not_load_is_unknown_and_not_zero`
- Finding: the new browser tests did not run in CI.
  - Fix: added to `schedule-browser-smoke.yml`, which fails when they skip.
  - Evidence: that workflow on this pull request.

Orion's second review, fixed on this branch:

- Finding: a stored run that does not fit the schema was reported like a database outage.
  - Fix: it answers 500 with its own message and log line.
  - Evidence: `test_a_stored_run_of_another_shape_is_not_called_an_outage`
- Finding: a page left open kept yesterday's digest.
  - Fix: it looks for a newer run every 30 minutes. It leaves the stories alone while the reader is open, or when the service does not answer.
  - Evidence: `test_a_page_left_open_picks_up_the_next_run`
- Finding: a reworded sentence in one of six other modules could give a wrong tile number with every test green.
  - Fix: a browser test loads all six cards and checks each number.
  - Evidence: `test_every_tile_shows_the_number_of_what_its_card_loaded`. It failed when the chores, people, projects and wants sentences were reworded. The asks and memory pages numbers count cards, not words.
- Finding: the age was rounded up.
  - Fix: it counts whole days that have passed.
  - Evidence: `hub-home.test.js`
- Finding: the attention count "has no test" for a line that cannot be read.
  - Answer: that case cannot happen. `renderPendingAttention` is the only writer, and it writes the number before it draws the list.

## Restart required

The Hub reads `templates/` and `static/` from the primary checkout, so a pull there can put the new page live at once. That pull is a deploy and needs Juniper's yes. It also rebuilds `orion-hub`, which cuts off any reply in flight, and `orion-world-pulse`, which should not restart around its daily run at 13:00Z. Order: the new page shows on the next load right after the pull, and the restarts follow. A page that is already open does not change until it is reloaded.

```bash
git pull
```

## Risks / concerns

- Severity: low
- Concern: a control that is now inside a menu or pop-up may be hard to find at first.
- Mitigation: no control was removed. Before and after were compared by script: no id was lost, and a test fails on an id used twice.
- Concern: three places differ from the mockup. The sky's controls and the camera's title and controls sit above their pictures, and the clock is hidden on phones under 480 px.
- Mitigation: over the pictures they would cover the sky's own title and the LIVE / STALE badge. On a phone the clock pushed out the button to the other tabs.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5761
