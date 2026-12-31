## Why this exists

The Mind Atlas tabs in the Hub looked nothing like the prototype Juniper approved, and most of what the prototype shows was missing. Clouds was three blobs with raw debug text beside them. Mesh was a small ring, Block was a grid of bars, and Cites was overlapping words. All three sat squeezed next to the Clouds panel.

## The broader arc

This belongs to the 4D mind atlas design (`docs/superpowers/specs/2026-12-10-mind-atlas-design.md`). That arc wants one picture of what Orion's parts are doing and how it changes through time, where every dot leads back to a stored row. Its Patch 3 is "port the prototype's renderer to read live rows". The data side landed. The renderer was never really ported. This does that.

## What came before

- PR #4942 was the design.
- PR #4977 stored each thought path, and PR #5052 summarized each hour into links and clouds. This draws those rows.
- PR #5080 added the read routes and the tabs. This keeps both.
- PR #5087 put the drawing rules on the card, and PR #5089 drew the first turning clouds. This replaces their drawing and keeps their honesty labels.

## Related tickets

- The atlas routes had never been checked on the running Hub. They answer there now, and the click through to a source row worked against them, but the new grouping field still needs a Hub restart to prove. issue #5085 stays open for that.
- If the hourly job is down at the top of an hour, that hour is never stored. This does not fix it; the card draws such an hour as an empty box marked missing. issue #5028

## What this changes

- **Clouds** opens on message traffic: thousands of dots in named clouds such as "vision · frames", each with its share, its size, and growth since the last window. Click a cloud, then a group, then an organ, then a path, then the stored row. Clouds can be hidden. "Tokens" shows the older token clouds.
- **Mesh** is a turning 3D map of which organs pass messages to which, with first-time links dashed, busiest links in a table, and real paths that play along the lines.
- **Block** stacks that map through time. Each organ is a vertical line that breaks when the organ is silent.
- **Cites** shows each organ's use of a past experience as a line back through time.
- Each view has its own panel. In the narrow card the panel goes under the picture, so nothing is squeezed. "Full screen" gives the prototype's layout.

## What this does not do

- It is not live. Nothing was deployed.
- It stores nothing new. Message clouds are worked out when the page is read.
- The outside doors (Anthropic, OpenAI) are still left out of Mesh. The prototype drew them; an earlier review ruled that doors are not organs.
- The design says the clouds open on tokens. This opens on messages, because that is what the prototype shows and token work has only two or three clouds per window.

## Summary

- Rewrote the card's drawing, panels, controls and layout in `mind-atlas.js`. No new library.
- Added `message_groups` to the windows route: channels and organs sorted by the same two-level grouping the reducer uses, one grouping for the whole record.
- The card reads the windows once and switches views and units without another read.
- Partial windows say so under every view and are not compared with their neighbours.

## Outcome moved

All four tabs are readable in the card and full screen, checked in the real Hub page with live rows.

## Current architecture

The card fetched `/api/mind-atlas/windows` again for each unit, drew every view on one flat canvas, and kept the Clouds panel beside all of them.

## Architecture touched

`orion-hub` only: one static script and one additive field on one read route. The grouping helper lives in `orion/mind_atlas/`.

## Files changed

- `services/orion-hub/static/js/mind-atlas.js`: the card.
- `services/orion-hub/static/js/mind-atlas.test.js`: tests for the new behaviour.
- `orion/mind_atlas/message_groups.py`: groups message traffic when the route is read.
- `services/orion-hub/scripts/mind_atlas_routes.py`: returns `message_groups`.
- `services/orion-hub/tests/test_mind_atlas_routes.py`, `tests/test_mind_atlas_message_groups.py`: tests.
- `services/orion-hub/README.md`: what the tabs read.

## Schema / bus / API changes

- Added: `message_groups` on `GET /api/mind-atlas/windows`.
- Removed: none.
- Renamed: none.
- Behavior changed: none for existing fields.
- Compatibility notes: if the field is missing, broken or empty, the card falls back to token clouds, says so in the panel, and sets `data-clouds` and `data-message-groups` on `#mindAtlas`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
node --test services/orion-hub/static/js/mind-atlas.test.js      34 passed
pytest services/orion-hub/tests/test_mind_atlas_routes.py        19 passed
pytest tests/test_mind_atlas_message_groups.py                    6 passed
```

## Evals run

```text
None. There is no eval harness for this card. Grouping was run once on live rows: 15 clouds, 45 groups, 0.014 s at six hours (12 windows), 0.03 s at one hour (71 windows).
```

## Docker/build/smoke checks

```text
Real Hub page, new script swapped in by the test browser, live rows plus the new field computed offline: no script errors in any tab, card or full screen.
Test page against the live organ, path and source routes: organ -> path -> source row reached "Metacog trigger chat_turn [critical]".
One hour zoom, 71 windows, Block view: 60 frames a second in a headless browser.
UNVERIFIED: the route serving message_groups from the running Hub. No Docker build was run.
```

## Review findings fixed

A subagent reviewed the first commit and found 5 important bugs and 10 small ones. All 15 were changed. The five important ones have regression tests.

- Finding: switching to 1 hour kept the old hidden clouds, ring pick and path, which could crash Cites or hide the wrong cloud.
  - Fix: a new read clears them.
  - Evidence: "a new grain forgets the ring pick and the hidden clouds of the old one"
- Finding: a slow organ answer could land on a newer window.
  - Fix: each read is numbered and late ones are dropped.
  - Evidence: "a late organ answer does not land on a newer window"
- Finding: the real path on screen could belong to another window, and a failing path was retried forever.
  - Fix: the path follows the window on screen, is read once, and stops when all fail.
  - Evidence: "a real path always belongs to the window on screen, and failures stop"
- Finding: a failed 1 hour read relabelled six-hour rows as one hour.
  - Fix: labels use the rows on screen.
  - Evidence: "a failed 1 hour read does not rename the six-hour rows on screen"
- Finding: the undercount warning was gone from three views.
  - Fix: it is under every view.
  - Evidence: "a partial window says so under every view, and is not compared"
- Smaller ones: totals no longer shrink when a cloud is hidden, "Sent by" counts only this window, growth skips partial windows, and reduced motion stops the dots.

## Restart required

The script goes live as soon as the primary checkout pulls main. The message clouds also need a Hub rebuild, from the clean primary checkout on main:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: cloud names and colours can shift as new windows arrive, because the grouping is worked out over the whole stored record each time.
- Mitigation: within one page load every window shares one grouping, so playback is steady.
- Issues opened: issue #5117 (cloud colours can change between page loads). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5106
