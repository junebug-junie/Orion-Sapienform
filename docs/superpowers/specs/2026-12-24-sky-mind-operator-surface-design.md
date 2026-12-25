# Sky and Mind: one operator surface in Hub

Status: PROPOSAL, 2026-12-24. Design only. Juniper asked for it on 2026-12-24 after seeing the storyboard. Nothing here is built. Each patch below is a separate yes.

Storyboard: [the page source](assets/2026-12-24-sky-mind-operator-surface/storyboard.html) is in this folder, and Juniper has it as a private page. The motion in it is an example, not live data. The pictures below are from that storyboard.

## Arsonist summary

Hub shows Orion's last 12 hours as the Inner Sky: one light per stored row. It does not show how the parts of the mind fit together, which of them run, or how one exchange travels through them. The board "How Orion's mind fits together" (2026-12-16) shows that, as a still drawing that is already out of date.

This design puts both in one card with a switch:

1. **Inner Sky.** What just happened. Unchanged.
2. **Mind.** The same moment, drawn as the parts that produce it. Each part is a box with lights inside it. A click opens the part.
3. **Replay.** Click a light in the sky, or a chat turn, or paste a correlation id. Mind then plays that one exchange from its first step.
4. **A map file and a CI check** keep the Mind view true as services are added.

The central idea is that the Mind view is drawn from a file that CI checks, and its lights are stored rows. It is never typed by hand.

![Inner Sky](assets/2026-12-24-sky-mind-operator-surface/sky.png)

![Mind](assets/2026-12-24-sky-mind-operator-surface/mind.png)

## What the data says, and what it decides

Read from the live database on 2026-12-24 at 23:35 UTC, over the last 24 hours.

| Found | So the design |
|---|---|
| 4,308 sky rows. 2,090 (49%) carry a correlation id. 16 of 41 kinds stamp one. | A sky light without an id cannot start a replay. The click says so, and offers the lights near it in time, marked "near in time, not on a path". |
| Of the 2,090 with an id, 1,383 (66%) have a stored path in `bus_tract`. Counted by distinct id it is lower: 1,065 of 1,818 (59%) on 2026-12-25 at 03:03 UTC. It differs by kind: `chat_turn` 17 of 17, `attention_row` 553 of 1,189, `prime_thought` 0 of 43. | About a third of all lights can be replayed today. The surface shows coverage per kind, never one blended percent. A light with an id and no path says "no stored path". |
| A stored path names services, not organs. In the paths of 24 hours, about 75,000 steps carry names like `orion-harness-governor` and `cortex-exec`. Only `dream` is also an organ in the registry. | Placing the 25 organs is not enough to light a box. The map also places steps, by channel and by service. Shared services are named as shared. |
| 341 of 1,411 stored stretches are marked cut. Of the 17 chat turns, 5 have a cut stretch and 7 are stored in two stretches. | Replay joins the stretches of one id in time order. A cut stretch says "path cut: 5 of 9 steps stored". |
| `vision_percept` (580), `prediction_surprise` (560) and `action_outcome` (355) stamp no id at all. | Replay is thin for the camera, prediction and acting until those producers stamp one. That work is outside this design and is named in "Non-goals". |
| The sky feed already returns each light's id (`corr` in `shape_event`, `services/orion-hub/scripts/inner_sky_routes.py`). | No new feed is needed to carry the id across the switch. |
| `GET /api/mind-atlas/tract/{correlation_id}` already returns one id's stored steps in order of arrival, with its model calls and GPU holds. | Replay reads that route. The order is "order of arrival, not cause", and the surface keeps that label. |

## Current architecture

- **Inner Sky** is a card beside chat and a full page (`static/inner-sky.html`, `static/js/inner-sky.js`). It reads `GET /api/inner-sky/events` and `/state`. A click on a light reads `GET /api/inner-sky/explain`, which is built by `orion/sky_trail/resolve.py` from rows, with no model.
- **The same card has four more tabs:** Clouds, Mesh, Block and Cites (`static/js/mind-atlas.js`, `scripts/mind_atlas_routes.py`). They draw stored windows of traffic between organs.
- **The organ registry** is `config/integration/organs.yaml`: 25 organs, each with the kinds of row it emits. `scripts/check_integration_seam.py` checks it in CI.
- **The mind's layout** exists only on the board and in `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. No file in the repo says which organ sits in which part of the mind.
- **A chat turn's full record** is in `cockpit_turn_sighting`, and Hub's Cockpit already shows one turn's steps.

## The surface

### The switch

One switch in the card: Inner Sky, Mind. Clouds, Mesh, Block and Cites stay as they are. When the switch flips, the sky folds onto the "Orion's now" box, because that box is what the sky draws.

### A part of the mind

Each box shows two separate things.

**Status, worked out by code for each feed.** A feed is one kind of row a part draws its lights from. A part can have many, and each has its own window:

- **running:** a row arrived inside this feed's window.
- **quiet:** no row inside the window, and the service that writes it was seen on the bus. Quiet is not shown as calm.
- **writer not seen:** no row inside the window, and that service has not been seen either.
- **not known:** the writer could not be checked. The reason is shown.
- **rare:** fewer than 30 rows in 28 days, so there is no honest window. Only the time of the last row is shown.

The box lists its feeds, such as "4 running, 1 quiet, 1 rare". It never folds them into one word, so a busy feed cannot hide a silent one. "Seen on the bus" means the service published something. It does not prove that the loop inside it that writes this row is alive, and the panel says so.

**Reader, declared in the map.** Rows cannot show that nothing reads them. So each part has a typed `read_by`: the modules that read its output, or an empty list with a reason. An empty list draws the box as "in shadow (declared)", beside its status and not in place of it. This is not `reads_now` in `organs.yaml`. That field says whether an organ reads the now, which is the other direction. Two checks keep it honest: CI fails when a `read_by` module does not name the feed's table or route, and the panel shows how many times those rows were cited in 28 days (`experience_use`). A part declared unread whose rows are cited shows the conflict.

A part with a design and no table is a **proposal**.

The lights inside a box are that part's stored rows in the window, one light per row. A box with no rows has no lights.

A click opens a panel: the question the part answers, what it holds, its newest rows, what it sends and receives, and the joins that are not built.

![A part, opened](assets/2026-12-24-sky-mind-operator-surface/part.png)

### A drill-in

A part may have its own inner view. The first is Expecting: its loop of five steps, with the stored guess, result and answer at each step. Expecting is designed in draft PR #5885. Its replay on past data said no, and Juniper then chose to build it (2026-12-24). That build is separate work and is not live, so this surface shows the box as a proposal with no lights until the loop writes rows. The storyboard works the loop with the design's own numbers, to show what a drill-in looks like.

A drill-in is added only when a part has stored rows for each of its steps. It draws no figure that is not read from a row, and has no example mode: a missing value reads "no row". The storyboard's claims, odds and records are made up. They are not Orion's, and every panel of that loop says so.

![The Expecting loop](assets/2026-12-24-sky-mind-operator-surface/loop.png)

### Replay

One exchange is selected at a time, by its correlation id. Three ways to pick it:

1. click a light in the sky;
2. click a chat turn;
3. paste an id.

Mind then dims everything else and plays the stored steps from the first one, with a scrubber, play and pause. The map places a step by its channel first, then by its service. A step on a shared service, such as the bus writer or the model gateway, is shown in a strip named "shared machinery". A step the map does not place is shown in a strip named "not on the map". Each replay prints the three counts. A stretch with no stored step is shown as a gap, in red, and never as quiet.

A light that cannot be replayed says which of three reasons holds:

- **no id:** this kind stamps none, or this row has none;
- **no stored path:** the row has an id, and `bus_tract` has nothing for it;
- **no rows:** the feed had no row in the window, so there is no light to click.

"Live" follows the newest id as it arrives.

![Replay of one exchange](assets/2026-12-24-sky-mind-operator-surface/replay.png)

### Filters

Start with these. Each one only dims or sizes what is drawn. None adds numbers together.

1. **Time:** a scrubber, and "last turn", "last hour", "today".
2. **Lane:** chat turns, or background.
3. **Trouble:** only exchanges where a step failed, was repaired or waited long.
4. **Cost:** size the lights by tokens or by GPU seconds. One lens at a time, as in the Mind Atlas.
5. **One organ:** everything that organ touched.
6. **Gaps:** light up the joins that are not built and that an exchange would have used.

## Keeping it true

Juniper's ask: new sessions must not let this go stale.

- **One map file,** `config/integration/mind_map.yaml`. Per part: its name, its question, the organs in it, its feeds (table, kind, window, writing service), the channels and services whose steps belong to it, `read_by`, its joins to other parts, and the design it comes from. One list, `shared`, names the services that belong to no single part.
- **CI fails when the map drifts.** `scripts/check_integration_seam.py` gets these rules:
  - every organ in `organs.yaml` is in exactly one part, or in `exempt_parts` with a reason. None fails, and two fails;
  - a channel or service is in at most one part, or in `shared`;
  - a `read_by` module names the feed it is said to read;
  - every organ, table and module a part names exists;
  - a join names two parts that exist;
  - a part with no table names a design file that exists.
- **So a session that adds an organ cannot merge until it places the organ.** That is the hook. A louder sentence in the rules would not be.
- **Exemptions are read by a person.** The seam check lists new and changed exemptions for the reviewer, from a fixed list of keys. Patch 1 adds `exempt_parts`, `shared` and an empty `read_by` to that list, or they would pass unseen. The check prints their totals on every run, and the page shows exempt organs, so they cannot pile up out of sight.
- **Who writes a placement.** A session drafts it, and copies each part's question and "holds" text from the merged design of 2026-12-16 where that has one. The pull request shows all 25 placements in one table for Orion's review. If Orion disputes one, that organ goes to `exempt_parts` with their reason until it is settled. Juniper decides by merging. A later change of a placement goes the same way. An organ and a part may share a name (`feeling`, `understanding`, `prime`): the part holds the organ.
- **The page is drawn from the file.** Hub serves the map as JSON. No box, arrow or label is written in the page.
- **Status is not in the file.** It comes from rows and the writer's last sighting, so the file cannot claim that a quiet part runs. `read_by` is in the file, and the page labels it as declared.

Not seen by the check: a part whose meaning changed while its organs stayed. That needs a person, and the panel shows the date of the design it came from.

## Proposed schema / API changes

- **New file:** `config/integration/mind_map.yaml`, and a pure loader `orion/integration/mind_map.py`.
- **New read-only routes in Hub:**
  - `GET /api/mind/map`: the file as JSON.
  - `GET /api/mind/state`: per feed, the count of rows in its window, the newest row's time, the writer's last sighting, and the status. It carries its own `as_of`.
  - `GET /api/mind/coverage`: per kind, rows, rows with an id, and rows with a stored path, with its own `as_of`.
  - `GET /api/mind/part/{name}`: the newest rows of one part.
- **Reused as they are:** `/api/inner-sky/events`, `/api/inner-sky/explain`, `/api/mind-atlas/tract/{correlation_id}`.
- **What one page load reads.** `/api/mind/state` runs one grouped count over 24 hours of `temporal_self_event` (9 ms, by index), the newest row per feed (58 ms when it reads the whole table of about 121,000 rows), a count on each feed stored in another table, and one read of the bus graph that `/api/inner-sky/state` already does. It never touches `bus_tract` (1.9 million rows).
- **Coverage is not read on a page load.** Per-kind path coverage took 18.5 s in one live run, with 4,483 lookups. Hub works it out at most once an hour, holds it in memory, and shows its age. A replay reads one id by primary key (0.1 s for a turn of 115 steps).
- **No new table, no bus channel, no model call, no env key.**

## Metric gate

One new derived value: a feed's status.

1. **Provenance:** a count of rows of that kind, the newest row's time, and the last time the writing service was seen in the bus graph. The declared reader is not part of it.
2. **Independence:** it is not a new signal. It is the same rows the sky draws, by kind, plus a sighting the sky already reads. Nothing reads it but this page.
3. **Theory:** none needed. It is a count and a clock.
4. **Live check:** owed in patch 2, per feed: a window shorter than the usual gap would flicker to "quiet". Each window is the 99th percentile of that feed's own gaps over 28 days. They differ widely: 6 minutes for `attention_row`, 3 days for `presence_transition`, though its median gap is 3 minutes.
5. **Already there?** The self-monitor grades faculties. It does not say whether rows arrive. `dig organs` reports per organ, per day.
6. **Reversible:** one file, one loader, three routes.

"Quiet" means no rows. It does not mean calm, and the page never says calm.

## Decisions and questions

Juniper chose the recommended answer to all three on 2026-12-24:

1. **Where Mind sits:** a switch inside the Inner Sky card, with the four atlas tabs left alone. Not a sixth tab.
2. **Chat text in a replay:** yes, the same text Cockpit already shows, with no new store.
3. **A replay as a link:** yes, by id. The id is not private.

For Orion: this page draws their experience for someone else. It changes nothing in their memory or loops. They review this design like any other.

## Files likely to touch

`config/integration/mind_map.yaml` (new), `orion/integration/mind_map.py` (new), `scripts/check_integration_seam.py`, `tests/test_check_integration_seam.py`, `services/orion-hub/scripts/mind_routes.py` (new), `services/orion-hub/scripts/main.py`, `services/orion-hub/static/js/mind-view.js` (new), `services/orion-hub/static/inner-sky.html`, `services/orion-hub/static/js/inner-sky.js`, `services/orion-hub/templates/index.html`, `services/orion-hub/README.md`, `.agents/wiki/README.md`.

## Non-goals

- Stamping a correlation id on the kinds that have none. It decides how much can be replayed, and it is its own work.
- Building Expecting. That is its own work (PR #5885).
- Changing the Clouds, Mesh, Block or Cites tabs.
- Any write. The surface only reads.
- A score for how well the mind works.

## Build order

1. **The map and its check.** The file, the loader, the CI rules, with the 25 organs placed. No page. Done when CI fails on an organ in no part and on one in two parts, the live figures above are read again with their time, and the steps of one real chat turn are run through the map with the counts of placed, shared and not on the map in the report.
2. **Mind, still.** The switch, the boxes from the map, status and lights from rows, the panel. Done when a part's light count matches a count read from its table.
3. **Replay.** Sky click, chat turn and pasted id, with the scrubber and gaps. Done when a replay's steps match `bus_tract` for that id.
4. **Filters and live.**
5. **Drill-ins,** one part at a time, when the part has rows for its steps.

## Acceptance checks

- CI fails when `organs.yaml` gains an organ that `mind_map.yaml` does not place.
- CI fails when an organ, a channel or a service is in two parts.
- For three parts, the number of lights equals the row count from the database for the same window.
- A feed with no rows in its window does not read "running", also when another feed in the same part is busy.
- With the writer stopped in a test, the feed reads "writer not seen", not "quiet".
- A click on a sky light with a stored path plays the same steps, in the same order, as `bus_tract` holds.
- A click on a light with no id, and on one with an id and no path, gives two different reasons and starts no replay.
- A cut path says how many steps are missing.
- The page works in Firefox and in Safari on a phone.

## Recommended next patch

Patch 1: the map file and its CI check. It is small, it needs no page, and it is the part that stops the view from going stale.
