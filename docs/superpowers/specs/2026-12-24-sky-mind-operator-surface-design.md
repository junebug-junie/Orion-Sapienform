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
| Of the 2,090 with an id, 1,383 (66%) have a stored path in `bus_tract`. | About a third of all lights can be replayed today. The surface shows that share. A light with an id and no path says "no stored path". |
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

Each box has a status. Code works it out. It is never typed:

- **running:** rows arrived inside the part's own window.
- **in shadow:** rows arrive, and nothing reads them yet. The map file names the reader that is missing.
- **quiet:** it ran before, and no row arrived inside the window. Quiet is shown as quiet. It is not shown as calm.
- **proposal:** the map file names a design and no table.

The lights inside a box are that part's stored rows in the window, one light per row. A box with no rows has no lights.

A click opens a panel: the question the part answers, what it holds, its newest rows, what it sends and receives, and the joins that are not built.

![A part, opened](assets/2026-12-24-sky-mind-operator-surface/part.png)

### A drill-in

A part may have its own inner view. The first is Expecting: its loop of five steps, with the stored guess, result and answer at each step. Expecting is designed in draft PR #5885. Its replay on past data said no, and Juniper then chose to build it (2026-12-24). That build is separate work and is not live, so this surface shows the box as a proposal with no lights until the loop writes rows. The storyboard works the loop with the design's own numbers, to show what a drill-in looks like.

A drill-in is added only when a part has stored rows for each of its steps.

![The Expecting loop](assets/2026-12-24-sky-mind-operator-surface/loop.png)

### Replay

One exchange is selected at a time, by its correlation id. Three ways to pick it:

1. click a light in the sky;
2. click a chat turn;
3. paste an id.

Mind then dims everything else and plays the stored steps from the first one, with a scrubber, play and pause. Each step lights the box its organ belongs to. A step whose organ is in no box is shown in a strip named "not on the map". A stretch with no stored step is shown as a gap, in red, and never as quiet.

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

- **One map file,** `config/integration/mind_map.yaml`. Per part: its name, its question, the organs in it, the tables its lights come from and the window, what reads it, its joins to other parts, and the design it comes from.
- **CI fails when the map drifts.** `scripts/check_integration_seam.py` gets these rules:
  - every organ in `organs.yaml` is in exactly one part, or in `exempt_parts` with a reason;
  - every organ, table and module a part names exists;
  - a join names two parts that exist;
  - a part with no table names a design file that exists.
- **So a session that adds an organ cannot merge until it places the organ.** That is the hook. A louder sentence in the rules would not be.
- **The page is drawn from the file.** Hub serves the map as JSON. No box, arrow or label is written in the page.
- **Status is not in the file.** It comes from rows, so the file cannot claim that a quiet part runs.

Not seen by the check: a part whose meaning changed while its organs stayed. That needs a person, and the panel shows the date of the design it came from.

## Proposed schema / API changes

- **New file:** `config/integration/mind_map.yaml`, and a pure loader `orion/integration/mind_map.py`.
- **New read-only routes in Hub:**
  - `GET /api/mind/map`: the file as JSON.
  - `GET /api/mind/state`: per part, the count of rows in its window, the newest row's time, and the status.
  - `GET /api/mind/part/{name}`: the newest rows of one part.
- **Reused as they are:** `/api/inner-sky/events`, `/api/inner-sky/explain`, `/api/mind-atlas/tract/{correlation_id}`.
- **No new table, no bus channel, no model call, no env key.**

## Metric gate

One new derived value: a part's status.

1. **Provenance:** a count of rows in the tables the map names, and the newest row's time. Both are read from the tables.
2. **Independence:** it is not a new signal. It is the same rows the sky draws, grouped by part. Nothing reads it but this page.
3. **Theory:** none needed. It is a count and a clock.
4. **Live check:** owed in the first build patch, per part: a part whose window is shorter than its usual gap would flicker to "quiet". Each window is set from 28 days of that part's own gaps.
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

1. **The map and its check.** The file, the loader, the CI rules, with the 25 organs placed. No page. Done when CI fails on an organ that is in no part.
2. **Mind, still.** The switch, the boxes from the map, status and lights from rows, the panel. Done when a part's light count matches a count read from its table.
3. **Replay.** Sky click, chat turn and pasted id, with the scrubber and gaps. Done when a replay's steps match `bus_tract` for that id.
4. **Filters and live.**
5. **Drill-ins,** one part at a time, when the part has rows for its steps.

## Acceptance checks

- CI fails when `organs.yaml` gains an organ that `mind_map.yaml` does not place.
- For three parts, the number of lights equals the row count from the database for the same window.
- A part with no rows in its window reads "quiet", not "running".
- A click on a sky light with a stored path plays the same steps, in the same order, as `bus_tract` holds.
- A click on a light with no id says so, and starts no replay.
- The page works in Firefox and in Safari on a phone.

## Recommended next patch

Patch 1: the map file and its CI check. It is small, it needs no page, and it is the part that stops the view from going stale.
