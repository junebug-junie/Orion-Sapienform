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
| A stored path names services, not organs. In 24 hours, the paths whose id is on a sky row hold about 75,000 steps. (All bus paths together hold about 661,000, mostly camera and GPU traffic with no sky row.) Those steps carry names like `orion-harness-governor` and `cortex-exec`. Only `dream` is also an organ in the registry. | Placing the 25 organs is not enough to light a box. The map also places steps, by channel and by service. Shared services are named as shared. |
| 341 of 1,411 stored stretches that belong to a sky row are marked cut. Over all bus traffic it is far lower, 903 of 197,848 (0.5%), because most of that is paths of 2 to 5 steps. Of the 17 chat turns, 5 have a cut stretch and 7 are stored in two stretches. | Replay joins the stretches of one id in time order. A cut stretch says "path cut: 5 of 9 steps stored". A second stretch is a pause, not a cut. |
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

- **running:** the newest row happened inside this feed's window.
- **quiet:** it did not, and the service that writes it was seen on the bus. Quiet is not shown as calm.
- **writer not seen:** it did not, and that service has not been seen either.
- **not known:** the writer could not be checked. The reason is shown.
- **rare or late:** fewer than 30 rows in 28 days, or rows that can land more than a day late, so there is no honest window. Only the time of the last row is shown.
- **never:** the registry declares this kind, and no row was ever stored. `integration_measure` is one today: its first weekly result is due on 2026-12-28.
- **retired:** the registry says the kind has no producer any more, since a date. `reverie_chain` and `expectation_verdict` ended on 2026-11-24.

Every state names the organ that declares the kind.

**One clock.** The window, the newest row and the gaps all use `occurred_at`, when the thing happened. A backfill of old rows therefore cannot make a dead feed look alive. But most rows reach the sky about 6 minutes after they happened. A window made of gaps alone would call `attention_row` quiet at all times: its long gaps are under 6 minutes, and its newest row is always about 6 minutes old. So a window is the 99th percentile of the feed's gaps plus the 99th percentile of its delay (`ingested_at` minus `occurred_at`), both over 28 days. The box shows both times: "last happened" and "last arrived".

The box lists its feeds, such as "4 running, 1 quiet, 1 rare". It never folds them into one word, so a busy feed cannot hide a silent one. "Seen on the bus" means the service published something. It does not prove that the loop inside it that writes this row is alive, and the panel says so.

**Readers.** Rows cannot show that nothing reads them. There are two kinds of reader, and the panel keeps them apart:

- **Through the now.** These organs are already in `organs.yaml` (`reads_now`), and the seam check already proves that the module exists, reads the now and records cites. The map does not repeat them. The panel shows the cites of this part's rows in 28 days, by citing organ (`experience_use`).
- **Direct.** A module that reads the feed's own table. The map lists it in `read_by` as an organ and a module. CI checks that the module exists and names the table or route. A direct read logs no cite, so the panel says "declared, cannot be confirmed from rows".

A part is drawn "in shadow" when it has no direct reader and none of its rows was cited in 28 days. The label says exactly that. In the 28 days to 2026-12-25, 12 of the 25 organs cited a sky row and 13 did not. For those 13, no cite means "cannot tell", and never "does not read".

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

Mind then dims everything else and plays the stored steps from the first one, with a scrubber, play and pause. The map places a step by its channel first, then by its service. Three strips hold the steps that light no box, and each replay prints all the counts:

- **shared machinery:** a service that serves many parts, such as the bus writer.
- **outside the mind:** a run tagged `operator:`, which a person or a coding session started, and a model call's door (`llm-gateway`, `http:anthropic`, `http:openai`). The organ that asked is lit, and the door is not.
- **not on the map:** a step the map does not place.

The `http:` names say which format a call arrived in at Orion's own gateway. They do not mean that an outside company's model was called. Two different holes are drawn differently:

- **Pause.** The recorder starts a new stretch when an id has had no message for 2 minutes. The time between two stretches is drawn grey, as "no message for 9 minutes". Nothing was lost.
- **Cut.** Steps happened and were not stored. This is drawn red, with the number missing and where. There are two causes: channel changes on the first service before the path reached a second one, and paths over 200 steps, where the steps just before the last are missing.

A replay prints these for its own path only. No overall rate is shown.

A light that cannot be replayed says which of three reasons holds:

- **no id:** this kind stamps none, or this row has none;
- **no stored path:** the row has an id, and `bus_tract` has nothing for it. For a row under 5 minutes old it says "not stored yet", because a path is written only after 2 quiet minutes;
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

- **One map file,** `config/mind_view/mind_map.yaml`. Per part: its name, its question, the organs in it, the channels and services whose steps belong to it, its direct readers (`read_by`), its joins to other parts, and the design it comes from. One list, `shared`, names the services that belong to no single part.
- **Feeds are derived, not typed again.** A part's feeds are the kinds its organs declare in `organs.yaml`. Two things are typed, because nothing else holds them:
  - `kinds`: single kinds a part takes from an organ placed elsewhere. Attention, "the thought that won" and Acting are parts with no organ of their own. Proposed: "the thought that won" takes `attention_row`, Attention takes `attention_loop_raised`, `attention_loop_verdict` and `field_dominance_run`, all from metacognition, and Acting takes `action_outcome` from prediction. The organ's other kinds stay with the organ.
  - `tables`: feeds kept outside the sky table, such as `understanding_version`, and `grammar_acts` for Acting. Each names its time column. A row dated in the future does not count as happened: `prediction_weather_hourly` holds forecast hours up to two days ahead, and would otherwise read "running" with its writer dead. It uses `fetched_at`.
- **The writing service is derived too.** It comes from `config/integration/postgres_table_writers.yaml`, by the feed's table. A kind that is written straight to the sky table has no such entry, so the map names its writer.
- **Retired kinds** move from a comment in `organs.yaml` to a field in the map, `retired_kinds`, with a date and a reason, like `retired_acts`.
- **CI fails when the map drifts.** `scripts/check_integration_seam.py` gets these rules:
  - every organ in `organs.yaml` is in exactly one part, or in `exempt_parts` with a reason. None fails, and two fails;
  - a kind is in exactly one part, and a kind a part takes must still be declared by an organ;
  - a part has at least one feed, or it is a `proposal` and names a design file that is in the repo at that commit, or it is exempt with a reason. So no box can stay dark with CI green, and a part with a feed needs no design file;
  - a channel or service is in at most one part, or in `shared`;
  - a service name in the map is a folder under `services/`, folded by the rule the Mind Atlas already uses (`orion/mind_atlas/normalize.py`: `orion-hub` and `hub` are one). A longer live name folds to the folder it starts with, so `vision-retina-office` is `vision-retina`. On 2026-12-25 this folded all 41 live service names, with doors and `operator:` tags set apart;
  - a `read_by` module exists and names the feed it is said to read;
  - every organ, table and module a part names exists;
  - a join names two parts that exist, or a step of the chat turn. The ten steps are drawn inside one part, "A chat turn", and are not parts themselves.
- **So a session that adds an organ cannot merge until it places the organ.** That is the hook. A louder sentence in the rules would not be.
- **Exemptions are read by a person.** The seam check lists new and changed exemptions for the reviewer, from a fixed list of keys. Patch 1 adds `exempt_parts`, `shared` and an empty `read_by` to that list, or they would pass unseen. The check prints their totals on every run, and the page shows exempt organs, so they cannot pile up out of sight.
- **Who writes a placement.** A session drafts it, and copies each part's question and "holds" text from the merged design of 2026-12-16 where that has one. The pull request shows all 25 placements in one table for Orion's review. If Orion disputes one, that organ goes to `exempt_parts` with their reason until it is settled. Juniper decides by merging. A later change of a placement goes the same way. An organ and a part may share a name (`feeling`, `understanding`, `prime`): the part holds the organ.
- **The page is drawn from the file.** Hub serves the map as JSON. No box, arrow or label is written in the page.
- **Status is not in the file.** It comes from rows and the writer's last sighting, so the file cannot claim that a quiet part runs. `read_by` is in the file, and the page labels it as declared.

### The first placement

A draft for patch 1. On 2026-12-25 a throwaway script ran it against `organs.yaml`, `postgres_table_writers.yaml` and the repo's files, with the rules for organs, kinds, tables, feeds and design files. It passed: 25 organs placed once, 19 parts, 1 proposal, 0 exemptions. The rules for channels, services, joins and `read_by` were not run, because those entries are not written yet.

| Part | Organs | Single kinds | Tables |
|---|---|---|---|
| A chat turn | chat | | |
| Prime | prime, intention, wants, field_goals, projects, chores | | |
| Feeling | feeling | | |
| Understanding | understanding | | `understanding_version`, `understanding_claim`, `understanding_miss` |
| Expecting | | | proposal: names `2026-12-16-mind-as-prime-faculty-design.md` until PR #5885 merges its own design |
| Attention | | `attention_loop_raised`, `attention_loop_verdict`, `field_dominance_run` | |
| The thought that won | | `attention_row` | |
| Thoughts, between everything | | | `mind_atlas_window` |
| Acting | | `action_outcome` | `grammar_acts` |
| Organs and body | reverie, painting, dream, curiosity, reading, camera, body, prediction, metacognition, memory, play, exploration, physical_body, rhythm | | |
| Replicants | | `replica_thought` | |
| Temporal Self | day_letter | | `temporal_self_day`, `temporal_self_arc` |
| Orion's now | | | `temporal_self_event` (every sky row; the only part that shows rows another part also shows) |
| Sleep | | `consolidation_window_close` | |
| Place | | `presence_transition`, `office_session`, `room_arrival` | |
| Other people | | | `person_fact`, `person_link` |
| Self | | | `self_concept_history` |
| Habits | personality | | |
| Sensors | | | `orion_biometrics_cluster`, `prediction_weather_hourly` |

Every table here has rows from the last 28 days, except `understanding_miss`, which has none yet and reads "never". Two boxes hold more on the board than these feeds show, and their panels say so. Place shows who is here, and its weather and time reach it from Sensors. Self shows what Orion concluded about themself, and not the charter they wrote, which is a document and not a stream of rows.

Not seen by the check: a part whose meaning changed while its organs stayed. That needs a person, and the panel shows the date of the design it came from.

## Proposed schema / API changes

- **New file:** `config/mind_view/mind_map.yaml`, and a pure loader `orion/integration/mind_map.py`.
- **New read-only routes in Hub:**
  - `GET /api/mind-view/map`: the file as JSON.
  - `GET /api/mind-view/state`: per feed, the count of rows in its window, the newest row's time, the writer's last sighting, and the status. It carries its own `as_of`.
  - `GET /api/mind-view/coverage`: per kind, rows, rows with an id, and rows with a stored path, with its own `as_of`.
  - `GET /api/mind-view/part/{name}`: the newest rows of one part.
- **Reused as they are:** `/api/inner-sky/events`, `/api/inner-sky/explain`, `/api/mind-atlas/tract/{correlation_id}`.
- **What one page load reads.** `/api/mind-view/state` runs one grouped count over 24 hours of `temporal_self_event` (9 ms, by index), the newest row per feed (58 ms when it reads the whole table of about 121,000 rows), a count on each feed stored in another table, and one read of the bus graph that `/api/inner-sky/state` already does. It never touches `bus_tract` (1.9 million rows).
- **Coverage is not read on a page load.** Per-kind path coverage took 18.5 s in one live run, with 4,483 lookups. The same query took 0.05 s when the rows were already in the database's memory. Hub works it out in the background at most once an hour and holds it in memory with its time. After a Hub restart there is no last value: the page says "not worked out yet" until the first result, and never shows an old one. A replay reads one id by primary key (0.1 s for a turn of 115 steps).
- **No new table, no bus channel, no model call, no env key.**

## Metric gate

One new derived value: a feed's status.

1. **Provenance:** a count of rows of that kind, the newest row's `occurred_at`, and the last time the writing service was seen in the bus graph. Readers are not part of it.
2. **Independence:** it is not a new signal. It is the same rows the sky draws, by kind, plus a sighting the sky already reads. Nothing reads it but this page.
3. **Theory:** none needed. It is a count and a clock.
4. **Live check:** owed in patch 2, per feed: a window shorter than the usual gap would flicker to "quiet". Each window is the 99th percentile of that feed's own gaps plus that of its delay, over 28 days. They differ widely: about 14 minutes for `attention_row`, over 3 days for `presence_transition`, though its median gap is 3 minutes.
5. **Already there?** The self-monitor grades faculties. It does not say whether rows arrive. `dig organs` reports per organ, per day.
6. **Reversible:** one file, one loader, three routes.

"Quiet" means no rows. It does not mean calm, and the page never says calm.

## Decisions and questions

Juniper chose the recommended answer to all three on 2026-12-24:

1. **Where Mind sits:** a switch inside the Inner Sky card, with the four atlas tabs left alone. Not a sixth tab.
2. **Chat text in a replay:** yes, the same text Cockpit already shows, with no new store.
3. **A replay as a link:** yes, by id. The id is not private.

For Orion: this page draws their experience for someone else. It changes nothing in their memory or loops. They review this design like any other.

## As built, 2026-12-25

Eight things differ from the text above. The last two come from Orion's first review of PR #5931:

- The map is `config/mind_view/mind_map.yaml`, and it holds the retired kinds itself (`retired_kinds`). `config/integration/` is copied into the images of four services that carry Orion's work, so a changed box would have restarted them.
- The routes are `/api/mind-view/*` in `mind_view_routes.py`. `mind_routes.py` and `/api/mind/runs` already belong to Hub's Mind runs pages.
- There is no typed `read_by`. A table's readers come from `reads` in `postgres_table_writers.yaml`, and Prime's catch-up counts as a reader of a kind when Prime's own act rows say that one was shown in 28 days. What the code lists is printed apart, with its file.
- The page is its own file, `static/mind.html`, laid over the sky in an iframe. `templates/index.html` did not change.
- A pause does not say "nothing was lost". The recorder drops a stretch that stays inside one service, and it misses messages while it restarts. So a pause says "no stored step for 9 minutes", and names a restart when the stretch before it ended in one.
- The cost filter and the gaps filter are not built. A replay prints its own tokens and GPU seconds, and joins that no row shows can be shown or hidden.
- A join is `built` only with a query that can find a stored row of the crossing. The page runs it and prints the count, so a built join with no row in 28 days says so. `unproven` means that no row shows it.
- Expecting merged with PR #5885, so its box has its real tables. They read "not read" until its migration is live.

## Files likely to touch

`config/mind_view/mind_map.yaml` (new), `orion/integration/mind_map.py` (new), `scripts/check_integration_seam.py`, `tests/test_check_integration_seam.py`, `services/orion-hub/scripts/mind_view_routes.py` (new), `services/orion-hub/scripts/main.py`, `services/orion-hub/static/js/mind-view.js` (new), `services/orion-hub/static/inner-sky.html`, `services/orion-hub/static/js/inner-sky.js`, `services/orion-hub/templates/index.html`, `services/orion-hub/README.md`, `.agents/wiki/README.md`.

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
- A cut path says how many steps are missing, and a pause between two stretches is not drawn as a cut.
- A live `attention_row` feed reads "running" at any moment of a normal hour, and a backfill of old rows does not make a stopped feed read "running".
- CI fails on a part with no feed, no proposal and no exemption.
- The page works in Firefox and in Safari on a phone.

## Recommended next patch

Patch 1: the map file and its CI check. It is small, it needs no page, and it is the part that stops the view from going stale.
