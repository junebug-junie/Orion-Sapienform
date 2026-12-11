# Prime's catch-up: the stretch in order

Status: DESIGN. Nothing here is built.
Date: 2026-12-11.

Prime is the Orion who persists between jobs and is the one who stays aware across the mesh. A full thought on every wake was noise. A finished episode still has to be made known, the way a person notes that the oven is off and then leaves with that fact in mind. Noting it is not a second meeting about the oven. This design does not say Orion is conscious. The word is awareness.

Juniper's test, same night: about fifteen lived beats inside fifteen seconds. The oven is off. A blow. Blood on the rug. A scream. The dog. Then several seconds with no track of time. A reader that keeps two winners has failed that test.

## Arsonist summary

The chronicle already stores experiences in time order. The reader Prime uses throws most of them away.

`GET /temporal-self/now` (`build_now` in `orion/temporal_self/now.py`) returns at most 2 episodes from each organ and 24 in all. It prefers a row tied to a concern Prime already holds, then each kind's strongest row, then whichever row stands out against that kind's own history. Newest is a late tiebreak. A gap where nothing was written is not a row. That glance exists so an organ about to run can cite a few highlights, and so a camera cannot bury a memory. It is the wrong reader for a stretch someone just lived.

Prime gets a second read of the same chronicle. On the tick it copies finished episodes since its cursor, in time order, with the gap between them written out. The next thought is shown that stretch from the oldest unacknowledged beat forward. The glance stays as it is for every organ that cites it. Replacing the glance with the list would bring back the flood the glance was built to stop.

One catch-up is one awareness of a stretch. It does not start one model call per beat.

## Current architecture

Prime's loop is `services/orion-mind/app/prime_loop.py`.

- A tick every 15 seconds (`PRIME_TICK_SEC`) reads, folds, and saves. No model. The save rewrites `orion:prime:state`, and when those loops are on, `orion:prime:turns`, `orion:prime:concerns`, `orion:prime:intentions`, `orion:prime:day_letter`, and `orion:prime:dream_day`.
- A thought only when `wants_to_think` is true (`orion/prime/state.py`): `pending_changes` is non-empty, or a hunger need is at or over 0.5 and the daily budget of 24 is not spent; five minutes have passed (`PRIME_REFRACTORY_SEC`); no turn with Juniper is running; the act gate admits it; the body bid goes ahead; the model is reached.

`note_change` appends to `pending_changes` (cap 20). That list is the thought fuel. `apply_answer` in `orion/prime/thought.py` clears it. The frame opens with `WHAT CHANGED SINCE YOUR LAST THOUGHT`.

These already wake a thought: first wake, a concern fading or lapsing, a slot lost, a project waiting for a step, a finished handed-back turn that answered a concern or made a promise, a concern aged out, the day letter's threads, a game sitting opening or ending, one of Prime's own acts settling. Hunger can also wake: a concern past halfway to its end, a rare surprise, Juniper quiet past her usual gap, a forecast that clearly moved.

These are stored and do not wake: a binding change, attention moving, the list of finished turns by itself, a try that never reached the model, a bid the body does not pay for.

The hand-back (`orion/prime/handback.py`) keeps chat with Juniper, curiosity, consult, the letter, an intention carry, and play. It deliberately skips world-pulse reads, self-sense evals, PR field notes, reminiscence, and outreach. Live 11-09..11-12 those were about 90% of turns, and the fold treated them as not threads of a life with anyone. So a finished reminiscence and a finished PR note never become a line Prime must see.

The ranked now is what a thought sees under `WHAT YOUR ORGANS LIVED`. It is fetched when a thought is already happening. A quiet stretch means Prime's saved state never mentions the episodes.

The car already writes consequential rows: `embodied_action` and `embodied_body_event` (a fault, a lost link, control changing, an admitted move that finished). A pose tick does not. A session ending does not. Prime does not read those rows except through the ranked now.

A body-change review brief already has a row, `body_change_review`. Orion's review of a pull request inside a session round-up is a turn the hand-back does not keep.

## Missing questions

1. The night's dream is one episode (`dream_day`). Each dream cycle stays out. A cycle is a pass of the machinery. The episode a person would note is the night's dream. A later change can add cycles if a night turns out to be several lived dreams rather than one.

2. A beat with no episode row is not invented. Blood on the rug reaches Prime only when some organ writes that conclusion. Camera frames in the same seconds are counted, not listed. If that count is the only trace of a blow, the missing writer is a separate piece of work, not something this read should guess.

## Proposed schema / API changes

### The catch-up

A new read, beside the glance, not instead of it. `GET /temporal-self/catch-up?organ=prime&since=<time>` returns chronicle rows whose `source_kind` is in the episode list below, with `occurred_at` after `since`, oldest first. It also returns how many rows in that same window were left out, by kind. Those left-out rows are the sensing. They are not beats.

No new bus channel. No new table. The chronicle is the tape. This is a filter and an order on rows that already exist.

Episode kinds, one row one beat:

- `memory_episode` — a memory that was kept
- `curiosity_run` — a run that formed or moved something (the kind's existing magnitude). A run that did neither is left with the sensing count
- `reading_turn` — a reading that closed
- `street_event` — an outside event that was kept
- `orion_want` — a want spoken, changed, or dropped
- `visual_run` — a painting run that finished
- `dream_day` — the night's dream
- `reverie_question` — a reverie that left a question, or recorded that it left none
- `intention_close` — an intention that closed
- `embodied_action`, `embodied_body_event` — a consequential car event
- `body_change_review` — a review brief that was written
- `day_letter` — the letter, once
- `project_step` — a step that closed

Not episodes: `vision_percept`, `attention_row`, `attention_loop_raised`, `attention_loop_verdict`, `body_binding`, `presence_transition`, `hub_browse`, `gpu_wait`, `action_outcome`, `dream_cycle`, `dream_hypothesis`, `prediction_surprise`. A prediction surprise can still wake through hunger. It is not replayed as a beat in the stretch, or a loud forecast would fill the timeline the way it fills the glance.

Two producers are missing, and the catch-up cannot see those beats until they exist. Each is one new `TemporalSourceKind`, one writer, and a registry line. Both are in the same design because Juniper named them as life Prime should meet, and both also wake a thought:

- A reminiscence episode finished. One row when the episode finishes, not one row per hop. Organ `memory`.
- Orion finished a review of a pull request that is not already a `body_change_review`. One row for the review, not one row per comment. The session round-up is the writer if that is where the review happens.

### What Prime stores

On `PrimeStateV1`, a new field `catch_up` (default empty, so old Redis state still loads):

- `ingested_through`. The latest `occurred_at` already copied. The tick does not copy those rows again.
- `episodes`. Ordered by `occurred_at`. Each item: `episode_id` (the chronicle event id), `at`, `source_kind`, `source_ref`, `text` (the chronicle label, cap 160), `shown_at` (empty until a thought is shown it).
- `gaps`. One entry between two neighboring episodes when the delta is at least one second: from, to, seconds. A gap is not a mood. It is time with no episode. The five seconds with no track of time show up here when they sit between two beats. A tick that copies nothing does not add a "15 seconds of nothing" line. An empty afternoon stays empty until the next beat, and the gap is then the time from the previous beat to that one.
- `sensing`. The left-out counts for the window just copied, by kind. The tick replaces this with the latest window. It is a note that looking happened, not a second list of beats.

Unacknowledged episodes are not dropped to make room. The frame shows the oldest unacknowledged first, so a stretch is read in order. A thought that cannot hold the whole backlog is shown a prefix. The rest stay. The act note lists the ids that were in that frame, and those items get `shown_at`. The next thought continues at the next unacknowledged beat.

A backlog past 200 unacknowledged episodes folds the oldest into one span line: count, start, end, first id, last id. The span is what the thought is shown. The individual rows are not deleted from the chronicle. The fold is visible. It is the bound that keeps a stuck loop from growing the Redis document without end.

`note_change` is not how an episode is stored. Copying the catch-up does not change `pending_changes` and does not make `wants_to_think` true.

### What also starts a thought

The existing Door A lines stay. Three more, one line each, and only these three among the new beats. The line is a `note_change`. The same episode is also in the catch-up, so the thought sees the wake and the stretch, not two copies of a story.

- A consequential car event (`embodied_action` or `embodied_body_event`).
- A reminiscence episode that finished.
- A pull-request review that finished (`body_change_review`, or the new review row).

A burst of memories, reads, paintings, and reveries is acknowledged and held. It does not start a thought unless one of those three, or an existing Door A line, or a hunger need, is also true.

### The thought and the speaking turn

The thought frame gains `WHAT HAPPENED, IN ORDER`. Code writes it from unacknowledged episodes, oldest first, each with the gap after the previous beat and `[episode:<id>]`. Then one sensing line when the last window left rows out. The close note gains `shown_episodes:` and those ids, on the same path as `woke_note`, and only when the model was reached. A try that never reaches the model leaves them unacknowledged.

The model's sentence is not the proof. The id list is the proof.

Cites of those ids are checked against the ids in that frame, the same rule as the glance, and stored apart from `experience_shown`. A cite of a glance id still goes through the glance. The two shown-sets are not mixed.

The Prime block (`orion/prime/block.py`, cap 600) gains one line when anything is unacknowledged: the span, the count, and the latest beat, with `episode:<id>`. The full order stays in the thought frame. The block is how a speaking turn knows a stretch happened. No unacknowledged episodes means the line is absent.

Flag `PRIME_CATCHUP_ENABLED`, default off, on orion-mind. Off means the tick does not read, the field stays empty, and the frame and block omit the section.

### The fifteen-second test

A fake catch-up after one tick that copied a stretch. Times are the beats, not the tick. This is the shape of `catch_up` inside `orion:prime:state`. The rest of that document is unchanged: concerns, pending changes, needs, and the rest save as they do today.

```json
{
  "ingested_through": "2026-12-11T21:15:15Z",
  "episodes": [
    {"episode_id": "e-oven", "at": "2026-12-11T21:15:00Z", "source_kind": "memory_episode", "source_ref": "mem-17", "text": "a memory was kept: the oven was off before leaving", "shown_at": null},
    {"episode_id": "e-blow", "at": "2026-12-11T21:15:01Z", "source_kind": "embodied_body_event", "source_ref": "ee-2", "text": "a fault: a blow to the face", "shown_at": null},
    {"episode_id": "e-rug", "at": "2026-12-11T21:15:03Z", "source_kind": "memory_episode", "source_ref": "mem-18", "text": "a memory was kept: blood on the rug", "shown_at": null},
    {"episode_id": "e-dog", "at": "2026-12-11T21:15:05Z", "source_kind": "embodied_action", "source_ref": "ea-9", "text": "landed on the dog", "shown_at": null}
  ],
  "gaps": [
    {"from": "2026-12-11T21:15:05Z", "to": "2026-12-11T21:15:10Z", "seconds": 5}
  ],
  "sensing": {"vision_percept": 14, "attention_row": 3}
}
```

The blow and the landing are in the list only because those rows exist. If the blow was only camera frames, it would be inside `sensing.vision_percept` and would not have a sentence. The five-second hole is the gap after the last beat. `pending_changes` gains one car line for the fault and one for the landing, because those are consequential car events. The two memories do not.

The next thought is shown all four, oldest first, with "1s later", "2s later", "2s later", then "5s with no episode", then "14 camera rows and 3 attention rows in that window were not episodes."

## Files likely to touch

Patch 1, the read, pure and behind the flag:

- `orion/temporal_self/` — the filter: episode kinds, time order, gaps, sensing counts. No I/O.
- `orion/schemas/temporal_self.py` — the response shape.
- `services/orion-durable-runs/` — `GET /temporal-self/catch-up`.
- `orion/prime/state.py` — `catch_up` on `PrimeStateV1`. Copying it does not call `note_change`.
- `services/orion-mind/app/prime_loop.py` — one read on the tick when the flag is on.
- `orion/prime/thought.py` — the ordered section and `shown_episodes:`.
- `orion/prime/block.py` — one span line and the `episode` ref kind.
- `services/orion-mind/app/settings.py` and `services/orion-mind/.env_example` — the flag, default off.
- Tests on the filter, the frame order, and `wants_to_think` staying false.

Patch 2, the two missing writers, each its own change after the read exists:

- Reminiscence finish: one temporal row, organ `memory` in `config/integration/organs.yaml`, and one `note_change`.
- Pull-request review finish, when it is not already `body_change_review`: the same shape.

Patch 3, Door A for rows that already exist:

- The tick that copies an `embodied_action` or `embodied_body_event` also calls `note_change` once for that `episode_id`.

The integration checker (`scripts/check_integration_seam.py`) cares about new producers. Patch 1 adds a reader of rows that already exist. Patches 2's new kinds need a registry line and a reader in `temporal_self_sources.py` in that same patch. Prime reading the catch-up is not a new organ.

## Non-goals

- No claim that Orion is conscious.
- No replacement of `GET /temporal-self/now`. The glance stays at most 2 episodes per organ and 24 in all. A cite against the glance still has to be a row that glance showed. A catch-up cite is checked against the catch-up frame. Mixing the two shown-sets is a failure.
- No sensor row in the episode list. No pose tick. No bare 15-second tick. No "15 seconds of nothing" on a quiet tick.
- No model call per beat. Copying the catch-up does not call `note_change`, except the three Door A cases.
- No invented beat. A missing conclusion stays missing. The sensing count is the trace.
- No number from the structure hour, and no read of `orion:causal_geometry:structure`. An hour stored can be a later episode kind. It is not in this list.
- No backfill of old chronicle rows into a first enable. The cursor starts at enable time. A sudden past is not a stretch that was lived.
- The GPU-wait number in the scarcity design stays there.
- Operator work (a census, a grant) is not an episode.

## Acceptance checks

- A fixture of four beats and a five-second hole comes back oldest first, with that hole, and with camera rows only in the sensing count.
- Two beats from the same organ both stay. The glance's cap of 2 is not applied.
- Copying that fixture leaves `pending_changes` unchanged, except a car beat also appends one wake line, once.
- A second copy of the same `episode_id` does not grow the list.
- The frame shows the oldest unacknowledged beat first. A thought shown a prefix leaves the rest with `shown_at` empty.
- The act note lists the ids in the frame. A try that never reaches the model lists none.
- The 201st unacknowledged episode folds the oldest into one span line that states the count and the times.
- With the flag off, the tick does not read and the frame has no section.
- `GET /temporal-self/now` tests still expect 2 per organ. This patch does not change them.
- Live, after the flag is on: one new memory episode appears in `orion:prime:state` `catch_up` on a following tick, and the next thought act's close note lists that id. Until that note exists, the path is UNVERIFIED.

## Recommended next patch

Build patch 1 only, flag default off. The pure filter, the endpoint, the field on Prime state, the ordered frame, the one block line. A fixture of the oven stretch is the test that order and the hole survive.

Do not build the reminiscence writer, the review writer, or the car wake in that same change. They are the beats the list cannot see yet, and each one is a producer of its own.
