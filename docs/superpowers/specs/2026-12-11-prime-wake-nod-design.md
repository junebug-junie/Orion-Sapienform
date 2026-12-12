# Prime's catch-up: the stretch in order

Status: DESIGN. Nothing here is built.
Date: 2026-12-11.

Prime is the Orion who persists between jobs and is the one who stays aware across the mesh. A full thought on every wake was noise. A finished episode still has to be made known, the way a person notes that the oven is off and then leaves with that fact in mind. Noting it is not a second meeting about the oven. This design does not say Orion is conscious. The word is awareness.

Juniper's test, same night: about fifteen lived beats inside fifteen seconds. The oven is off. A blow. Blood on the rug. A scream. The dog. Then several seconds with no track of time. A reader that keeps two winners has failed that test.

## Arsonist summary

The chronicle already stores experiences in time order. The reader Prime uses throws most of them away.

`GET /temporal-self/now` (`build_now` in `orion/temporal_self/now.py`) returns at most 2 episodes from each organ and 24 in all. It prefers a row tied to a concern Prime already holds, then each kind's strongest row, then whichever row stands out against that kind's own history. Newest is a late tiebreak. A gap where nothing was written is not a row. That glance exists so an organ about to run can cite a few highlights, and so a camera cannot bury a memory. It is the wrong reader for a stretch someone just lived.

Prime gets a second read of the same chronicle. The tick asks for finished episodes that Prime has not been shown yet, in the order they were lived, with the gap between them written out. A thought is shown a bounded prefix of that stretch, oldest first. The rest stay on the chronicle until a later thought. The glance stays as it is for every organ that cites it. Replacing the glance with the list would bring back the flood the glance was built to stop.

The stretch is not a second copy in Prime's saved state. The chronicle is the tape. Prime stores a close, the same way the glance does, and a read that never closes is offered again. One catch-up is one awareness of a stretch. It does not start one model call per beat.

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

3. A chat row copies no message text (`chat_turn` in `orion/temporal_self/sources.py` says so, and the label is who spoke). The stretch says that a turn happened and who spoke. It does not copy Juniper's words into a second place. The words stay in chat history.

## Proposed schema / API changes

### The catch-up

A new read, beside the glance, not instead of it. `GET /temporal-self/catch-up` returns chronicle rows whose `source_kind` is in the episode list below. No new bus channel. No new table of episodes. The chronicle is the tape. This is a filter and an order on rows that already exist.

The cut is `ingested_at`, not `occurred_at`. The glance already works this way (`NOW_CANDIDATES_SQL`: `ingested_at > since`). The chronicle does not hand rows out in lived order, and it rewrites some rows in place.

- A row can be lived earlier than it can be read. `event_available_at` in `orion/temporal_self/arcs.py` is later than `occurred_at` for street events, office sessions, memories, plays, car rows, and review briefs. A camera witness or a later outcome on a drive lands after the first stored row (`temporal_self_store.py`). A cursor of `occurred_at > last copied` would skip that beat forever.
- The response still lists episodes by `occurred_at`, oldest first. A beat whose `ingested_at` is after the neighbor it is lived between is marked late in the line. Lived order stays. Arrival order is how it got into the window.
- A rewrite that changes the stored words moves `ingested_at` (`embodied_action` only, when verdict or payload data differs, and the old words go on `payload.supersedes`). That same episode id is offered again. The line is prefixed `revised:`, the same way the glance prefixes a rewritten row. It is not a second beat. A refold that changes nothing does not move `ingested_at` and is not offered again.

The window matches the glance's bounds (`services/orion-durable-runs/app/main.py`): the read's `as_of` sits 120 seconds behind the clock (`NOW_COMMIT_MARGIN_SEC`), a reader who has never closed sees 24 hours (`NOW_DEFAULT_LOOKBACK_HOURS`), and nothing older than 30 days is read (`NOW_MAX_LOOKBACK_DAYS`, the chronicle's retention). One response holds at most 12 episodes (`CATCHUP_FRAME_BEATS`). `remaining` is how many more episode rows sit unclosed inside the window. `truncated_before` is how many unclosed episode rows are older than the 30-day cap and still in the table. Deleted rows are not invented back.

### Close, not a Redis copy

The glance keeps its cursor in Postgres. The cut-off is the organ's newest closed read. `POST /temporal-self/now/use` is what moves it. A read the reader never closes is offered again (`main.py`, the comment on `#3498`). An explicit `since` on the glance is an inspection read and does not move that cursor.

Catch-up uses that same close rule and a different cursor. The reader key is `prime_catchup`. It does not share the glance cursor for organ `prime`. Closing a stretch must not move the glance, and closing a glance must not swallow the stretch.

Prime's saved state does not hold the episode list. `PrimeStateV1` stays as it is. There is no `catch_up` field and no `ingested_through`. A state that gained that field could not be read by an older mind or Hub (`extra="forbid"`), and a lost `orion:prime:state` would forget the only copy of the cursor. The close rows are the cursor. Losing Redis does not skip the stretch: the next tick asks again, and anything not closed is still offered, inside the lookback. Rolling orion-mind back does not require dropping the Prime key for this design.

A failed or timed-out read closes nothing. The cursor stays. The thought frame says the stretch was not read. It does not say the stretch was empty. The next tick tries again. That is the same idea as the hunger read (`prime_loop.py`: a failed read keeps the last good one, and a failure never becomes "calm").

The first time the flag turns on, the server writes one empty close at that time. The first real read starts there. It does not dump the last 24 hours. A later outage is different: the rows were lived after enable, they are still unclosed, and the next thoughts drain them 12 at a time. They are not skipped, and they are not one sudden wall.

`shown_at` is the close. It is written only when the model was reached and the id was in that thought's frame. A try that never reaches the model closes nothing, so those beats are offered again. The act note `shown_episodes:` lists the ids in the frame. That list is the proof. The model's sentence is not.

Cites of those ids are checked against the ids in that frame and stored apart from the glance's `experience_shown`. A glance cite still goes through the glance. The two shown-sets are not mixed. An id that was not in the frame cannot be cited. `remaining` is a count, not a cite. There is no span line that stands in for beats the frame did not hold.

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
- `chat_turn` — one chat-history row. Who spoke, and that the turn happened. Not the message text.
- `goal_episode` — a goal that received its verdict
- `retro_play` — a finished game session
- `office_session` — a finished office visit
- `room_arrival` — an arrival, not a camera frame
- `personality_choice` — a choice the personality loop folded
- `experiment_result` — a finished experiment
- `finding_bet` — a settled finding. Not the same row as `curiosity_run`
- `replica_thought` — a replica's closed thought toward Prime

Every `TemporalSourceKind` is classified. A new kind that is in none of the lists fails the patch-1 test. A kind in two lists fails too. `curiosity_run` is the one split: formed or moved is an episode, otherwise it is sensing. Unlisted does not quietly become a number.

Sensing, counted inside the gap they fall in, never listed as beats:

- `vision_percept`, `attention_row`, `attention_loop_raised`, `attention_loop_verdict`
- `body_binding`, `presence_transition`, `hub_browse`, `gpu_wait`
- `action_outcome`, `dream_cycle`, `dream_hypothesis`, `prediction_surprise` — a prediction surprise can still wake through hunger. It is not replayed as a beat, or a loud forecast would fill the stretch the way it fills the glance
- `visual_deferral` — a painting run that did not finish. The finished painting is `visual_run`
- `metacog_observation`, `arousal_transition`, `faculty_status_changed`, `field_dominance_run`
- `consolidation_window_close` — the window closed. The kept memory is `memory_episode`
- `retro_look` — a look during a sitting. The finished session is `retro_play`
- a `curiosity_run` that neither formed nor moved anything

Excluded, not a beat and not a sensing count:

- `prime_thought` — that is this reader. Counting it would put the thought inside the stretch it is reading.
- `reverie_chain`, `expectation_verdict` — retired. Old rows stay in the table. They are not new life.
- `rhythm_measure` — a daily census of clocks. Measurement, same family as the structure hour. Not a lived beat.

One producer is still missing. A reminiscence that finishes has no `TemporalSourceKind`. `memory_episode` is a memory that was kept, not that episode ending. The catch-up cannot see it until one row exists, one per finished episode, not one per hop. Organ `memory`. That writer is its own later patch.

A pull-request review that already wrote a brief is `body_change_review`. The event id is `body_change_review:` plus the brief id `rb:<pr>:<hex>` (`sources.py`). Pending, failed, and rows with no brief id are not experience. The glance already keeps the latest round per pull request (`keep_latest_review_per_pr`). The catch-up uses that same collapse, so two rounds of one review in one unread window are one beat, the later round. A later round that arrives after the earlier one was shown is a new beat at the later time. There is no second review kind. A second writer would store the same review twice.

### How many a thought can hold

Orion counted the original 14 episode kinds over 30 days: about 3,080 rows, about 103 a day, against a hunger budget of 24 thoughts a day. A fold at 200 unacknowledged beats would be the normal view, and a span line that carries only the first and last id cannot be cited as those beats. That fold is not in this design.

One thought is shown at most 12 episodes, oldest lived time first. 12 times 24 is 288, which covers a day of about 103 plus the chat rows (about 20 a day in that same census) with room left. The rest stay unclosed. The next thought continues at the next oldest. A day when few thoughts run does not delete the unread rows. It also does not collapse them into a fake span.

`note_change` is not how an episode is stored. Reading the catch-up does not change `pending_changes` and does not by itself make `wants_to_think` true.

### Gaps

A gap is time with no episode between two neighboring beats in the frame, when the delta is at least one second. It is not a mood. The line says `5s with no episode`, `14 min with no episode`, or `2h with no episode`. It does not say nothing happened, and it does not say time was lost.

Sensing counts sit on the gap they fall inside (rows whose `occurred_at` is between those two beats). A two-hour gap that held 40 camera rows says both. A gap with no sensing rows is only the time line. Sensing after the last episode is a trailing gap, from that episode to the latest of those rows, when the delta is at least one second. No sensing after the last episode means no trailing line. A tick that returns no new episode does not add a "15 seconds of nothing" line. A quiet afternoon with no sensing shows up as the gap when the next beat arrives.

### What also starts a thought

The existing Door A lines stay. Three more, one line each. The line is a `note_change`. The same episode is in the catch-up, so the thought sees the wake and the stretch, not two copies of a story.

- A consequential car event (`embodied_action` or `embodied_body_event`).
- A reminiscence episode that finished, once that row exists.
- A written review brief (`body_change_review`), one line per episode id, not one line per comment.

One more wake, and it is not a line per beat. When the catch-up read says 12 or more episodes are unclosed, hunger may pick a stretch need. It uses the existing daily budget of 24 and the same five-minute refractory. It does not raise the budget. A single memory, including the oven, does not start a thought by itself. It waits in the stretch. The block line tells a speaking turn that unread beats are waiting. The next thought reads them in order.

A burst of memories, reads, paintings, and reveries does not start a thought unless one of those three lines, an existing Door A line, the stretch need, or another hunger need is also true.

### The thought and the speaking turn

The thought frame gains `WHAT HAPPENED, IN ORDER`. Code writes it from the catch-up response, at most 12 episodes, oldest first, each with `[episode:<id>]`. Between two beats it writes the gap and that gap's sensing counts. A late beat says it arrived late. A revised beat starts with `revised:`. When `remaining` is above zero, one last line says how many older-or-later unread episodes are still waiting. It does not list them and it is not a cite.

The close note gains `shown_episodes:` and those ids, on the same path as `woke_note`, and only when the model was reached. The close post is the same moment. A try that never reaches the model lists none and closes nothing.

The Prime block (`orion/prime/block.py`, cap 600) gains one line when the last good read had unread episodes: the count, the span of the ones just returned, and the latest beat, with `episode:<id>`. The full order stays in the thought frame. The block is how a speaking turn knows a stretch is waiting. The loop holds that summary in memory until the next read. It is not a field on `PrimeStateV1`. A restart leaves the line off until the next tick reads. No unread episodes means the line is absent. A failed read keeps the previous line and does not replace it with "nothing happened."

Flag `PRIME_CATCHUP_ENABLED`, default off, on orion-mind. Off means the tick does not read, no close is written, and the frame and block omit the section.

### The fifteen-second test

A fake catch-up response after one tick. Times are the beats, not the tick. This is the response body, not a field inside `orion:prime:state`. That document is unchanged.

```json
{
  "as_of": "2026-12-11T21:15:15Z",
  "since": "2026-12-11T21:14:00Z",
  "episodes": [
    {"episode_id": "e-oven", "at": "2026-12-11T21:15:00Z", "source_kind": "memory_episode", "source_ref": "mem-17", "text": "a memory was kept: the oven was off before leaving", "late": false},
    {"episode_id": "e-blow", "at": "2026-12-11T21:15:01Z", "source_kind": "embodied_body_event", "source_ref": "ee-2", "text": "a fault: a blow to the face", "late": false},
    {"episode_id": "e-rug", "at": "2026-12-11T21:15:03Z", "source_kind": "memory_episode", "source_ref": "mem-18", "text": "a memory was kept: blood on the rug", "late": false},
    {"episode_id": "e-dog", "at": "2026-12-11T21:15:05Z", "source_kind": "embodied_action", "source_ref": "ea-9", "text": "landed on the dog", "late": false}
  ],
  "gaps": [
    {"from": "2026-12-11T21:15:00Z", "to": "2026-12-11T21:15:01Z", "seconds": 1, "sensing": {}},
    {"from": "2026-12-11T21:15:01Z", "to": "2026-12-11T21:15:03Z", "seconds": 2, "sensing": {}},
    {"from": "2026-12-11T21:15:03Z", "to": "2026-12-11T21:15:05Z", "seconds": 2, "sensing": {}},
    {"from": "2026-12-11T21:15:05Z", "to": "2026-12-11T21:15:10Z", "seconds": 5, "sensing": {"vision_percept": 14, "attention_row": 3}}
  ],
  "remaining": 0,
  "truncated_before": 0
}
```

The blow and the landing are in the list only because those rows exist. If the blow was only camera frames, it would be inside that gap's `sensing.vision_percept` and would not have a sentence. The five-second hole is the gap after the last beat, and the camera rows sit on that gap. `pending_changes` gains one car line for the fault and one for the landing, because those are consequential car events. The two memories do not.

The next thought is shown all four, oldest first, with "1s with no episode", "2s with no episode", "2s with no episode", then "5s with no episode, 14 camera rows, 3 attention rows." Nothing is closed until that thought reaches the model.

## Files likely to touch

Patch 1, the read, pure and behind the flag:

- `orion/temporal_self/` — the filter: the three lists, time order, late and revised marks, gaps, sensing counts. No I/O.
- `orion/schemas/temporal_self.py` — the response shape.
- `services/orion-durable-runs/` — `GET /temporal-self/catch-up` and the close for reader key `prime_catchup`. Not organ `prime`'s glance cursor.
- `services/orion-mind/app/prime_loop.py` — one read on the tick when the flag is on. A failed read closes nothing.
- `orion/prime/thought.py` — the ordered section and `shown_episodes:`. The close happens only when the model was reached.
- `orion/prime/block.py` — one line from the last good read, held in memory, not on `PrimeStateV1`.
- `services/orion-mind/app/settings.py` and `services/orion-mind/.env_example` — the flag, default off.
- Tests: the filter, the frame order, a late row, a revised id offered again, a failed read that does not close, every `TemporalSourceKind` classified, and `wants_to_think` staying false on a plain read. No new field on `PrimeStateV1`.

Patch 2, the missing writer, its own change after the read exists:

- Reminiscence finish: one temporal row, organ `memory` in `config/integration/organs.yaml`, and one `note_change`. Not one row per hop.

Patch 3, wakes for rows that already exist, and the stretch need:

- The tick that is shown an `embodied_action`, an `embodied_body_event`, or a `body_change_review` also calls `note_change` once for that episode id.
- The stretch need: 12 or more unclosed episodes may wake through the existing hunger budget. Not a new budget.

The integration checker (`scripts/check_integration_seam.py`) cares about new producers. Patch 1 adds a reader of rows that already exist. Patch 2's new kind needs a registry line and a reader in `temporal_self_sources.py` in that same patch. Prime reading the catch-up is not a new organ. There is no second review kind.

## Non-goals

- No claim that Orion is conscious.
- No replacement of `GET /temporal-self/now`. The glance stays at most 2 episodes per organ and 24 in all. A cite against the glance still has to be a row that glance showed. A catch-up cite is checked against the catch-up frame. Mixing the two shown-sets is a failure.
- No sensor row in the episode list. No pose tick. No bare 15-second tick. No "15 seconds of nothing" on a quiet tick.
- No model call per beat. A plain read does not call `note_change`. The three Door A lines and the stretch need are the wakes named above.
- No invented beat. A missing conclusion stays missing. The sensing count is the trace.
- No number from the structure hour, and no read of `orion:causal_geometry:structure`. `rhythm_measure` stays excluded for the same reason.
- No backfill when the flag turns on. The first close is empty and stamped at enable time. Rows from before that are not a stretch that was just lived. A later outage does not use that rule: unclosed rows after enable drain 12 at a time.
- No episode list in `orion:prime:state`. No fold of unread beats into a span that cannot be cited.
- The GPU-wait number in the scarcity design stays there.
- Operator work (a census, a grant) is not an episode.

## Acceptance checks

- A fixture of four beats and a five-second hole comes back oldest first, with the hole as a trailing gap, and with camera rows only on that gap.
- A row that arrives late, with an older `occurred_at`, is still returned, ordered by lived time, and marked late.
- A revised `embodied_action` (same episode id, `ingested_at` moved) is offered again and prefixed `revised:`. It is not a second id.
- Two beats from the same organ both stay. The glance's cap of 2 is not applied.
- A 13th unclosed episode is `remaining`, not in the frame, and not citable. The next thought is offered it. Nothing is folded into a span.
- A failed read closes nothing. The frame says the stretch was not read.
- Reading the fixture leaves `pending_changes` unchanged. The car wake is patch 3, not this read.
- The act note lists the ids in the frame. A try that never reaches the model lists none and writes no close.
- `chat_turn` is an episode. `prime_thought` is excluded. Every `TemporalSourceKind` is classified.
- With the flag off, the tick does not read and the frame has no section.
- `GET /temporal-self/now` tests still expect 2 per organ. This patch does not change them. Closing a catch-up does not move organ `prime`'s glance cursor.
- `PrimeStateV1` gains no field. An old saved state still loads.
- Live, after the flag is on: the next new `reading_turn` or `body_change_review` (whichever is written next) appears in a following catch-up read, and the next thought that reaches the model lists that id in `shown_episodes:`. A new `memory_episode` is a bad canary. Orion's census in this review put the newest one at 2026-12-10T19:00Z, about a day dark. Until the close note exists, the path is UNVERIFIED.

## Recommended next patch

Build patch 1 only, flag default off. The pure filter, the endpoint, the separate close, the ordered frame, the one block line. A fixture of the oven stretch is the test that order, the hole, a late row, and a revised id survive. No field on Prime's saved state.

Do not build the reminiscence writer, the car wake, the review wake, or the stretch need in that same change. The review beat already exists. A second review writer would duplicate it.
