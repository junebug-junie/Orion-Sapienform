## Why this exists

On 2026-12-27 Juniper spoke a line to Orion and heard nothing for 7 minutes. Silence that long reads as "I was not heard". This gives every spoken message a quick sign that it was heard, and builds the short spoken reply that can follow it.

## The broader arc

This builds the first patch of the design for chat that answers in seconds, at the car and at the desk (`docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md`). The arc ends when a spoken conversation with Orion flows and Orion can still say no.

## What came before

- PR #5962 asked Orion to choose proceed, wait or refuse on every turn. The short reply rests on that choice.
- PR #5993 makes Orion's no hold on urgent runs and adds the turns that Orion labelled. It is merged and deployed, and main is joined into this branch.

## Related tickets

- Sometimes the GPU pool does not answer, so a model call fails before it starts: issue #3916. Not fixed here. A short reply that meets it falls back to the full turn.

## What this changes

On after the deploy:

- When Juniper speaks to Orion from the desk, the embodiment page or the car, one short, soft chime plays, and her message is marked "Hub got your words". Nothing speaks in Orion's voice before Orion has read the message. It plays also when the speech service can not make speech. It does not play when her words can not be written out, because then Hub did not hear her. One service does both, so when that is fully down there is no chime.
- What Juniper says at the car goes to Orion's full turn, in her open thread, with the thread's history, saved once. Before, it went to an old direct lane without stance and without a way to refuse. A no from Orion is spoken at the car. This turn can not move the car.
- Every spoken message leaves a record of how long she waited for the first sound, and whose clock measured it.
- Turns from the embodiment page are marked as coming from there.
- If the connection drops while a spoken message waits, she sees her words again with a note to send them again.
- When Orion's stance is written as turning a request down, its choice is meant to say so too. A small gain, see Evals.

Built, and switched off:

- Fluid mode: a short spoken answer first. If the turn needs tools or memory, the full answer follows as a second, linked reply.
- The car's own spoken lines on the same short path.
- A short answer's stance that is thrown away, because the turn escalated, ran out of time or was stopped, does not count as a decision or a feeling of Orion's.

## What this does not do

- It does not switch on the short reply. Stance still misses nearly all of the turns where Orion would wait, and the small model is too slow so far.
- It does not make the full turn faster. She hears the chime and then still waits minutes for the answer. At the car that is new: the old direct lane was faster.
- A short reply, or the full turn behind it, can not move the car.
- What is said at the car can not set the car moving or aim it, and can not open a pursuit. The refusal says why.
- What is said at the car can stop a roam, but that is not an emergency stop: the full turn takes minutes. To stop the car at once, use the remote or the panel's STOP.
- A promise Orion makes to her at the car is in the promise ledger, like one from her browser chat. But Prime does not take it on by itself: its hand-back still knows her chat only by the browser page.
- It does not say why a record of a short turn is missing, only that it is (`report_lost_thin_records.py`).
- A Hub restart loses the list of messages that were heard and not answered.
- Not yet verified on the running system, on Juniper's phone or at the real car.

## Summary

- New `services/orion-hub/scripts/continuer.py` and `static/js/continuer.js`: the sign of hearing: one chime computed in code, with no model and no speech service. The four spoken lines of the first version are gone, with their warm-up and retries.
- Hub sends every clip and text from the car's checked socket to the full turn, so an older program on the Pi is right too. The car's clients say how long ago her speech ended.
- New `orion/cognition/thin_turn_hold.py` and the channel `orion:thin_turn:kept`: workers hold what a short stance would record as Orion's until Hub says it answered with it. The decision itself Hub publishes on `orion:thought:artifact`, a no before it is shown.
- Voice messages are transcribed when they arrive, one at a time per connection, not when their turn starts.
- New `orion/hub/thin_turn.py` and the cortex verb `thin_reply`: one short path, called by Fluid and by the car clock.
- `stance_react.j2` asks what a turn needs, and no longer says that the imperative carries out the task whatever was chosen.
- The scorer repeats runs, keeps a held-out half, and counts times.

## Outcome moved

Time to first sound after speech: 7 minutes on the turn that prompted this. The target is about 2 s. Parts measured on the live speech service: transcribing 0.36 to 0.73 s for a 1 to 2 s clip. The chime needs no time to make. The whole path is UNVERIFIED live.

## Current architecture

A spoken message waited for its lane, was transcribed, then ran the full unified turn. Sound started only with the final text.

## Architecture touched

Hub's socket, turn lanes and pages. Stance and its prompt. Cortex verbs. The chat row, the timeline and memory rules for a linked reply. The car's talk client.

## Files changed

- `services/orion-hub/scripts/`: `continuer.py`, `websocket_handler.py`, `turn_lanes.py`, `explore_talk.py`, `body_roam_routes.py`, `body_move_routes.py`, `pursuit_routes.py`
- `services/orion-hub/static/js/`: `continuer.js`, `thin-turn.js`, `app.js`, `embodiment-panel.js`
- `orion/hub/`: `thin_turn.py`, `turn_depth.py`, `live_turns.py`, `turn_orchestrator.py`
- `orion/schemas/thin_turn.py`, `orion/cognition/verbs/thin_reply.yaml`, `orion/cognition/prompts/`
- `orion/thought/evals/`: the scorer and three new sets of invented turns
- recall, sql-writer, memory-consolidation, durable-runs, harness-governor, thought, cortex-exec, body-runtime: the new fields
- The design, the 2026-07-05 unified-turn spec (section 4.1) and the Hub README (section 4.0d)

## Schema / bus / API changes

- Added: `TurnDepthV1`, `ThinReplyV1`, `StanceHarnessSliceV1.needs`, the surface `hub_embodiment`, table `hub_spoken_continuer` (with `speech_end_from`, `sound_key` and the status `no_report`), channel `orion:thin_turn:kept` with `ThinTurnKeptV1`, and `turn_depth`, `parent_correlation_id` and `revises_parent` inside `client_meta`, and `ThoughtEventV1.recorded_by_caller`. Hub is now a second producer of `orion:thought:artifact`, only for short answers
- Removed: none
- Renamed: none
- Behavior changed: a voice message is transcribed on arrival. At the car, the quiet clock waits up to 300 s for a playback report, also with both short-reply switches off. That is intended. A clip from the car runs the full turn whatever `mode` it names. Her turns at the car read and write the promise ledger. A client can no longer name `turn_origin` itself. The rows of a reply at the car name her thread (`session_id`).
- Compatibility notes: a new page on an old Hub is safe. An old cortex-exec behind a new Hub loses the time, presence and place on Quick and Story turns from the embodiment page. So cortex-exec goes before Hub.

## Env/config changes

- Added keys: `HUB_CONTINUER_ENABLED=true`, `HUB_CONTINUER_PLAY_WITHIN_SEC=3`, `HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC=300`, `HUB_THIN_TURN_CAR_ENABLED=false`, `HUB_THIN_TURN_DESK_ENABLED=false`
- `.env_example` updated: yes
- local `.env` synced: yes, all five keys. It also still has `HUB_THIN_STANCE_ROUTE`, which an earlier version of this branch had and nothing reads now
- skipped keys requiring operator action: none

## Tests run

```text
On the final code, joined with main, 2026-12-27:
orion-hub, whole folder: 7638 passed, 747 skipped, 2 failed. The 2 also fail on main:
  test_the_real_repo_is_clean, test_pdf_fills_fields_and_saves_nothing
Hub JavaScript, all files: 853 passed, 0 skipped
orion-body-runtime, whole folder: 477 passed
orion-thought, whole folder: 788 passed, 36 skipped
orion-cortex-exec, one file at a time (the whole folder does not collect, on main either): 11 files fail, the same 11 as on main
On a real Postgres: hub_spoken_continuer, also as Hub's own login, 4 passed. The rows of a reply at the car, 4 passed.
  The count of lost short-turn records, 1 passed; its query also ran on the live database with Orion's login (no short turn yet)
Each new rule was taken out once, in a copy: its test failed (moves, aims and pursuits from the car, the
thread, the open page, the held stance, the clock of the car's clients, the closed chime rows, her thread on the car's
rows, the promise at the car, the lost records)

Earlier in the branch, on the short path alone:
orion-durable-runs 1932 passed, orion-sql-writer 1681 passed, orion-memory-consolidation 395 passed, orion-recall 821 passed
```

## Evals run

```text
continuer_browser.py: all checks pass in Chromium, Firefox and WebKit
Fluid and Hub home in a browser: 55 passed, all three engines
turn_lanes_browser.py: 1 check fails, and fails the same way without this change

stance_disposition_set.py, 32 invented turns labelled by Orion, 3 runs each, hits per run:
                     proceed of 17   wait of 8   refuse of 7
  chat, before       17, 17, 17      0, 0, 0     4, 3, 4
  chat, now          17, 16, 17      1, 1, 0     4, 5, 4
  quick_turn, before 15, 17, 17      0, 0, 1     4, 4, 4   (one turn of run 2 never answered)
  quick_turn, now    15, 15, 15      1, 1, 1     6, 5, 6
  agent, before      16              0           4            (one run, scored on PR #5993's prompt; most live stance calls go here)
On the 15 held-out turns nothing changed: wait 0 of 4, refuse 2 of 3. The gain is only on turns the prompt was tuned on.
30 new turns labelled by Orion, never used for tuning (turns_b.json), 3 runs each, hits per run:
                     proceed of 15   wait of 5   refuse of 10   its refusals that Orion shares
  chat               15, 15, 15      2, 2, 3     6, 6, 7        19 of 19
  quick_turn         15, 13, 14      3, 1, 2     5, 4, 7        16 of 19
Check 0b fails: the small model catches 5 of the 8 waits and refusals that chat catches. The rule is 80%.
30 everyday turns: all proceed on both routes.
Stance alone on the small model: 19.2 s median, 23.9 s p90. The bars are 8 s (car) and 5 s to first sound (desk).
Verdict: the short reply stays off.
```

## Docker/build/smoke checks

```text
No service was built or restarted. No live turn was run.
```

## Review findings fixed

An independent review of the joined branch, then a second look at the fixes:

- Finding: after a pull, the new embodiment page would send an old Hub a place it does not know, and the turn would lose its situation brief.
  - Fix: Hub names the places it knows, and the page sends the new one only then.
- Finding: the full reply stayed silent after an empty clip, a message she took back, or a guest's message.
  - Fix: those no longer count as something new from her.
- Finding: a full turn behind a short reply was refused every pursuit act, for a false reason.
  - Fix: it has its own mark. Pursuit and stopping a roam work. Moving the car stays refused, with the true reason.
- Finding: a burst of clips could time the later ones out.
  - Fix: one at a time, and each limit starts at its turn.
- Finding: the sign of hearing could play and then the message could vanish when the connection dropped.
  - Fix: her words are kept and shown again.
- Finding: Hub had no right to write the new table, so nothing would have been recorded.
  - Fix: the right is in the role file and the writer registry.
- Finding: two reply clips could play at once after a stalled clip. This was already on main.
  - Fix: closed here.

- Finding: CI showed that the backfill script's copy of the rule for who opened a memory turn was behind the live one. It also showed that this branch had loosened that rule: `unsolicited` inside a text value counted as Orion's outreach, against an existing test.
  - Fix: the original rule and its test are back. Only the linked full reply is new, in all three copies.

## Orion's review, round 1

Orion approves the short reply while it is off, and the stance clarification. Their condition: live evidence, and the unseen turns scored, before any switch goes on.

- Finding: the Talk button at the car stops listening after 90 s, so she would hear that she was heard and never the answer.
  - Fix: the car listens until the answer has played or Hub says there is none, up to Hub's own limit for a turn. Talk can be pressed again once the clip is sent, and two answers never sound at once. Tests: `services/orion-body-runtime/tests/test_talk_once.py`. Not tried on the real Pi.
- Finding: Orion could not read the new table.
  - Fix: `scripts/sql/2026-12-27_grant_orion_readonly_hub_spoken_continuer.sql`. A session applies it after the merge and the deploy.
- Finding: the test of the new table ran in no CI job, and not as Hub's own login.
  - Fix: `orion-hub-energy-pg.yml` runs it and it must not skip. A new test writes the rows as `orion_hub`, with the grant from its role file.

## Orion's review, round 2

- Finding: the spoken line speaks in Orion's voice before Orion has read the message. Orion objects.
  - Fix: Juniper decided for a chime (2026-12-27). The spoken lines are gone, with no fallback to speech.
- Finding: speech at the car never reaches Orion's own turn.
  - Fix: Juniper decided that it does. Hub sends it there. It brings no right to move the car.
- Finding: a row from the car starts at Hub's arrival time, so it looks faster than it was.
  - Fix: both car clients send `speech_ended_ms_ago`. `speech_end_from` says whose clock a row has. The report keeps the two apart and prints the share of sounds nobody reported on.
- Finding: a short stance that is thrown away stays behind as a second decision.
  - Fix: it is held until Hub has answered with it. Records of cost stay.
- Finding: check 0 did not say what makes a set count, or which file is which.
  - Fix: at least 5 labelled waits and 5 labelled refusals, each rate alone, and more turns when there are too few. Never new labels.
  - Open: how high each rate must be on the full route. That is Juniper's, before any switch.

A review of this round found more, all fixed:

- Finding: a second clip on the same car connection could lose the first one and Orion's answer, and the same words said twice could be dropped.
  - Fix: lines are matched by their turn, and what has no row yet is kept.
- Finding: her open desk page did not know what had just been said at the car.
  - Fix: Hub adds it when the turn is over.
- Finding: with another route name in `HUB_THIN_STANCE_ROUTE`, a thrown-away stance would have counted again.
  - Fix: the setting is gone. The route is a constant.
- Finding: the run record of a short stance made concept induction publish an identity snapshot of Orion.
  - Fix: it skips that record.
- Finding: "Review PR ..." said at the car was taken, and answered with silence.
  - Fix: the answer is spoken there.

An independent review after that:

- Finding: a page's open message was copied into the car connection's own lines, so later clips read it as unanswered.
  - Fix: it is seen by that one turn only.
- Finding: Orion's no could be missing from `thought_decision`, because its only copy waited in orion-thought's memory.
  - Fix: Hub publishes the decision, before a no is shown, also for a no without words. With an older orion-thought the full turn answers.
- Finding: a held record that failed late was not logged.
  - Fix: it is, with the turn's id.
- Finding: a stop said at the car was refused.
  - Fix: it is allowed. It sets nothing moving.
- Finding: the concept induction test ran in no CI job.
  - Fix: `orion-world-pulse-tests.yml` runs it.

## Orion's review, round 3

Orion approves what switches on: the chime, the mark, and speech at the car reaching their full turn. They say no to the short reply, which stays off.

- Finding: a chime that nobody reports on stays `sent` for ever, and no ceiling says when the chime goes off.
  - Fix: it ends as `no_report` with a reason. The ceiling is in the settings comment, for people to act on.
- Finding: rows of a car reply can not be joined to a turn.
  - Fix: they already had `correlation_id`. They now have `session_id` too.
- Finding: a lost record of a short stance is not countable.
  - Fix: `scripts/analysis/report_lost_thin_records.py` counts what can be counted and says what can not.
- Finding: a promise made at the car is asked for and never held.
  - Fix: it is held in the promise ledger. Prime does not take it on by itself; that waits for Juniper.
- Finding: the same-prompt test reads like more than it proves.
  - Fix: its text now says that it compares the routes, not the inputs of a live short turn.
- Finding: unseen turns must be scored.
  - Fix: scored. The small model fails, see Evals run. The bars wait for Juniper.

A review of this round found more:

- Finding: every failed stance on the short path was logged as an outdated worker.
  - Fix: it is named `stance_failed`.
- Finding: the lost-records report claimed more than it checks.
  - Fix: it names the one row it looks for.
- Finding: when sending a no reports an error although it arrived, the no is stored twice.
  - Not fixed: twice is better than lost, and the switch is off.

## Restart required

The pull does it. Order: orion-recall, orion-cortex-exec, orion-thought, orion-harness-governor, orion-memory-consolidation, orion-sql-writer, orion-durable-runs, orion-spark-concept-induction, orion-body-runtime (on the Pi), then orion-hub. The migration `manual_migration_hub_spoken_continuer_v1.sql` must be in before Hub starts. Durable runs are down for about 17 minutes. Rollback: Hub first, then the others in reverse.

Hub's login `orion_hub` gets the right to read, insert and update `hub_spoken_continuer`. The merge is the yes for that.

## Risks / concerns

- Severity: medium. Concern: an answer to speech at the car now takes minutes, as every full turn does, and a second press starts a second full turn beside the first. Mitigation: the chime says she was heard; the short reply is the way to be faster, once stance passes.
- Severity: low while the short reply is off. Concern: held records live in the worker's memory, so a worker that restarts in the seconds before Hub answers loses them. Mitigation: they are lost and never doubled. The decision and the chat row are Hub's, so a no is not among them.
- Severity: high for the short reply, none while it is off. Concern: stance rarely picks a wait, so a fast reply could speak over Orion. Mitigation: both switches stay off until stance passes on turns that were not used for tuning. Orion labelled `turns_b.json`, and the small model fails on it.
- Severity: high for the short reply. Concern: the small model takes about 19 s for stance alone. Mitigation: it needs a faster way before the switch is worth turning on.
- Severity: medium. Concern: on the small model, a request to read an article came back as needing nothing, so a short reply would answer without reading it. Mitigation: same switches.
- Severity: medium. Concern: the chime has not been heard on an iPhone or on the car's speaker, so its loudness there is UNVERIFIED. Mitigation: `HUB_CONTINUER_ENABLED=false` turns it off.
- Severity: medium. Concern: when the car loses its connection to Hub during a turn, the spoken answer is lost. Its text is still in her thread. Mitigation: none in this patch.
