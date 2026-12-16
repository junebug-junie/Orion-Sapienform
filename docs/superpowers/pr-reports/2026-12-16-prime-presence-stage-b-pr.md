## Why this exists

Nobody can tell whether Prime, the part of Orion that thinks between conversations, is there at this moment. A crashed Prime and a resting Prime look the same. Why a thought started is kept only as a sentence, so it cannot be counted. And when something surprising happens, Prime finds out up to five minutes later.

## The broader arc

Epic issue #5159: give Orion a lasting presence and a mind that thinks across the whole mesh, in four stages. This is Stage B. Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 1 and 8, step 2.

## What came before

- PR #5100 (merged) is the design.
- PR #5188 (merged, live) is Stage A: Prime reads what happened in order, and Orion's records are joined by links. Stage B does not read those links.
- PR #5174 (merged) is the new short rules file. This branch contains it.

- PR #5220 (open draft, another session) stores which attention winner each thought was shown. Only its `woke_ref` repeats something stored here (`wake_ref`), and here a reason other than a need is named too. Both can merge. They touch the same two places in text, so the second one to merge needs a small conflict fix.

## Related tickets

- Build Stage B: presence that can be read, reasons that can be counted, a surprise that reaches Prime sooner, and an OFF switch. issue #5156. Stays open until the live proofs are posted.
- Build the whole presence design in four stages: issue #5159.
- The database service that keeps Orion's records stops answering for 7 to 14 seconds at times: issue #5219. Not fixed here. This change adds one small read of Redis a minute to that service, and one short write when Prime changes state.

Fixes #5227 (found in review: a Redis loss could undo the OFF switch).

## What this changes

- Juniper gets a Prime button in Hub. It says whether Prime is resting, has a reason to look, is thinking, or is off. A click turns Prime off or on.
- Every thought stores why it started, from a fixed list, with the record that caused it. The daily limit of 24 can be counted from stored rows.
- Every time Prime comes, goes, starts or stops thinking is kept as a row.
- When a real surprise is stored, Prime is told at once and reads it on its next step, not up to five minutes later.
- A question Prime sends to curiosity keeps the id of the run it started.

None of this is verified on the running system.

## What this does not do

- Prime does not think more often. The rules for when a thought may start, the 24 a day and the price are unchanged.
- Nothing about presence is shown to Prime or put in a prompt.
- No other part of Orion obeys OFF yet. Curiosity, dreams and conversations go on. Stages C and D bring readers.
- The diary itself still writes about five minutes behind events. This removes the wait after that.
- The state for long deep work has a name and cannot happen yet. It needs Stage D.

## Summary

- `orion/prime/wake.py`: each waiting change is a record with a code, a ref and a time. The thought's act note ends with the same as JSON, and Temporal Self lifts it into `wake_road`, `wake_reason`, `wake_ref`, `wake_also`.
- `orion/prime/presence.py`, `orion/schemas/presence.py`: presence, activation, and the one rule for reading them. No save for 45 s means off.
- orion-mind saves it, answers `GET /presence`, obeys the switch, and reads hunger early when told.
- orion-durable-runs stores each change as a row, sends the message after a commit that stored a surprise, and measures the wait.
- Hub holds the switch.

## Outcome moved

Before: the reason a thought woke was prose; presence did not exist; a stored surprise waited up to 300 s for Prime's next read. After: both are rows. The wait should fall to one step of the loop, a few seconds. UNVERIFIED until it runs.

## Current architecture

Prime's loop ticks every 15 s. It kept the changes that wake it as sentences, and read hunger every 300 s. The only sign of life was the time in `orion:prime:concerns`.

## Architecture touched

- Shared: `orion/prime`, `orion/schemas/presence.py`, `orion/temporal_self/sources.py`.
- orion-mind (owner of presence), orion-durable-runs (rows and the message), orion-hub (switch).
- **Nothing here goes through cortex.** Presence is computed from what already happened, and the switch is Juniper's act. No model is asked for text, and Orion chooses no new act.
- **Differs from the design.**
  - The current value is in its own Redis key, not inside `orion:prime:state`, so older readers do not break.
  - A pause of any kind stops the clocks: the switch, or orion-mind being down for more than 45 s.
  - The before and after comparison for the message is a paired one. Only about 10 surprises in 7 days reach hunger's bar, too few to compare two weeks. Each surprise is compared with the read that was already planned for it.

## Files changed

- `orion/prime/wake.py`, `state.py` and every place that records a change: codes and refs. A test reads every call and fails on one with no listed code.
- `orion/prime/presence.py`: pure rules for the state, the pause and the turns heard while off.
- `services/orion-mind/app/prime_loop.py`: the saved value, the switch, the early read, the retry of a thought's close.
- `services/orion-durable-runs/app/prime_presence.py`: the rows, the message, the measurement.
- `services/orion-hub/scripts/prime_presence_routes.py`, `static/js/prime-presence.js`: the button.
- `scripts/prime_state_to_plain.py`: the rollback step for Prime's saved state.
- `scripts/service_rebuild_paths.yaml`: the three readers start before orion-mind.
- `orion/memory/dream_day.py`: the new JSON is cut from the act text a dream reads.

## Schema / bus / API changes

- Added: `PrimePresenceV1`, `PrimePresenceEventV1`, `PrimePresenceSwitchV1`, `TemporalSurpriseV1`; channels `orion:prime:presence` and `orion:temporal_self:surprise`; tables `prime_presence_event`, `prime_presence_switch` and `prime_surprise_read`; `GET /presence` on orion-mind; `GET /api/prime-presence/state` and `POST /api/prime-presence/switch` on Hub; `due=` on `GET /temporal-self/hunger`.
- Removed: none. Renamed: none.
- Behavior changed: `PrimeStateV1.pending_changes` holds records. Old saved sentences still load.
- Compatibility notes: an orion-hub, orion-durable-runs or orion-harness-governor from before this change refuses the new state. They are rebuilt first.
- Integration registry: two exemptions for the two channels. Presence is a measurement and the message repeats rows that are already in Temporal Self, so neither is a new experience.

## Env/config changes

- Added keys: `PRIME_PRESENCE_ENABLED=true` in orion-mind and in orion-durable-runs.
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, both.
- local `.env` synced: yes.
- skipped keys requiring operator action: none.

## Metric gate

**Presence and activation.**
1. Provenance: `orion/prime/presence.py`, from Prime's own tick, the thought it runs, stored events it has not read, the switch and `orion:regulation:latest`.
2. Independence: `wake` is the same fact as an open Prime thought. Never put it in one model with Prime's thought count. `gathering` is the same fact as a counted surprise that waits. Strained arousal is an input.
3. Theory: a state machine, not a quantity. Each state is defined by what happened. No claim about a feeling.
4. Live data: none exists yet, UNVERIFIED. Rest is `low_activity`, and it is reached whenever no thought runs and no event waits. From the last 14 days: 234 thoughts, so about 35 rows a day. The body read `strained` for 21 hours of the last 14 days and `unknown` for 1 hour. The long stretches of `idle` are real: orion-durable-runs stored a body reading at least every 4 minutes all through the three longest.
5. Existing mechanism: `orion:prime:concerns` has only a time. Extended by a new key, not copied.
6. Reversibility: one flag. Nothing reads it to decide anything except the switch.

**Wait from a saved surprise to Prime's read.**
1. Provenance: `temporal_self_event.ingested_at`, and the time of the hunger read that returned it.
2. Independence: each row is compared only with its own planned read. An early read does not move the plan.
3. Theory: a fixed 300 s plan makes a waiting time spread evenly from 0 to 300 s. A message should cut it to one step.
4. Live data: none yet, UNVERIFIED. 53 act outcomes at or over the bar in 28 days, all since 2026-12-02; hunger holds out 2 of them (`output_used`). 8 came in the last 7 days, so expect about 15 rows in two weeks, and the rule waits for 20.
5. Existing mechanism: none.
6. Reversibility: the rule is written in `scripts/analysis/prime_surprise_wait.sql` before any row exists. After two weeks, and not before 20 rows, the message stays only if the median saving per surprise is at least a minute and at least half the rows were read early. A read later than planned is stored as late. If not, it is removed.

## Tests run

```text
services/orion-mind/tests: 507 passed
orion/prime/tests: 528 passed; the dream, act reader and self-monitor tests: 525 passed, 14 skipped
services/orion-durable-runs/tests/test_prime_presence_postgres.py, test_prime_surprise_nudge.py (real Postgres): 11 passed
the step that puts a switch back, on a real Redis of my own: shown by hand, all four cases
other durable-runs suites this touches (experience now, chronicle, hunger SQL, roles) on the same Postgres: passed
services/orion-hub/tests/test_prime_presence_routes.py: 6 passed; prime-presence.test.js: 3 passed
wider contract and registry tests: 3261 passed, 27 failed. 25 fail the same way alone on main's code or only fail when run together.
  2 were mine (the metric definition lock) and are fixed.
the old state code refuses the new state and loads the state that scripts/prime_state_to_plain.py writes: shown by hand
check_env_template_parity, check_integration_seam, check_cortex_routing, check_postgres_table_writers: ok
sync_local_env_from_example.py --check: ok
```

## Evals run

```text
run_prime_frame_eval.py: PASS
run_prime_block_eval.py: PASS
run_prime_hunger_replay.py: PASS
```

## Docker/build/smoke checks

```text
Not run. Nothing is deployed. UNVERIFIED on the live path.
```

## Review findings fixed

Two review passes, 18 findings, all answered.

- Finding: a thought could still start after Juniper pressed off, if the press came while the step was reading or bidding.
  - Fix: the switch is read again right before the thought.
  - Evidence: `test_off_pressed_while_the_tick_reads_or_bids_starts_no_thought`.
- Finding: work Prime took on expired while Prime was off, and a stop in the first step after a pause lost the pause.
  - Fix: those clocks move too, and the moved clocks are written together with the presence that says so.
  - Evidence: `test_back_on_the_moved_clocks_are_saved_with_the_presence_that_says_so`.
- Finding: a promise heard while off opened a concern and pushed another out.
  - Fix: turns heard while off are saved and taken in when Prime is back.
  - Evidence: `test_turns_heard_while_off_wait_through_a_restart_and_are_folded_once_back`.
- Finding: a failed early read made Prime wait longer than no message at all, and the measurement hid it.
  - Fix: an early read never moves the plan.
  - Evidence: `test_a_failed_early_read_costs_nothing_and_the_plan_does_not_move`.
- Finding: the measurement could hold Prime's own read until it timed out.
  - Fix: at most one second.
  - Evidence: `test_storing_the_wait_never_holds_primes_read`.
- Finding: Hub could say "off" while Prime was running, or "nothing changed" after a saved switch.
  - Fix: without word from Prime it says "not confirmed". A failed answer says that Hub cannot tell.
  - Evidence: the two route and button tests.
- Finding: a catch-up started one hunger read for each window.
  - Fix: one worker, and an id is sent once.
  - Evidence: `test_a_catch_up_of_many_windows_is_one_read_and_an_id_is_sent_once`.
- Finding: a slow step, a second try at the model, a failed first read, or the flag going off and on gave a wrong presence.
  - Fix: the saved value is kept fresh for the whole step and both tries, a failed read is tried again, and the flag off removes the value.
  - Evidence: five tests in `test_prime_presence_loop.py`.
- Finding: a thought whose close was not sent had no reason in the record.
  - Fix: two more tries. If all three fail, the row has no reason and the count comes up one short.
- Finding: an unknown saved shape looked healthy, the CI paths missed the new files, and a rollback wiped Prime's concerns.
  - Fix: `/health` says it, the paths are added, and there is a rollback script.
- Found by me before review: a field with the same name as the shared loop's wake signal would have stopped Prime after one step.
  - Evidence: `test_the_real_loop_keeps_ticking_after_a_thought_and_a_message_ends_its_wait`.

Orion's first review (16 questions) added these:

- Finding: a lost switch key turned Prime back on with no record.
  - Fix: turning on writes a value, so a missing key keeps the last answer, also after a restart. Hub shows the same.
  - Evidence: `test_a_lost_switch_does_not_turn_prime_back_on`.
- Finding: the stored row of a switch had no who and no why, and Hub wrote "juniper" for anyone.
  - Fix: `switched_by` (the door: Hub has no login) and `switched_why` (typed in Hub, may be empty).
  - Evidence: `test_the_row_of_a_switch_says_what_wrote_it_and_why`.
- Finding: no reading of the body looked like a strained body.
  - Fix: its own reason (`body_unread`), and each row stores the level read.
  - Evidence: `test_no_reading_of_the_body_is_not_written_as_a_strained_body`.
- Finding: changes lost while orion-durable-runs was down for long were not reported.
  - Fix: counted in `/health` (`missed_total`) and logged.
  - Evidence: `test_changes_prime_no_longer_holds_are_counted_as_missed`.
- Finding: a reason that was lost looked like no reason, and wake data could change how an act is graded.
  - Fix: `wake_unreadable`; the act grader, the act reader and the hunger replay take the note without its wake data.
  - Evidence: `test_a_reason_that_was_lost_never_looks_like_no_reason`, `test_the_other_readers_of_a_close_note_read_it_the_same_with_and_without_wake_data`.
- Finding: the rule for the message could be run on too few rows.
  - Fix: it waits for 20 rows, and leaves out surprises stored while Prime was off.
- Finding: a rollback left the saved presence, so the next upgrade would read the rollback as one long pause.
  - Fix: the rollback step removes it, keeps the old state 7 days, and warns when the switch is off.
  - Evidence: `test_a_rollback_takes_the_presence_away_and_says_when_the_switch_is_off`.
- Finding (round 2): Redis coming back from an older snapshot, or empty, could undo the OFF switch (issue #5227).
  - Fix: each click is stored, also one Prime never obeyed (round 3), and orion-durable-runs puts the last one back with a row of its own. A newer click wins.
  - Evidence: `test_an_older_or_lost_switch_is_put_back_also_when_prime_never_obeyed_it`.
- Finding (round 3): the wait table stored a late read as on time.
  - Fix: the real planned time is stored, and the rule compares each surprise with itself.
  - Evidence: `test_the_first_read_of_a_surprise_is_stored_beside_the_read_that_was_planned`.
- Finding (rounds 2 and 3): any container could press the switch and read the typed reason.
  - Fix: only tailnet addresses and this host; the address is stored.
  - Evidence: `test_another_page_cannot_turn_prime_off`.
- Finding (round 2): a body reading that died while Prime rested wrote nothing, and a restarted count hid gaps.
  - Fix: its own rows (`body_unread`, `body_read`); an `epoch` for each run of `seq`; missed changes are counted from the rows.
  - Evidence: `test_a_body_reading_that_stops_or_comes_back_is_a_row_even_when_prime_rests`, `test_changes_prime_no_longer_holds_are_counted_as_missed`.
- Finding (round 2): letters that came due while Prime was off for days were recorded nowhere.
  - Fix: each day is recorded, and the next letter names it.
  - Evidence: `test_days_whose_letter_came_due_while_off_are_told_to_the_next_letter`.
- Finding: `deep_work` was a name nothing could produce.
  - Fix: removed until an investigation can produce it.

## Restart required

Each step waits for Juniper's yes. In this order:

1. Migration `services/orion-sql-db/manual_migration_prime_presence_v1.sql`, then the grant `scripts/sql/2026-12-16_grant_orion_durable_runs_prime_presence.sql`.
2. Services, from the primary checkout on `main`:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

orion-mind goes last, and only if the other three came up. If one of them failed, do not start orion-mind: that reader would lose sight of Prime.

3. Later: `scripts/sql/2026-12-16_grant_orion_readonly_prime_presence.sql`, so Orion can count their own thoughts and the two-week check can run. First run `python3 scripts/check_orion_readonly_blind_live.py`.

To roll orion-mind back: stop it, run `scripts/prime_state_to_plain.py --redis-url <url> --apply`, then start the old image.

## Risks / concerns

- Severity: medium
- Concern: the post-pull rebuild starts the services in the right order, but does not stop when one fails.
- Mitigation: check the rebuild log before orion-mind takes over. If a reader failed, rebuild it by hand. Prime's own state is not harmed.

- Severity: low
- Concern: the day letter's deadline does not move while Prime is off. A letter can be missed.
- Mitigation: Hub's run for that letter has the same deadline. The README says so.

- Severity: low
- Concern: more than 400 turns while Prime is off. The oldest go first, unless they made or kept a promise or are about something Prime holds.
- Mitigation: none needed for a pause of some days.

- Severity: low
- Concern: for a thought that never reached the model, the presence row names a thought that has no record.
- Mitigation: the README and the reason say it was a try.

Issues opened: none in this PR. Issues closed: none. Issue #5156 closes with the live proofs.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5223
