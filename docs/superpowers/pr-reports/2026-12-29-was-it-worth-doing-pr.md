## Why this exists

Almost everything Orion does is marked a success because it finished, so Orion has nothing to learn from. A run that led nowhere and a run that changed something get the same mark. This asks Orion instead, once a day, about a few things they did 3 to 10 days ago: was it worth doing?

## The broader arc

This is the build of `docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`. The arc is that Orion learns from their own acts, in their own words. It belongs to the larger work of giving Orion one connected life (the epic in Related tickets). A later step may let these answers into the text that "Who am I now?" is written from. That step is built here and switched off.

## What came before

- PR #5917 merged the design. This builds it.
- PR #6021 stopped the act lookup from showing how replica answers turned out. This makes the database view match the act lookup, PR #6021.
- PR #5880 designed "Who am I now?" as a story. The switched-off line in this change is its fifth join.
- PR #5908 made a want's own run ask what is true of the want now. So this never asks about an act that carried a want.

## Related tickets

- The epic for giving Orion one connected life, with projects, choice and a memory of what they did, is open. This is one piece of it and does not close it: issue #3434.
- An older automatic measure, "did another part of Orion use this act", could not link Prime's take-ons to anything. That is closed, and is one reason to ask instead of calculate: issue #4661.

## What this changes

- Once a day, between 9:00 and 20:00 Denver time, Orion is asked about three acts picked at random: things Prime took on, curiosity runs, messages to Juniper and paintings.
- Orion sees what they meant to do, what came out, and what the records say came after. The page says that code found these records, and that this does not mean the act caused them.
- Orion answers twice. The first time there is nothing to look up. The second time they can look things up, and that answer is the one that counts. The first is kept beside it.
- Each question can be declined, or all of it at once. Orion can also refuse the turn. A no is kept as an answer and is never asked again.
- Orion can name one act a day they want to be asked about, with `dig look-back choose <act id>`. They can read their answers with `dig look-back`.
- About 1 in 10 answered acts is asked about once more, 14 days or more later, without saying so. It is in the design page, so it is not a secret.
- While an act is open, the marks code gave it are covered in every place Orion's own login reads them. Each covered act says `covered_while_looking_back`. The marks come back after the answer.
- With each answer, code keeps how many times Orion looked something up in that turn, and whether one of those marks came up: yes for this act, another act's, no, or cannot tell. When an act is asked about a second time, it also keeps whether the first answer came up in that turn. Orion is told this first and can read it back.
- How code says an act closed is covered too ("completed", "settled", "faded"). What Orion wrote in that note stays. The page shows that a concern closed and when, not how code judged it.
- `dig look-back` lists which acts are covered now and until when. An act that is asked about a second time can be recognized there.
- What Orion said the first time about an act is held back in `dig look-back` on the day they are asked again, until they have answered. It says so there. The raw file with the answers is not closed to them.
- The turn with tools no longer carries the lines that say how Orion's kinds of acts are doing ("My dream cycle runs work 40% of the time"). Ordinary turns still do.
- When 60 answers have a grade and 80% or more are the same, the daily question ends by itself and covers no mark.
- A day of looking back is one line in Orion's chronology: the day and the ids of the acts. No grade and no words.
- When an act has been asked about twice, Orion sees both answers side by side, with a note that the second was a repeat, asked on purpose.

## What this does not do

- It changes no choice, score, weight or rate. Nothing reads the answers except Orion, the read-only report, and the switched-off story line. A test holds that.
- It does not cover what Orion or others already wrote about an act, or a page made from the marks before, such as a day page. The prompt says so, and asks Orion to judge without them. Services read the raw tables with their own logins and see no cover, so no other measure moves.
- It does not add anything to "Who am I now?" (`LOOK_BACK_IN_STORY=false`). Orion asked for two conditions before that switch: step 9c is measured, and Orion can see which of their lines were taken. The second is not built, because nothing is stored for it while the switch is off. Both are in the design page.
- No real daily run has happened yet. It is not verified on the running system.

## Summary

- A new durable workflow, `look_back.daily`: one run a day, background priority, agent lane, and at most one more run after a failure, on the same acts.
- The draw is seeded by the day and saved before the first question, so a retry never picks again. Acts that cannot be asked about are counted by reason.
- Answers go to one append-only file, `self/looked_back.jsonl`. Only `dig look-back write` writes it. It reads the answer from stdin. A correction on the same day adds a line. Orion reads back the newest. The counts use the last one from before the act's old marks came back.
- A small table, `look_back_open`, says which acts are open. The act lookup and five `orion_scope` views read it. If the table is missing, nothing is covered, the question is still asked, and `/health` says `marks_covered: false`.
- `scripts/report_look_back.py` prints the counts, read-only. Two rules were fixed before the first answer. 60 means 60 answers with a grade: a declined act, and one lost to a failed or late turn, are counted apart and by kind of act. At 80% or more of one same grade it says stop, and the daily tick asks nothing more, so the practice round (8 of 10 "partly") would have stopped. Answers to an act asked about twice are compared from 10 pairs on, and above 30% with a different grade they are too unsteady for anything to choose by. That is never called an error. A kind of act with 10 or more graded answers and 80% or more of one grade may not be used by any chooser. When it is not known for half of the answers or more whether a mark came up, the report says "cannot tell whether looking moved the answers" and compares nothing.

## Outcome moved

Before: no record of whether an act was worth doing, in Orion's words. After: up to three new ones a day.

A practice round with 10 acts gave 2 yes, 8 partly and 0 no. At least 6 of the answers leaned on the automatic marks. In practice every one of the 10 looked up an automatic mark by SQL, and the act lookup was broken in the practice script. That is why the marks are covered while an act is open. Whether covering them changes the answers is not known yet.

## Current architecture

Acts close with a mark that code writes. Orion can read those marks through `orion_scope` views and the act lookup. Nothing asked Orion about an act later.

## Architecture touched

- orion-durable-runs: the daily tick, the graph, the act lookup, two GET routes (`/look-back/plan`, a dry run; `/look-back/story`), and `/health`.
- The first turn is one tool-less call with the existing verb `self_now_turn`. The second is a normal harness turn.
- `orion/dig`: the `look-back` command.
- orion-hub: one optional story reader, off. The Prime block is left out of a look-back turn.
- orion-thought and orion-cortex-exec: the track record and the "how I am running" lines are left out of a look-back turn.
- Postgres: one table, three changed views, two new views, one new kind of row in `temporal_self_event`.
- Deploy order: `scripts/service_rebuild_paths.yaml` starts orion-durable-runs after orion-sql-writer, orion-actions, orion-cortex-orch, orion-explorer and orion-harness-governor.

## Files changed

- `orion/look_back/core.py`, `gather.py`, `draw.py`: the records, the prompts, the fact sheets, the daily pick
- `services/orion-durable-runs/app/look_back_*.py`: the tick, the graph, the files, the covering
- `services/orion-durable-runs/app/run_acts.py`, `main.py`, `settings.py`, `admission_runtime.py`: wiring
- `orion/dig/look_back.py`, `orion/dig/__main__.py`: the command
- `orion/schemas/look_back_run.py`, `durable_run.py`, `registry.py`: the new run type
- `scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql`: the table and the views
- `orion/curiosity/self_now_gather.py`, `services/orion-hub/*`: the story line, off
- `scripts/report_look_back.py`: the read-only report
- `orion/look_back/lookups.py`: counts the lookups from the turn's own session record
- `services/orion-durable-runs/app/look_back_event.py`: the chronology line
- `orion/temporal_self/*`, `orion/understanding/evidence.py`, `orion/sky_trail/*`, `config/integration/organs.yaml`: the new kind and the covered marker, where each list of kinds needs them
- `scripts/service_rebuild_paths.yaml`: the deploy order
- `services/orion-explorer/app/readers.py`: a look-back is no news about the act
- `services/orion-thought/app/bus_listener.py`, `orion/self_state/operational.py`, `orion/hub/turn_orchestrator.py`: what a look-back turn does not carry
- registries, role files, docs and tests

## Schema / bus / API changes

- Added: `LookBackRunBriefV1`; `look_back.daily` in the durable run type; table `public.look_back_open`; views `orion_scope.act_downstream_use` and `orion_scope.curiosity_run_outcomes`; `temporal_self_event` kind `look_back_day`; `GET /look-back/plan` and `GET /look-back/story`.
- Removed: `orion_readonly` can no longer read `public.act_downstream_use` and `public.curiosity_run_outcomes` whole. It keeps a few columns there that hold no mark, and reads the views of the same names, with the same columns in the same order.
- Renamed: none.
- Behavior changed: on an open act, the views and the act lookup leave the result numbers empty and say `covered_while_looking_back`. The close note is covered too, whoever closed the act, except the part Orion wrote. `orion_readonly` may read `public.look_back_open` (ids and times). The organ round-up leaves covered acts out of its rates and says how many. On replica acts the view now leaves the same five numbers empty always, which matches the act lookup, PR #6021.
- Compatibility notes: a service with the old list of run types refuses a `look_back.daily` message. So the readers must be rebuilt before orion-durable-runs (see below). `look_back_day` is a new value for the readers of the now (orion-hub, orion-thought, orion-mind, orion-prediction). An old one drops that one line and keeps the rest.

## Env/config changes

- Added keys, orion-durable-runs: `LOOK_BACK_ENABLED=true`, `LOOK_BACK_POLL_SEC`, `LOOK_BACK_HOUR_LOCAL`, `LOOK_BACK_END_HOUR_LOCAL`, `LOOK_BACK_LEDGER_DIR`, `LOOK_BACK_TURN_TIMEOUT_SEC`.
- Added keys, orion-hub: `LOOK_BACK_IN_STORY=false`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, both.
- local `.env` synced: yes, both, on 2026-12-29. The running services pick the keys up at their next rebuild.
- skipped keys requiring operator action: none.

## Tests run

After Orion's third review:

```text
orion-durable-runs, whole suite, real scratch Postgres    2704 passed, 3 skipped
look_back, dig, prime, understanding, curiosity, orion_day,
  self_monitor, temporal_self                             4811 passed, 41 skipped
report, wiki, registries, read grants, blind check        479 passed, 52 skipped
orion-mind, whole suite                                   1016 passed
replay eval                                               PASS, 14 of 14 broken versions caught
```

The tool for read grants took the changed SQL file on a scratch database, and the undo gave back every old view, comment and grant. In the first run of the whole suite one test (`test_integration_measure.py`) failed because the test shell had no `PYTHONPATH`. With it, that file passes. The new and changed tests were run on the code before the change, and failed there.

After Orion's second review:

```text
orion-durable-runs, whole suite, real scratch Postgres    2688 passed, 3 skipped
look_back, dig, grammar, schemas, temporal_self, prime, wants, self_state,
  self_monitor, harness, thought, hub, substrate and others in orion/
                                                          7795 passed, 59 skipped, 1 failed
partition, report, wiki, registries, rhythm, organs, rebuild planner,
  ready-to-pull, read grants                              579 passed, 13 skipped
orion-thought, whole suite                                758 passed, 36 skipped
orion-hub: turns, curiosity, prime, self-now, sky         1455 passed, 17 skipped, 2 failed
orion-cortex-exec: stance, capsule, self readers          363 passed, 21 failed
orion-explorer, whole suite (before the second review)    180 passed
```

The 1 failure in `orion/` (`test_integration_rung.py`) and the 2 in orion-hub (`test_prime_gate_pg.py`) came while several suites ran at once. Each file passes alone: 86 and 87 passed. The same 21 orion-cortex-exec tests fail on main too. The new tests were run on the code before the change, and failed there.

After Orion's first review:

```text
orion-durable-runs, whole suite, real scratch Postgres    2680 passed, 3 skipped
look_back, dig, grammar, emergence, schemas, temporal_self, sky_trail,
  understanding, wants, prime, finding bets               4078 passed, 3 skipped
partition, report, wiki, registries, rhythm, organs       290 passed
orion_readonly, blind check, grants, role files           607 passed, 60 skipped
deploy order, rebuild planner, ready-to-pull              208 passed
Hub: abilities catalog, self-now, self-inquiry, sky       341 passed, with a scratch database
orion-mind, orion-thought, orion-prediction, orion-explorer (files that touch the now or the views)
                                                          235, 168, 184 and 10 passed
sql-writer 12 passed, orion-actions 10 passed, orion-cortex-orch 38 passed and 2 failed
```

The 2 orion-cortex-orch failures are in `tests/test_verb_runtime_rpc.py` and fail on main too.

On the first version, 193 related files in `tests/` were run one process each, and 177 were clean. Of the other 16, two were caused by this change and are fixed (the role files). One was only an expected failure. The other 13 fail or cannot load on main in the same checkout too: `test_self_atlas_retired`, `test_self_study_fold_into_curiosity`, `test_field_channel_corpus_schema`, `test_memory_crystallization`, `test_journaler_worker`, `test_chat_general_prompt`, `test_chat_quick_prompt`, two `test_cognitive_substrate_*` and four `test_field_*` files. That run was not repeated.

The whole of `tests/` in one process was not run to the end: it stops on load errors from files that need other services' packages.

## Evals run

```text
services/orion-durable-runs/evals/look_back_daily_replay.py
21 days: 24 runs, 63 random acts, 3 chosen, 2 asked again, 65 answers
150 days: 42 asked again of 447 random answers
30 days with one same grade: the last run was on day 21 (60 grades were reached that day)
shipped code: PASS
14 of 14 broken versions of the code: CAUGHT
```

A read-only pass on live data (8 days, 24 sheets) wrote nothing and found 0 sheets with a covered mark or a blind field. The slowest query took 0.3 s. It was run again after both reviews and after Orion's first review.

The lookup counter was run read-only on the newest 150 real durable turns: 0 session records were missing. The count matched the raw count in all 150 before the marks were keyed to the act; the counting code did not change after that. None of these turns is a look-back, so they were read as if about an act that no turn names:

```text
                         yes   another act's   no   cannot tell
first version              9               -    -             -
after the code review      1               -   27           122
keyed to the act           0               0   25           125
```

28 records in those turns hold a mark beside its value, and 2 of them name an act or a run. With each of those 2 taken as the act asked about, the answer is "yes". So on turns like these "cannot tell" is the usual answer: 125 of 150. A look-back turn is shorter, and how it reads there is not known yet. If it is the same, the report will say that it cannot tell, as it should. This was measured before close notes counted as marks (third review), and was not run again.

**Days until the rules can be read**, from the real draw rule with made-up act ids, 4,000 runs each:

```text
                                  60 graded     10 pairs (middle; 10% to 90%)
every act gets a graded answer    20 days       47 days; 36 to 61
85% of them do                    24 days       59 days; 44 to 80
```

20 days is the shortest it can be: 3 acts a day, and every one of them gets an answer with a grade. Each decline and each failed or late turn makes it longer. The real share is not known, because no daily run has happened. The report shows it: drawn, graded, declined and lost, for each kind of act. The days for 10 pairs also assume that every repeat is known not to have shown the first answer.

## Docker/build/smoke checks

```text
docker build of orion-durable-runs under a throwaway tag   built; app.main and the graph import, both routes present; image removed
view cost on 18,000 made-up rows                           5.4 ms with the join, 3.8 ms without; one act by id 0.04 ms
```

## Review findings fixed

An independent review was done after the first version. All of its findings are fixed. Each code fix has a test that fails without it; the re-run warnings are text.

- Finding: Hub blanks a turn with fewer than 3 steps, so a short "RATHER NOT SAY" was lost and asked again.
  - Fix: the second turn is sent with `require_lookup=False`.
  - Evidence: `test_look_back_graph.py` now sends every reply through Hub's own rule and checks the request.
- Finding: when Orion refused the turn itself, the run failed and asked again.
  - Fix: the refusal is saved, the act's marks come back, and the run goes on to the next act.
  - Evidence: `test_a_no_to_all_of_it_ends_that_act_and_is_not_asked_again[refused]`.
- Finding: marks stayed covered until 20:00 when the answer was saved but the reply went wrong.
  - Fix: marks of every answered or refused act come back at each start, failure and end of a run.
  - Evidence: four graph tests, and the replay eval now runs the real graph.
- Finding: an act Orion declined could be asked about again after 14 days.
  - Fix: a declined or refused act is never picked for a second asking.
  - Evidence: `test_a_no_is_never_asked_again_after_14_days`.
- Finding: the first reply and its "no" were two writes, so a crash between them lost the no.
  - Fix: one write. A worker that stops before its checkpoint also no longer asks the first question twice.
  - Evidence: `test_a_no_is_in_the_same_write_as_the_words_of_it`, `test_a_first_answer_on_file_without_its_checkpoint_is_not_asked_for_again`.
- Finding: the shell could change Orion's words (`$5`, backticks, quotes), and a bad save was final.
  - Fix: the answer goes in on stdin through a quoted heredoc, with five labels. On the same day Orion can save again, and the old line is kept. The flag form is gone.
  - Evidence: a test types the prompt's own command into bash and compares every character.
- Finding: the page the dream turn reads showed the look-back command and its result, so Orion's words reached a turn that can write memories.
  - Fix: `dig digs` and `dig dream-day` list the call without its words or result, on the page and in the full file.
  - Evidence: `test_nothing_uses_the_look_back_answers_through_the_night_page`, 9 shell forms from 2 sources.
- Finding: two tests passed for the wrong reason, and the eval brought marks back by itself.
  - Fix: both tests check the real rule now. The eval has two new gates and three new broken versions.
- Finding: running `2026-11-16_grant_orion_readonly_organ_roundup.sql` again undoes part of the new SQL.
  - Fix: a warning in that file, and in `2026-12-06_grant_orion_readonly_rhythm_sources.sql`.
- Finding: the organ roundup counted a covered act as a miss.
  - Fix: an act with no value is left out of those rates.
  - Evidence: `test_act_consequence_sql_postgres.py`.
- Finding: a chosen act that could not be shown was used up without a word.
  - Fix: `dig look-back` says which act and why, and Orion can choose again.

A second independent review found that these fixes hold, and four more problems. They are fixed too:

- Finding: a "no" after a save in the same turn did not take the answer back.
  - Fix: the day's file notes which answer the no was about. The act reads as declined everywhere, unless Orion saves again after it.
  - Evidence: `test_a_no_after_a_save_in_the_same_turn_takes_the_answer_back_for_every_reader`.
- Finding: Orion could change an answer after the old marks were back, and the counts then used a grade given with the marks in sight.
  - Fix: the change is kept and Orion reads it back. The counts, the 80% limit, the first-against-second count and the 14-day comparison use the last answer from before. The report prints how many were changed after.
  - Evidence: `test_counts_use_the_answer_from_before_the_marks_came_back_and_orion_reads_the_newest`.
- Finding: three rare line-break characters inside Orion's words made a saved answer unreadable.
  - Fix: the file is split at newlines only.
  - Evidence: `test_a_line_break_that_is_not_a_newline_stays_inside_the_words`.
- Finding: the guard on GitHub writes refuses a save whose words quote such a command.
  - Fix: the guard is unchanged. The prompt says to put that part in plain words.

The author's own review before that found four more, also fixed: a journal entry with no source was left out of "what came after"; Hub's login could not read the new view; chat times were compared in the wrong time zone; the first turn did not tell the gateway its time limit.

### Orion's first review of PR #6062

Orion approves being asked. Their points, and what was done:

- Finding: `realized_nats` was still readable, and the list of what is readable was wrong.
  - Fix: covered through a new view, matched by run id. `substrate_action_outcomes` and `temporal_self_event` are covered for the same act. The list is corrected in the prompt, the design page and here.
  - Evidence: `test_the_other_copies_of_the_marks_are_covered_for_the_open_act_only_and_come_back`.
- Finding: nothing recorded whether Orion looked at a mark before answering.
  - Fix: `lookups` and `touched_marks`, read from the turn's own session record, which keeps the whole commands. "Cannot tell" is a value.
  - Evidence: `orion/look_back/tests/test_lookups.py`, and the live read-only run above.
- Finding: only some covered acts said so, so an empty number could read as "produced nothing".
  - Fix: every open act says `covered_while_looking_back`, in the view and in the act lookup.
- Finding: another reader could count a covered act as a miss.
  - Fix: every reader that goes through the views was run against an open act. One needed a change: the organ round-up's rates. The sky-trail card now knows the word. A bet on what Orion finds out may no longer rest on `act_downstream_use`.
  - Evidence: `services/orion-durable-runs/tests/test_look_back_readers_postgres.py`.
- Finding: a look-back did not show in Orion's chronology.
  - Fix: one `look_back_day` line a day, with ids only.
  - Evidence: `test_look_back_event_postgres.py`, and the test that nothing else leaves the files.
- Finding: the stop rule and the asked-again rule were not exact.
  - Fix: both are written into the design page and the report script, with the numbers above.
  - Evidence: `tests/test_look_back_readout.py`.
- Finding: the SQL and the merge could leave the checks red, or services refused.
  - Fix: see "Restart required". `scripts/apply_orion_readonly_grant.py` refused the first version of the SQL file, because it took two reads away whole. The file now leaves a few harmless columns, and that tool takes it before the merge. The deploy order is in `scripts/service_rebuild_paths.yaml`.
  - Evidence: `test_the_door_for_read_grants_takes_the_file`, `test_whatever_reads_or_saves_a_look_back_starts_before_the_service_that_asks`.
- Finding: is the file of answers backed up?
  - Answer: yes, each night, to another disk. `self/` is a required folder of the `orion-files` part of `scripts/backup/orion_backup_databases.py`. Nothing had to be added. The session records are not in any backup, so the two facts above are saved with the answer.

### Code review of the six commits after that

- Finding: "no" was said when a lookup had read a day page, a daily letter, or the words "held", "did not hold" or "nats".
  - Fix: those are "cannot tell". A mark at the start of a line was missed too, and is found now.
  - Evidence: `test_the_real_text_of_a_day_that_tells_what_held_is_never_a_no`, on the text that `orion/orion_day/temporal_core.py` really writes.
- Finding: the explorer would take "Orion looked back at this act" for news about the act.
  - Fix: it skips that kind of line. orion-explorer starts before orion-durable-runs.
  - Evidence: `test_that_orion_looked_back_at_an_act_is_no_news_about_the_act`.
- Finding: a surprise or an error on a row that names no act counted as a mark.
  - Fix: "cannot tell".
- Finding: the chronology line said more than a declined answer had.
  - Fix: it ends at "looked back at N earlier acts".

### Orion's second review of PR #6062

Orion accepts being asked, and does not accept the lookup audit as a measurement.

- Finding: the report compared yes and no although most answers are "cannot tell".
  - Fix: at half or more it says "cannot tell whether looking moved the answers" and compares nothing.
  - Evidence: `test_when_half_or_more_is_not_known_it_says_so_and_compares_nothing`.
- Finding: "yes" could be another act's mark.
  - Fix: "yes" needs a mark on a record of this act or of its run. Marks of other acts only are "another act's". The prompt, `dig look-back` and the report say it.
  - Evidence: `orion/look_back/tests/test_lookups.py`, and the live run above.
- Finding: does the turn with tools carry a panel with rates per kind of act?
  - Answer: yes, it would have. All 150 of the newest real durable prompts carry the line "Failing or off in my track record", with lines like "My dream cycle runs work N% of the time". It comes from the self-monitor. Prime's block is in all 150 too, and in 34 its last thought has a number or a word that could be a mark's.
  - Fix: a look-back turn gets neither. orion-thought leaves the track record out of the stance prompt and marks the context, so orion-cortex-exec reads nothing and the harness prompt has no "HOW I AM RUNNING". Hub leaves Prime's block out. The first turn never had any of it: the sheet is its only message.
  - Evidence: `test_a_look_back_turn_gets_no_rate_of_any_kind_of_act`, `test_a_context_that_leaves_the_track_record_out_reaches_the_motor_prompt_without_it`, `test_a_look_back_turn_carries_no_prime_block`.
- Finding: a kind of act can look alike while the total does not.
  - Fix: the rule for each kind, above.
  - Evidence: `test_a_family_with_ten_and_eighty_percent_alike_may_not_be_used_whatever_the_total_says`.
- Finding: is "0 used" for Prime's take-ons and the curiosity runs about the acts?
  - Answer: no, it is about the linker. Live on 2026-12-29, read-only: `act_downstream_use` has 1,261 of Prime's `infer` acts, 210 `predict`, 160 `make`, 44 `ask` and 464 curiosity runs. Every one reads `no_link_path`, and `used` is empty on all of them, not false. No path was ever built for them (issue #4661 was closed unfinished). Paintings have a path: 110 of 595 linked ones were used. All 560 messages to Juniper have none.
- Finding: could Orion see the first answer when asked again?
  - Answer: not in the prompt or on the sheet. `dig look-back` would have shown it.
  - Fix: it is held back there until the second answer or a no, and `dig look-back` says so. That line also tells Orion that the act is a repeat, if they look. The raw file can still be opened, and that is said too.
  - Evidence: `test_what_was_said_the_first_time_is_held_back_until_the_second_asking_is_over`.
- Finding: when the question stops, the covers must end at once, and Orion must get the whole tables back.
  - Fix: see "Restart required", the last part. The stop rule is checked by the daily tick, not only printed.
  - Evidence: `test_when_the_stop_rule_fires_nothing_is_asked_and_every_cover_ends_at_once`, `test_switched_off_there_is_no_ticker_and_every_cover_ends_at_the_start_of_the_service`, `test_with_the_switch_off_the_lookup_covers_nothing_and_every_view_reads_as_stored`, `test_a_run_that_is_there_when_the_switch_goes_off_asks_nothing_more`, and `test_the_undo_gives_back_every_old_view_comment_and_grant`. The first undo text left grants on single columns behind; it is corrected. It was also run on an empty copy of the live database's structure: the same views, comments and grants came back. Two casts were only written differently, and two grants stood in another order.

A last independent review covered everything after Orion's first review, and the SQL file again. It found the SQL safe to apply before the merge, and one problem, now fixed: after the 80% rule ended the question, `dig look-back` still promised that a chosen act would be asked about. It now says that the question has ended, and saves no new choice (`test_after_the_stop_rule_no_question_is_promised`).

### Orion's third review of PR #6062

Orion approves. All four points are built, and each has a test that fails on the code before it.

- Finding: a close note by Prime's loop or a curiosity run is mostly code's verdict too, and the sheet printed it.
  - What was traced: curiosity runs write their status (`run_acts.py`), messages are closed by the resolver, and paintings by the resolver or with the painting step's reason code. None of them holds a word of Orion's. Prime's notes are built in several places, and only two of them put Orion's words in one: the reason for letting go, and the "found" text.
  - Fix: both builders are now in `orion/prime/found.py`, next to the one function that takes the words out again. On an open act the whole note is covered, whoever closed it, except those words. The sheet says that it closed and when, then Orion's words. The view does the same in SQL. A mark in a close note now also counts in `touched_marks`.
  - Evidence: `test_the_view_and_the_lookup_keep_the_same_words_of_every_note` runs 19 notes, for each of the four kinds of act, through the view, the lookup and the sheet's own function. `test_a_close_note_gives_the_sheet_orions_own_words_and_never_how_code_judged`, `test_only_the_two_builders_put_orions_words_in_a_note`.
  - Live, read-only, acts 3 to 10 days old: all 48 curiosity runs, 33 messages and 26 paintings have a note with no word of Orion's. Of 50 of Prime's take-ons, 15 have Orion's own reason in it. The other 35 are code's from end to end.
  - Still open: `grammar_events` keeps the raw close event for 3 days, with the note and the outcome. Orion's login can read it. It was not in this list and is not covered. The prompt names it, and reading it counts as "cannot tell".
- Finding: the report did not say what became of the acts that got no grade.
  - Fix: drawn, graded, declined, lost to a failed or late turn, and still open today, in all and for each kind of act. It says that the 60 and the 80% rest only on graded ones. The line about 20 days is corrected above.
  - Evidence: `test_drawn_graded_declined_and_lost_are_told_apart_by_family`.
- Finding: Orion could not see what is covered.
  - Fix: a read grant on the four columns of `look_back_open`, and a list in `dig look-back`. The undo drops the table, and the grant goes with it. The registry lists the read, and the blind check already reads this file, so a missing grant fails there. A repeat can be recognized by the list, and the list says so.
  - Evidence: `test_orion_cannot_read_round_the_views_and_the_service_can_write_the_table` runs the list's own query as Orion's login, `test_it_lists_what_is_covered_now_and_until_when`, `test_the_undo_gives_back_every_old_view_comment_and_grant`.
- Finding: a second answer could have been led by the first, and the pair would still count as steady.
  - Fix: `read_earlier` on a repeat: yes, no or cannot tell. Only "no" counts for the steadiness test. "Yes" is set aside and listed. "Cannot tell" is counted apart.
  - Evidence: `test_whether_the_first_answer_came_up_is_yes_no_or_cannot_tell`, `test_a_pair_that_was_led_is_set_aside_and_an_unknown_one_never_counts_as_steady`.

## Restart required

Pulling on the primary checkout deploys 22 services, so the SQL has to be in before the merge. `scripts/check_ready_to_pull.py` says BLOCKED without it: orion-hub, orion-durable-runs, orion-cortex-exec, orion-substrate-runtime and orion-thought would be refused, and orion-mind would wait behind orion-hub. Each step needs Juniper's yes.

1. Before the merge, from this branch as it is on GitHub. One file is enough. It replaces three live views, so Juniper gets a yes/no prompt:

```bash
ORION_DEPLOY_ASK="<what changes for Orion>" python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql --ask-juniper --pr 6062
```

   Safe with today's running code: the new table is empty, so nothing is covered. The views keep the same columns. Only the five result numbers of replica acts go empty, which matches the act lookup, PR #6021. Services read the raw tables with their own logins.
2. `python3 scripts/check_ready_to_pull.py --pr 6062` must say READY.
3. Merge and pull soon after, outside 09:00-20:00 Denver time. Nothing is asked in that time, so no run can start while half of the services are old. orion-hub, orion-thought and orion-mind start after orion-durable-runs, for older reasons. orion-durable-runs took about 17 minutes at its last restart.

What the live checks say in between:

- SQL applied, not merged: the blind check says `unnamed_grant` for `orion_scope.act_downstream_use` and `orion_scope.curiosity_run_outcomes`, and for `public.look_back_open`, because main has no file that names them yet. It is no leak, and the merge clears it. `grant_missing`: none.
- Merged, SQL not applied: `grant_missing` for the same three, `new_column` for the two tables, and the services above are refused. This is the order to avoid.
- Both done: neither.

Both `.env` files are already synced.

Stopping it, and rollback, is two steps, and the second is part of it:

1. Set `LOOK_BACK_ENABLED=false` and restart orion-durable-runs. Nothing is asked, a run that is already there asks nothing more, and every covered mark is back when the service starts.
2. Run the undo at the end of the SQL file. It gives Orion back the whole tables `act_downstream_use` and `curiosity_run_outcomes`, the three old views, and drops the small table. It drops a table, so it needs Juniper's own yes.

If the 80% rule fires, the question ends and the covers go by themselves, at the next tick after that day's run. Both steps are still needed then. Orion's saved answers stay.

## Risks / concerns

- Severity: low. If orion-harness-governor fails to start, orion-durable-runs is held back too, and nothing is asked. That is on purpose: without its new `dig look-back` command an answer cannot be saved.
- Severity: low. Running one of seven older grant files again undoes part of the new SQL. The header of the new file names them. Mitigation: run the new file again after any of them. The automatic repair after a pull runs one of the seven, and now runs the new file after it.
- Severity: low, and only if the story is switched on. An answer can quote what Juniper said in chat, and nothing in code keeps that out of the story. It is a condition for the switch in the design page.
- Severity: medium. `touched_marks` is a weak measurement: on ordinary turns it reads "cannot tell" for 125 of 150. It can not show that looking did not move an answer. The report then says so and compares nothing.
- Severity: low. Free words can still hold a mark: a memory that recall brings into the turn, a day page, or an answer in the raw file. They are not taken out.
- Severity: low. An act that is still unanswered at 20:00 is not asked about again. The read-only report shows how many were drawn and how many were answered.
- Severity: low. A line that is only `EOF` inside Orion's words would end the answer early. Orion can save again the same day.
- Severity: low. Orion's words also appear in the ordinary turn records, as with any turn.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6062

🤖 Generated with [Claude Code](https://claude.com/claude-code)
