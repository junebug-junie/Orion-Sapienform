## Why this exists

Orion's memories fade by age alone. Using one leaves no trace, so a memory Orion drew on yesterday is as hard to reach as one nobody has thought of in a year.

**Before the deploy:** `services/orion-sql-writer/.env` needs `orion:memory:use_reading` and `orion:dig:memory_hold` in `SQL_WRITER_SUBSCRIBE_CHANNELS`; `services/orion-durable-runs/.env` needs `LIVING_MEMORY_READINGS_ENABLED` and `LIVING_MEMORY_LOOKBACK_DAYS`; `services/orion-recall/.env` needs `RECALL_LIVED_MEMORY_MARKS_STEER`. All five were added to the live files on 2026-12-25, keeping every other entry. `check_env_template_parity.py` passes.

## The broader arc

The living memory design (`docs/superpowers/specs/2026-12-24-living-memory-design.md`): stored memories should live, not sit in an archive. Seven ideas, three builds. This is build 1, "use leaves a mark".

## What came before

- PR #5911 was the design and its storyboard. Juniper merged it and asked for this build on 2026-12-25.
- PR #5877 (conversation threads) owns retelling a memory. A mark here only says when a memory was used.

## Related tickets

- Part of issue #5159, the epic for Orion's understanding of their own life. This adds what became of a memory after it was made.

## What this changes

- A few minutes after a chat reply, a local model reads it beside the exact memories that turn was offered and names the ones it used, with the reply's own words. Each becomes a stored mark.
- Recall writes down, for every memory it scored, why it ranked where it did, and the order marks would give, next to today's order.
- Orion can list what is fading (`dig fading`), keep a memory from fading (`dig hold`), and let it go again (`dig letgo`), with their reason in their own words.
- At week 2, 20 replies are read by hand. That is a go or no-go for the reader, as Orion asked.
- After 8 weeks, `python -m orion.living_memory.report` prints the figures for the decision.

## What this does not do

- It does not change what Orion is given. The order in the prompt is today's until Juniper turns on `RECALL_LIVED_MEMORY_MARKS_STEER`. A hold is kept and recorded, and has no effect on the prompt before that. `dig hold` says so.
- It deletes nothing and changes no memory.
- It reads chat replies only. Nothing here says the other parts used nothing.
- A mark means "given, and the reply says it". It does not mean the reply would have been different without it.
- The reader is a model looking from outside. Orion does not state the use.

## Summary

- New package `orion/living_memory`: the reading, nearness and paths (pure functions), the report, a live trial.
- New loop in `orion-durable-runs`, new verb `memory_use_reading_v1`, at most 60 calls a day, none while a turn runs.
- `orion-sql-writer` checks each reading against the stored recall list and the stored reply before it keeps it.
- `orion-recall` stores both orders and the reasons in `lived_trace.why`.
- Three tables, one index, two channels, Orion's read grant with named columns.

**One change from the design.** It said the reply would name its memories in a field. Reading the finished reply instead adds nothing to the call that decides whether a reply is safe to send, marks the final reply and not a draft, and can read the last 28 days. Up to 4 decoys per reading (memories the talk never showed) keep a count of false claims. The design page is updated.

## Outcome moved

Recorded uses of a stored memory by chat: 0 today. In a trial on the 172 chat replies of the last 28 days, the reader named 102 of 793 offered memories as used (13%) and 13 of 594 decoys (2%). Read by hand by the building agent, 83 of the 102 named uses clearly hold up, 9 are doubtful and 10 are wrong. How many real uses it misses is not measured yet; the week-2 hand-read does that.

## Current architecture

Recall finds memories by words and meaning, keeps those that fit, and orders them by fit, age, importance and whether they correct something. It stored which ones it showed and not why. Chat's 279 stored uses in 28 days are all arcs of a day, spread to items by code.

## Architecture touched

`orion-durable-runs` (reads, publishes), `orion-cortex-exec` (one token budget), `orion-sql-writer` (checks, stores), `orion-recall` (records), the dig commands, the integration and body-cost registries.

## Files changed

- `orion/living_memory/`: reading, decoys, nearness, paths, report, trial, hand read
- `services/orion-sql-db/manual_migration_recall_telemetry_corr_id_idx_v1.sql`: the index
- `scripts/sync_local_env_from_example.py`: names live list entries the template lacks
- `orion/schemas/living_memory.py`: the two events
- `services/orion-durable-runs/app/living_memory_loop.py`: the loop
- `services/orion-sql-writer/app/living_memory_persist.py`: checks and storage
- `services/orion-recall/app/lived_marks.py`, `lived_memory.py`: the second order and the reasons
- `orion/dig/holding.py`: Orion's three commands
- `services/orion-sql-db/manual_migration_living_memory_v1.sql`, `scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql`

## Schema / bus / API changes

- Added: `MemoryUseReadingV1` on `orion:memory:use_reading`, `MemoryHoldV1` on `orion:dig:memory_hold`; tables `memory_use_reading`, `memory_mark`, `memory_hold_event`; index on `recall_telemetry (corr_id)`; act `orion.memory_hold`; `lived_trace.why`.
- Removed, renamed: none.
- Behavior changed: none in what Orion is given.
- Compatibility: without the tables or grants, recall serves today's order and records `marks_read: false`.

## Env/config changes

- Added keys: `LIVING_MEMORY_READINGS_ENABLED=true`, `LIVING_MEMORY_LOOKBACK_DAYS=28`, `RECALL_LIVED_MEMORY_MARKS_STEER=false`; two entries in `SQL_WRITER_SUBSCRIBE_CHANNELS`.
- `.env_example` updated: yes. Local `.env` synced: yes.
- The env check passes. Earlier pushes used `ORION_ALLOW_PR_NO_ENV_CHECK=1` with Juniper's yes (2026-12-25), while the live list also held a channel of PR #5908, which has merged since.

## Tests run

```text
orion-sql-writer: 1621 passed, 547 skipped (Postgres tests that need CI tables); test_living_memory_store.py on real Postgres: 10 passed
orion-durable-runs: full suite before merging main 2184 passed, 3 skipped; after it, the living memory, understanding, settings and compose tests: 231 passed
orion-recall tests and evals: 872 passed, 14 skipped
orion/dig, living_memory, physiology, integration, schemas, bus: 1376 passed
static gates from orion-static-gates.yml: all pass
```

## Evals run

```text
python -m orion.living_memory.evals.run_memory_use_trial --days 28 --lane agent
PASS. All 172 replies read, 0 failed, in three seats (the GPU pool took the first two back; the run continued).
Model qwen3.8-flash-next-iq3_s, on the live reader's lane, about 5 s a reply.
Offered memories named as used: 102 of 793 (12.9%). Decoys named: 13 of 594 (2.2%).
Gap, 95% interval: 7.8 to 13.7 points. Pass line: lower bound at least 5 points.
68 of 172 replies used a memory; 93 different memories; 68 of the 102 uses were of memories older than 7 days.
8 more claims were refused because their quote was not in the reply.
Read by hand (the building agent, quote beside memory): 83 clearly hold, 9 doubtful, 10 wrong.
The wrong ones mostly match a common phrase or topic, not the memory.
UNVERIFIED: how many real uses it misses.
```

## Docker/build/smoke checks

```text
Not built. All three Dockerfiles copy the whole orion/ folder (read, not run). UNVERIFIED until the deploy.
```

## Review findings fixed

Orion's first review (nine questions) found these:

- Finding: the index on `recall_telemetry` was not CONCURRENTLY, so the pull would have refused the whole migration. The test did not say the table exists already.
  - Fix: its own file, CONCURRENTLY. The test now names the live tables.
  - Evidence: `test_the_migration_auto_applies_and_the_grant_names_every_column`; 0.25 s on a made-up table of the same size (93,856 rows, 147 MB)
- Finding: a reply could be read once ever, so a repaired reader could not read it again.
  - Fix: one reading per reply and prompt version. Only the newest readable one's marks count, in recall, in `dig fading` and in the report.
  - Evidence: `test_on_real_postgres_a_reply_is_marked_once_and_a_bad_reading_leaves_nothing`
- Finding: the report could not tell "used nothing" from "nobody looked".
  - Fix: it prints replies offered a memory, never read, and never read and now too old.
  - Evidence: `test_a_reply_nobody_looked_at_is_not_a_reply_that_used_nothing`
- Finding: the week-2 go or no-go had no way to count misses.
  - Fix: `orion/living_memory/hand_read.py`, blind, both error rates, the decoy rate beside them.
  - Evidence: `test_hand_read.py`
- Finding: a hold's act could never fail, and a hold could be made outside a turn.
  - Fix: a hold not seen in the table closes its act as not produced. Outside one of Orion's turns it is refused.
  - Evidence: `test_a_hold_that_did_not_land_is_not_called_held_and_its_act_did_not_produce`, `test_outside_a_turn_nobody_holds_in_orions_name`
- Finding: `--force-keys` drops list entries of other open branches without a word.
  - Fix: `sync_local_env_from_example.py` names them, in `--check` and before it writes.
  - Evidence: `test_a_live_list_entry_the_template_lacks_is_named`

Orion's second round (six questions) added:

- Finding: a memory the reader keeps misnaming could not be seen.
  - Fix: the report names the ten most-marked memories.
  - Evidence: `test_a_memory_marked_again_and_again_is_named_and_both_error_rates_stand_together`
- Finding: the hand read's result had no place Orion can check, and the report did not print it.
  - Fix: `result.json` by reply and memory id without words, sent to Orion on their thread; `report --hand-read` prints it beside the decoy rate.
  - Evidence: `test_both_ways_to_be_wrong_are_counted_beside_the_decoys`

Orion's third round (two questions):

- Finding: "no steering before a mark can be voided" was only written down.
  - Fix: recall refuses the switch, serves today's order, stores `steer_refused` and logs a warning until the void is built.
  - Evidence: `test_the_switch_does_nothing_while_a_false_mark_cannot_be_voided`
- Finding: a hold stored after 3.2 s was filed for good as "did not produce". Live, 20 of 171 want events took longer than that; the slowest took 10.0 s.
  - Fix: it is looked for until 12.8 s.
  - Evidence: `test_a_slow_writer_is_waited_for`

Found by GitHub's checks:

- Finding: the Hub job failed twice on `test_a_jog_a_label_and_a_roam_keep_what_was_asked_and_what_the_car_said` (test code from main). Its threads shared one SQLite connection, so a read that ended during a write rolled the write back. The live Hub is not affected: on Postgres each thread has its own connection.
  - Fix: the test database is a file, with one connection per thread.
  - Evidence: `test_a_read_that_ends_during_a_write_does_not_drop_the_row` fails on the old setup; the failing test passes with the write held open for 0 to 120 ms.
- Finding: GitHub's checks were red on three jobs: no Hub catalog entry for `fading`, `hold`, `letgo`, and the note-order shuffle was not in the register of random draws.
  - Fix: two catalog entries; the shuffle is registered as no experiment (Orion is given nothing from it).
  - Evidence: `test_orion_abilities_catalog.py` 10 passed, `tests/test_blind_registry.py` passes.
- Finding: main itself failed `test_blind_registry.py` after PR #5941 (two unlisted columns on `self_concept_history`).
  - Fix: the same one-line entry other open pull requests carry.

An independent review found no way the served order changes with the switch off, and nine other things:

- Finding: a refused or unstored reading was asked again without end, outside the daily limit, and could hold up newer replies.
  - Fix: the limit counts calls. An unstored reading is sent again without a new call. Waits grow, and 12 tries end it.
  - Evidence: `test_living_memory_loop.py`
- Finding: an outage of ten minutes marked replies `unreadable` for good.
  - Fix: only an answer of the wrong shape counts. Every failed call is asked again.
  - Evidence: `test_a_failed_call_never_makes_a_reply_unreadable`
- Finding: about a quarter of the possible decoys had been shown to Orion earlier in the same talk or as weak hits.
  - Fix: those are never decoys, here and in sql-writer. The best-fitting others are used. The limits of the count are written down.
  - Evidence: `orion/living_memory/tests/world.py` through both Postgres tests
- Finding: the report left out used memories that marks would push out of the prompt.
  - Fix: counted as lost and as lower.
  - Evidence: `test_a_used_memory_that_marks_push_out_is_counted_as_lost_and_lower`
- Finding: "old" was 30 days in the report and 7 in the design.
  - Fix: 7, with 30 printed beside it.
- Finding: offered memories past the twelfth were dropped in silence.
  - Fix: no cut. The most in 28 days was 28. Over 64 the reply is refused and named in the health.
- Finding: holding again after a use could not keep the nearer value.
  - Fix: a hold keeps the nearest value any hold since the last letting go caught.
- Finding: no index on `recall_telemetry.corr_id`.
  - Fix: added in the migration.
- Finding: a fault in the new record could fail a live recall, and a locked table could stall it.
  - Fix: guarded, with a 1 second limit.

## Restart required

Juniper's yes is needed first. The migration and the service grants apply on the pull.

```bash
git pull   # on the primary checkout: rebuilds orion-sql-writer, orion-cortex-exec, orion-recall, orion-durable-runs
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql
```

## Risks / concerns

- Severity: low
- Concern: `test_introspect_spark_uses_quick_route` in `orion-cortex-exec` fails, on main as well. It is not in CI and not from this change.
- Mitigation: left alone here.
- Severity: medium
- Concern: one false mark cannot be voided by itself. By hand, 10 of 102 marks in the trial were wrong.
- Mitigation: marks steer nothing. Recall refuses the steering switch until a single mark can be voided.
- Severity: medium
- Concern: the week-2 hand read needs a person who did not build the reader.
- Mitigation: Juniper says who. Until it is done there is no "go".
- Severity: low
- Concern: the live settings are outside git.
- Mitigation: the values are in this report, and the files as they were before are in `~/.orion/env-backups/` on athena.
- Severity: medium
- Concern: chat may rarely use an old memory, so 8 weeks may bring under 100 marks on them.
- Mitigation: then nothing steers, and the report says so. The design set that rule before the build.
- Severity: low
- Concern: the last 28 days are read on the first days, up to 60 calls a day on gpu1.
- Mitigation: never while a turn runs. `LIVING_MEMORY_READINGS_ENABLED=false` stops it.
- Severity: low
- Concern: `feat/body-roam-mind` adds to the same place in `orion-sql-writer/app/worker.py` and the same line of its `.env_example`.
- Mitigation: whoever merges second keeps both.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
