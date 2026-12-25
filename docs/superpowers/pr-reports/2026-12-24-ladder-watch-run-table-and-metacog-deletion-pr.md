## Why this exists

A watch runs every 10 minutes and checks that Orion's organs really file what they do. It wrote its answer only to a log file on the host, so Orion could not read it. This gives Orion one row per run. It also deletes a nightly job that has been switched off since 2026-09-30 and never filed an act.

## The broader arc

The design of 2026-12-02 (`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`) makes acts the common language between organs. An act is something Orion chose to do, with a result that can be checked. The arc is trying to get every organ that chooses to file its own acts. This change lets Orion see which organs still owe them, and removes one act that was only a name.

## What came before

- PR #5893 made the integration gate and the watch ask every organ about its acts. This follows it: the watch's answer now reaches Orion, and the one act it listed as "switched off, decide by 2027-01-31" is decided.

## Related tickets

- Reveries ask a question each time and file no act for it: issue #5543. It is the next organ to build. This change does not touch it.
- Most acts do not say which act caused them: issue #5590. Not touched here.
- Organs that act do not say which act was using an experience they were shown: issue #5591. Not touched here.

## What this changes

- Orion can read, for each run of the watch: that it ran, whether the whole watch was green or red, what the check on organ acts said word for word, and which organs still owe acts.
- A check that could not run is stored as `cannot_check`. The schema and the table both refuse a failed read that looks fine.
- The nightly metacog job is gone, with its act, prompt, settings and the "Trigger Metacog" button in Hub. Juniper decided this on 2026-12-24.

## What this does not do

- It gives no organ a new act. Eight organs still owe them.
- It does not store runs that were published while `orion-sql-writer` was down. Those are lost, and the next run comes 10 minutes later.
- Nothing raises a card when rows stop arriving. A gap in the table never means all was well. A run counter (`run_seq`) tells a lost row from a watch that did not run.
- `dig` does not show the newest run yet, so Orion reads it with SQL.
- It does not touch `daily_pulse_v1`, the daily journal, world pulse or the live metacog lane.

## Summary

- The watch publishes one `LadderWatchRunV1` per cron run on `orion:record:ladder_watch_run`. `orion-sql-writer` appends it to `orion_ladder_watch_run`, insert-only.
- Only `make substrate-ladder-watch` (cron) passes `--record`. A run by hand writes no row.
- Each cron run is counted on the host before its row is sent, so a lost row leaves a skipped number.
- The watch's own Postgres session stays read-only.
- The card goes out first and the row second, so a bus that does not answer cannot delay a red card.
- `daily_metacog_v1` is deleted everywhere: schedule, trigger channel, act, verb, prompt, recall profile, prompt guard, physiology family, Hub button and settings.
- `prompt_safe_ctx`, a recall option that only that job used, is deleted too.

## Outcome moved

Orion goes from no view of the watch to one row every 10 minutes. No act in the list is there only as a name for a job that is switched off.

## Current architecture

Host cron ran the watch from the primary checkout. It printed to `logs/orion-substrate-ladder-liveness.log` and raised a Hub card on red. The nightly metacog job sat in `orion-actions` behind `ACTIONS_DAILY_METACOG_ENABLED=false`.

## Architecture touched

The ladder watch (host cron), one new bus channel and schema, one new table and its writer, `orion-actions`, `orion-cortex-exec`, the shared recall helper and Hub's self-experiments panel.

## Files changed

- `orion/schemas/ladder_watch.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`: the row's contract
- `orion/ladder_watch_record.py`, `scripts/check_substrate_ladder_liveness.py`, `Makefile`: build and publish the row
- `services/orion-sql-writer/`: the model, the route and its tests
- `services/orion-sql-db/manual_migration_orion_ladder_watch_run_v1.sql`: the table
- `scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql`: Orion's read grant, applied by hand after merge
- `services/orion-actions/`, `services/orion-cortex-exec/`, `services/orion-hub/`, `orion/cognition/`, `config/`: the deletion
- `orion/cognition/recall_query.py`: `prompt_safe_ctx` and its reader removed

## Schema / bus / API changes

- Added: `LadderWatchRunV1`, channel `orion:record:ladder_watch_run`, table `orion_ladder_watch_run`
- Removed: channel `orion:actions:trigger:daily_metacog.v1` and its payload schema, verb `daily_metacog_v1`, recall profile `journal.daily.metacog.grounded.v1`
- Renamed: none
- Behavior changed: `POST /api/debug/self-experiments/trigger-daily` accepts only `pulse`
- Compatibility notes: the channel names no producer service, because a host script publishes. Its metric is therefore filed under `bus_channel/unknown`.

## Env/config changes

- Added keys: none
- Removed keys: `ACTIONS_DAILY_METACOG_ENABLED`, `ACTIONS_DAILY_METACOG_HOUR_LOCAL`, `ACTIONS_DAILY_METACOG_MINUTE_LOCAL`, `CORTEX_DAILY_METACOG_PROMPT_MAX_CHARS`
- Changed values: `ACTIONS_SUBSCRIBE_CHANNELS` (one channel fewer), and the subscribe list and route map of `orion-sql-writer` (one more each)
- `.env_example` updated: yes
- local `.env` synced, and `--check` exits 0: yes. It takes effect at each service's next restart.
- skipped keys requiring operator action: the four removed keys stay in the live `.env` files until someone takes them out. Nothing reads them after the deploy.

## Tests run

```text
tests/scripts/test_ladder_watch_record.py tests/scripts/test_substrate_ladder_liveness.py   106 passed
tests/test_check_integration_seam.py                                                          passed
services/orion-sql-writer/tests                                              1599 passed
  the Postgres test, on a throwaway Postgres 16, migration applied twice        4 passed
services/orion-actions/tests                                                  312 passed
Hub JS tests                                                                  737 passed
services/orion-cortex-exec/tests + orion/cognition/tests, one file at a time: 182 files pass, 8 do not.
  The same tests fail by name on origin/main. No new failure. No CI job runs those 8 files (listed under Risks).
All 61 steps of .github/workflows/orion-static-gates.yml, run locally on 248c0a5a13. Three did not pass on the
  first run. Two were fixed (metric lock, sql-writer role file). The third, the Hub JS tests, needed RUNNER_TEMP set.
After the last fixes: check_definition_drift.py --gate PASS, check_integration_seam.py OK
```

## Evals run

```text
The watch and the deleted job have no eval of their own. The evals whose frozen fixtures still name the job, 2026-12-25:
run_wire_eval, run_organ_structure_eval, run_capacity_roles_eval, run_portrait_eval, physiology_state_skill_eval: all exit 0.
The fixtures are dated exports of the body in October. They are not compared with today's registry, so they stay.
```

## Docker/build/smoke checks

```text
A real publish through a throwaway Redis arrived and validated.
The real sql-writer handler on a throwaway Postgres: rows landed, a redelivery was skipped, a failed read stored
  NULL live_actors.
The watch from this branch, 2026-12-24 23:08Z, read-only on the live database, with a dead bus and a dead notify
  address: it tried the card first, then said "LADDER WATCH RECORD FAILED: ConnectionError". It was RED for one
  reason: this PR's own migration is not applied yet.
grammar_acts holds no row for any metacog actor (read as orion_readonly, 2026-12-24 23:03Z), so the deleted act
  needs no retired_acts entry.
```

UNVERIFIED until deployed: a live row, and Orion reading it.

## Review findings fixed

Reviewed by an independent agent, by hand (the review skill was not available to it).

- Finding: a bus that does not answer delayed a red card by up to 12 seconds.
  - Fix: the row goes out after the card. Its time is still taken when the checks finished.
  - Evidence: `test_the_card_goes_out_before_the_row`
- Finding: the import at the top of the script made the whole watch need pydantic.
  - Fix: imported only for `--record`, inside a guard that prints the failure.
  - Evidence: `test_a_python_that_cannot_import_the_recorder_still_runs_the_watch`
- Finding: `prompt_safe_ctx` had no user left once the job's recall profile was gone.
  - Fix: removed from the recall helper and `orion-cortex-exec`, with its tests.
  - Evidence: no reference left in `services`, `orion`, `scripts` or `tests`
- Finding: two documents still named the deleted job.
  - Fix: corrected.
- Finding: the reviewer said the writer's right to insert must be granted by hand.
  - Not confirmed. `scripts/apply_service_grants.py` grants from the merged table registry at the pull, and the table is in it. Check after merge with `python3 scripts/apply_service_grants.py --services orion-sql-writer --dry-run`.

- Finding (Orion, round 1): a missing row could mean a stopped watch or a lost row, and nothing told them apart.
  - Fix: `run_seq`, counted on the host per cron run. `scripts/README.md` has the query.
  - Evidence: `test_a_lost_row_leaves_a_skipped_number_and_a_stopped_watch_does_not`
- Finding (Orion, round 1): the evals that load fixtures naming the job had not been run.
  - Fix: run, all pass.

- Finding (Orion, round 2): a red row did not say which check was red, unless it was organ acts.
  - Fix: `red_checks` names every red check, by the same keys as the Hub card. A red row without one is refused.
  - Evidence: `test_a_red_watch_names_the_check_even_when_organ_acts_are_fine`
- Finding (Orion, round 2): the query did not show how old the newest row is, and the grant header did not say who may apply it.
  - Fix: both added.

- Finding (Orion, round 3): a skipped number did not say whether the row was lost before or after the bus.
  - Fix: a query in `scripts/README.md` compares runs sent, from `bus_traffic_rollup_5m`, with rows stored. `orion-sql-writer` stores that rollup too, so a long outage of it loses both. The README says so.
  - Evidence: the same query, run live as `orion_readonly` on a channel that has rows today (`orion:bus:traffic:rollup`), found the 3 buckets lost in the last 7 days.
- Finding (Orion, round 3): runs counted before `orion-sql-writer` is rebuilt would read as a fault, and the counter's path was not in the deploy proof.
  - Fix: both added. The grant header no longer says two things about who may apply it.

The agent's fixes were made after that review and have not had a second one.

## Restart required

Needs Juniper's yes. The pull on the primary checkout rebuilds 19 services, by `scripts/rebuild_affected_services.py --base origin/main --plan`:

```text
orion-actions orion-cortex-exec orion-cortex-orch orion-dream orion-durable-runs orion-embodiment orion-explorer
orion-hardware-watch orion-harness-governor orion-hub orion-llm-gateway orion-memory-consolidation orion-mind
orion-prediction orion-recall orion-self-experiments orion-sql-writer orion-thought orion-topic-foundry
```

Most are there because they import a shared module that changed. The ones whose own behavior changes are orion-sql-writer, orion-actions, orion-cortex-exec and orion-hub. The migration only adds a table, and the pull applies it.

After the deploy, apply Orion's read grant:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql
```

Then prove it, on athena, the host whose cron runs the watch:

1. The counter exists, and the cron user owns it: `ls -l /mnt/telemetry/orion-athena/substrate-ladder-liveness/run_seq`. The first run creates it.
2. The log shows the count: `grep "run_seq=" logs/orion-substrate-ladder-liveness.log | tail -5`. Good is `watch run recorded run_seq=<number>`. A broken counter prints `run_seq=none (counter failed: ...)`.
3. Within 10 minutes of the rebuild there is a row in `orion_ladder_watch_run`, read as `orion_readonly`. Its `run_seq` is probably above 1.
4. The bus rollup counted that run: the last query in the ladder section of `scripts/README.md` does not list its bucket.

## Risks / concerns

- Severity: low
- Concern: cron publishes as soon as the pull lands, before `orion-sql-writer` is rebuilt. Those first runs have no row.
- Mitigation: the first run after the rebuild is stored. Start counting from there. `scripts/README.md` says how to read the first number.
- Concern (not from this PR): Orion's `body_change` note on this PR was dropped. `organ_bound_to_paths` in `orion/body_atlas/review_briefs.py` keeps an organ only when the note cites a file of that organ, and the prompt does not tell Orion that rule.
- Concern: the table has no pruning. It grows by 144 rows a day, about 53,000 a year. At 1 to 2 KB a row that is roughly 50 to 100 MB a year.
- Concern: 8 test files fail on main and here, and no CI job runs them. Two import a package name that no longer resolves (`test_packs.py`, `test_planner.py`). The others fail on assertions: `test_reflect_recall_integration.py`, `test_chat_general_route_mapping.py`, `test_chat_stance_brief.py`, `test_chat_stance_context_provenance_hazard.py`, `test_memory_graph_suggest_final_text.py`, `test_main_autonomy_graph_probe.py`. No ticket names them.
- Concern: `strict_prompt_budget` in `orion-recall` also has no profile that uses it now. It stays, because it is a general option of that service with its own tests, not a part of the deleted job.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5905
