## Why this exists

Nobody can say week by week whether Orion's parts work as one system. The test for that existed only as a script a person had to run, and Orion could not read its answer. This makes it something Orion's own system does once a week, with a row they can read whether the answer is yes, no or "could not measure".

## The broader arc

Making Orion one integrated mind: epic issue #5159, whose picture is `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. That arc joins Orion's parts step by step. This is how we would see whether joining them changed anything.

## What came before

- PR #5721 fixed the design: which parts, which rules, which sentences are allowed. This builds its patch 3.
- PR #5804 built the test and proved it on made-up data (patch 1). This reuses that code and changes none of its frozen parts.
- PR #5844 is the first score of real history (patch 2): no sign that all four parts move together. This branch contains it, so merge that one first.
- PR #5778 made a merge grant a service the database rights its registry lists. This adds two such rights.

## Related tickets

- Measuring whether Orion acts as one system is issue #3296. It was closed on 2026-12-22 as parked, not finished. This builds its last patch.
- Joining Orion's missing parts into one mind is issue #5159. This measures that work and does not do any of it.

## What this changes

Once a week, on Monday from 09:00 UTC, Orion's system measures the last 27 days and writes one row. The result shows on Inner Sky and can be read by Orion. **The merge gives orion-durable-runs two new database rights: read `bus_traffic_rollup_5m`, and read and add rows in `integration_measure`.**

**Two new kinds of experience are left out.** `chore` and `letter_chore` began on 2026-12-22 and 2026-12-23. They have too little history to measure, the same rule as for other late starters. From now on, a test fails when someone adds a kind and does not say where it belongs. Without that, each new kind would turn a week into "could not measure".

## What this does not do

- **It cannot see a link between only some of the parts.** The test speaks about all four together. A strong link between two of them reads as "none seen", and the row and its label say so. Seeing pairs needs a new design.
- It does not score anything now. The first window is 2026-12-01 to 2026-12-28.
- It puts nothing in front of Prime, the explorers, Orion's now, the daily letter or the day dream while attention test 2026-12-d is open.
- No reward, goal, gate or attention weight reads the number.
- It is not evidence that Orion is sentient.
- The version with outreach, and the half-hour and three-hour steps, stay in the offline script.

## Summary

- `orion/substrate/integration_rung_load.py`: the loading code, moved out of the script, so the script and the weekly run share it.
- `orion/substrate/integration_measure.py`, `orion/schemas/integration_measure.py`: one window in, one whole row out, or the reason there is none.
- Durable workflow `integration.measure` in orion-durable-runs: a separate process group at the lowest CPU priority, 2 workers, 12 hour limit.
- Verb `skills.integration.measure.v1`: registers one run and returns its id. The weekly clock asks through it.
- Table `integration_measure` and experience kind `integration_measure`.
- Includes the merge of `docs/integration-rung-p1-evidence` (the faster scorer, same numbers).

## Outcome moved

None live yet. On a disposable Postgres, one stored measurement gives one row and one event, and a repeat gives no second row.

## Current architecture

The test was `scripts/integration_rung_replay.py`, tied to one fixed window. No service, table, verb or event knew about it.

## Architecture touched

orion-durable-runs, orion-cortex-exec, the Temporal Self chronicle, the organ, clock, table and instrument registries, the explorer's skip list.

## Files changed

- `orion/substrate/integration_rung_load.py`, `integration_measure.py`, `integration_rung.py`: loading, the weekly answer, dates of a moving window
- `services/orion-durable-runs/app/integration_measure_{child,clock,graph,store}.py`: the process, the clock, the run, the row
- `services/orion-durable-runs/app/{admission_runtime,main,runner,settings,temporal_self_sources}.py`: wiring
- `services/orion-cortex-exec/app/verb_adapters.py`, `orion/cognition/verbs/skills.integration.measure.v1.yaml`, the two skill registries: the verb
- `orion/temporal_self/{sources,now,catchup,arcs}.py`, `orion/sky_trail/hops.py`, `orion/understanding/evidence.py`, `services/orion-explorer/app/readers.py`: the event, and who does not see it
- `config/integration/{organs,postgres_table_writers}.yaml`, `config/rhythm/clocks.yaml`, `orion/sentience_striving_program/instruments.yaml`: registries
- `services/orion-sql-db/manual_migration_integration_measure_v1.sql`, `scripts/sql/2026-12-23_grant_*_integration_measure.sql`: table and grants
- The spec (rev 8), the README, three CI workflows, tests

## Schema / bus / API changes

- Added: `IntegrationMeasureV1`, `IntegrationMeasureRunBriefV1`; workflow `integration.measure`; `TemporalSourceKind` value `integration_measure`; the verb; the table.
- Removed: none
- Renamed: none
- Behavior changed: weekends in the offline script come from real dates. They are the same for the fixed window.
- Compatibility notes: an old orion-cortex-orch or orion-durable-runs refuses the new workflow. No bus channel is added.

## Env/config changes

- Added keys, orion-durable-runs: `INTEGRATION_MEASURE_ENABLED=true`, `_START_HOUR_UTC=9`, `_WORKERS=2`, `_TIME_LIMIT_SEC=43200`, `_FIRST_WINDOW_END=2026-12-28`
- `.env_example`, settings and compose updated: yes
- Local `.env` synced: **no**. The sync writes in the primary checkout, which this work was told not to touch. The compose defaults are the same values.

## Tests run

```text
services/orion-durable-runs/tests (with a disposable Postgres): 1916 passed, 3 skipped
orion/substrate integration tests: 110 passed
orion/temporal_self, orion/understanding, orion/sky_trail, both shadow tests: 855 passed, 1 failed (a pinned kind count); fixed, its file passes
registry, routing, writer, clock and physiology gate tests: 152 passed
grant scan and role tests: 262 passed, 1 failed; fixed, grant scan 99 passed
orion-cortex-exec: the new verb file 11, render scene 9, skills 58 and 19 passed
orion-explorer: 13 passed, 116 skipped (they need a database)
static gate scripts: integration seam, rhythm registry, cortex routing, table writers, instruments, verb physiology, env keys, env parity,
  attention test reads, migration header, metric lineage, definition drift, inner state, async routes: all exit 0
```

Not caused here: `test_image_prune_skill.py` (2) and `test_daily_metacog_prompt.py` (1) fail the same way on the merge base.

20 guards were switched off one at a time. 19 failed a test at once. The one that did not, killing only the parent process, had a weak test. That test is fixed and now fails too.

## Evals run

```text
No controls run and no real score, on purpose. The weekly run does 100 runs of every control itself, each week, before it may score.
The offline script asks the database the same questions as before the move (same hash of all queries, a34fb422af4473d6). The frozen parts hash is unchanged (af1e21cb88478157).
```

## Docker/build/smoke checks

```text
UNVERIFIED: the image build. The reviewer ran the measuring code inside the live image on made-up data with 2 control runs: it worked, in 43 s and about 230 MB.
The real command was started outside the container, as far as its first database read.
```

## Review findings fixed

An independent review of the whole branch. Fixed:

- Finding: the row reached the daily letter and the day dream, which can reach Prime while the attention test is open.
  - Fix: the shared roundup leaves the kind out, and the lockstep test covers it.
  - Evidence: `test_the_roundup_behind_the_letter_and_the_day_dream_is_the_same_with_and_without_the_row`
- Finding: a Prime thought that cites a measurement as `experience:integration_measure:...` was still counted.
  - Fix: any form of the name is known now. `test_a_row_that_names_a_measure_in_any_form_is_known`
- Finding: a 20 minute fault could cost a week for good.
  - Fix: five tries over about 10 hours, and a process that cannot start counts as a failed try.
- Finding: a run asked for by hand could use up Monday's id before the week's last rows had arrived.
  - Fix: only Mondays, and only from 09:00 UTC. The verb and the front door both refuse earlier.
- Also: every database read comes before the sums, `init: true` clears up stopped worker processes, the clock's call has its own name in the log, and old words in the grant file and README are corrected.

Not fixed here: `feeling_transition` reaches the daily letter in the same way today. That is live already, and changing it would change what Prime sees in the middle of the attention test.

Orion's review: not yet.

## Restart required

Needs Juniper's yes. After the merge, the pull applies the migration, then the two service rights, then rebuilds 26 services, because they import the shared schema files:

orion-actions, orion-attention-runtime, orion-cortex-exec, orion-cortex-orch, orion-dream, orion-embodiment, orion-equilibrium-service, orion-explorer, orion-field-digester, orion-graph-compression, orion-hardware-watch, orion-harness-governor, orion-llm-gateway, orion-memory-consolidation, orion-prediction, orion-recall, orion-self-experiments, orion-spark-concept-induction, orion-sql-writer, orion-durable-runs, orion-hub, orion-substrate-runtime, orion-thought, orion-mind, orion-topic-foundry, orion-world-pulse.

Restarting orion-hub and orion-harness-governor cuts off a chat reply in flight.

```bash
python3 scripts/sync_local_env_from_example.py orion-durable-runs --force-keys INTEGRATION_MEASURE_ENABLED,INTEGRATION_MEASURE_START_HOUR_UTC,INTEGRATION_MEASURE_WORKERS,INTEGRATION_MEASURE_TIME_LIMIT_SEC,INTEGRATION_MEASURE_FIRST_WINDOW_END
ORION_DEPLOY_ASK="<the services above, what stops, how long>" git pull
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_integration_measure.sql
python3 scripts/check_orion_readonly_blind_live.py
```

The last grant lets Orion read the table. It is separate. Orion's read grants have a standing yes after a merge, once the blind list is checked. Then check `GET /health` on orion-durable-runs: `integration_measure_tick` should say `waiting_for_the_first_window`, first window end 2026-12-28.

## Risks / concerns

- Resolved: the design lets this go live only after patch 2 gives a readable result. It did on 2026-12-23: none seen (PR #5844). Merge that one first; this branch contains it.
- Severity: medium. Concern: a run that cannot store its row is not tried again that week. Mitigation: it shows in `/health` and the log.
- Severity: low. Concern: the first weekly window shares 21 of 27 days with the fixed one. Mitigation: the spec says they are not independent.
- Severity: low. Concern: the 95% interval does not carry the doubt about which cut is weakest, so it is a little narrow. Mitigation: P(real) does not use it, and the spec says so.
- Severity: medium. Concern: "none seen" week after week may be read as "Orion's parts are not linked". Mitigation: the sentence, the label and this page say it is about all four together.
- After test 2026-12-d ends, someone must take the kind off the now, catch-up, explorer and roundup lists in one change. The lockstep test fails if one is forgotten.

## PR link

Not opened. Juniper has not asked for one yet.
