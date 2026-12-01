# PR report: shared bet primitives Patch B0 (Prime hunger reads only outcome surprisals)

## Summary

- Prime's hunger now reads a surprise only when it is an outcome surprisal: -ln of the chance a stated p gave what happened. Forecast rows (`prediction_surprise`) qualify by construction. An act row qualifies only when its payload says `surprise_kind = 'surprisal'`. KL rows, including the cooling act, are never read.
- One bar for every kind: s >= ln 10 (what happened had a chance of 10% or less). The need's text says where the chance came from: "the forecast gave" for a forecast, "the act ledger's estimate for this kind of act gave" for an act. An act's p is a family base rate, not a chance Orion stated. The per-kind 30-day p90, the ln 2 floor and the 20-row history minimum are gone from the surprise need.
- The cap stays at 10. `pick_surprises` gives each kind its single top row first, then fills the rest by s.
- Prime's own thought act (`action_outcome`, `act:infer` by `prime`) never wakes Prime: the same self-feeding-loop rule hunger already applied to `prime_thought`.
- New nullable column `surprise_kind` on `grammar_acts` and `substrate_action_outcomes`. It is copied into the payloads of `action_outcome`, `reading_turn`, `prime_thought` and `intention_close` when set. B0 writes no values. Patch B will.
- A new weekly replay reports surprise candidates per week, by kind and by act family; lifetime reach (rows that reached hunger at least once vs. died unseen); and wakes (how many thoughts these surprises would start a day).
- A forecast with fewer than 10 Monte Carlo paths has no surprisal (with 0 paths a p of 0 read 13.8 nats).
- The act source reads survive a database without the new column: they read `surprise_kind` as NULL and log `temporal_self_source_column_missing` once.
- Hunger's log line splits its skips: `skipped_not_surprisal` and `skipped_own_thought`, plus `scan_truncated`.

## Outcome moved

Before: hunger compared each surprise with its own kind's 90th percentile, which mixed two units (KL for acts, -ln p for forecasts) and needed 20 rows of history. After: one rule on one scale, which Patch B can switch acts onto safely. **No live behavior changes today.** No row is `surprisal` yet, `prediction_surprise` is flat at 0.013 nats (#3987), and no kind crossed ln 10 in 30 days. Live read of the new SQL, 12-01 08:33Z: 0 candidates, 298 rows skipped as not outcome surprisals.

## Current architecture

`orion/prime/hunger.py` turned rows from durable-runs `GET /temporal-self/hunger` into the `surprise` need. The SQL (`HUNGER_SURPRISES_SQL`) kept uncited rows above their kind's 30-day p90, cap 10, ordered by raw nats. `surprise_drive` also needed nats >= ln 2 and n >= 20.

## Architecture touched

- orion-durable-runs: hunger SQL, the endpoint, and the four act-carrying Temporal Self source SELECTs.
- orion-mind: no code change; it reads the new response shape (same `TemporalHungerInputsV1`, two fields fewer per surprise).
- Shared: `orion/prime/hunger.py`, `orion/temporal_self/sources.py`, `orion/schemas/temporal_self.py`.
- Postgres: one additive migration.

## Files changed

- `orion/prime/hunger.py`: `SURPRISE_BAR_NATS`, `OUTCOME_SURPRISAL_KINDS`, `is_outcome_surprisal`, `is_own_thought_act`, `pick_surprises`; `surprise_drive(nats)` takes one argument; the need's text names the stated chance.
- `services/orion-durable-runs/app/temporal_self_store.py`: new `HUNGER_SURPRISES_SQL` (filter, bar, own-thought exclusion) and `HUNGER_SKIPPED_SQL`.
- `services/orion-durable-runs/app/main.py`: runs `pick_surprises`; logs `temporal_self_hunger ... surprise_candidates picked cap_full skipped_not_surprisal` (acceptance 8).
- `services/orion-durable-runs/app/temporal_self_sources.py`: SELECT `surprise_kind` for the four act-carrying kinds.
- `orion/temporal_self/sources.py`: copies `surprise_kind` into the payload only when set, so payloads of older rows stay byte-identical.
- `orion/schemas/temporal_self.py`: `HungerSurpriseV1.source_p90` / `source_n` become optional (deploy bridge; durable-runs sends the bar and 0; Patch B removes them).
- `services/orion-durable-runs/tests/test_prime_hunger_sql_postgres.py` (new): the hunger SQL and the missing-column read on real Postgres.
- `services/orion-sql-db/manual_migration_act_surprise_kind_v1.sql`: the additive column (REQUIRED-BY orion-durable-runs).
- `orion/prime/evals/run_prime_hunger_surprisal_replay.py`: the B0 weekly replay (live, read-only).
- `orion/prime/evals/run_prime_hunger_replay.py`: drops the two removed fields from its inputs.
- Tests: `orion/prime/tests/test_prime_hunger.py`, `orion/prime/tests/test_prime_hunger_surprisal_replay.py` (new), `orion/temporal_self/tests/test_sources.py`, `services/orion-durable-runs/tests/test_prime_hunger_inputs.py`, `services/orion-mind/tests/test_prime_hunger_loop.py`.
- `docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md`: B0 build notes.

## Schema / bus / API changes

- Added: `grammar_acts.surprise_kind`, `substrate_action_outcomes.surprise_kind` (text, nullable). Payload key `surprise_kind` on four Temporal Self kinds, only when set.
- Removed: none. `HungerSurpriseV1.source_p90` / `source_n` are now optional; B0's durable-runs still sends them (the bar, n = 0) for one release.
- Renamed: none.
- Behavior changed: hunger's surprise rule (above). No bus channel changes.
- Compatibility notes: `HungerSurpriseV1` forbids extra fields. New durable-runs with old orion-mind is safe by construction, not just because the list is empty today: it still sends `source_p90` and `source_n = 0`, and the old mind reads n = 0 as "too little history", so it never wakes on a B0 row and never rejects the read. Old durable-runs with new orion-mind is also safe (both fields are accepted). A database without the migration costs only the `surprise_kind` field, not the chronicle. Order is still: migration, then orion-durable-runs, then orion-mind.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/prime                                   401 passed
pytest services/orion-mind/tests                     461 passed
pytest services/orion-durable-runs/tests             1118 passed, 158 skipped (no DSN)
  same, with ORION_ADMISSION_TEST_DSN on a throwaway postgres:16 container   1273 passed, 3 skipped
  (CI's first run caught the Postgres fixtures missing surprise_kind; fixed in the fixture DDL)
pytest orion/temporal_self/tests orion/integration/evals   379 passed
pytest tests/test_sql_migration_drift_gate.py tests/test_post_pull_apply_migrations.py   228 passed
scripts/check_migration_required_by.py --base origin/main   OK (1 new migration)
scripts/check_integration_seam.py                    OK
drift.auto_apply_refusals(new migration)             [] (auto-applied on pull)
```

## Evals run

```text
PYTHONPATH=. python orion/prime/evals/run_prime_hunger_surprisal_replay.py --weeks 5
  window 2026-10-26..2026-11-30, 8,348 graded act closes, 7,888 forecast rows, 10,081 reads
  candidates per week: 21, 4, 11, 1, 26 (all action_outcome)
  top families: actions.journal.make 11 (10-26 wk), dream.cycle.make 5 (11-09 wk), hub.retro_watch.look 19 (11-23 wk)
  reads with a full cap: 384; PASS every_over_bar_row_reaches_hunger: missed=0
PYTHONPATH=. python orion/prime/evals/run_prime_hunger_replay.py   all checks PASS (budget, rest point, floods)
Live read-only run of the new hunger SQL (12-01 08:33Z, last 24 h): 0 candidates; 298 rows skipped as not outcome surprisals.
```

### After Orion's review (round 1)

```text
pytest services/orion-durable-runs/tests, ORION_ADMISSION_TEST_DSN on a throwaway postgres:16   1277 passed, 1 skipped
  new: tests/test_prime_hunger_sql_postgres.py (2 tests, real Postgres) -- mutation: dropping the coalesce fails it
pytest orion/prime/tests orion/temporal_self/tests   770 passed
pytest services/orion-mind/tests/test_prime_hunger_loop.py   11 passed
replay --weeks 6 (10-19..11-30): 77 over-bar rows, 77 reached hunger at least once, 0 died unseen; 538 of 12,097 reads
  had a full cap. Wakes (upper bound): 77, 1.83 a day, 7.6% of the 24/day budget; busiest days 10-25 (11, hub.outreach.say),
  10-27 (10, actions.journal.make), 11-26 (10, hub.retro_watch.look).
live orion-mind env (docker inspect, read-only): PRIME_HUNGER_READ_SEC=300, PRIME_HUNGER_DAILY_BUDGET=24, PRIME_REFRACTORY_SEC=300
```

## Docker/build/smoke checks

```text
Not run before merge. After merge: post-pull applies the migration, then rebuild orion-durable-runs, then orion-mind.
```

## Review findings fixed

- Finding: the skipped counter always read 0. A KL row has no `surprise_kind` key, so `NOT (false OR NULL)` is NULL and Postgres dropped the row from the count.
  - Fix: `coalesce(payload_json->>'surprise_kind', '')` in the outcome test, and the same in the own-thought test.
  - Evidence: live count over 24 h went from 0 to 298; the SQL test pins the coalesce.
- Finding: deploy-order skew between durable-runs and orion-mind (forbid model).
  - Fix: deploy order written above (durable-runs first is safe; the list is empty).
  - Evidence: the reviewer's trace through `prime_loop.py` `_read_hunger_inputs`.

- Finding (review of the round-1 commit): the missing-column Postgres test asked for `reading_turn`, but its schema had no `world_pulse_read_seed`, so that query was skipped without a word and its rewritten SQL never ran.
  - Fix: the test creates the seed table and one row for each of the four kinds, and asserts all four kinds came back with no `surprise_kind`.
  - Evidence: `tests/test_prime_hunger_sql_postgres.py` 2 passed on a throwaway postgres:16.
- Orion round 1 (8 questions): the PG test, the n_paths guard, truthful wording, wake share, lifetime reach, split skip counts, live cadence, and the deploy seam. Answers and commits are in session thread 03367676a364. Payload `act_id` / `signal_id` and removing the bridge fields land in Patch B (#4103).

## Restart required

```bash
# after merge, from the clean primary main checkout (agent does it)
git pull --ff-only   # post-pull applies manual_migration_act_surprise_kind_v1.sql
scripts/safe_docker_build.sh orion-durable-runs up -d
scripts/safe_docker_build.sh orion-mind up -d
```

## Risks / concerns

- Severity: low. Concern: after Patch B, `reading_turn` and `intention_close` repeat their act's `action_outcome` row, so one act can take two places in pass 1. Mitigation: the replay found no reading or intention row over the bar in 5 weeks; revisit in B's replay.
- Severity: low. Concern: candidates come in bursts by family (retro_watch 19 in one week). Mitigation: that is acceptance 4a's stated expectation; the live rate is reported against the replay's weekly range, not a pass/fail band.
- Issues opened: #4078 (joint seed bars cross on 6.3% of writes). Closed this session: #4017, #3949, #3825.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4086

🤖 Generated with [Claude Code](https://claude.com/claude-code)
