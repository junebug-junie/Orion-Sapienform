## Why this exists

The daily clock census was skipping 18 of 46 clocks. Their source was the word UNVERIFIED, so the measure pass wrote skip_reason unverified_source and said nothing about those loops. On 2026-12-09 that was 28 measured and 18 skipped.

## The broader arc

This is Layer A1 of the mind-rhythm design: one registry of Orion's clocks, then a daily measure of how often each one actually fires. The design is `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`, opened as PR #4204. The registry and the daily census shipped in PR #4484. This patch finishes the source list that census reads.

## What came before

PR #4204 wrote the six-band census and named loops whose table was not recorded. PR #4484 put every census loop in `config/rhythm/clocks.yaml` and stored one measure row per clock per day; clocks with no confirmed table were left as UNVERIFIED. PR #4528 granted Orion's read-only role SELECT on the tables that were already confirmed, and collapsed ticks in the measure pass. PR #4859 turned the census experience on and, in review, asked why 18 clocks were still skipped. This patch answers that question.

## Related tickets

The census skips a clock whose table or time column is the word UNVERIFIED, and 18 clocks were still marked that way. issue #4874.

Orion could see the measure number but not the source rows behind it, so the read-only role was granted SELECT on the confirmed source tables. issue #4504.

Each experience-event clock must name the column that groups rows from one tick. issue #4501.

The census writes one experience into the now only when its own flag is on. issue #4564.

The mind-rhythm design asked for one clock registry before any higher layer. PR #4204.

## What this changes

After the next census on a build that contains this registry, six more clocks can be measured: the field-digester receipt poll, the office publish, a situation change, the morning world pulse, the day close, and a reminiscence run. The other twelve stay skipped, and each note now says what was checked and why there is no row to time. Orion can SELECT those six tables only after the grant file is applied by hand. That apply was not run.

## What this does not do

It does not measure a loop that writes no timestamped row. It does not change the measure pass, invent a period, or add a new skip type. It does not rebuild orion-durable-runs, so the running census is unchanged until that rebuild. It does not run the read grant. It does not prove the next census on the live service. That path is UNVERIFIED.

## Summary

Fixes #4874.

- Six clocks now name the table and time column their loop writes.
- Twelve clocks stay unmeasured. Each note says what was checked. The source stays the existing UNVERIFIED mark, which is how the loader and the measure pass already skip a clock.
- The read grant file lists five new tables. It was not applied. `durable_admission_runs` stays on the column grant from issue #4914, which already includes `created_at` and does not include `request`.
- The world-pulse clock now points at ACTIONS_WORLD_PULSE_HOUR_LOCAL (06:00 Denver). The old label named a different job, daily_pulse_v1, which does not write this table. The period stays one day.
- A test pins the six sources and the twelve checked skips.

## Outcome moved

A census that loads this registry no longer skips a clock for a vague UNVERIFIED. The six loops that write a timestamped row can be measured. The twelve that do not still skip, and the note names the real fact. The live census on 2026-12-09 is not re-run here.

## Current architecture

`config/rhythm/clocks.yaml` lists 46 clocks. The daily pass in orion-durable-runs measures a clock only when both source.table and source.time_column are not the word UNVERIFIED. On 2026-12-09 that skipped 18 clocks. The loader already requires the word UNVERIFIED in the note when the source is that sentinel. There is no other skip field.

## Architecture touched

- `config/rhythm/clocks.yaml` — sources and notes only.
- `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql` — five more whole-table GRANT SELECT lines. `durable_admission_runs` is not among them. Not applied.
- `orion/rhythm/tests/test_registry.py` — pins the eighteen outcomes.

No bus channel. No schema change. The measure loop is unchanged.

## Files changed

- `config/rhythm/clocks.yaml`: six real sources, twelve notes that name the check, and the world-pulse configured_from label.
- `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql`: GRANT SELECT for office_env_sample, substrate_durable_run_state, substrate_field_state, temporal_self_day, and world_pulse_run. None of those tables has an arm column. `durable_admission_runs` is omitted so this file cannot reopen `request` or revoke the column grant. temporal_self_event stays revoked.
- `orion/rhythm/tests/test_registry.py`: the six wired clocks and the twelve remaining skips.
- `docs/superpowers/pr-reports/2026-12-11-rhythm-clock-sources-pr.md`: this report.

## Schema / bus / API changes

- Added: nothing.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: the next census that loads this file will measure six clocks it used to skip. Twelve still skip as unverified_source, with a note that says why.
- Compatibility notes: the grant file is idempotent and is not a migration. Applying it later does not grant `durable_admission_runs`. Until it is applied, orion_readonly cannot SELECT the five new tables. The measure pass reads as the postgres writer, so it does not need this grant. `created_at` on `durable_admission_runs` is already allowed by the column grant.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none. `orion-actions.daily_pulse` configured_from changed from the label `const:daily_pulse_v1` to `const:ACTIONS_WORLD_PULSE_HOUR_LOCAL`. configured_sec stays 86400. That label is not a period key.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed. No example key changed.
- skipped keys requiring operator action: none.

## Tests run

```text
POSTGRES_URI=postgresql://localhost/conjourney \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/rhythm/tests/test_registry.py \
  orion/rhythm/tests/test_acceptance_a1.py \
  tests/test_check_rhythm_registry.py \
  services/orion-durable-runs/tests/test_rhythm_measure_loop.py \
  -q --tb=line -p no:cacheprovider --import-mode=importlib
59 passed in 6.04s

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_rhythm_registry.py
check_rhythm_registry: OK (157 period keys, 46 source kinds, 19 kinds on clocks, 159 exemptions)

After the receipt-poll and situation notes were clarified, the registry tests and the checker were run again: 32 passed, check_rhythm_registry OK. The measure SQL did not change, so the measure-loop file was not re-run.
```

The worktree has no `services/orion-durable-runs/.env`. One measure-loop test imports the service settings at import time, so the run set POSTGRES_URI to a local placeholder. It does not connect.

## Evals run

```text
orion/rhythm/tests/test_acceptance_a1.py is the Layer A1 acceptance check. It passed inside the pytest run above.
No separate eval script covers this registry. None was added. The change is which table a clock names, and the registry tests lock that.
```

## Docker/build/smoke checks

```text
Not run as a deploy. This patch does not change a service image, a port, or the measure loop. The running census keeps the old registry until orion-durable-runs is rebuilt from main after merge. That rebuild was not run.

A read-only SELECT of the six measure queries, as the postgres writer, over 2026-11-27 07:00Z to 2026-12-11 07:00Z. Nothing was written.

- receipt_poll: tick_count 115389, median gap 2.056 s, coverage 243970 s
- office publish: tick_count 40234, median gap 30.0 s, coverage 1209580 s
- situation: tick_count 204, median gap 515.9 s, coverage 1170197 s
- world pulse: tick_count 17, median gap 86393 s, coverage 1123331 s
- day close: tick_count 14, median gap 86400 s, coverage 1123200 s
- reminiscence: tick_count 16, median gap 86307 s, coverage 1123456 s
```

## Review findings fixed

- Finding: the day-close note said the row is written at 07:00 UTC. The chronicle sets closed_at to Denver local midnight, which is 07:00 UTC in winter and 06:00 UTC in summer.
  - Fix: the note now says Denver local midnight, and both UTC hours.
  - Evidence: `orion/temporal_self/day.py` `day_window` is the half-open Denver day, and `orion/temporal_self/arcs.py` sets `closed_at=day_end`. Registry tests re-run: 59 passed.
- Finding: a whole-table GRANT on durable_admission_runs would reopen request, which holds prompts, and the undo would strip the column grant from issue #4914.
  - Fix: this grant file no longer names that table. The test requires the column grant in the 2026-12-09 file and refuses a table grant here.
  - Evidence: scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql grants run_id, created_at, control, terminal, updated_at only. Live has_column_privilege on request is false. The file was not applied.
- Finding: the receipt-poll note did not say the table is pruned at 72 hours, or that an idle tick still measures about 2 s when no biometric reading arrived.
  - Fix: the note now says both. The census window stays 14 days. The source stays every field-state row, because this clock is the poll, not a reading.
  - Evidence: `prune_field_state` deletes rows older than `FIELD_STATE_RETENTION_HOURS` (default 72). Live plan for the 14-day query is a sequential scan of the retained table, about 122k rows, because every retained row is inside 14 days. The `generated_at` index exists and is not used for that predicate.
- Finding: the situation note did not say what the census logs when the change gap is slower than the 900 s tick.
  - Fix: the note names `rhythm_band_alarm` above band 2's 1 hour ceiling, and `rhythm_source_mismatch` above ten times 900 s. The row stores the gap and no drift flag.
  - Evidence: `band_verdict` in `orion/rhythm/bands.py`. Band 2's ceiling is 3600 s. `SOURCE_MISMATCH_FACTOR` is 10.
- Finding: the world-pulse note did not say that a dry run writes no row, and it did not say created_at is the insert time.
  - Fix: the note now says a dry run writes no row, the example sets ACTIONS_WORLD_PULSE_RUN_DRY_RUN=false, and created_at is the insert time.
  - Evidence: `emit_sql_runtime` returns before publish when `run.dry_run` is true. `services/orion-actions/.env_example` sets ACTIONS_WORLD_PULSE_RUN_DRY_RUN=false. The review found no other material issue. The measure loop, the 19 experience-event clocks, and the required note words were left as they were.

## Restart required

After merge, from the clean primary checkout synced with origin/main. Do not run this from the worktree.

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

The read grant is separate, and it was not applied. The census does not need it. Orion's read-only checks of the five new tables do. Do not expect this file to grant `durable_admission_runs`.

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql
```

## Risks / concerns

- Severity: low
- Concern: the grant file is not applied, so orion_readonly still cannot SELECT the five new tables. Those tables hold json. A key-name sample found no arm-shaped key. The newest 300 `field_json` rows were sampled, not the whole table. temporal_self_day includes day_json. The grant is the same whole-table SELECT the earlier source grant uses.
- Mitigation: the measure pass uses the postgres writer, so the next census can measure without this grant. Apply the file when Orion should read those rows. The undo comment matches the grant list.

- Severity: low
- Concern: the live census is unchanged until orion-durable-runs is rebuilt. This path is UNVERIFIED.
- Mitigation: the registry tests load the real clocks file and build the measure SQL for every measurable clock. Rebuild after merge, then one census window should show unverified_source only for the twelve clocks whose notes name the skip.

- Severity: low
- Concern: a world-pulse retry the same morning, or a reminiscence run id ending in -a2, writes a second row and a short gap.
- Mitigation: the notes say so. The period was not changed. The measure pass was not given a new per-day collapse.

Opened issue #4998. A clock whose query returns no rows is stored as a measured silence (tick_count 0, burst, skip_reason null). This pull request does not change that. The measure loop was left as it is.

Opened issue #5010. Nothing flags a clock whose `source_coverage_sec` is only a fraction of the 14-day window. The receipt-poll note names that short span. The loop was not changed.

This pull request names the fix for issue #4874. It does not close any other issue.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4981
